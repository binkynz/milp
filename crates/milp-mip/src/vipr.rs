//! Parallel and single-worker iterative VIPR 1.0 proof recording, prerequisite
//! enforcement, canonical barrier stitching, and streaming verification emission.
//!
//! Enforces strict certification prerequisites (presolve disabled, cutting planes disabled,
//! conflict clauses disabled, and 1-to-1 identity scaling) across `Inline`, `Dedicated`, and
//! `Pool` execution backends, records worker-local [`stitch::WorkerProofFragment`]s during
//! epochs, stitches fragments deterministically in ascending [`milp_core::clock::WorkerId`] order
//! into immutable [`basis::ProofStepId`] handles independent of `CutPool` eviction, gates
//! `CutoffRef` assumptions strictly on gridded integer objectives with clean discharge on
//! optimal, infeasible, work-limited, memory-limited, and cancelled stops, and emits VIPR 1.0
//! certificates via an explicit-stack iterative two-pass `Enter`/`Exit` traversal.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, Daniel E. Steffy (2017). Verifying integer programming
//!   results. In Integer Programming and Combinatorial Optimization (IPCO 2017), LNCS 10328,
//!   Springer, pp. 148-160.
//! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual
//!   proof analysis in a numerically exact MIP solver. arXiv:2403.13567.
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.

pub mod basis;
pub mod dag;
pub mod derive;
pub mod emit;
pub mod leaf;
pub mod remap;
pub mod stitch;
#[cfg(test)]
mod stitch_tests;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::sync::Arc;

use num_rational::BigRational;
use thiserror::Error;

use milp_core::model::{column, level, problem};
use milp_core::{domain, exec, scale};
use milp_exact::number;
use milp_lp::solver as lp_solver;

use crate::config::{self, types};
use crate::node::store;

/// Errors raised when certified VIPR prerequisites fail or proof emission exceeds limits.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ViprError {
    /// Presolve must be disabled for certified VIPR proof emission.
    #[error("VIPR certification requires presolve to be disabled")]
    PresolveEnabled,
    /// Cutting planes must be disabled unless certified separation is active.
    #[error("VIPR certification requires cuts to be disabled")]
    CutsEnabled,
    /// Conflict clause learning must be disabled for certified VIPR proof emission.
    #[error("VIPR certification requires conflict clauses to be disabled")]
    ConflictClausesEnabled,
    /// Model scaling is not a 1-to-1 identity map.
    #[error("VIPR certification requires 1-to-1 identity scaling against raw coordinates")]
    NonIdentityScaling,
    /// Target objective level was invalid or missing.
    #[error("invalid lexicographic objective level {0:?}")]
    InvalidLevel(level::Id),
    /// Proof size exceeded the configured `proof_cap` byte budget.
    #[error("VIPR certificate size exceeded configured proof_cap of {cap} bytes")]
    ProofCapExceeded {
        /// Configured byte cap.
        cap: u64,
    },
    /// Proof capacity overflowed `u32` or `u64` limits.
    #[error("VIPR proof step or line index overflowed")]
    CapacityOverflow,
    /// Proof DAG referenced an unknown step or row identifier.
    #[error("VIPR proof referenced an unknown step or constraint")]
    UnknownReference,
    /// Proof DAG contained a cycle.
    #[error("VIPR proof DAG contained a cycle")]
    CyclicProofDag,
    /// Required exact bound axiom was missing for a column with nonzero dual residual.
    #[error("missing exact bound axiom on column {col} for VIPR dual combination")]
    MissingBoundAxiom {
        /// Zero-based column index.
        col: usize,
    },
    /// Farkas multipliers did not yield a strictly positive contradiction margin.
    #[error("Farkas multipliers did not produce a positive contradiction margin")]
    NonContradictoryFarkas,
    /// Leaf LP relaxation stopped with a verdict that cannot produce an exact dual or Farkas step.
    #[error("leaf LP relaxation returned non-certifiable verdict: {0}")]
    NonCertifiableLeafLp(&'static str),
    /// Claimed infeasibility alongside a feasible primal witness.
    #[error("cannot emit infeasible VIPR proof with a primal witness")]
    InfeasibleWithWitness,
    /// Underlying VIPR writer failed during streaming serialization.
    #[error("VIPR serialization failed: {0}")]
    Serialization(String),
    /// Exact LP leaf verification failed.
    #[error("LP verification error: {0}")]
    Lp(#[from] lp_solver::LpError),
}

/// Certification outcome recorded for a single level solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ViprStatus {
    /// Proof recording was not requested for this level.
    #[default]
    NotRequested,
    /// Proof certifies optimality, infeasibility, or a finite dual lower bound within `proof_cap`.
    Certified,
    /// Proof size exceeded the configured `proof_cap` byte budget.
    BudgetCapped,
    /// Solve stopped without deriving an infeasibility or finite dual lower bound proof.
    NotProven,
}

/// Whether an emitted VIPR document carries a proved infeasibility or finite lower bound claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProofClaimState {
    Unproven,
    Proven,
}

/// Emitted VIPR bytes paired with whether the proof establishes a non-trivial claim.
pub(crate) struct EmittedProof {
    pub(crate) bytes: Vec<u8>,
    pub(crate) claim_state: ProofClaimState,
}

/// Policy controlling whether an active gridded `CutoffRef` premise may be combined at a leaf.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CutoffUsage {
    /// May combine the leaf's dual bound with an active gridded `CutoffRef` assumption.
    #[default]
    Allowed,
    /// Must derive an assumption-free dual bound or Farkas proof without using `CutoffRef`.
    Disabled,
}

/// Validates that solver configuration, execution mode, and scaling satisfy all prerequisites for
/// single-worker or parallel certified VIPR 1.0 proof generation.
pub fn verify_prerequisites(
    cfg: &config::EngineConfig,
    execution: &exec::Execution,
    rescale: Option<&scale::Rescale>,
) -> Result<u64, ViprError> {
    let proof_cap = match cfg.runtime.certified {
        types::CertifiedMode::On { proof_cap } => proof_cap,
        types::CertifiedMode::Off => return Ok(0),
    };
    if cfg.relaxation.presolve.enabled.is_on() {
        return Err(ViprError::PresolveEnabled);
    }
    if cfg.relaxation.cuts.policy.enabled.is_on() {
        return Err(ViprError::CutsEnabled);
    }
    if cfg.search.conflict.switches.clauses.is_on() {
        return Err(ViprError::ConflictClausesEnabled);
    }
    let _ = execution;
    if let Some(rs) = rescale
        && !rs.is_identity()
    {
        return Err(ViprError::NonIdentityScaling);
    }

    Ok(proof_cap)
}

#[derive(Clone, Debug)]
pub(crate) struct BranchRecord {
    pub(crate) parent: Option<store::NodeId>,
    pub(crate) asm_step: Option<basis::ProofStepId>,
    pub(crate) children: Option<[(store::NodeId, domain::Side); 2]>,
    pub(crate) leaf_claim: Option<basis::ProvedClaim>,
    pub(crate) active_bounds: basis::NodeActiveBounds,
}

#[derive(Clone, Copy)]
pub(crate) enum TreeFrame {
    Enter(store::NodeId),
    Exit(store::NodeId),
}

/// Iterative VIPR 1.0 proof recorder coordinating parallel worker fragment stitching, search-tree
/// assumptions, leaf dual/Farkas derivations, gridded cutoff discharge, and stack-safe emission.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ViprRecorder {
    dag: dag::ProofDag,
    problem_col_count: usize,
    tree_nodes: BTreeMap<store::NodeId, BranchRecord>,
    proof_cap: u64,
}

impl ViprRecorder {
    /// Creates a new [`ViprRecorder`] after checking certified prerequisites.
    pub fn new(
        problem: &problem::MipProblem,
        active_level: level::Id,
        cfg: &config::EngineConfig,
        execution: &exec::Execution,
        rescale: Option<&scale::Rescale>,
    ) -> Result<Self, ViprError> {
        let proof_cap = verify_prerequisites(cfg, execution, rescale)?;
        let proof_dag = dag::ProofDag::from_problem(problem, active_level)?;
        let initial_bounds = basis::NodeActiveBounds::from_dag(&proof_dag);
        let mut tree_nodes = BTreeMap::new();
        tree_nodes.insert(
            store::NodeId::ROOT,
            BranchRecord {
                parent: None,
                asm_step: None,
                children: None,
                leaf_claim: None,
                active_bounds: initial_bounds,
            },
        );

        Ok(Self {
            dag: proof_dag,
            problem_col_count: problem.columns().len(),
            tree_nodes,
            proof_cap,
        })
    }

    /// Returns a reference to the underlying [`dag::ProofDag`].
    #[must_use]
    pub const fn dag(&self) -> &dag::ProofDag {
        &self.dag
    }

    /// Returns a mutable reference to the underlying [`dag::ProofDag`].
    #[must_use]
    pub const fn dag_mut(&mut self) -> &mut dag::ProofDag {
        &mut self.dag
    }

    /// Returns the active column bounds recorded for `node_id`.
    #[must_use]
    pub fn node_bounds(&self, node_id: store::NodeId) -> Option<&basis::NodeActiveBounds> {
        self.tree_nodes.get(&node_id).map(|rec| &rec.active_bounds)
    }

    /// Records a binary split of `parent_id` on `column <= below` (`down_id`) and
    /// `column >= below + 1` (`up_id`).
    pub fn record_branch(
        &mut self,
        parent_id: store::NodeId,
        col: column::Id,
        below: i64,
        down_id: store::NodeId,
        up_id: store::NodeId,
    ) -> Result<(), ViprError> {
        if down_id == up_id || down_id == parent_id || up_id == parent_id {
            return Err(ViprError::UnknownReference);
        }
        if self.tree_nodes.contains_key(&down_id) || self.tree_nodes.contains_key(&up_id) {
            return Err(ViprError::UnknownReference);
        }
        let parent_bounds = {
            let parent_rec = self
                .tree_nodes
                .get(&parent_id)
                .ok_or(ViprError::UnknownReference)?;
            if parent_rec.children.is_some() || parent_rec.leaf_claim.is_some() {
                return Err(ViprError::UnknownReference);
            }
            parent_rec.active_bounds.clone()
        };

        let down_asm = self
            .dag
            .assume_bound_for(col, domain::Side::Upper, below, down_id)?;
        let mut down_bounds = parent_bounds.clone();
        down_bounds.tighten(col.slot(), domain::Side::Upper, down_asm, below);

        let up_val = below.checked_add(1).ok_or(ViprError::CapacityOverflow)?;
        let up_asm = self
            .dag
            .assume_bound_for(col, domain::Side::Lower, up_val, up_id)?;
        let mut up_bounds = parent_bounds;
        up_bounds.tighten(col.slot(), domain::Side::Lower, up_asm, up_val);

        if let Some(parent_rec) = self.tree_nodes.get_mut(&parent_id) {
            parent_rec.children =
                Some([(down_id, domain::Side::Upper), (up_id, domain::Side::Lower)]);
        }
        self.tree_nodes.insert(
            down_id,
            BranchRecord {
                parent: Some(parent_id),
                asm_step: Some(down_asm),
                children: None,
                leaf_claim: None,
                active_bounds: down_bounds,
            },
        );
        self.tree_nodes.insert(
            up_id,
            BranchRecord {
                parent: Some(parent_id),
                asm_step: Some(up_asm),
                children: None,
                leaf_claim: None,
                active_bounds: up_bounds,
            },
        );

        Ok(())
    }

    /// Records a single-child fixing transition `parent_id -> open_child` where the
    /// complementary `closed_child` will be attached to a leaf proof via [`Self::record_leaf`],
    /// recording both branch assumptions so `unsplit_branches` discharges them cleanly.
    pub fn record_unary_branch(
        &mut self,
        parent_id: store::NodeId,
        col: column::Id,
        side: domain::Side,
        val: i64,
        open_child: store::NodeId,
        closed_child: store::NodeId,
    ) -> Result<(), ViprError> {
        let below = match side {
            domain::Side::Upper => val,
            domain::Side::Lower => val.checked_sub(1).ok_or(ViprError::CapacityOverflow)?,
        };
        let (down_id, up_id) = match side {
            domain::Side::Upper => (open_child, closed_child),
            domain::Side::Lower => (closed_child, open_child),
        };
        self.record_branch(parent_id, col, below, down_id, up_id)?;

        Ok(())
    }

    /// Attaches an exact leaf [`basis::ProvedClaim`] to `node_id`.
    pub fn record_leaf(
        &mut self,
        node_id: store::NodeId,
        claim: basis::ProvedClaim,
    ) -> Result<(), ViprError> {
        let rec = self
            .tree_nodes
            .get_mut(&node_id)
            .ok_or(ViprError::UnknownReference)?;
        if rec.children.is_some() || rec.leaf_claim.is_some() {
            return Err(ViprError::UnknownReference);
        }
        rec.leaf_claim = Some(claim);

        Ok(())
    }

    /// Returns `true` when `node_id` already has a recorded leaf or node claim.
    #[must_use]
    pub fn has_leaf_claim(&self, node_id: store::NodeId) -> bool {
        self.tree_nodes
            .get(&node_id)
            .is_some_and(|rec| rec.leaf_claim.is_some())
    }

    /// Returns all currently unbranched, unclosed leaf [`store::NodeId`]s in deterministic
    /// order.
    #[must_use]
    pub fn open_leaf_ids(&self) -> Vec<store::NodeId> {
        self.tree_nodes
            .iter()
            .filter(|(_, rec)| rec.children.is_none() && rec.leaf_claim.is_none())
            .map(|(&nid, _)| nid)
            .collect()
    }

    /// Installs or retrieves a gridded integer-objective `CutoffRef` premise on the global DAG.
    pub fn assume_gridded_cutoff(
        &mut self,
        incumbent_with_offset: &number::Rational,
    ) -> Result<Option<(basis::ProofStepId, BigRational)>, ViprError> {
        self.dag.assume_gridded_cutoff(incumbent_with_offset)
    }

    /// Builds an immutable [`stitch::ViprEpochSnapshot`] providing `task_nodes` with their active
    /// ancestor bounds and the epoch's committed global state.
    pub fn snapshot_for_nodes(
        &self,
        task_nodes: &[Option<store::NodeId>],
    ) -> Result<stitch::ViprEpochSnapshot, ViprError> {
        let committed_len = self.dag.committed_len()?;
        let mut task_bounds = Vec::with_capacity(task_nodes.len());
        for opt_nid in task_nodes {
            match opt_nid {
                Some(nid) => {
                    let bounds = self
                        .node_bounds(*nid)
                        .cloned()
                        .ok_or(ViprError::UnknownReference)?;
                    task_bounds.push(Some(bounds));
                }
                None => task_bounds.push(None),
            }
        }

        Ok(stitch::ViprEpochSnapshot::new(
            Arc::clone(self.dag.basis()),
            committed_len,
            self.dag.active_cutoff(),
            task_bounds,
        ))
    }

    /// Stitches worker-local [`stitch::WorkerProofFragment`]s into the global [`dag::ProofDag`]
    /// and search tree in ascending [`milp_core::clock::WorkerId`] order (`0..W`).
    pub fn stitch_fragments(
        &mut self,
        fragments: Vec<stitch::WorkerProofFragment>,
    ) -> Result<(), ViprError> {
        remap::stitch_epoch_fragments(&mut self.dag, &mut self.tree_nodes, fragments)
    }

    /// Discharges the recorded search tree iteratively up to [`store::NodeId::ROOT`],
    /// discharges any active gridded `CutoffRef` premises, and serializes the complete VIPR 1.0
    /// certificate into UTF-8 bytes.
    pub fn finish_and_emit(
        &mut self,
        incumbent_values: Option<&[number::Rational]>,
        incumbent_active_value: Option<&number::Rational>,
    ) -> Result<Vec<u8>, ViprError> {
        self.finish_and_emit_status(incumbent_values, incumbent_active_value, None)
            .map(|out| out.bytes)
    }

    pub(crate) fn finish_and_emit_status(
        &mut self,
        incumbent_values: Option<&[number::Rational]>,
        incumbent_active_value: Option<&number::Rational>,
        fallback_root_claim: Option<&basis::ProvedClaim>,
    ) -> Result<EmittedProof, ViprError> {
        let root_claim = self.collapse_tree_iteratively(store::NodeId::ROOT)?;
        let discharged = match root_claim {
            Some(claim) => {
                let fallback_inc = number::Rational::from(0);
                let inc_ref = incumbent_active_value.unwrap_or(&fallback_inc);
                Some(self.dag.discharge_cutoff(claim, inc_ref)?)
            }
            None => fallback_root_claim.cloned(),
        };
        let claim_state = if discharged.is_some() {
            ProofClaimState::Proven
        } else {
            ProofClaimState::Unproven
        };

        let witness: Option<Vec<(usize, BigRational)>> = incumbent_values.map(|vals| {
            vals.iter()
                .take(self.problem_col_count)
                .enumerate()
                .filter(|(_, v)| !v.is_zero())
                .map(|(col, v)| (col, v.to_big_rational()))
                .collect()
        });

        let bytes = emit::emit_vipr_bytes(
            &self.dag,
            discharged.as_ref(),
            witness.as_deref(),
            self.proof_cap,
        )?;

        Ok(EmittedProof { bytes, claim_state })
    }

    fn collapse_tree_iteratively(
        &mut self,
        root: store::NodeId,
    ) -> Result<Option<basis::ProvedClaim>, ViprError> {
        let mut proved: BTreeMap<store::NodeId, Option<basis::ProvedClaim>> = BTreeMap::new();
        let mut stack = vec![TreeFrame::Enter(root)];

        while let Some(frame) = stack.pop() {
            match frame {
                TreeFrame::Enter(nid) => {
                    let rec = self
                        .tree_nodes
                        .get(&nid)
                        .ok_or(ViprError::UnknownReference)?;
                    if let Some([(c1, _), (c2, _)]) = rec.children {
                        if c1 == c2 {
                            stack.push(TreeFrame::Exit(nid));
                            stack.push(TreeFrame::Enter(c1));
                        } else {
                            stack.push(TreeFrame::Exit(nid));
                            stack.push(TreeFrame::Enter(c2));
                            stack.push(TreeFrame::Enter(c1));
                        }
                    } else {
                        proved.insert(nid, rec.leaf_claim.clone());
                    }
                }
                TreeFrame::Exit(nid) => {
                    let rec = self
                        .tree_nodes
                        .get(&nid)
                        .ok_or(ViprError::UnknownReference)?
                        .clone();
                    let Some([(c1, s1), (c2, _)]) = rec.children else {
                        continue;
                    };
                    if c1 == c2 {
                        let p = proved.remove(&c1).flatten();
                        proved.insert(nid, p);
                        continue;
                    }
                    let (below_id, above_id) = match s1 {
                        domain::Side::Upper => (c1, c2),
                        domain::Side::Lower => (c2, c1),
                    };
                    let p_below = proved.remove(&below_id).flatten();
                    let p_above = proved.remove(&above_id).flatten();
                    let combined = match (p_below, p_above) {
                        (Some(pb), Some(pa)) => {
                            let asm_b = self
                                .tree_nodes
                                .get(&below_id)
                                .and_then(|r| r.asm_step)
                                .ok_or(ViprError::UnknownReference)?;
                            let asm_a = self
                                .tree_nodes
                                .get(&above_id)
                                .and_then(|r| r.asm_step)
                                .ok_or(ViprError::UnknownReference)?;
                            Some(self.dag.unsplit_branches(&pb, asm_b, &pa, asm_a)?)
                        }
                        _ => None,
                    };
                    proved.insert(nid, combined);
                }
            }
        }

        Ok(proved.remove(&root).flatten())
    }
}
