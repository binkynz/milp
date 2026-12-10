//! Proof checking, exact leaf verification, and VIPR 1.0 proof DAG stitching.
//!
//! Provides certification policies and, when the optional `vipr` feature is enabled, coordinates
//! parallel worker-local proof fragment recording, canonical epoch-barrier stitching, cut-pool
//! independent `ProofStepId` commitment, gridded cutoff discharge, and explicit-stack iterative
//! two-pass VIPR 1.0 emission.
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

#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub mod basis;
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub mod dag;
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub mod derive;
#[cfg(feature = "vipr")]
pub(crate) mod derive_cut;
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub mod emit;
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub mod leaf;
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub mod remap;
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub mod stitch;

#[cfg(feature = "vipr")]
use std::collections::BTreeMap;
#[cfg(feature = "vipr")]
use std::sync::Arc;

#[cfg(feature = "vipr")]
use num_rational::BigRational;
#[cfg(feature = "vipr")]
use thiserror::Error;

#[cfg(feature = "vipr")]
use milp_core::problem::{column, constraint, objective};
#[cfg(feature = "vipr")]
use milp_core::space::node as space_node;
#[cfg(feature = "vipr")]
use milp_core::{domain, scale};
#[cfg(feature = "vipr")]
use milp_exact::number;

use crate::policy;

/// Summary configuration binding certification behavior to a [`policy::CertPolicy`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CertContext {
    /// Active certification policy.
    pub policy: policy::CertPolicy,
}

/// Canonical root [`space_node::NodeId`] (`epoch = 0, sequence = 0`) anchored at the top of
/// certified proof trees.
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
#[must_use]
pub fn root_node_id() -> space_node::NodeId {
    space_node::NodeId::new(0, 0)
}

/// Errors raised when certified VIPR prerequisites fail or proof emission exceeds limits.
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ViprError {
    /// Conflict clause learning must be disabled when standalone conflict clauses are not
    /// re-derived into VIPR proof steps.
    #[error("VIPR certification requires conflict clauses to be disabled")]
    ConflictClausesEnabled,
    /// Model scaling is not a 1-to-1 identity map.
    #[error("VIPR certification requires 1-to-1 identity scaling against raw coordinates")]
    NonIdentityScaling,
    /// Target objective level was invalid or missing.
    #[error("invalid lexicographic objective level {0:?}")]
    InvalidLevel(objective::LevelId),
    /// Proof size exceeded the configured `proof_cap` byte budget.
    #[error("VIPR certificate size exceeded configured proof_cap of {cap} bytes")]
    ProofCapExceeded {
        /// Configured byte cap.
        cap: u64,
    },
    /// Proof capacity overflowed `u32` or `u64` limits.
    #[error("VIPR proof step or line index overflowed")]
    CapacityOverflow,
    /// Proof DAG referenced an unknown step, node, or constraint identifier.
    #[error("VIPR proof referenced an unknown step, node, or constraint")]
    UnknownReference,
    /// Proof DAG contained a dependency cycle.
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
    /// Missing or non-linear cut proof premise prevented translating a cut into VIPR steps.
    #[error("cut proof {0:?} cannot be lowered into a self-contained VIPR derivation")]
    UnsupportedCutProof(Option<constraint::Id>),
    /// LP lowering or simplex solve error occurred while proving a leaf.
    #[error("LP verification error: {0}")]
    Lp(String),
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

/// Policy controlling whether an active gridded `CutoffRef` premise may be combined at a leaf.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CutoffUsage {
    /// May combine the leaf's dual bound with an active gridded cutoff assumption.
    #[default]
    Allowed,
    /// Must derive an assumption-free dual bound or Farkas proof without using a cutoff premise.
    Disabled,
}

/// Whether an emitted VIPR document carries a proved infeasibility or finite lower bound claim.
#[cfg(feature = "vipr")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProofClaimState {
    Unproven,
    Proven,
}

/// Emitted VIPR bytes paired with whether the proof establishes a non-trivial claim.
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmittedProof {
    /// Serialized VIPR 1.0 document bytes.
    pub bytes: Vec<u8>,
    /// True when the emitted proof establishes a proved infeasibility or dual bound claim.
    pub proven: bool,
}

#[cfg(feature = "vipr")]
#[derive(Clone, Debug)]
pub(crate) struct BranchRecord {
    pub(crate) parent: Option<space_node::NodeId>,
    pub(crate) asm_step: Option<basis::ProofStepId>,
    pub(crate) children: Option<[(space_node::NodeId, domain::Side); 2]>,
    pub(crate) leaf_claim: Option<basis::ProvedClaim>,
    pub(crate) active_bounds: basis::NodeActiveBounds,
}

#[cfg(feature = "vipr")]
#[derive(Clone, Copy)]
enum TreeFrame {
    Enter(space_node::NodeId),
    Exit(space_node::NodeId),
}

/// Default proof cap in bytes (`256 MiB`) when [`policy::CertifiedMode::Vipr`] is active.
#[cfg(feature = "vipr")]
pub const DEFAULT_PROOF_CAP_BYTES: u64 = 256 * 1024 * 1024;

/// Validates that solver policy and model scaling satisfy certification prerequisites.
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub fn verify_prerequisites(
    mip_policy: &policy::MipPolicy,
    rescale: Option<&scale::Rescale>,
    proof_cap: u64,
) -> Result<u64, ViprError> {
    if mip_policy.cert.mode != policy::CertifiedMode::Vipr {
        return Ok(0);
    }
    if mip_policy.kernel.conflict_clauses.is_on() {
        return Err(ViprError::ConflictClausesEnabled);
    }
    if let Some(rs) = rescale
        && !rs.is_identity()
    {
        return Err(ViprError::NonIdentityScaling);
    }

    Ok(proof_cap.max(1))
}

/// Iterative VIPR 1.0 proof recorder coordinating parallel worker fragment stitching, search-tree
/// assumptions, leaf dual/Farkas derivations, gridded cutoff discharge, and stack-safe emission.
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ViprRecorder {
    dag: dag::ProofDag,
    problem_col_count: usize,
    tree_nodes: BTreeMap<space_node::NodeId, BranchRecord>,
    proof_cap: u64,
}

#[cfg(feature = "vipr")]
impl ViprRecorder {
    /// Creates a new [`ViprRecorder`] for `problem` at `active_level` with byte cap `proof_cap`.
    pub fn new(
        problem: &milp_core::problem::Problem,
        active_level: objective::LevelId,
        mip_policy: &policy::MipPolicy,
        proof_cap: u64,
    ) -> Result<Self, ViprError> {
        let cap = verify_prerequisites(mip_policy, problem.rescale(), proof_cap)?;
        let effective_cap = if cap == 0 {
            DEFAULT_PROOF_CAP_BYTES
        } else {
            cap
        };
        let proof_dag = dag::ProofDag::from_problem(problem, active_level)?;
        let initial_bounds = basis::NodeActiveBounds::from_dag(&proof_dag);
        let mut tree_nodes = BTreeMap::new();
        tree_nodes.insert(
            root_node_id(),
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
            proof_cap: effective_cap,
        })
    }

    /// Borrows the underlying immutable [`dag::ProofDag`].
    #[must_use]
    pub const fn dag(&self) -> &dag::ProofDag {
        &self.dag
    }

    /// Mutably borrows the underlying [`dag::ProofDag`].
    #[must_use]
    pub const fn dag_mut(&mut self) -> &mut dag::ProofDag {
        &mut self.dag
    }

    /// Returns active column bounds recorded for `node_id`.
    #[must_use]
    pub fn node_bounds(&self, node_id: space_node::NodeId) -> Option<&basis::NodeActiveBounds> {
        self.tree_nodes.get(&node_id).map(|rec| &rec.active_bounds)
    }

    /// Records a binary split of `parent_id` on `col <= below` (`down_id`) and
    /// `col >= below + 1` (`up_id`).
    pub fn record_branch(
        &mut self,
        parent_id: space_node::NodeId,
        col: column::Id,
        below: i64,
        down_id: space_node::NodeId,
        up_id: space_node::NodeId,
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

    /// Attaches an exact leaf [`basis::ProvedClaim`] to `node_id`.
    pub fn record_leaf(
        &mut self,
        node_id: space_node::NodeId,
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

    /// Returns `true` when `node_id` already holds a recorded leaf claim.
    #[must_use]
    pub fn has_leaf_claim(&self, node_id: space_node::NodeId) -> bool {
        self.tree_nodes
            .get(&node_id)
            .is_some_and(|rec| rec.leaf_claim.is_some())
    }

    /// Returns all currently unbranched, unclosed leaf nodes in deterministic canonical order.
    #[must_use]
    pub fn open_leaf_ids(&self) -> Vec<space_node::NodeId> {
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
    /// ancestor bounds and the epoch's committed global DAG prefix.
    pub fn snapshot_for_nodes(
        &self,
        task_nodes: &[(milp_core::clock::WorkerId, Option<space_node::NodeId>)],
    ) -> Result<stitch::ViprEpochSnapshot, ViprError> {
        let committed_len = self.dag.committed_len()?;
        let mut task_bounds = BTreeMap::new();
        for &(worker, opt_nid) in task_nodes {
            if let Some(nid) = opt_nid {
                let bounds = self
                    .node_bounds(nid)
                    .cloned()
                    .ok_or(ViprError::UnknownReference)?;
                task_bounds.insert(worker, bounds);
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

    /// Collapses the search tree iteratively up to root, discharges active gridded cutoff
    /// assumptions, and serializes the complete VIPR 1.0 certificate into UTF-8 bytes.
    pub fn finish_and_emit(
        &mut self,
        incumbent_values: Option<&[number::Rational]>,
        incumbent_active_value: Option<&number::Rational>,
        fallback_root_claim: Option<&basis::ProvedClaim>,
    ) -> Result<EmittedProof, ViprError> {
        let root_claim = self.collapse_tree_iteratively(root_node_id())?;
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

        Ok(EmittedProof {
            bytes,
            proven: claim_state == ProofClaimState::Proven,
        })
    }

    fn collapse_tree_iteratively(
        &mut self,
        root: space_node::NodeId,
    ) -> Result<Option<basis::ProvedClaim>, ViprError> {
        let mut proved: BTreeMap<space_node::NodeId, Option<basis::ProvedClaim>> = BTreeMap::new();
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
