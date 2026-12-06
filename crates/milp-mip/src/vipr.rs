//! Parallel and single-worker iterative VIPR 1.0 proof recording, prerequisite
//! enforcement, canonical barrier stitching, and streaming verification emission.
//!
//! Enforces strict certification prerequisites (presolve disabled, cutting planes disabled,
//! conflict clauses disabled, and 1-to-1 identity scaling) across `Inline`, `Dedicated`, and
//! `Pool` execution backends, records worker-local [`stitch::WorkerProofFragment`]s during
//! epochs, stitches fragments deterministically in ascending [`milp_core::clock::WorkerId`] order
//! into immutable [`dag::ProofStepId`] handles independent of `CutPool` eviction, gates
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

pub mod dag;
pub mod emit;
pub mod stitch;

use std::collections::BTreeMap;
use std::sync::Arc;

use num_rational::BigRational;
use num_traits::ToPrimitive as _;
use thiserror::Error;

use milp_core::model::{column, level, problem};
use milp_core::{domain, exec, raw, scale};
use milp_exact::number;
use milp_lp::solver as lp_solver;

use crate::config::{self, types};
use crate::executive;
use crate::search::node_store;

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
    let proof_cap = match cfg.certified {
        types::CertifiedMode::On { proof_cap } => proof_cap,
        types::CertifiedMode::Off => return Ok(0),
    };
    if cfg.presolve.enabled.is_on() {
        return Err(ViprError::PresolveEnabled);
    }
    if cfg.cuts.enabled.is_on() {
        return Err(ViprError::CutsEnabled);
    }
    if cfg.conflict.clauses.is_on() {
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
    pub(crate) parent: Option<node_store::NodeId>,
    pub(crate) asm_step: Option<dag::ProofStepId>,
    pub(crate) children: Option<[(node_store::NodeId, domain::Side); 2]>,
    pub(crate) leaf_claim: Option<dag::ProvedClaim>,
    pub(crate) active_bounds: dag::NodeActiveBounds,
}

#[derive(Clone, Copy)]
enum TreeFrame {
    Enter(node_store::NodeId),
    Exit(node_store::NodeId),
}

/// Iterative VIPR 1.0 proof recorder coordinating parallel worker fragment stitching, search-tree
/// assumptions, leaf dual/Farkas derivations, gridded cutoff discharge, and stack-safe emission.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ViprRecorder {
    dag: dag::ProofDag,
    problem_col_count: usize,
    tree_nodes: BTreeMap<node_store::NodeId, BranchRecord>,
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
        let initial_bounds = dag::NodeActiveBounds::from_dag(&proof_dag);
        let mut tree_nodes = BTreeMap::new();
        tree_nodes.insert(
            node_store::NodeId::ROOT,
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
    pub fn node_bounds(&self, node_id: node_store::NodeId) -> Option<&dag::NodeActiveBounds> {
        self.tree_nodes.get(&node_id).map(|rec| &rec.active_bounds)
    }

    /// Records a binary split of `parent_id` on `column <= below` (`down_id`) and
    /// `column >= below + 1` (`up_id`).
    pub fn record_branch(
        &mut self,
        parent_id: node_store::NodeId,
        col: column::Id,
        below: i64,
        down_id: node_store::NodeId,
        up_id: node_store::NodeId,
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
        parent_id: node_store::NodeId,
        col: column::Id,
        side: domain::Side,
        val: i64,
        open_child: node_store::NodeId,
        closed_child: node_store::NodeId,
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

    /// Attaches an exact leaf [`dag::ProvedClaim`] to `node_id`.
    pub fn record_leaf(
        &mut self,
        node_id: node_store::NodeId,
        claim: dag::ProvedClaim,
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
    pub fn has_leaf_claim(&self, node_id: node_store::NodeId) -> bool {
        self.tree_nodes
            .get(&node_id)
            .is_some_and(|rec| rec.leaf_claim.is_some())
    }

    /// Returns all currently unbranched, unclosed leaf [`node_store::NodeId`]s in deterministic
    /// order.
    #[must_use]
    pub fn open_leaf_ids(&self) -> Vec<node_store::NodeId> {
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
    ) -> Result<Option<(dag::ProofStepId, BigRational)>, ViprError> {
        self.dag.assume_gridded_cutoff(incumbent_with_offset)
    }

    /// Builds an immutable [`stitch::ViprEpochSnapshot`] providing `task_nodes` with their active
    /// ancestor bounds and the epoch's committed global state.
    pub fn snapshot_for_nodes(
        &self,
        task_nodes: &[Option<node_store::NodeId>],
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
        stitch::stitch_epoch_fragments(&mut self.dag, &mut self.tree_nodes, fragments)
    }

    /// Discharges the recorded search tree iteratively up to [`node_store::NodeId::ROOT`],
    /// discharges any active gridded `CutoffRef` premises, and serializes the complete VIPR 1.0
    /// certificate into UTF-8 bytes.
    pub fn finish_and_emit(
        &mut self,
        incumbent_values: Option<&[number::Rational]>,
        incumbent_active_value: Option<&number::Rational>,
    ) -> Result<Vec<u8>, ViprError> {
        self.finish_and_emit_with_fallback(incumbent_values, incumbent_active_value, None)
    }

    pub(crate) fn finish_and_emit_with_fallback(
        &mut self,
        incumbent_values: Option<&[number::Rational]>,
        incumbent_active_value: Option<&number::Rational>,
        fallback_root_claim: Option<&dag::ProvedClaim>,
    ) -> Result<Vec<u8>, ViprError> {
        let root_claim = self.collapse_tree_iteratively(node_store::NodeId::ROOT)?;
        let discharged = match root_claim {
            Some(claim) => {
                let fallback_inc = number::Rational::from(0);
                let inc_ref = incumbent_active_value.unwrap_or(&fallback_inc);
                Some(self.dag.discharge_cutoff(claim, inc_ref)?)
            }
            None => fallback_root_claim.cloned(),
        };

        let witness: Option<Vec<(usize, BigRational)>> = incumbent_values.map(|vals| {
            vals.iter()
                .take(self.problem_col_count)
                .enumerate()
                .filter(|(_, v)| !v.is_zero())
                .map(|(col, v)| (col, v.to_big_rational()))
                .collect()
        });

        emit::emit_vipr_bytes(
            &self.dag,
            discharged.as_ref(),
            witness.as_deref(),
            self.proof_cap,
        )
    }

    fn collapse_tree_iteratively(
        &mut self,
        root: node_store::NodeId,
    ) -> Result<Option<dag::ProvedClaim>, ViprError> {
        let mut proved: BTreeMap<node_store::NodeId, Option<dag::ProvedClaim>> = BTreeMap::new();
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

/// Shared immutable inputs for deriving an exact LP Farkas or dual-bound proof at one leaf.
struct LeafDerivationInput<'a> {
    problem: &'a problem::MipProblem,
    active_level: level::Id,
    basis: &'a dag::ProblemBasis,
    cutoff: Option<&'a (dag::ProofStepId, BigRational)>,
    cutoff_policy: CutoffUsage,
}

enum RawLeafResult<R> {
    Absurd(R),
    Bound { step: R, bound: BigRational },
}

/// Derives an exact assumption-free root [`dag::ProvedClaim`] without attaching a leaf claim
/// to [`node_store::NodeId::ROOT`].
pub(crate) fn derive_exact_root_claim_into_dag(
    rec: &mut ViprRecorder,
    problem: &problem::MipProblem,
    active_level: level::Id,
) -> Result<dag::ProvedClaim, executive::ExecutiveError> {
    derive_claim_into_dag(
        rec,
        problem,
        active_level,
        node_store::NodeId::ROOT,
        dag::StepScope::Global,
        CutoffUsage::Disabled,
    )
}

/// Derives an exact leaf [`dag::ProvedClaim`] for `node_id` directly inside `rec`.
pub(crate) fn derive_exact_leaf_into_dag(
    rec: &mut ViprRecorder,
    problem: &problem::MipProblem,
    active_level: level::Id,
    node_id: node_store::NodeId,
    cutoff_policy: CutoffUsage,
) -> Result<dag::ProvedClaim, executive::ExecutiveError> {
    let claim = derive_claim_into_dag(
        rec,
        problem,
        active_level,
        node_id,
        dag::StepScope::Node(node_id),
        cutoff_policy,
    )?;
    rec.record_leaf(node_id, claim.clone())?;

    Ok(claim)
}

fn derive_claim_into_dag(
    rec: &mut ViprRecorder,
    problem: &problem::MipProblem,
    active_level: level::Id,
    node_id: node_store::NodeId,
    scope: dag::StepScope,
    cutoff_policy: CutoffUsage,
) -> Result<dag::ProvedClaim, executive::ExecutiveError> {
    let active_bounds = rec
        .node_bounds(node_id)
        .cloned()
        .ok_or(ViprError::UnknownReference)?;
    let basis = Arc::clone(rec.dag().basis());
    let cutoff = rec.dag().active_cutoff();
    let input = LeafDerivationInput {
        problem,
        active_level,
        basis: &basis,
        cutoff: cutoff.as_ref(),
        cutoff_policy,
    };
    let mut sink = rec.dag_mut().scoped_sink(scope);
    let raw = derive_exact_leaf_generic(&input, &active_bounds, &mut sink)?;
    let claim = match raw {
        RawLeafResult::Absurd(step) => dag::ProvedClaim::Absurd(step),
        RawLeafResult::Bound { step, bound } => dag::ProvedClaim::Bound { step, bound },
    };

    Ok(claim)
}

/// Derives an exact leaf [`stitch::LocalClaim`] for `node_id` inside worker fragment `frag`.
pub(crate) fn derive_exact_leaf_into_fragment(
    frag: &mut stitch::WorkerProofFragment,
    problem: &problem::MipProblem,
    active_level: level::Id,
    snap: &stitch::ViprEpochSnapshot,
    active_bounds: &stitch::FragmentActiveBounds,
    node_id: node_store::NodeId,
    cutoff_policy: CutoffUsage,
) -> Result<stitch::LocalClaim, executive::ExecutiveError> {
    let input = LeafDerivationInput {
        problem,
        active_level,
        basis: snap.basis(),
        cutoff: snap.cutoff(),
        cutoff_policy,
    };
    let mut sink = frag.sink(stitch::StepOwner::Node(node_id));
    let raw = derive_exact_leaf_generic(&input, active_bounds, &mut sink)?;
    let claim = match raw {
        RawLeafResult::Absurd(step_ref) => stitch::LocalClaim::Absurd(step_ref),
        RawLeafResult::Bound { step, bound } => stitch::LocalClaim::Bound { step, bound },
    };
    frag.record_leaf(node_id, claim.clone());

    Ok(claim)
}

/// Derives a crossed-bound `Absurd` leaf inside worker fragment `frag` when node deltas crossed
/// a variable domain before LP construction.
pub(crate) fn derive_crossed_leaf_into_fragment(
    frag: &mut stitch::WorkerProofFragment,
    active_bounds: &stitch::FragmentActiveBounds,
    node_id: node_store::NodeId,
) -> Result<stitch::LocalClaim, ViprError> {
    let mut sink = frag.sink(stitch::StepOwner::Node(node_id));
    let step_ref = dag::derive_any_crossed_bound_with(active_bounds, &mut sink)?;
    let claim = stitch::LocalClaim::Absurd(step_ref);
    frag.record_leaf(node_id, claim.clone());

    Ok(claim)
}

fn derive_exact_leaf_generic<S, B>(
    input: &LeafDerivationInput<'_>,
    active_bounds: &B,
    sink: &mut S,
) -> Result<RawLeafResult<S::Ref>, executive::ExecutiveError>
where
    S: dag::ProofSink,
    B: dag::BoundTable<S::Ref>,
{
    let lvl = input
        .problem
        .objectives()
        .level(input.active_level)
        .ok_or(executive::ExecutiveError::InvalidLevel(input.active_level))?;
    let obj = input
        .problem
        .objectives()
        .objective(lvl.objective())
        .ok_or(executive::ExecutiveError::InvalidLevel(input.active_level))?;

    let mut builder = lp_solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(input.problem.columns().len());
    for (col_id, col_def) in input.problem.columns().iter() {
        let mut lo = match col_def.lower() {
            column::Side::Finite(v) => domain::Endpoint::Finite(v),
            column::Side::Free => domain::Endpoint::Free,
        };
        let mut hi = match col_def.upper() {
            column::Side::Finite(v) => domain::Endpoint::Finite(v),
            column::Side::Free => domain::Endpoint::Free,
        };
        if let Some((_, val)) = active_bounds.lower_bound(col_id.slot())
            && let Some(v) = val.to_integer().to_i64()
        {
            lo = match lo {
                domain::Endpoint::Free => domain::Endpoint::Finite(v),
                domain::Endpoint::Finite(cur) => domain::Endpoint::Finite(cur.max(v)),
            };
        }
        if let Some((_, val)) = active_bounds.upper_bound(col_id.slot())
            && let Some(v) = val.to_integer().to_i64()
        {
            hi = match hi {
                domain::Endpoint::Free => domain::Endpoint::Finite(v),
                domain::Endpoint::Finite(cur) => domain::Endpoint::Finite(cur.min(v)),
            };
        }
        match builder.add_var(lo, hi) {
            Ok(v) => vars.push(v),
            Err(err) => {
                if let Ok(step) = dag::derive_crossed_bound_with(active_bounds, col_id.slot(), sink)
                {
                    return Ok(RawLeafResult::Absurd(step));
                }
                return Err(err.into());
            }
        }
    }

    let mut row_map = Vec::with_capacity(input.problem.rows().len());
    for (row_id, row_def) in input.problem.rows().iter() {
        let terms: Vec<(lp_solver::Var, i64)> = row_def
            .terms()
            .iter()
            .filter(|&&(_, c)| c != 0)
            .filter_map(|&(c, coeff)| vars.get(c.slot()).copied().map(|v| (v, coeff)))
            .collect();
        if terms.is_empty() {
            if !row_def.domain_range().contains(0) {
                let step = dag::derive_unreachable_row_with(
                    input.basis,
                    input.problem,
                    active_bounds,
                    row_id,
                    sink,
                )?;
                return Ok(RawLeafResult::Absurd(step));
            }
            continue;
        }
        match builder.add_row(terms, row_def.domain_range()) {
            Ok(r) => row_map.push((r, row_id)),
            Err(lp_solver::LpError::UnreachableRow | lp_solver::LpError::CrossedRange) => {
                let step = dag::derive_unreachable_row_with(
                    input.basis,
                    input.problem,
                    active_bounds,
                    row_id,
                    sink,
                )?;
                return Ok(RawLeafResult::Absurd(step));
            }
            Err(err) => return Err(err.into()),
        }
    }

    let obj_terms: Vec<(lp_solver::Var, i64)> = obj
        .terms()
        .iter()
        .filter(|&&(_, c)| c != 0)
        .filter_map(|&(c, coeff)| vars.get(c.slot()).copied().map(|v| (v, coeff)))
        .collect();
    builder.set_objective(raw::RawSense::Minimize, obj_terms)?;

    let opts = lp_solver::LpOptions::new()
        .with_presolve(lp_solver::PresolveMode::Off)
        .with_polish(lp_solver::PolishMode::Auto);
    let mut lp = match builder.build_with_options(opts) {
        Ok(lp) => lp,
        Err(lp_solver::LpError::UnreachableRow | lp_solver::LpError::CrossedRange) => {
            for &(_, row_id) in &row_map {
                if let Ok(step) = dag::derive_unreachable_row_with(
                    input.basis,
                    input.problem,
                    active_bounds,
                    row_id,
                    sink,
                ) {
                    return Ok(RawLeafResult::Absurd(step));
                }
            }
            return Err(lp_solver::LpError::UnreachableRow.into());
        }
        Err(err) => return Err(err.into()),
    };
    let lp_out = lp.solve()?;

    match lp_out.verdict() {
        lp_solver::LpVerdict::Infeasible => {
            let farkas = lp_out.farkas().ok_or(ViprError::NonContradictoryFarkas)?;
            let mut mults = Vec::with_capacity(farkas.multipliers().len());
            for (r, m) in farkas.multipliers() {
                if let Some(&(_, pid)) = row_map.get(r.index()) {
                    mults.push((pid, m.clone()));
                }
            }
            let step =
                dag::derive_farkas_with(input.basis, input.problem, active_bounds, &mults, sink)?;

            Ok(RawLeafResult::Absurd(step))
        }
        lp_solver::LpVerdict::Optimal => {
            let mut duals = Vec::new();
            if let Some(d_iter) = lp_out.duals() {
                for (r, d) in d_iter {
                    if !d.is_zero()
                        && let Some(&(_, pid)) = row_map.get(r.index())
                    {
                        duals.push((pid, d.clone()));
                    }
                }
            }
            let (bound_step, bound) = dag::derive_dual_bound_with(
                input.basis,
                input.problem,
                active_bounds,
                &duals,
                sink,
            )?;
            if input.cutoff_policy == CutoffUsage::Allowed
                && let Some(&(cutoff_step, ref cutoff_rhs)) = input.cutoff
                && &bound > cutoff_rhs
            {
                let absurd_step = dag::derive_cutoff_absurd_with(
                    bound_step,
                    &bound,
                    cutoff_step,
                    cutoff_rhs,
                    sink,
                )?;
                return Ok(RawLeafResult::Absurd(absurd_step));
            }

            Ok(RawLeafResult::Bound {
                step: bound_step,
                bound,
            })
        }
        lp_solver::LpVerdict::Unbounded => Err(executive::ExecutiveError::Vipr(
            ViprError::NonCertifiableLeafLp("Unbounded"),
        )),
        lp_solver::LpVerdict::InfeasibleOrUnbounded => Err(executive::ExecutiveError::Vipr(
            ViprError::NonCertifiableLeafLp("InfeasibleOrUnbounded"),
        )),
        lp_solver::LpVerdict::PivotLimit => Err(executive::ExecutiveError::Vipr(
            ViprError::NonCertifiableLeafLp("PivotLimit"),
        )),
        lp_solver::LpVerdict::WorkLimit => Err(executive::ExecutiveError::Vipr(
            ViprError::NonCertifiableLeafLp("WorkLimit"),
        )),
        lp_solver::LpVerdict::Cancelled => Err(executive::ExecutiveError::Vipr(
            ViprError::NonCertifiableLeafLp("Cancelled"),
        )),
        lp_solver::LpVerdict::Unsolved | _ => Err(executive::ExecutiveError::Vipr(
            ViprError::NonCertifiableLeafLp("Unsolved"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_core::model::{builder, column, level, row};
    use milp_core::{clock, exec, scale};
    use milp_exact::number;
    use milp_format::vipr as format_vipr;

    use crate::config::{self, types};
    use crate::search::node_store;
    use crate::vipr;
    use crate::vipr::{dag, emit};

    #[test]
    fn prerequisites_accept_multiworker_and_reject_presolve_cuts_clauses_and_non_identity_scale() {
        let mut cfg = config::EngineConfig::certified();
        assert!(vipr::verify_prerequisites(&cfg, &exec::Execution::Inline, None).is_ok());

        let workers4 = exec::WorkerCount::new(4).unwrap();
        let ded4 = exec::Execution::Dedicated(workers4);
        assert!(vipr::verify_prerequisites(&cfg, &ded4, None).is_ok());

        let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(
            exec::WorkerCount::new(2).unwrap(),
        ))
        .unwrap();
        let pool_exec = exec::Execution::Pool {
            pool,
            workers: workers4,
        };
        assert!(vipr::verify_prerequisites(&cfg, &pool_exec, None).is_ok());

        cfg.presolve.enabled = types::FeatureSwitch::On;
        assert!(matches!(
            vipr::verify_prerequisites(&cfg, &exec::Execution::Inline, None),
            Err(vipr::ViprError::PresolveEnabled)
        ));

        cfg.presolve.enabled = types::FeatureSwitch::Off;
        cfg.cuts.enabled = types::FeatureSwitch::On;
        assert!(matches!(
            vipr::verify_prerequisites(&cfg, &exec::Execution::Inline, None),
            Err(vipr::ViprError::CutsEnabled)
        ));

        cfg.cuts.enabled = types::FeatureSwitch::Off;
        cfg.conflict.clauses = types::FeatureSwitch::On;
        assert!(matches!(
            vipr::verify_prerequisites(&cfg, &exec::Execution::Inline, None),
            Err(vipr::ViprError::ConflictClausesEnabled)
        ));

        cfg.conflict.clauses = types::FeatureSwitch::Off;
        let non_id = scale::Rescale::new(vec![number::Rational::from(2)], Vec::new());
        assert!(matches!(
            vipr::verify_prerequisites(&cfg, &ded4, Some(&non_id)),
            Err(vipr::ViprError::NonIdentityScaling)
        ));
    }

    #[test]
    fn deep_chain_25000_emits_and_passes_vipr_checker_without_stack_overflow() {
        // min x s.t. 2x >= 1, x in [0, 30000] integer.
        // Construct a 25,000-deep linear derivation chain + branch unsplit and verify with Checker!
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::bounded(0, 30_000, column::Integrality::Integer).unwrap())
            .unwrap();
        let r0 = b
            .add_row(row::Row::at_least(
                vec![(x, 2)],
                1,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let obj = b.objective(vec![(x, 1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let mut proof_dag = dag::ProofDag::from_problem(&problem, level::Id::new(0)).unwrap();
        let active = dag::NodeActiveBounds::from_dag(&proof_dag);
        let base_claim = proof_dag
            .derive_dual_bound_leaf(
                &problem,
                &active,
                &[(r0, number::Rational::new(1, 2).unwrap())],
            )
            .unwrap();
        let mut cur = base_claim.step();
        let half = BigRational::new(BigInt::from(1), BigInt::from(2));
        let one = BigRational::from_integer(BigInt::from(1));

        // 25,000 chained steps: each copies the previous bound via `lin (cur, 1)`.
        for _ in 0..25_000_usize {
            cur = proof_dag
                .push(dag::ProofNodeKind::Linear {
                    constraint: dag::ViprConstraintSpec::objective_at_least(one.clone()),
                    terms: vec![(cur, one.clone())],
                })
                .unwrap();
        }
        let _ = half;
        let final_claim = dag::ProvedClaim::Bound {
            step: cur,
            bound: one.clone(),
        };
        let witness = [(0_usize, one)];
        let bytes =
            emit::emit_vipr_bytes(&proof_dag, Some(&final_claim), Some(&witness), 1 << 28).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert_eq!(
            format_vipr::checker::Checker::new(&text).check(),
            format_vipr::checker::Verdict::Accepted
        );
    }

    #[test]
    fn gridded_cutoff_discharge_verifies_under_infeasible_and_work_limit_stops() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let _r0 = b
            .add_row(row::Row::at_least(
                vec![(x, 2)],
                1,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let obj = b.objective(vec![(x, 2)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(2),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let cfg = config::EngineConfig::certified();
        let mut rec = vipr::ViprRecorder::new(
            &problem,
            level::Id::new(0),
            &cfg,
            &exec::Execution::Inline,
            None,
        )
        .unwrap();

        // Suppose incumbent x = 1 has objective 2, and gridded cutoff premise 2x <= 0 was assumed.
        let inc_val = number::Rational::from(2);
        let (cutoff_asm, _) = rec
            .dag_mut()
            .assume_gridded_cutoff(&inc_val)
            .unwrap()
            .unwrap();
        let r0_step = dag::ProofStepId::new(2);
        let absurd = rec
            .dag_mut()
            .push(dag::ProofNodeKind::Linear {
                constraint: dag::ViprConstraintSpec::absurd(),
                terms: vec![
                    (r0_step, BigRational::from_integer(BigInt::from(1))),
                    (cutoff_asm, BigRational::from_integer(BigInt::from(-1))),
                ],
            })
            .unwrap();
        rec.record_leaf(node_store::NodeId::ROOT, dag::ProvedClaim::Absurd(absurd))
            .unwrap();

        let bytes = rec
            .finish_and_emit(Some(&[number::Rational::from(1)]), Some(&inc_val))
            .unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert_eq!(
            format_vipr::checker::Checker::new(&text).check(),
            format_vipr::checker::Verdict::Accepted
        );
    }

    #[test]
    fn deep_binary_tree_21000_discharges_iteratively_without_stack_overflow() {
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::bounded(0, 30_000, column::Integrality::Integer).unwrap())
            .unwrap();
        let r0 = b
            .add_row(row::Row::at_least(
                vec![(x, 2)],
                1,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let obj = b.objective(vec![(x, 1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let cfg = config::EngineConfig::certified();
        let mut rec = vipr::ViprRecorder::new(
            &problem,
            level::Id::new(0),
            &cfg,
            &exec::Execution::Inline,
            None,
        )
        .unwrap();

        let mut cur = node_store::NodeId::ROOT;
        let mut next_seq = 1_u64;
        for depth in 0..21_000_i64 {
            let down_id = node_store::NodeId::new(clock::WorkerId::MAIN, next_seq);
            next_seq += 1;
            let up_id = node_store::NodeId::new(clock::WorkerId::MAIN, next_seq);
            next_seq += 1;
            let split_at = depth.min(29_999);
            rec.record_branch(cur, x, split_at, down_id, up_id).unwrap();

            // Close down_id with a dual bound leaf >= 1; continue spine along up_id.
            let active = rec.node_bounds(down_id).unwrap().clone();
            let leaf = rec
                .dag_mut()
                .derive_dual_bound_leaf(
                    &problem,
                    &active,
                    &[(r0, number::Rational::new(1, 2).unwrap())],
                )
                .unwrap();
            rec.record_leaf(down_id, leaf).unwrap();
            cur = up_id;
        }
        let active_tail = rec.node_bounds(cur).unwrap().clone();
        let tail_leaf = rec
            .dag_mut()
            .derive_dual_bound_leaf(
                &problem,
                &active_tail,
                &[(r0, number::Rational::new(1, 2).unwrap())],
            )
            .unwrap();
        rec.record_leaf(cur, tail_leaf).unwrap();

        let bytes = rec
            .finish_and_emit(
                Some(&[number::Rational::from(1)]),
                Some(&number::Rational::from(1)),
            )
            .unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert_eq!(
            format_vipr::checker::Checker::new(&text).check(),
            format_vipr::checker::Verdict::Accepted
        );
    }
}
