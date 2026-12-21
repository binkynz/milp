//! Cohesive runtime, carryover, and telemetry records backing [`super::ResumableTreeState`]
//! and [`super::SingleLevelResult`].

use std::sync::Arc;

#[cfg(feature = "vipr")]
use milp_cert as cert;
use milp_core::clock;
use milp_cuts::pool;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{conflict, metrics};
use milp_model::lp_bridge::basis;
use milp_presolve::postsolve;

use super::{CachedReducedState, DeferredRootPolish, StaticLexEmission};
#[cfg(feature = "vipr")]
use crate::vipr_bridge;
use crate::{branch, restart};

/// Runtime symmetry-detection scheduling state carried across tree-search slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SymmetryRuntime {
    pub(crate) first_branch_done: bool,
    pub(crate) lex_cuts: StaticLexEmission,
    pub(crate) next_periodic_nodes: u64,
}

impl Default for SymmetryRuntime {
    fn default() -> Self {
        Self {
            first_branch_done: false,
            lex_cuts: StaticLexEmission::Pending,
            next_periodic_nodes: 0,
        }
    }
}

/// Root-restart counter, trigger monitor, and optional suspended restart stage.
pub(crate) struct RestartRuntime {
    pub(crate) restarts_done: u32,
    pub(crate) monitor: restart::RestartMonitor,
    /// Restarted root stage stopped by a slice budget, resumed before the next tree epoch.
    pub(crate) pending_root: Option<restart::SuspendedRestartRoot>,
}

/// Current and entry-root reduced-cost fixing tables handed off to subsequent levels.
#[derive(Default)]
pub(crate) struct ReducedCostHandoff {
    pub(crate) root: Option<branch::reduced_costs::SafeReducedCostTable>,
    /// Entry root's table, kept after a root restart for the next level.
    pub(crate) entry: Option<branch::reduced_costs::SafeReducedCostTable>,
}

/// Root-stage basis, deferred polish snapshot, postsolve map, dual bound, and sub-MIP spend.
pub(crate) struct RootCarryover {
    pub(crate) basis: Option<basis::BasisState>,
    pub(crate) deferred_polish: Option<DeferredRootPolish>,
    pub(crate) initial_postsolve: Arc<postsolve::Postsolve>,
    pub(crate) initial_root_dual: Option<number::Rational>,
    pub(crate) sub_mip_sub_ticks: u64,
}

/// Prior-slice metrics, heuristic scheduler, and optional active VIPR recorder.
pub(crate) struct PriorTreeState {
    pub(crate) metrics: metrics::Metrics,
    pub(crate) heur: heur::scheduler::HeurScheduler,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_recorder: Option<vipr_bridge::TreeViprState>,
}

/// Surviving working-space tables and reduced-space caches carried across levels.
pub(crate) struct LevelCarryover {
    pub(crate) final_basis: Option<basis::BasisState>,
    pub(crate) surviving_cuts: pool::CutPool,
    pub(crate) surviving_clauses: conflict::ConflictStore,
    pub(crate) surviving_fixings: Vec<branch::reduced_costs::GlobalFixing>,
    pub(crate) surviving_pseudocosts: Option<branch::pseudocost::PendingPseudocostUpdates>,
    pub(crate) root_postsolve: Option<Arc<postsolve::Postsolve>>,
    pub(crate) root_reduced_costs: Option<branch::reduced_costs::SafeReducedCostTable>,
    pub(crate) cached_reduced: Option<CachedReducedState>,
}

/// Level execution metrics and cumulative deterministic work totals.
pub(crate) struct LevelTelemetry {
    pub(crate) metrics: metrics::Metrics,
    pub(crate) cumulative_sub_ticks: u64,
    pub(crate) cumulative_stats: clock::UnweightedStats,
}

/// Certification status and optional emitted VIPR proof artifact for one level.
pub(crate) struct LevelCertResult {
    pub(crate) vipr_status: crate::ViprStatus,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_proof: Option<cert::EmittedProof>,
}

/// Surviving working tables selected at single-level exit.
pub(super) struct SurvivingTables {
    pub(super) final_basis: Option<basis::BasisState>,
    pub(super) surviving_cuts: pool::CutPool,
    pub(super) surviving_clauses: conflict::ConflictStore,
    pub(super) surviving_fixings: Vec<branch::reduced_costs::GlobalFixing>,
    pub(super) surviving_pseudocosts: Option<branch::pseudocost::PendingPseudocostUpdates>,
}

pub(super) fn select_surviving_tables(
    keep_reduced: bool,
    clone_state: crate::holds::LexWorkingClone,
    fixings_table: &branch::reduced_costs::GlobalFixingTable,
    active_level: milp_core::problem::objective::LevelId,
) -> SurvivingTables {
    if keep_reduced {
        SurvivingTables {
            final_basis: clone_state.carried_basis,
            surviving_cuts: clone_state.carried_cuts,
            surviving_clauses: clone_state.carried_clauses,
            surviving_fixings: fixings_table.active_slice(active_level, None),
            surviving_pseudocosts: clone_state.carried_pseudocosts,
        }
    } else {
        SurvivingTables {
            final_basis: None,
            surviving_cuts: pool::CutPool::with_capacity(0),
            surviving_clauses: conflict::ConflictStore::with_limits(1, 1),
            surviving_fixings: Vec::new(),
            surviving_pseudocosts: None,
        }
    }
}

pub(crate) fn run_bounded_symmetry(
    problem: &milp_core::problem::Problem,
    mip_policy: &milp_model::policy::MipPolicy,
    remaining_cap: Option<u64>,
    cancel: Option<&clock::CancelToken>,
    clk: &mut clock::DetClock,
) -> Result<milp_sym::SymmetryDetection, crate::SearchError> {
    if let Some(cap) = remaining_cap {
        let mut frame = clk.push_frame_sub_ticks(cap.max(1));
        let det = milp_sym::detect_symmetries(
            problem,
            mip_policy.symmetry,
            milp_sym::graph::DetectionContext::default(),
            cancel,
            frame.clock_mut(),
        )?;
        let _ = frame.finish();
        Ok(det)
    } else {
        Ok(milp_sym::detect_symmetries(
            problem,
            mip_policy.symmetry,
            milp_sym::graph::DetectionContext::default(),
            cancel,
            clk,
        )?)
    }
}

pub(crate) fn is_column_identity(ps: &postsolve::Postsolve) -> bool {
    if ps.is_identity() {
        return true;
    }
    let (Some(orig_w), Some(red_w), Some(fates)) =
        (ps.original_width(), ps.reduced_width(), ps.column_fates())
    else {
        return false;
    };
    if orig_w != red_w {
        return false;
    }
    fates
        .iter()
        .enumerate()
        .all(|(idx, fate)| matches!(fate, postsolve::Fate::Kept(red) if red.slot() == idx))
}
