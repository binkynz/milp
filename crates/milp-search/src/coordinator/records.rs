//! Cohesive runtime, carryover, and telemetry records backing [`super::ResumableTreeState`]
//! and [`super::SingleLevelResult`].

use std::sync::Arc;

#[cfg(feature = "vipr")]
use milp_cert as cert;
use milp_core::{clock, problem, proof, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{cert_policy, conflict, metrics};
use milp_model::lp_bridge::basis;
#[cfg(feature = "vipr")]
use milp_model::policy;
use milp_presolve::postsolve;

use super::slice_policy;
#[cfg(feature = "vipr")]
use crate::vipr_bridge;
use crate::{self as search, branch, restart};

/// Runtime symmetry-detection scheduling state carried across tree-search slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SymmetryRuntime {
    pub(crate) first_branch_done: bool,
    pub(crate) lex_cuts: super::StaticLexEmission,
    pub(crate) next_periodic_nodes: u64,
}

impl Default for SymmetryRuntime {
    fn default() -> Self {
        Self {
            first_branch_done: false,
            lex_cuts: super::StaticLexEmission::Pending,
            next_periodic_nodes: 0,
        }
    }
}

/// Root-restart counter, trigger monitor, and optional suspended restart stage.
pub(crate) struct RestartRuntime {
    pub(crate) restarts_done: u32,
    pub(crate) monitor: restart::RestartMonitor,
    /// Restarted root stage stopped by a slice budget, resumed before the next tree epoch.
    pub(crate) pending_root: Option<restart::root_restart::SuspendedRestartRoot>,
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
    pub(crate) deferred_polish: Option<super::DeferredRootPolish>,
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
    /// [`crate::holds::LexWorkingClone::carried_below`] of `surviving_cuts`.
    pub(crate) carried_below: u64,
    pub(crate) surviving_clauses: conflict::ConflictStore,
    pub(crate) surviving_fixings: Vec<branch::reduced_costs::GlobalFixing>,
    pub(crate) surviving_pseudocosts: Option<branch::pseudocost::PendingPseudocostUpdates>,
    pub(crate) root_postsolve: Option<Arc<postsolve::Postsolve>>,
    pub(crate) root_reduced_costs: Option<branch::reduced_costs::SafeReducedCostTable>,
    pub(crate) cached_reduced: Option<super::CachedReducedState>,
}

/// Level execution metrics and cumulative deterministic work totals.
pub(crate) struct LevelTelemetry {
    pub(crate) metrics: metrics::Metrics,
    pub(crate) closes: branch::close_reason::CloseCounts,
    pub(crate) cumulative_sub_ticks: u64,
    pub(crate) cumulative_stats: clock::UnweightedStats,
}

impl LevelTelemetry {
    /// Telemetry of a level left before the tree closed any node.
    pub(super) fn without_closes(metrics: metrics::Metrics, clk: &clock::GlobalClock) -> Self {
        Self {
            metrics,
            closes: branch::close_reason::CloseCounts::default(),
            cumulative_sub_ticks: clk.cumulative_sub_ticks(),
            cumulative_stats: clk.cumulative_stats(),
        }
    }
}

/// Certification status and optional emitted VIPR proof artifact for one level.
pub(crate) struct LevelCertResult {
    pub(crate) vipr_status: crate::ViprStatus,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_proof: Option<cert::EmittedProof>,
}

impl LevelCertResult {
    /// Result of a level that emitted no proof.
    pub(super) const fn unproven(cert_pol: cert_policy::CertificationPolicy) -> Self {
        Self {
            vipr_status: if cert_pol.emit_vipr_certificate {
                crate::ViprStatus::NotProven
            } else {
                crate::ViprStatus::NotRequested
            },
            #[cfg(feature = "vipr")]
            vipr_proof: None,
        }
    }
}

/// Outcome of a level that has not been held yet, charged with the level work of `clk`.
pub(super) fn unheld_outcome(
    level: problem::objective::LevelId,
    status: search::SolveStatus,
    best_dual_bound: Option<number::Rational>,
    best_incumbent: Option<number::Rational>,
    nodes_explored: u64,
    clk: &clock::GlobalClock,
) -> search::LevelOutcome {
    search::LevelOutcome {
        level,
        status,
        best_dual_bound,
        best_incumbent,
        hold_state: search::HoldState::None,
        nodes_explored,
        work_spent_sub_ticks: clk.level_sub_ticks(),
        incumbent_trail: search::IncumbentTrail::default(),
    }
}

/// Outcome fields finalized when returning early from Node 0.
pub(super) struct RootStopOutcomeState {
    pub(super) reason: clock::StopReason,
    pub(super) best_dual_bound: Option<number::Rational>,
    pub(super) final_inc: Option<search::IncumbentRecord>,
    pub(super) infeasible_or_unbounded_ray: Option<proof::Ray>,
    pub(super) root_reduced_costs: Option<branch::reduced_costs::SafeReducedCostTable>,
}

/// Carried reduced-space state and retention mode finalized on a Node 0 stop.
pub(super) struct RootStopCarryover {
    pub(super) initial_postsolve: Arc<postsolve::Postsolve>,
    pub(super) table_retention: restart::finalize::TableRetention,
    pub(super) carried_pseudocost_table: Option<Arc<branch::PseudocostTable>>,
    pub(super) carried_orig_fixings: Vec<branch::reduced_costs::GlobalFixing>,
}

impl RootStopCarryover {
    /// Carryover of a level left at Node 0, with its working tables and reduced-space cache kept
    /// only when the retention mode allows it.
    pub(super) fn into_level_carryover(
        self,
        ctx: Arc<branch::state::LevelContext>,
        clone_state: crate::holds::LexWorkingClone,
        fixings_table: &branch::reduced_costs::GlobalFixingTable,
        active_level: problem::objective::LevelId,
    ) -> LevelCarryover {
        let keep_reduced =
            slice_policy::retain_tables(self.table_retention, &ctx, &self.carried_orig_fixings);
        let surviving =
            select_surviving_tables(keep_reduced, clone_state, fixings_table, active_level);
        LevelCarryover {
            final_basis: surviving.final_basis,
            surviving_cuts: surviving.surviving_cuts,
            carried_below: surviving.carried_below,
            surviving_clauses: surviving.surviving_clauses,
            surviving_fixings: surviving.surviving_fixings,
            surviving_pseudocosts: surviving.surviving_pseudocosts,
            root_postsolve: Some(self.initial_postsolve),
            root_reduced_costs: None,
            cached_reduced: Some(super::CachedReducedState {
                ctx,
                pseudocost_table: keep_reduced
                    .then_some(self.carried_pseudocost_table)
                    .flatten(),
                orig_fixings: if keep_reduced {
                    self.carried_orig_fixings
                } else {
                    Vec::new()
                },
            }),
        }
    }
}

/// Certification context used when settling a level at Node 0.
pub(super) struct RootStopCert<'a> {
    pub(super) cert_pol: cert_policy::CertificationPolicy,
    #[cfg(feature = "vipr")]
    pub(super) prob: &'a problem::Problem,
    #[cfg(feature = "vipr")]
    pub(super) mip_policy: &'a policy::MipPolicy,
    #[cfg(feature = "vipr")]
    pub(super) vipr_recorder: Option<&'a mut cert::ViprRecorder>,
    #[cfg(not(feature = "vipr"))]
    pub(super) _marker: std::marker::PhantomData<&'a ()>,
}

impl RootStopCert<'_> {
    /// Emits the claim that `incumbent` is optimal, or that the level is infeasible without one.
    #[cfg(feature = "vipr")]
    pub(super) fn emit(
        self,
        active_level: problem::objective::LevelId,
        incumbent: Option<&search::IncumbentRecord>,
        global_clock: &mut clock::GlobalClock,
    ) -> Result<LevelCertResult, search::SearchError> {
        let (vipr_proof, vipr_status) = vipr_bridge::emit_root_vipr_opt(
            self.vipr_recorder,
            self.prob,
            active_level,
            self.mip_policy,
            incumbent,
            global_clock,
        )?;

        Ok(LevelCertResult {
            vipr_status,
            vipr_proof,
        })
    }

    /// Reports the proof as missing: this build has no certificate writer.
    #[cfg(not(feature = "vipr"))]
    pub(super) fn emit(
        self,
        _active_level: problem::objective::LevelId,
        _incumbent: Option<&search::IncumbentRecord>,
        _global_clock: &mut clock::GlobalClock,
    ) -> Result<LevelCertResult, search::SearchError> {
        Ok(LevelCertResult::unproven(self.cert_pol))
    }
}

/// Surviving working tables selected at single-level exit.
struct SurvivingTables {
    final_basis: Option<basis::BasisState>,
    surviving_cuts: pool::CutPool,
    carried_below: u64,
    surviving_clauses: conflict::ConflictStore,
    surviving_fixings: Vec<branch::reduced_costs::GlobalFixing>,
    surviving_pseudocosts: Option<branch::pseudocost::PendingPseudocostUpdates>,
}

fn select_surviving_tables(
    keep_reduced: bool,
    clone_state: crate::holds::LexWorkingClone,
    fixings_table: &branch::reduced_costs::GlobalFixingTable,
    active_level: problem::objective::LevelId,
) -> SurvivingTables {
    if keep_reduced {
        SurvivingTables {
            final_basis: clone_state.carried_basis,
            surviving_cuts: clone_state.carried_cuts,
            carried_below: clone_state.carried_below,
            surviving_clauses: clone_state.carried_clauses,
            surviving_fixings: fixings_table.active_slice(active_level, None),
            surviving_pseudocosts: clone_state.carried_pseudocosts,
        }
    } else {
        SurvivingTables {
            final_basis: None,
            surviving_cuts: pool::CutPool::with_capacity(0),
            carried_below: 0,
            surviving_clauses: conflict::ConflictStore::with_limits(1, 1),
            surviving_fixings: Vec::new(),
            surviving_pseudocosts: None,
        }
    }
}

pub(crate) fn run_bounded_symmetry(
    problem: &problem::Problem,
    mip_policy: &milp_model::policy::MipPolicy,
    remaining_cap: Option<u64>,
    cancel: Option<&clock::CancelToken>,
    clk: &mut clock::DetClock,
) -> Result<milp_sym::SymmetryDetection, crate::SearchError> {
    let det = clk
        .run_with_stop(remaining_cap, clock::ZeroStop::FloorToOne, |active_clk| {
            milp_sym::detect_symmetries(
                problem,
                mip_policy.symmetry,
                milp_sym::DetectionContext::default(),
                cancel,
                active_clk,
            )
        })
        .value?;

    Ok(det)
}

/// Whether a lazy family may still reject a fractional point, so that a relaxation bound meeting
/// the incumbent does not settle the level.
pub(super) fn has_fractional_family(problem: &problem::Problem) -> bool {
    problem
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional)
}

/// Whether `bound` meets the incumbent of `problem` and settles the level.
pub(super) fn gap_closed(
    problem: &problem::Problem,
    bound: Option<&number::Rational>,
    incumbent: Option<&search::IncumbentRecord>,
) -> bool {
    !has_fractional_family(problem)
        && match (bound, incumbent) {
            (Some(lb), Some(inc)) => *lb >= inc.point.objective,
            _ => false,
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
