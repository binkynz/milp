//! Deterministic fixed-coordinate, clairvoyant tree-estimate, and stall-EMA restart evaluation
//! with escalated re-presolve and symmetry preservation across restarts.

use milp_core::{clock, util};
use milp_exact::number;
use milp_model::kernel::{metrics, regime};
use milp_model::policy;
use milp_presolve::postsolve;

use crate as search;
use crate::branch::{reduced_costs, state};
use crate::{commit, root};

mod carry;
pub(crate) mod execute;
pub(crate) mod finalize;
pub(crate) mod root_restart;

/// Dual bound progress observed during one barrier epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DualProgress {
    Unchanged,
    Improved,
}

/// Primal incumbent progress observed during one barrier epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrimalProgress {
    Unchanged,
    Improved,
}

/// Domain-named epoch progress summary passed to [`RestartMonitor::record_epoch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EpochProgress {
    pub(crate) dual: DualProgress,
    pub(crate) primal: PrimalProgress,
}

impl EpochProgress {
    /// Builds [`EpochProgress`] from a barrier [`commit::epoch::CommitSummary`].
    #[must_use]
    pub(crate) const fn from_summary(summary: &commit::epoch::CommitSummary) -> Self {
        Self {
            dual: if summary.dual_bound_improved {
                DualProgress::Improved
            } else {
                DualProgress::Unchanged
            },
            primal: if summary.incumbent_improved {
                PrimalProgress::Improved
            } else {
                PrimalProgress::Unchanged
            },
        }
    }
}

/// Whether symmetry detection has already evaluated the restarted reduced formulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SymmetryDetectionStatus {
    /// Symmetry detection already ran (or symmetry/VIPR does not require detection).
    Checked,
    /// Symmetry detection has not yet evaluated the restarted formulation.
    Pending,
}

/// Whether symmetry was active on the formulation prior to restarting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PreRestartSymmetry {
    /// No active symmetry propagator existed prior to restarting.
    Absent,
    /// An active symmetry propagator existed prior to restarting.
    Present,
}

/// Launch or resume specification for [`root_restart::run_restarted_root`].
pub(crate) enum RestartRootResume {
    /// Launch a freshly restarted root stage.
    Fresh {
        cut_schedule: root::RootCutSchedule,
        symmetry_status: SymmetryDetectionStatus,
        pre_restart_symmetry: PreRestartSymmetry,
        /// Basis of the previous formulation's root, renamed onto the restarted one.
        warm_basis: Option<postsolve::ProblemBasis>,
        /// Generation below which the cut pool holds cuts carried from that formulation.
        carried_below: u64,
    },
    /// Resume a slice-suspended restarted root stage.
    Suspended {
        pending: root_restart::SuspendedRestartRoot,
        cut_schedule: root::RootCutSchedule,
    },
}
/// Deterministic decision evaluated at epoch barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RestartDecision {
    None,
    CleanFrontier,
    RestartRoot,
}

/// Deterministic work-normalized dual and primal velocity monitor driving clairvoyant
/// stall restarts across epoch barriers.
#[derive(Clone, Debug)]
pub(crate) struct RestartMonitor {
    last_node_lp_sub: u64,
    last_dual_bound: Option<f64>,
    last_incumbent_obj: Option<f64>,
    stalled_work_sub: u64,
    dual_stall_epochs: u32,
    dual_velocity_ema: f64,
    primal_velocity_ema: f64,
    peak_velocity_ema: f64,
    search_regime: regime::SearchRegime,
}

impl RestartMonitor {
    /// Initializes a restart monitor from the opening node-LP counter and initial bounds.
    #[must_use]
    pub(crate) fn new(
        node_lp_sub: u64,
        dual_bound: Option<&number::Rational>,
        incumbent: Option<&search::IncumbentRecord>,
    ) -> Self {
        Self {
            last_node_lp_sub: node_lp_sub,
            last_dual_bound: dual_bound
                .map(number::Rational::to_f64_lossy)
                .filter(|v| v.is_finite()),
            last_incumbent_obj: incumbent
                .map(|inc| inc.point.objective.to_f64_lossy())
                .filter(|v| v.is_finite()),
            stalled_work_sub: 0,
            dual_stall_epochs: 0,
            dual_velocity_ema: 0.0,
            primal_velocity_ema: 0.0,
            peak_velocity_ema: 0.0,
            search_regime: regime::SearchRegime::default(),
        }
    }

    /// Synchronizes the latest barrier [`regime::SearchRegime`] snapshot into the monitor.
    pub(crate) const fn sync_regime(&mut self, search_regime: regime::SearchRegime) {
        self.search_regime = search_regime;
    }

    /// Resets stall counters and velocity baselines after a restart completes.
    pub(crate) fn on_restart(
        &mut self,
        node_lp_sub: u64,
        dual_bound: Option<&number::Rational>,
        incumbent: Option<&search::IncumbentRecord>,
    ) {
        *self = Self::new(node_lp_sub, dual_bound, incumbent);
    }

    /// Updates work-normalized dual and primal progress EMAs after committing one epoch barrier.
    pub(crate) fn record_epoch(
        &mut self,
        node_lp_sub: u64,
        dual_bound: Option<&number::Rational>,
        incumbent: Option<&search::IncumbentRecord>,
        progress: EpochProgress,
        ref_work_sub: u64,
    ) {
        let dual_improved = progress.dual == DualProgress::Improved;
        let inc_improved = progress.primal == PrimalProgress::Improved;
        let delta_sub = node_lp_sub.saturating_sub(self.last_node_lp_sub);
        self.last_node_lp_sub = node_lp_sub;
        if dual_improved {
            self.dual_stall_epochs = 0;
        } else {
            self.dual_stall_epochs = self.dual_stall_epochs.saturating_add(1);
        }
        if dual_improved || inc_improved {
            self.stalled_work_sub = 0;
        } else {
            self.stalled_work_sub = self.stalled_work_sub.saturating_add(delta_sub);
        }

        let cur_dual = dual_bound
            .map(number::Rational::to_f64_lossy)
            .filter(|v| v.is_finite());
        let cur_inc = incumbent
            .map(|inc| inc.point.objective.to_f64_lossy())
            .filter(|v| v.is_finite());

        if delta_sub > 0 {
            let wu_scale =
                f64::from(u32::try_from(clock::DetClock::SUB_TICKS_PER_WORK_UNIT).unwrap_or(1_024));
            let delta_wu = (delta_sub as f64 / wu_scale).max(1.0);
            let dual_gain = match (dual_improved, self.last_dual_bound, cur_dual) {
                (true, Some(prev), Some(cur)) if cur > prev => {
                    let diff = cur - prev;
                    let denom = cur_inc
                        .filter(|&u| u > prev)
                        .map_or_else(|| prev.abs().max(1.0), |u| u - prev);
                    if diff.is_finite() && denom.is_finite() && denom > 0.0 {
                        let ratio = diff / denom;
                        if ratio.is_finite() {
                            ratio.clamp(0.0, 1.0)
                        } else {
                            1.0
                        }
                    } else if cur_inc.is_some_and(|u| u <= cur) {
                        1.0
                    } else {
                        0.5
                    }
                }
                _ => 0.0,
            };
            let primal_gain = match (inc_improved, self.last_incumbent_obj, cur_inc) {
                (true, Some(prev), Some(cur)) if cur < prev => {
                    let diff = prev - cur;
                    let denom = cur_dual
                        .filter(|&l| prev > l)
                        .map_or_else(|| prev.abs().max(1.0), |l| prev - l);
                    if diff.is_finite() && denom.is_finite() && denom > 0.0 {
                        let ratio = diff / denom;
                        if ratio.is_finite() {
                            ratio.clamp(0.0, 1.0)
                        } else {
                            1.0
                        }
                    } else if cur_dual.is_some_and(|l| cur <= l) {
                        1.0
                    } else {
                        0.5
                    }
                }
                // No measurable gain; a first incumbent only seeds last_incumbent_obj.
                _ => 0.0,
            };
            let ref_f = (ref_work_sub.max(1)) as f64;
            let ratio = (delta_sub as f64) / ref_f;
            let decay = if ratio.is_finite() {
                (-ratio).exp().clamp(0.0, 1.0)
            } else {
                0.0
            };
            let alpha = (1.0 - decay).clamp(0.02, 0.999);
            let inst_dual = dual_gain / delta_wu;
            let inst_primal = primal_gain / delta_wu;
            if inst_dual.is_finite() && inst_primal.is_finite() {
                let next_dual = decay * self.dual_velocity_ema + alpha * inst_dual;
                let next_primal = decay * self.primal_velocity_ema + alpha * inst_primal;
                if next_dual.is_finite() {
                    self.dual_velocity_ema = next_dual;
                }
                if next_primal.is_finite() {
                    self.primal_velocity_ema = next_primal;
                }
                let combined = self.dual_velocity_ema + self.primal_velocity_ema;
                if combined.is_finite() && combined > self.peak_velocity_ema {
                    self.peak_velocity_ema = combined;
                }
            }
        }

        self.last_dual_bound = cur_dual;
        self.last_incumbent_obj = cur_inc;
    }

    /// Consecutive epoch barriers without strict dual-bound improvement.
    #[must_use]
    pub(crate) const fn dual_stall_epochs(&self) -> u32 {
        self.dual_stall_epochs
    }
}

/// Evaluates deterministic restart triggers combining global fixing progress with clairvoyant
/// online tree-size divergence and work-normalized dual/primal stall EMAs without consulting
/// wall clocks or remaining budgets.
pub(crate) fn evaluate_restart(
    coord: &commit::CoordinatorState,
    ctx: &state::LevelContext,
    global_metrics: &metrics::Metrics,
    mip_policy: &policy::MipPolicy,
    restarts_done: u32,
    initial_dual: Option<&number::Rational>,
    monitor: Option<&RestartMonitor>,
) -> RestartDecision {
    if !finalize::restart_allowed(coord, mip_policy, restarts_done) {
        return RestartDecision::None;
    }

    let lp_work_since = global_metrics
        .phase_sub_ticks(metrics::Phase::NodeLp)
        .saturating_sub(coord.restart.node_lp_at_restart);

    let prob = &ctx.problems.problem;
    let sqrt_scale = u64::from(mip_policy.search.epoch.restart.sqrt_scale_per_mille.get());
    let cols_sqrt = util::integer_sqrt(prob.columns().len() as u64).max(1);
    let base_min_work_sub = clock::DetClock::work_units_to_sub_ticks(
        cols_sqrt.saturating_mul(sqrt_scale).saturating_mul(8),
    );
    let escalated_min_work_sub = base_min_work_sub.saturating_mul(1_u64 << restarts_done.min(4));
    if lp_work_since < escalated_min_work_sub {
        return RestartDecision::None;
    }

    let active_fixings = coord.active_global_fixings_slice(ctx.objective.active_level);
    let fixing_decision = finalize::fixing_restart_decision(
        coord,
        ctx,
        mip_policy,
        initial_dual,
        active_fixings.len(),
    );
    if fixing_decision != RestartDecision::None {
        return fixing_decision;
    }

    if let Some(mon) = monitor {
        return clairvoyant_stall_restart_decision(
            coord,
            ctx,
            global_metrics,
            &active_fixings,
            restarts_done,
            base_min_work_sub,
            mon,
        );
    }

    RestartDecision::None
}

fn clairvoyant_stall_restart_decision(
    coord: &commit::CoordinatorState,
    ctx: &state::LevelContext,
    global_metrics: &metrics::Metrics,
    active_fixings: &[reduced_costs::GlobalFixing],
    restarts_done: u32,
    base_min_work_sub: u64,
    monitor: &RestartMonitor,
) -> RestartDecision {
    let lp_work_since = global_metrics
        .phase_sub_ticks(metrics::Phase::NodeLp)
        .saturating_sub(coord.restart.node_lp_at_restart);
    let escalated_work_sub = base_min_work_sub.saturating_mul(2_u64 << restarts_done.min(4));
    if lp_work_since < escalated_work_sub || monitor.stalled_work_sub < escalated_work_sub {
        return RestartDecision::None;
    }

    let tree_progress = global_metrics.tree_progress();
    if !tree_progress.is_started() || tree_progress.is_closed() || tree_progress.ppm() >= 750_000 {
        return RestartDecision::None;
    }
    let Some(rem_sub) = tree_progress.remaining_work_sub_ticks() else {
        return RestartDecision::None;
    };

    let effective_root_lp = global_metrics.phase_sub_ticks(metrics::Phase::RootLp).max(
        global_metrics
            .lp_cost()
            .effective_resolve_sub_ticks(ctx.problems.kernel_model.total_nnz())
            .unwrap_or(0),
    );
    let root_cost_sub = global_metrics
        .phase_sub_ticks(metrics::Phase::Presolve)
        .saturating_add(effective_root_lp)
        .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::RootCuts));
    let per_restart_root = root_cost_sub / u64::from(restarts_done.saturating_add(1));
    let effective_root_cost = per_restart_root.max(base_min_work_sub);
    if rem_sub < effective_root_cost.saturating_mul(4) || rem_sub < lp_work_since {
        return RestartDecision::None;
    }

    let has_mappable = active_fixings.iter().any(|fix| {
        ctx.problems
            .postsolve
            .unmerged_original_column(fix.column.into())
            .is_some()
    });
    let combined_vel = monitor.dual_velocity_ema + monitor.primal_velocity_ema;
    let stall_ratio =
        (0.15 * (1.0 + 0.5 * monitor.search_regime.primal_stall_ema())).clamp(0.15, 0.225);
    let observed_stall = monitor.peak_velocity_ema > 1e-12
        && combined_vel <= stall_ratio * monitor.peak_velocity_ema;
    let stalled_without_progress = monitor.peak_velocity_ema <= 1e-12
        && (has_mappable || coord.tables.clauses.shared().unit_count() > 0);
    if !(observed_stall || stalled_without_progress) {
        return RestartDecision::None;
    }

    if has_mappable {
        RestartDecision::RestartRoot
    } else if (coord.primal_dual.incumbent.is_none() || monitor.peak_velocity_ema > 1e-12)
        && has_learned_restart_state(coord)
    {
        RestartDecision::CleanFrontier
    } else {
        RestartDecision::None
    }
}

fn has_learned_restart_state(coord: &commit::CoordinatorState) -> bool {
    if coord.primal_dual.incumbent.is_none() {
        coord.tables.clauses.shared().unit_count() > 0
            || coord.tables.clauses.shared().live_multi_count() >= 16
    } else {
        coord.tables.clauses.shared().unit_count() > 0
            || coord.tables.clauses.shared().live_multi_count() >= 8
            || !coord.tables.cuts.shared().is_empty()
            || coord.tables.pseudocosts.rev() >= 64
    }
}

/// Whether the root should restart on entering the tree, once the root cut loop and heuristics
/// have committed their fixings: the barrier rule without its tree-work delay, since an open
/// root gap already shows the tree is needed, and with no dual progress yet to credit.
pub(crate) fn should_restart_at_tree_entry(
    coord: &commit::CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    restarts_done: u32,
) -> bool {
    if !finalize::restart_allowed(coord, mip_policy, restarts_done) {
        return false;
    }
    let total_valid_fixings = coord
        .active_global_fixings_slice(ctx.objective.active_level)
        .len();
    finalize::fixing_restart_decision(coord, ctx, mip_policy, None, total_valid_fixings)
        == RestartDecision::RestartRoot
}

#[cfg(test)]
mod tests;
