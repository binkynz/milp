//! Deterministic fixed-coordinate, clairvoyant tree-estimate, and stall-EMA restart evaluation
//! with escalated re-presolve and symmetry preservation across restarts.

use milp_core::{clock, util};
use milp_exact::number;
use milp_model::kernel::{metrics, regime};
use milp_model::policy;

use crate as search;
use crate::branch::{reduced_costs, state};
use crate::{commit, root};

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
                (true, None, Some(_)) => 0.5,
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
            .unmerged_original_column(fix.column)
            .is_some()
    });
    let combined_vel = monitor.dual_velocity_ema + monitor.primal_velocity_ema;
    let stall_ratio =
        (0.15 * (1.0 + 0.5 * monitor.search_regime.primal_stall_ema())).clamp(0.15, 0.225);
    let observed_stall = monitor.peak_velocity_ema > 1e-12
        && combined_vel <= stall_ratio * monitor.peak_velocity_ema;
    let stalled_without_progress = monitor.peak_velocity_ema <= 1e-12
        && (has_mappable || coord.tables.clauses.table.unit_count() > 0);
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
        coord.tables.clauses.table.unit_count() > 0
            || coord.tables.clauses.table.live_multi_count() >= 16
    } else {
        coord.tables.clauses.table.unit_count() > 0
            || coord.tables.clauses.table.live_multi_count() >= 8
            || !coord.tables.cuts.table.is_empty()
            || coord.tables.pseudocosts.rev >= 64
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
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, domain, exec, problem, proof, space};
    use milp_cuts::pool;
    use milp_exact::number;
    use milp_heur as heur;
    use milp_model::kernel::{cut, cut_proof};
    use milp_model::kernel::{metrics, structure};
    use milp_model::lp_bridge::direct;
    use milp_model::policy;
    use milp_presolve::{postsolve, record as presolve_record};

    use super::finalize;
    use super::root_restart;
    use crate::branch::{self, reduced_costs, state, store};
    use crate::{self as search, barrier, commit, coordinator, root};

    struct RestartFixture {
        ctx: Arc<state::LevelContext>,
        coord: commit::CoordinatorState,
        runner: barrier::BarrierRunner,
        cols: Vec<problem::column::Id>,
    }

    /// Covering model `sum x >= n / 4` with costs `1..=n`, an all-ones incumbent and an observed
    /// pseudocost on every column; `fix` lists the committed global fixings.
    fn restart_fixture(
        n: usize,
        fix: impl Fn(&[problem::column::Id]) -> Vec<reduced_costs::GlobalFixing>,
    ) -> RestartFixture {
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        let need = i64::try_from(n / 4).expect("need").max(1);
        b.add_linear_domain(
            cols.iter().map(|&c| (c, 1)).collect(),
            domain::Range::AtLeast(need),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            cols.iter().zip(1_i64..).map(|(&c, w)| (c, w)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip = policy::MipPolicy::default();

        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let _ = fixings.merge_fixings(&fix(&cols));
        let total: i64 = (1_i64..).take(n).sum();
        let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
        frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
        let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier,
            cut_pool: pool::CutPool::with_capacity(8),
            fixings,
            incumbent: Some(crate::test_support::incumbent(
                heur::PrimalCandidate {
                    values: vec![number::Rational::from(1_i64); n],
                    objective: number::Rational::from(total),
                    source: heur::CandidateSource::Rounding,
                    rule: None,
                },
                vec![number::Rational::from(total)],
            )),
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(number::Rational::zero()),
            held_limits: Vec::new(),
            root_primals: None,
        });
        let table = Arc::make_mut(&mut coord.tables.pseudocosts.table);
        for &c in &cols {
            table.record_observation(c, branch::BranchDirection::Up, 1_000, 1, mip.branch.scoring);
        }
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lowered"));
        let runner = barrier::BarrierRunner::new_with_lowered(
            exec::Execution::Dedicated(exec::WorkerCount::new(1).expect("workers")),
            exec::SolveId::new(1),
            &ctx,
            lowered,
            None,
            &mip,
            0,
        )
        .expect("runner");

        RestartFixture {
            ctx,
            coord,
            runner,
            cols,
        }
    }

    fn run_restart(fx: &mut RestartFixture) -> super::root_restart::RootRestartOutcome {
        let mip = policy::MipPolicy::default();
        let mut clock = clock::GlobalClock::new(mip.execution.family_weights());
        let mut metrics = metrics::Metrics::new();
        let mut heur_scheduler = heur::scheduler::HeurScheduler::default();
        let mut heur_delta = heur::scheduler::SchedulerDelta::new();
        let mut observer = search::NullObserver;
        super::root_restart::apply_root_restart(
            &mut fx.coord,
            &mut fx.ctx,
            &mut fx.runner,
            &mip,
            None,
            super::root_restart::RootRestartHooks {
                global_clock: &mut clock,
                global_metrics: &mut metrics,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut observer,
            },
            root::RootCutSchedule::RunInStage3,
        )
        .expect("restart")
    }

    #[test]
    fn root_restart_resolves_the_fixed_root_and_carries_kept_pseudocosts_across_ladder() {
        for n in [8_usize, 24, 64] {
            // Fixing the costliest half to zero leaves the cheap half for the restarted root.
            let mut fx = restart_fixture(n, |cols| {
                cols.iter()
                    .skip(n / 2)
                    .map(|&c| {
                        reduced_costs::GlobalFixing::new(
                            c,
                            domain::Side::Upper,
                            0,
                            structure::global_validity(),
                        )
                    })
                    .collect()
            });
            let old_ctx = Arc::clone(&fx.ctx);
            let old_inc = fx
                .coord
                .primal_dual
                .incumbent
                .as_ref()
                .map(|i| i.point.objective.clone());

            let outcome = run_restart(&mut fx);
            assert!(matches!(
                outcome,
                super::root_restart::RootRestartOutcome::Restarted(_)
            ));
            assert!(!Arc::ptr_eq(&old_ctx, &fx.ctx));
            assert_eq!(fx.coord.restart.generation, 1);
            let inc = fx
                .coord
                .primal_dual
                .incumbent
                .as_ref()
                .map(|i| i.point.objective.clone());
            assert!(inc.is_some() && inc <= old_inc);
            // The re-solved root either closes the level or opens the restarted generation.
            if fx.coord.tree.frontier.is_empty() {
                assert!(
                    fx.coord.primal_dual.best_dual_bound.is_some()
                        && fx.coord.primal_dual.best_dual_bound >= inc
                );
            }
            while let Some(node) = fx.coord.tree.frontier.pop_next() {
                assert_eq!(node.tree.generation, 1);
            }
            for (i, &c) in fx.cols.iter().enumerate() {
                let mapped = root_restart::restarted_column(&old_ctx, &fx.ctx, c);
                // A fixed column either leaves the formulation or keeps its fixed bound.
                if i >= n / 2
                    && let Some(m) = mapped
                {
                    let col = fx.ctx.problems.problem.columns().get(m).expect("col");
                    assert_eq!(col.upper(), problem::column::Side::Finite(0));
                }
                let carried = mapped.and_then(|m| fx.coord.tables.pseudocosts.table.entry(m));
                assert_eq!(carried.is_some(), mapped.is_some());
            }
            assert_eq!(
                fx.coord.tables.pseudocosts.table.global_up_mean_ppm(),
                Some(1_000)
            );
        }
    }

    #[test]
    fn root_restart_on_contradictory_fixings_settles_the_incumbent_across_ladder() {
        for n in [8_usize, 24, 64] {
            let mut fx = restart_fixture(n, |cols| {
                let v = structure::global_validity();
                cols.first().map_or_else(Vec::new, |&c| {
                    vec![
                        reduced_costs::GlobalFixing::new(c, domain::Side::Lower, 1, v),
                        reduced_costs::GlobalFixing::new(c, domain::Side::Upper, 0, v),
                    ]
                })
            });
            let inc = fx
                .coord
                .primal_dual
                .incumbent
                .as_ref()
                .map(|i| i.point.objective.clone());

            let outcome = run_restart(&mut fx);
            assert!(matches!(
                outcome,
                super::root_restart::RootRestartOutcome::Closed
            ));
            assert!(fx.coord.tree.frontier.is_empty());
            assert_eq!(fx.coord.primal_dual.best_dual_bound, inc);

            fx.coord.primal_dual.incumbent = None;
            assert!(matches!(
                run_restart(&mut fx),
                super::root_restart::RootRestartOutcome::Infeasible
            ));
        }
    }

    #[test]
    fn clean_frontier_restart_preserves_tables_and_requires_high_or_eq_fixings() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();

        let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
        frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let _ = fixings.merge_fixings(&[reduced_costs::GlobalFixing::new(
            x0,
            domain::Side::Lower,
            1,
            ctx.problems.problem.validity(),
        )]);

        let mut pool = pool::CutPool::with_capacity(8);
        let cut_proof = cut_proof::CutProof::combined(
            prob.validity(),
            cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
        );
        let dummy_cut = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x0, 1), (x1, 1)],
            1,
            cut_proof,
        )
        .expect("cut");
        let _ = pool.insert(dummy_cut);

        let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier,
            cut_pool: pool,
            fixings,
            incumbent: Some(crate::test_support::incumbent(
                heur::PrimalCandidate {
                    values: vec![number::Rational::from(1_i64), number::Rational::from(1_i64)],
                    objective: number::Rational::from(3_i64),
                    source: heur::CandidateSource::Rounding,
                    rule: None,
                },
                vec![number::Rational::from(3_i64)],
            )),
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(number::Rational::from(1_i64)),
            held_limits: Vec::new(),
            root_primals: None,
        });
        // Continuous sqrt(cols) DetClock interval: 2 cols -> cols_sqrt = 1, scale = 150 -> 1,200 WU.
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, wu(600));

        // Below sqrt(cols)-scaled DetClock interval, restart must not trigger.
        assert_eq!(
            super::evaluate_restart(
                &coord,
                &ctx,
                &m,
                &mip,
                0,
                Some(&number::Rational::from(1_i64)),
                None,
            ),
            super::RestartDecision::None
        );

        m.record_phase(metrics::Phase::NodeLp, wu(600));
        // With initial_dual = 1, best_dual = 1, inc = 3 -> 0% dual progress < 300‰,
        // while fixing_ratio_pm = 500 >= 300 -> triggers RestartRoot; with higher threshold (800‰)
        // it triggers CleanFrontier.
        let mut mip_high_prog = mip;
        mip_high_prog.search.epoch.restart.progress_per_mille =
            policy::PerMille::const_clamped(800);
        assert_eq!(
            super::evaluate_restart(
                &coord,
                &ctx,
                &m,
                &mip_high_prog,
                0,
                Some(&number::Rational::from(1_i64)),
                None,
            ),
            super::RestartDecision::CleanFrontier
        );

        // Closing 50% of the gap (initial_dual = 0, best_dual = 1, inc = 2) exceeds 300‰ -> RestartRoot.
        assert_eq!(
            super::evaluate_restart(
                &coord,
                &ctx,
                &m,
                &mip,
                0,
                Some(&number::Rational::from(0_i64)),
                None,
            ),
            super::RestartDecision::RestartRoot
        );

        let applied =
            super::root_restart::apply_clean_frontier_restart(&mut coord, &ctx, None, &mip, &mut m);
        assert_eq!(applied, Some(true));
        assert_eq!(coord.tables.cuts.table.len(), 1);
        assert_eq!(coord.restart.fixings_at_restart, 1);
        assert_eq!(
            super::evaluate_restart(
                &coord,
                &ctx,
                &m,
                &mip,
                1,
                Some(&number::Rational::from(1_i64)),
                None,
            ),
            super::RestartDecision::None
        );
    }

    #[test]
    fn restart_work_interval_scales_smoothly_with_sqrt_cols_without_node_floor() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..100).map(|_| b.add_binary().expect("x")).collect();
        b.add_linear_domain(
            vars.iter().map(|&v| (v, 1)).collect(),
            domain::Range::AtLeast(10),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();

        let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
        frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        for &v in vars.iter().take(40) {
            let _ = fixings.merge_fixings(&[reduced_costs::GlobalFixing::new(
                v,
                domain::Side::Lower,
                1,
                ctx.problems.problem.validity(),
            )]);
        }
        let coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier,
            cut_pool: pool::CutPool::with_capacity(8),
            fixings,
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(number::Rational::from(10_i64)),
            held_limits: Vec::new(),
            root_primals: None,
        });

        // 100 cols -> cols_sqrt = 10, scale = 150 -> 10 * 150 * 8 = 12_000 WU (independent of node count).
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, wu(11_999));
        assert_eq!(
            super::evaluate_restart(&coord, &ctx, &m, &mip, 0, None, None),
            super::RestartDecision::None
        );

        m.record_phase(metrics::Phase::NodeLp, wu(1));
        assert_ne!(
            super::evaluate_restart(&coord, &ctx, &m, &mip, 0, None, None),
            super::RestartDecision::None
        );
    }

    #[test]
    fn tree_entry_restart_follows_the_fixing_fraction_without_a_work_delay_across_ladder() {
        for n in [16_usize, 48, 128] {
            let mut b = problem::builder::Builder::new();
            let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
            b.add_linear_domain(
                vars.iter().map(|&v| (v, 1)).collect(),
                domain::Range::AtLeast(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("c0");
            b.add_level(
                problem::objective::Sense::Minimize,
                vars.iter().map(|&v| (v, 1)),
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let prob = Arc::new(b.build().expect("prob"));
            let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
            let ctx = state::LevelContext::new(bundle, 0, None);
            let mip = policy::MipPolicy::default();
            let coord_with = |fixed: usize| {
                let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
                frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
                let mut fixings = reduced_costs::GlobalFixingTable::new();
                let fix: Vec<_> = vars
                    .iter()
                    .take(fixed)
                    .map(|&v| {
                        reduced_costs::GlobalFixing::new(
                            v,
                            domain::Side::Upper,
                            0,
                            ctx.problems.problem.validity(),
                        )
                    })
                    .collect();
                let _ = fixings.merge_fixings(&fix);
                commit::CoordinatorState::new(commit::CoordinatorInit {
                    mip_policy: mip,
                    frontier,
                    cut_pool: pool::CutPool::with_capacity(8),
                    fixings,
                    incumbent: None,
                    incumbent_kernel_pool: Vec::new(),
                    best_dual_bound: Some(number::Rational::zero()),
                    held_limits: Vec::new(),
                    root_primals: None,
                })
            };
            let progress = usize::try_from(mip.search.epoch.restart.progress_per_mille.get())
                .expect("per mille");
            let below = coord_with(n * progress / 1_000 - 1);
            let at = coord_with((n * progress).div_ceil(1_000));
            assert!(
                !super::should_restart_at_tree_entry(&below, &ctx, &mip, 0),
                "n={n}"
            );
            assert!(
                super::should_restart_at_tree_entry(&at, &ctx, &mip, 0),
                "n={n}"
            );
            let max = mip.search.epoch.restart.max_restarts.get();
            assert!(!super::should_restart_at_tree_entry(&at, &ctx, &mip, max));
            let mut vipr = mip;
            vipr.cert.mode = policy::CertifiedMode::Vipr;
            assert!(!super::should_restart_at_tree_entry(&at, &ctx, &vipr, 0));
        }
    }

    #[test]
    fn clairvoyant_stall_ema_restart_triggers_on_divergence_and_escalates_cleanly() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..16).map(|_| b.add_binary().expect("x")).collect();
        b.add_linear_domain(
            vars.iter().map(|&v| (v, 1)).collect(),
            domain::Range::AtLeast(4),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();

        // 16 cols -> cols_sqrt = 4, sqrt_scale = 150 -> base_min_work = 4 * 150 * 8 = 4_800 WU.
        // Clairvoyant requires 2x = 9_600 WU at restarts_done = 0, and 4x = 19_200 WU at restarts_done = 1.
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
        frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));

        // 1 mappable fixing (below high_fixings ratio), so clairvoyant stall triggers RestartRoot
        // when mappable fixings exist, or CleanFrontier when learned state exists without fixings.
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let _ = fixings.merge_fixings(&[reduced_costs::GlobalFixing::new(
            vars.first().copied().expect("var0"),
            domain::Side::Upper,
            0,
            ctx.problems.problem.validity(),
        )]);
        let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier,
            cut_pool: pool::CutPool::with_capacity(8),
            fixings,
            incumbent: Some(crate::test_support::incumbent(
                heur::PrimalCandidate {
                    values: vec![number::Rational::from(1_i64); 16],
                    objective: number::Rational::from(16_i64),
                    source: heur::CandidateSource::Rounding,
                    rule: None,
                },
                vec![number::Rational::from(16_i64)],
            )),
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(number::Rational::from(4_i64)),
            held_limits: Vec::new(),
            root_primals: None,
        });

        let mut monitor = super::RestartMonitor::new(
            0,
            coord.primal_dual.best_dual_bound.as_ref(),
            coord.primal_dual.incumbent.as_ref(),
        );
        // Simulate an initial productive epoch followed by sustained dual/primal stall.
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::RootLp, wu(1_000));
        m.record_phase(metrics::Phase::NodeLp, wu(1_000));
        monitor.record_epoch(
            wu(1_000),
            Some(&number::Rational::from(6_i64)),
            coord.primal_dual.incumbent.as_ref(),
            super::EpochProgress {
                dual: super::DualProgress::Improved,
                primal: super::PrimalProgress::Unchanged,
            },
            wu(1_000),
        );
        m.record_phase(metrics::Phase::NodeLp, wu(10_000));
        monitor.record_epoch(
            wu(11_000),
            Some(&number::Rational::from(6_i64)),
            coord.primal_dual.incumbent.as_ref(),
            super::EpochProgress {
                dual: super::DualProgress::Unchanged,
                primal: super::PrimalProgress::Unchanged,
            },
            wu(1_000),
        );

        // Feed tree_estimate with diverging remaining work (>> 4x root cost and >> 2x elapsed lp_work).
        let mut est = milp_model::kernel::estimate::TreeEstimator::default();
        est.begin_barrier(0, wu(1_000), Some(4.0));
        let mut view = milp_model::kernel::estimate::FrontierView {
            incumbent: Some(16.0),
            ..Default::default()
        };
        view.insert(1, Some(4.0));
        let _ = est.end_barrier(wu(2_000), &view);
        let _ = est.end_barrier(wu(5_000), &view);
        let prog = est.end_barrier(wu(100_000), &view);
        m.record_tree_progress(prog);
        assert!(prog.remaining_work_sub_ticks().unwrap_or(0) > wu(50_000));

        assert_eq!(
            super::evaluate_restart(
                &coord,
                &ctx,
                &m,
                &mip,
                0,
                Some(&number::Rational::from(4_i64)),
                Some(&monitor),
            ),
            super::RestartDecision::RestartRoot
        );

        // Escalated DetClock threshold blocks immediate re-trigger at restarts_done = 1.
        assert_eq!(
            super::evaluate_restart(
                &coord,
                &ctx,
                &m,
                &mip,
                1,
                Some(&number::Rational::from(4_i64)),
                Some(&monitor),
            ),
            super::RestartDecision::None
        );

        // Guarded cleanly when RestartRule::Off or CertifiedMode::Vipr.
        let mut off = mip;
        off.execution.restart_rule = policy::RestartRule::Off;
        assert_eq!(
            super::evaluate_restart(
                &coord,
                &ctx,
                &m,
                &off,
                0,
                Some(&number::Rational::from(4_i64)),
                Some(&monitor),
            ),
            super::RestartDecision::None
        );
        let mut vipr = mip;
        vipr.cert.mode = policy::CertifiedMode::Vipr;
        assert_eq!(
            super::evaluate_restart(
                &coord,
                &ctx,
                &m,
                &vipr,
                0,
                Some(&number::Rational::from(4_i64)),
                Some(&monitor),
            ),
            super::RestartDecision::None
        );

        // With zero global fixings and matured pseudocosts, clairvoyant stall triggers CleanFrontier.
        coord.fixings.table = reduced_costs::GlobalFixingTable::new();
        coord.fixings.rev = coord.fixings.rev.saturating_add(1);
        coord.tables.pseudocosts.rev = 64;
        assert_eq!(
            super::evaluate_restart(
                &coord,
                &ctx,
                &m,
                &mip,
                0,
                Some(&number::Rational::from(4_i64)),
                Some(&monitor),
            ),
            super::RestartDecision::CleanFrontier
        );

        // CleanFrontier deltas must carry depth 0 so global fixings are not treated as depth-1 branches.
        let mut fixed_again = reduced_costs::GlobalFixingTable::new();
        let _ = fixed_again.merge_fixings(&[reduced_costs::GlobalFixing::new(
            vars.first().copied().expect("var0"),
            domain::Side::Upper,
            0,
            ctx.problems.problem.validity(),
        )]);
        coord.fixings.table = fixed_again;
        coord.fixings.rev = coord.fixings.rev.saturating_add(1);
        assert_eq!(
            super::root_restart::apply_clean_frontier_restart(&mut coord, &ctx, None, &mip, &mut m),
            Some(true)
        );
        let cleaned_root = coord.tree.frontier.pop_next().expect("cleaned root");
        assert!(
            cleaned_root
                .payload
                .deltas
                .iter()
                .all(|d| d.depth == Some(0)),
            "clean-frontier global fixings must carry depth 0"
        );
    }

    #[test]
    fn extreme_bounds_never_poison_restart_monitor_velocity_ema() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mag = num_bigint::BigInt::from(10_u32).pow(308);
        let big_neg =
            number::Rational::from_bigint_parts(-mag.clone(), num_bigint::BigInt::from(1))
                .expect("-1e308");
        let big_pos =
            number::Rational::from_bigint_parts(mag, num_bigint::BigInt::from(1)).expect("1e308");
        let inc_pos = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: big_pos.clone(),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![big_pos.clone()],
        );
        let inc_neg = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: big_neg.clone(),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![big_neg.clone()],
        );

        let mut monitor = super::RestartMonitor::new(0, Some(&big_neg), Some(&inc_pos));
        monitor.record_epoch(
            wu(1_000),
            Some(&big_pos),
            Some(&inc_pos),
            super::EpochProgress {
                dual: super::DualProgress::Improved,
                primal: super::PrimalProgress::Unchanged,
            },
            wu(1_000),
        );
        monitor.record_epoch(
            wu(2_000),
            Some(&big_neg),
            Some(&inc_neg),
            super::EpochProgress {
                dual: super::DualProgress::Unchanged,
                primal: super::PrimalProgress::Improved,
            },
            wu(1_000),
        );
        assert!(monitor.dual_velocity_ema.is_finite());
        assert!(monitor.primal_velocity_ema.is_finite());
        assert!(monitor.peak_velocity_ema.is_finite());
    }

    #[test]
    fn clairvoyant_stall_scaling_ladder_and_end_to_end_solve() {
        use milp_core::{check, exec};

        use crate::SolveDriver as _;

        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mip = policy::MipPolicy::default();

        // 1. Escalating DetClock threshold across column counts [16, 64, 256] and restarts_done 0..=5.
        for cols_n in [16_usize, 64, 256] {
            let mut b = problem::builder::Builder::new();
            let vars: Vec<_> = (0..cols_n).map(|_| b.add_binary().expect("x")).collect();
            b.add_linear_domain(
                vars.iter().map(|&v| (v, 1)).collect(),
                domain::Range::AtLeast(4),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("c0");
            b.add_level(
                problem::objective::Sense::Minimize,
                vars.iter().map(|&v| (v, 1)),
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let prob = Arc::new(b.build().expect("prob"));
            let bundle = state::ProblemBundle::unreduced(prob).expect("bundle");
            let ctx = state::LevelContext::new(bundle, 0, None);

            let cols_sqrt = milp_core::util::integer_sqrt(cols_n as u64).max(1);
            let sqrt_scale = u64::from(mip.search.epoch.restart.sqrt_scale_per_mille.get());
            let base_wu = cols_sqrt.saturating_mul(sqrt_scale).saturating_mul(8);

            let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
            frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
            let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
                mip_policy: mip,
                frontier,
                cut_pool: pool::CutPool::with_capacity(8),
                fixings: reduced_costs::GlobalFixingTable::new(),
                incumbent: Some(crate::test_support::incumbent(
                    heur::PrimalCandidate {
                        values: vec![number::Rational::from(1_i64); cols_n],
                        objective: number::Rational::from(i128::try_from(cols_n).expect("cols")),
                        source: heur::CandidateSource::Rounding,
                        rule: None,
                    },
                    vec![number::Rational::from(
                        i128::try_from(cols_n).expect("cols"),
                    )],
                )),
                incumbent_kernel_pool: Vec::new(),
                best_dual_bound: Some(number::Rational::from(4_i64)),
                held_limits: Vec::new(),
                root_primals: None,
            });
            coord.tables.pseudocosts.rev = 64;

            for restarts_done in 0..=5_u32 {
                let threshold_wu = base_wu.saturating_mul(2_u64 << restarts_done.min(4));
                let below_wu = threshold_wu.saturating_sub(1);

                let mut est = milp_model::kernel::estimate::TreeEstimator::default();
                est.begin_barrier(0, wu(1), Some(4.0));
                let mut view = milp_model::kernel::estimate::FrontierView {
                    incumbent: Some(cols_n as f64),
                    ..Default::default()
                };
                view.insert(1, Some(4.0));
                let _ = est.end_barrier(wu(10), &view);
                let _ = est.end_barrier(wu(100), &view);
                let prog = est.end_barrier(wu(threshold_wu.saturating_mul(16)), &view);

                let mut mon_below = super::RestartMonitor::new(
                    0,
                    coord.primal_dual.best_dual_bound.as_ref(),
                    coord.primal_dual.incumbent.as_ref(),
                );
                mon_below.record_epoch(
                    wu(1),
                    Some(&number::Rational::from(5_i64)),
                    coord.primal_dual.incumbent.as_ref(),
                    super::EpochProgress {
                        dual: super::DualProgress::Improved,
                        primal: super::PrimalProgress::Unchanged,
                    },
                    wu(1_000),
                );
                mon_below.record_epoch(
                    wu(below_wu),
                    Some(&number::Rational::from(5_i64)),
                    coord.primal_dual.incumbent.as_ref(),
                    super::EpochProgress {
                        dual: super::DualProgress::Unchanged,
                        primal: super::PrimalProgress::Unchanged,
                    },
                    wu(1_000),
                );
                let mut m_below = metrics::Metrics::new();
                m_below.record_phase(metrics::Phase::NodeLp, wu(below_wu));
                m_below.record_tree_progress(prog);
                assert_eq!(
                    super::evaluate_restart(
                        &coord,
                        &ctx,
                        &m_below,
                        &mip,
                        restarts_done,
                        Some(&number::Rational::from(4_i64)),
                        Some(&mon_below),
                    ),
                    super::RestartDecision::None,
                    "cols={cols_n} restarts_done={restarts_done}: below threshold must not fire"
                );

                let mut mon_at = super::RestartMonitor::new(
                    0,
                    coord.primal_dual.best_dual_bound.as_ref(),
                    coord.primal_dual.incumbent.as_ref(),
                );
                mon_at.record_epoch(
                    wu(1),
                    Some(&number::Rational::from(5_i64)),
                    coord.primal_dual.incumbent.as_ref(),
                    super::EpochProgress {
                        dual: super::DualProgress::Improved,
                        primal: super::PrimalProgress::Unchanged,
                    },
                    wu(1_000),
                );
                mon_at.record_epoch(
                    wu(threshold_wu.saturating_add(1)),
                    Some(&number::Rational::from(5_i64)),
                    coord.primal_dual.incumbent.as_ref(),
                    super::EpochProgress {
                        dual: super::DualProgress::Unchanged,
                        primal: super::PrimalProgress::Unchanged,
                    },
                    wu(1_000),
                );
                let mut m_at = metrics::Metrics::new();
                m_at.record_phase(metrics::Phase::NodeLp, wu(threshold_wu));
                m_at.record_tree_progress(prog);
                assert_eq!(
                    super::evaluate_restart(
                        &coord,
                        &ctx,
                        &m_at,
                        &mip,
                        restarts_done,
                        Some(&number::Rational::from(4_i64)),
                        Some(&mon_at),
                    ),
                    super::RestartDecision::CleanFrontier,
                    "cols={cols_n} restarts_done={restarts_done}: at escalated threshold must fire"
                );
            }
        }

        // 2. End-to-end KernelSearchDriver solve triggering a mid-tree clairvoyant stall restart
        //    (without tree-entry fixings) and solving to exact optimality.
        let mut b = problem::builder::Builder::new();
        let mut cycles = Vec::with_capacity(8);
        let mut all_vars = Vec::with_capacity(40);
        for _ in 0..8 {
            let cyc: Vec<_> = (0..5).map(|_| b.add_binary().expect("c")).collect();
            all_vars.extend_from_slice(&cyc);
            cycles.push(cyc);
        }
        let mut tag_id = 0_u32;
        let mut next_tag = || {
            let t = problem::constraint::Tag::new(tag_id);
            tag_id = tag_id.saturating_add(1);
            problem::constraint::Origin::Model(t)
        };
        for cyc in &cycles {
            for i in 0..cyc.len() {
                let u = cyc.get(i).copied().expect("u");
                let v = cyc.get((i + 1) % cyc.len()).copied().expect("v");
                b.add_linear_domain(vec![(u, 1), (v, 1)], domain::Range::AtLeast(1), next_tag())
                    .expect("edge");
            }
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            all_vars.iter().map(|&v| (v, 1_i64)).collect::<Vec<_>>(),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        let mut pol = policy::MipPolicy::default();
        pol.presolve.enabled = policy::Switch::Off;
        pol.cuts.enabled = policy::Switch::Off;
        pol.heur.enabled = policy::Switch::Off;
        pol.symmetry.enabled = policy::Switch::Off;
        pol.search.epoch.epoch_work_budget = policy::DetBudget::from_ticks(1);
        pol.search.epoch.restart.sqrt_scale_per_mille = policy::PerMille::const_clamped(1);

        let mut drv = search::KernelSearchDriver;
        let mut obs = search::NullObserver;
        let out = drv
            .solve(
                search::SearchRequest::new(&prob, &pol, exec::Execution::Inline),
                &mut obs,
            )
            .expect("solve");
        assert_eq!(out.status, search::SolveStatus::Optimal);
        assert!(
            out.metrics.restarts() >= 1,
            "expected mid-tree clairvoyant stall restart, got {}",
            out.metrics.restarts()
        );
        let inc = out.incumbent.as_ref().expect("optimal incumbent");
        assert_eq!(inc.point.objective, number::Rational::from(24_i64));
        assert!(check::check_problem(&prob, &inc.point.values, check::CheckMode::Integral).is_ok());
    }

    #[test]
    fn restart_preserves_symmetry_and_l_vs_2l_prefix_determinism_on_symmetric_mip() {
        use milp_core::{check, exec};

        use crate::SolveDriver as _;

        // Symmetric 3xC_5 triangle-free vertex cover core (LP = 7.5, IP = 9) + 6 high-cost
        // variables (`f_0..f_5`, cost 10) in `sum f_j + sum sym >= 8` (LP = 8 < IP = 9, gap = 1)
        // fixed via reduced-cost fixing on tree entry so `should_restart_at_tree_entry` fires
        // while the 3xC_5 symmetric core remains active through presolve.
        let mut b = problem::builder::Builder::new();
        let mut cycles = Vec::with_capacity(3);
        let mut sym_cols = Vec::with_capacity(15);
        for _ in 0..3 {
            let cyc: Vec<_> = (0..5).map(|_| b.add_binary().expect("c")).collect();
            sym_cols.extend_from_slice(&cyc);
            cycles.push(cyc);
        }
        let fixed_cols: Vec<_> = (0..7).map(|_| b.add_binary().expect("f")).collect();
        let mut tag_id = 0_u32;
        let mut next_tag = || {
            let t = problem::constraint::Tag::new(tag_id);
            tag_id = tag_id.saturating_add(1);
            problem::constraint::Origin::Model(t)
        };
        for cyc in &cycles {
            for i in 0..cyc.len() {
                let u = cyc.get(i).copied().expect("u");
                let v = cyc.get((i + 1) % cyc.len()).copied().expect("v");
                b.add_linear_domain(vec![(u, 1), (v, 1)], domain::Range::AtLeast(1), next_tag())
                    .expect("edge");
            }
        }
        // Non-redundant global covering constraint raising root LP from 7.5 to 8 (< IP = 9).
        let mut all_terms: Vec<_> = sym_cols.iter().map(|&c| (c, 1_i64)).collect();
        for &fc in &fixed_cols {
            all_terms.push((fc, 1));
        }
        b.add_linear_domain(all_terms, domain::Range::AtLeast(8), next_tag())
            .expect("global_cover");
        let mut obj_terms: Vec<_> = sym_cols.iter().map(|&c| (c, 1_i64)).collect();
        for &fc in &fixed_cols {
            obj_terms.push((fc, 10));
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj_terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));

        // 1. Direct root_restart::apply_root_restart under SymmetryTrigger::Root preserves `ctx.symmetry` and syncs workers.
        for trigger in [
            policy::SymmetryTrigger::Root,
            policy::SymmetryTrigger::FirstBranch,
        ] {
            let mut mip = policy::MipPolicy::default();
            mip.symmetry.enabled = policy::Switch::On;
            mip.symmetry.trigger = trigger;

            let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
            let mut ctx_val = state::LevelContext::new(bundle, 0, None);
            let mut sym_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
            let det = coordinator::records::run_bounded_symmetry(
                &ctx_val.problems.problem,
                &mip,
                None,
                None,
                &mut sym_clk,
            )
            .expect("sym detect");
            assert!(!det.propagator.is_empty(), "pre-restart must have symmetry");
            ctx_val.symmetry = Some(Arc::new(det.propagator));
            let mut ctx = Arc::new(ctx_val);

            let mut fixings = reduced_costs::GlobalFixingTable::new();
            for &fc in &fixed_cols {
                let _ = fixings.merge_fixings(&[reduced_costs::GlobalFixing::new(
                    fc,
                    domain::Side::Upper,
                    0,
                    ctx.problems.problem.validity(),
                )]);
            }
            let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
            frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
            let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
                mip_policy: mip,
                frontier,
                cut_pool: pool::CutPool::with_capacity(8),
                fixings,
                incumbent: None,
                incumbent_kernel_pool: Vec::new(),
                best_dual_bound: Some(number::Rational::from(50_i64)),
                held_limits: Vec::new(),
                root_primals: None,
            });
            assert!(super::should_restart_at_tree_entry(&coord, &ctx, &mip, 0));

            let lowered = Arc::new(
                milp_model::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model)
                    .expect("lowered"),
            );
            let mut runner = barrier::BarrierRunner::new_with_lowered(
                exec::Execution::Dedicated(exec::WorkerCount::new(2).expect("workers")),
                exec::SolveId::new(1),
                &ctx,
                lowered,
                None,
                &mip,
                0,
            )
            .expect("runner");

            let mut global_clock = clock::GlobalClock::new(mip.execution.family_weights());
            let mut global_metrics = metrics::Metrics::new();
            let mut heur_scheduler = heur::scheduler::HeurScheduler::default();
            let mut heur_delta = heur::scheduler::SchedulerDelta::new();
            let mut observer = search::NullObserver;
            let outcome = super::root_restart::apply_root_restart(
                &mut coord,
                &mut ctx,
                &mut runner,
                &mip,
                None,
                super::root_restart::RootRestartHooks {
                    global_clock: &mut global_clock,
                    global_metrics: &mut global_metrics,
                    heur_scheduler: &mut heur_scheduler,
                    heur_delta: &mut heur_delta,
                    observer: &mut observer,
                },
                root::RootCutSchedule::RunInStage3,
            )
            .expect("root_restart::apply_root_restart");
            assert!(matches!(
                outcome,
                super::root_restart::RootRestartOutcome::Restarted(_)
            ));
            assert!(
                ctx.symmetry.as_ref().is_some_and(|s| !s.is_empty()),
                "symmetry must remain active after restart for {trigger:?}"
            );
        }

        // 1b. Verify worker slots on a 2-worker BarrierRunner actually receive synced sym_prop
        //     after root_restart::apply_root_restart by dispatching symmetry-dominated orbitope nodes.
        {
            use crate::epoch;

            let mut ob = problem::builder::Builder::new();
            let mut mat = [[problem::column::Id::new(0); 3]; 3];
            for row in &mut mat {
                for cell in row {
                    *cell = ob.add_binary().expect("x");
                }
            }
            let orb_fixed: Vec<_> = (0..5).map(|_| ob.add_binary().expect("f")).collect();
            let mut otag = 0_u32;
            let mut next_otag = || {
                let t = problem::constraint::Tag::new(otag);
                otag = otag.saturating_add(1);
                problem::constraint::Origin::Model(t)
            };
            for row in &mat {
                ob.add_linear_domain(
                    row.iter().map(|&c| (c, 1)).collect(),
                    domain::Range::AtMost(1),
                    next_otag(),
                )
                .expect("row");
            }
            for c_idx in 0..3 {
                ob.add_linear_domain(
                    mat.iter()
                        .filter_map(|r| r.get(c_idx).copied())
                        .map(|c| (c, 1))
                        .collect(),
                    domain::Range::AtMost(1),
                    next_otag(),
                )
                .expect("col");
            }
            let mut orb_obj: Vec<_> = mat
                .iter()
                .flat_map(|r| r.iter().copied())
                .map(|c| (c, 1_i64))
                .collect();
            for &fc in &orb_fixed {
                orb_obj.push((fc, 10));
            }
            ob.add_level(
                problem::objective::Sense::Minimize,
                orb_obj,
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let orb_prob = Arc::new(ob.build().expect("orb_prob"));

            let mut mip = policy::MipPolicy::default();
            mip.presolve.enabled = policy::Switch::Off;
            mip.symmetry.enabled = policy::Switch::On;
            mip.symmetry.trigger = policy::SymmetryTrigger::Root;
            mip.symmetry.orbital_gate = policy::SymmetryGate::Always;
            let bundle = state::ProblemBundle::unreduced(orb_prob).expect("bundle");
            let mut ctx_val = state::LevelContext::new(bundle, 0, None);
            let mut sym_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
            let det = coordinator::records::run_bounded_symmetry(
                &ctx_val.problems.problem,
                &mip,
                None,
                None,
                &mut sym_clk,
            )
            .expect("orb sym");
            assert!(!det.propagator.orbitopes.is_empty());
            ctx_val.symmetry = Some(Arc::new(det.propagator));
            let mut ctx = Arc::new(ctx_val);

            let mut fixings = reduced_costs::GlobalFixingTable::new();
            for &fc in &orb_fixed {
                let _ = fixings.merge_fixings(&[reduced_costs::GlobalFixing::new(
                    fc,
                    domain::Side::Upper,
                    0,
                    ctx.problems.problem.validity(),
                )]);
            }
            let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
            frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
            let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
                mip_policy: mip,
                frontier,
                cut_pool: pool::CutPool::with_capacity(8),
                fixings,
                incumbent: None,
                incumbent_kernel_pool: Vec::new(),
                best_dual_bound: Some(number::Rational::zero()),
                held_limits: Vec::new(),
                root_primals: None,
            });
            let lowered = Arc::new(
                milp_model::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model)
                    .expect("lowered"),
            );
            let mut runner = barrier::BarrierRunner::new_with_lowered(
                exec::Execution::Dedicated(exec::WorkerCount::new(2).expect("workers")),
                exec::SolveId::new(1),
                &ctx,
                lowered,
                None,
                &mip,
                0,
            )
            .expect("runner");
            let mut global_clock = clock::GlobalClock::new(mip.execution.family_weights());
            let mut global_metrics = metrics::Metrics::new();
            let mut heur_scheduler = heur::scheduler::HeurScheduler::default();
            let mut heur_delta = heur::scheduler::SchedulerDelta::new();
            let mut observer = search::NullObserver;
            let outcome = super::root_restart::apply_root_restart(
                &mut coord,
                &mut ctx,
                &mut runner,
                &mip,
                None,
                super::root_restart::RootRestartHooks {
                    global_clock: &mut global_clock,
                    global_metrics: &mut global_metrics,
                    heur_scheduler: &mut heur_scheduler,
                    heur_delta: &mut heur_delta,
                    observer: &mut observer,
                },
                root::RootCutSchedule::RunInStage3,
            )
            .expect("orb restart");
            assert!(matches!(
                outcome,
                super::root_restart::RootRestartOutcome::Restarted(_)
            ));

            // Build two symmetry-dominated nodes (forcing x_{0,1} = 1 with x_{0,0} = 0 violates
            // orbitope lex order). Both worker slots must fathom by symmetry with 0 LP solves.
            let x00 = mat.first().and_then(|r| r.first()).copied().expect("x00");
            let x01 = mat.first().and_then(|r| r.get(1)).copied().expect("x01");
            coord.tree.frontier = store::FrontierQueue::new(mip.branch.node_selection);
            for seq in 10_u64..12_u64 {
                let nid = space::node::NodeId::new(1, seq);
                let mut node = store::StoredNode::root(nid, 1);
                node.tree.depth = 2;
                node.payload.deltas = vec![
                    crate::branch::trail::PendingBoundDelta::new(
                        x00,
                        domain::Side::Upper,
                        0,
                        crate::branch::trail::BoxOrigin::Exact,
                    )
                    .with_depth(1),
                    crate::branch::trail::PendingBoundDelta::new(
                        x01,
                        domain::Side::Lower,
                        1,
                        crate::branch::trail::BoxOrigin::Exact,
                    )
                    .with_depth(2),
                ];
                coord.tree.frontier.push(node);
            }
            let mut paused = Vec::new();
            let sched = heur::scheduler::HeurScheduler::default();
            let reg = milp_model::kernel::regime::SearchRegime::from_bounds_and_metrics(
                None,
                None,
                coord.primal_dual.best_dual_bound.as_ref(),
                &global_metrics,
                sched.global_consecutive_misses(),
                milp_model::kernel::regime::RegimeConfig::default(),
            );
            let tracker = milp_cuts::control::tree_policy::TreeFamilyTracker::new();
            let plan = epoch::plan_epoch_with_tracker(
                epoch::EpochPlanInput {
                    epoch_index: 1,
                    num_workers: runner.num_workers(),
                    frontier: &mut coord.tree.frontier,
                    paused_tasks: &mut paused,
                    bounds: epoch::EpochPlanBounds {
                        best_incumbent: None,
                        best_dual_bound: coord.primal_dual.best_dual_bound.as_ref(),
                        incumbent_pool_len: coord.primal_dual.incumbent_kernel_pool.len(),
                    },
                    telemetry: epoch::EpochPlanTelemetry {
                        search_regime: reg,
                        search_metrics: &global_metrics,
                        heur_scheduler: &sched,
                        has_fresh_tree_frac_snapshot: false,
                    },
                    mip_policy: &mip,
                    rule_costs: epoch::TreeRuleCosts::default(),
                },
                &tracker,
            );
            assert_eq!(plan.assignments.len(), 2);
            let view = runner
                .build_epoch_view(barrier::EpochViewInput {
                    coord: &coord,
                    ctx: &ctx,
                    mip_policy: &mip,
                    metrics: &global_metrics,
                    heur_scheduler: &sched,
                    search_regime: reg,
                    global_clock: &global_clock,
                    #[cfg(feature = "vipr")]
                    plan: &plan,
                    #[cfg(feature = "vipr")]
                    vipr_rec: None,
                })
                .expect("view");
            let results = runner.run_epoch(&plan, &view, None).expect("run_epoch");
            assert_eq!(results.len(), 2);
            for res in results {
                assert_eq!(
                    res.epoch_delta.metrics.lp_solves, 0,
                    "worker {:?} must prune symmetry-dominated node without solving LP",
                    res.worker_id
                );
            }
        }

        // 2. Full search with forced fixing-triggered restart across Inline & Dedicated(2)
        //    and Root & FirstBranch triggers verifies optimality, feasibility, and L vs 2*L prefix determinism.
        #[derive(Default)]
        struct CollectObserver {
            events: Vec<search::SearchEvent>,
        }
        impl search::SearchObserver for CollectObserver {
            fn on_event(&mut self, event: &search::SearchEvent) {
                self.events.push(event.clone());
            }
        }

        for trigger in [
            policy::SymmetryTrigger::Root,
            policy::SymmetryTrigger::FirstBranch,
        ] {
            for execution in [
                exec::Execution::Inline,
                exec::Execution::Dedicated(exec::WorkerCount::new(2).expect("workers")),
            ] {
                let mut pol = policy::MipPolicy::default();
                pol.presolve.enabled = policy::Switch::Off;
                pol.cuts.enabled = policy::Switch::Off;
                pol.heur.submip.enabled = policy::Switch::Off;
                pol.symmetry.enabled = policy::Switch::On;
                pol.symmetry.trigger = trigger;
                pol.search.par_root.restart_fixing_ratio_per_mille =
                    policy::PerMille::const_clamped(100);
                pol.search.epoch.restart.progress_per_mille = policy::PerMille::const_clamped(100);

                let mut drv = search::KernelSearchDriver;
                let mut obs_full = CollectObserver::default();
                let req_full = search::SearchRequest::new(&prob, &pol, execution.clone());
                let out_full = drv.solve(req_full, &mut obs_full).expect("full solve");
                assert_eq!(out_full.status, search::SolveStatus::Optimal);
                assert!(
                    out_full.metrics.restarts() >= 1,
                    "expected at least one restart during full solve ({trigger:?}), got {}",
                    out_full.metrics.restarts()
                );
                let inc = out_full.incumbent.as_ref().expect("optimal incumbent");
                assert_eq!(inc.point.objective, number::Rational::from(9_i64));
                assert!(
                    check::check_problem(&prob, &inc.point.values, check::CheckMode::Integral)
                        .is_ok()
                );

                // Check L vs 2*L prefix determinism across budgets spanning the restart boundary.
                let total_work = out_full
                    .levels
                    .first()
                    .map_or(1_000_000, |l| l.work_spent_sub_ticks);
                let l_cap = (total_work / 2).max(1_024);
                let mut pol_l = pol;
                pol_l.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(l_cap));
                let mut pol_2l = pol;
                pol_2l.execution.work_limit =
                    Some(policy::DetBudget::from_sub_ticks(l_cap.saturating_mul(2)));

                let mut obs_l = CollectObserver::default();
                let _ = drv
                    .solve(
                        search::SearchRequest::new(&prob, &pol_l, execution.clone()),
                        &mut obs_l,
                    )
                    .expect("solve L");
                let mut obs_2l = CollectObserver::default();
                let out_2l = drv
                    .solve(
                        search::SearchRequest::new(&prob, &pol_2l, execution),
                        &mut obs_2l,
                    )
                    .expect("solve 2L");

                let common = obs_l.events.len().saturating_sub(1);
                assert_eq!(
                    obs_l.events.get(..common),
                    obs_2l.events.get(..common),
                    "L vs 2*L event stream must match on common prefix ({trigger:?})"
                );
                assert_eq!(out_2l.status, search::SolveStatus::Optimal);
            }
        }
    }

    #[test]
    fn suspended_restart_root_preserves_pre_restart_symmetry_across_resume() {
        let mut b = problem::builder::Builder::new();
        let x: Vec<_> = (0..5).map(|_| b.add_binary().expect("x")).collect();
        let mut tag = 0_u32;
        let mut next_tag = || {
            let t = problem::constraint::Tag::new(tag);
            tag = tag.saturating_add(1);
            problem::constraint::Origin::Model(t)
        };
        for i in 0..5 {
            let u = x.get(i).copied().expect("u");
            let v = x.get((i + 1) % 5).copied().expect("v");
            b.add_linear_domain(vec![(u, 1), (v, 1)], domain::Range::AtLeast(1), next_tag())
                .expect("edge");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            x.iter().map(|&c| (c, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));

        let mut mip = policy::MipPolicy::default();
        mip.presolve.enabled = policy::Switch::Off;
        mip.search.par_root.enabled = policy::Switch::Off;
        mip.symmetry.enabled = policy::Switch::On;
        mip.symmetry.trigger = policy::SymmetryTrigger::FirstBranch;

        // 1. Verify PreRestartSymmetry::Absent vs Present under SymmetryTrigger::FirstBranch.
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let mut clk = clock::GlobalClock::new(mip.execution.family_weights());
        let mut met = metrics::Metrics::new();

        let mut ctx_absent = Arc::new(state::LevelContext::new(bundle.clone(), 0, None));
        let st_absent = root_restart::detect_restarted_symmetry_if_due(
            &mut ctx_absent,
            &mip,
            None,
            &mut clk,
            &mut met,
            super::PreRestartSymmetry::Absent,
        )
        .expect("absent detect");
        assert_eq!(st_absent, super::SymmetryDetectionStatus::Pending);
        assert!(ctx_absent.symmetry.is_none());

        let mut ctx_present = Arc::new(state::LevelContext::new(bundle.clone(), 0, None));
        let st_present = root_restart::detect_restarted_symmetry_if_due(
            &mut ctx_present,
            &mip,
            None,
            &mut clk,
            &mut met,
            super::PreRestartSymmetry::Present,
        )
        .expect("present detect");
        assert_eq!(st_present, super::SymmetryDetectionStatus::Checked);
        assert!(ctx_present.symmetry.is_some());

        // 2. Suspend root stage mid-restart and resume through RestartRootResume::Suspended
        //    under both PreRestartSymmetry::Present and PreRestartSymmetry::Absent.
        let mut ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let make_suspended_stage = |ctx_ref: &Arc<state::LevelContext>| {
            let mut cut_pool = pool::CutPool::with_capacity(64);
            let mut fixings = reduced_costs::GlobalFixingTable::new();
            let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
            let mut gmet = metrics::Metrics::new();
            let mut hs = heur::scheduler::HeurScheduler::default();
            let mut hd = heur::scheduler::SchedulerDelta::new();
            let mut obs = search::NullObserver;
            let out = root::run_root_stage(
                root::RootStageRequest {
                    ctx: ctx_ref,
                    mip_policy: &mip,
                    execution: &exec::Execution::Inline,
                    carried_incumbent: None,
                    exact_held: &[],
                    held_levels: proof::HeldLevels::AllEarlier,
                    cancel: None,
                    state: root::types::RootStageResume {
                        warm_basis: None,
                        resume: None,
                        prior_root_lp_sub_ticks: 0,
                        prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
                    },
                    schedule: root::types::RootStageSchedule {
                        cut_schedule: root::RootCutSchedule::DeferToNextSlice,
                        pre_lp_cap: mip.search.budgets.root_stage_cap,
                    },
                },
                root::RootStageTargets {
                    cut_pool: &mut cut_pool,
                    fixings: &mut fixings,
                    global_clock: &mut gclk,
                    global_metrics: &mut gmet,
                    heur_scheduler: &mut hs,
                    heur_delta: &mut hd,
                    observer: &mut obs,
                },
            )
            .expect("defer root stage");
            let root_lp = gmet.phase_sub_ticks(metrics::Phase::RootLp);
            match out {
                root::RootStageOutcome::Stopped {
                    suspended: Some(stage),
                    ..
                } => (stage, root_lp),
                _ => panic!("expected Stopped with SuspendedRootStage"),
            }
        };

        let init_coord_runner = |ctx_ref: &Arc<state::LevelContext>| {
            let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
            frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
            let coord = commit::CoordinatorState::new(commit::CoordinatorInit {
                mip_policy: mip,
                frontier,
                cut_pool: pool::CutPool::with_capacity(64),
                fixings: reduced_costs::GlobalFixingTable::new(),
                incumbent: None,
                incumbent_kernel_pool: Vec::new(),
                best_dual_bound: Some(number::Rational::zero()),
                held_limits: Vec::new(),
                root_primals: None,
            });
            let lowered = Arc::new(
                milp_model::lp_bridge::direct::lower_kernel_model(&ctx_ref.problems.kernel_model)
                    .expect("lowered"),
            );
            let runner = barrier::BarrierRunner::new_with_lowered(
                exec::Execution::Inline,
                exec::SolveId::new(1),
                ctx_ref,
                lowered,
                None,
                &mip,
                0,
            )
            .expect("runner");
            (coord, runner)
        };

        // Case A: Suspended with Pending + PreRestartSymmetry::Present restores symmetry on resume.
        let (stage_a, lp_a) = make_suspended_stage(&ctx);
        let (mut coord_a, mut runner_a) = init_coord_runner(&ctx);
        let mut gclk_a = clock::GlobalClock::new(mip.execution.family_weights());
        let mut gmet_a = metrics::Metrics::new();
        let mut hsched_a = heur::scheduler::HeurScheduler::default();
        let mut hdelta_a = heur::scheduler::SchedulerDelta::new();
        let mut obs_a = search::NullObserver;
        let resumed_present = super::root_restart::run_restarted_root(
            &mut coord_a,
            &mut ctx,
            &mut runner_a,
            &mip,
            None,
            super::root_restart::RootRestartHooks {
                global_clock: &mut gclk_a,
                global_metrics: &mut gmet_a,
                heur_scheduler: &mut hsched_a,
                heur_delta: &mut hdelta_a,
                observer: &mut obs_a,
            },
            super::RestartRootResume::Suspended {
                pending: super::root_restart::SuspendedRestartRoot {
                    stage: stage_a,
                    root_lp_sub_ticks: lp_a,
                    symmetry_status: super::SymmetryDetectionStatus::Pending,
                    pre_restart_symmetry: super::PreRestartSymmetry::Present,
                },
                cut_schedule: root::RootCutSchedule::RunInStage3Resumable,
            },
        )
        .expect("resume present");
        match resumed_present {
            super::root_restart::RootRestartOutcome::Restarted(restarted) => {
                assert_eq!(
                    restarted.symmetry_status,
                    super::SymmetryDetectionStatus::Checked
                );
            }
            _ => panic!("expected Restarted on resumed root"),
        }
        assert!(
            ctx.symmetry.is_some(),
            "resuming root_restart::SuspendedRestartRoot with PreRestartSymmetry::Present must restore symmetry"
        );

        // Case B: Suspended with Pending + PreRestartSymmetry::Absent defers to FirstBranch.
        Arc::make_mut(&mut ctx).symmetry = None;
        let (stage_b, lp_b) = make_suspended_stage(&ctx);
        let (mut coord_b, mut runner_b) = init_coord_runner(&ctx);
        let mut gclk_b = clock::GlobalClock::new(mip.execution.family_weights());
        let mut gmet_b = metrics::Metrics::new();
        let mut hsched_b = heur::scheduler::HeurScheduler::default();
        let mut hdelta_b = heur::scheduler::SchedulerDelta::new();
        let mut obs_b = search::NullObserver;
        let resumed_absent = super::root_restart::run_restarted_root(
            &mut coord_b,
            &mut ctx,
            &mut runner_b,
            &mip,
            None,
            super::root_restart::RootRestartHooks {
                global_clock: &mut gclk_b,
                global_metrics: &mut gmet_b,
                heur_scheduler: &mut hsched_b,
                heur_delta: &mut hdelta_b,
                observer: &mut obs_b,
            },
            super::RestartRootResume::Suspended {
                pending: super::root_restart::SuspendedRestartRoot {
                    stage: stage_b,
                    root_lp_sub_ticks: lp_b,
                    symmetry_status: super::SymmetryDetectionStatus::Pending,
                    pre_restart_symmetry: super::PreRestartSymmetry::Absent,
                },
                cut_schedule: root::RootCutSchedule::RunInStage3Resumable,
            },
        )
        .expect("resume absent");
        match resumed_absent {
            super::root_restart::RootRestartOutcome::Restarted(restarted) => {
                assert_eq!(
                    restarted.symmetry_status,
                    super::SymmetryDetectionStatus::Pending
                );
            }
            _ => panic!("expected Restarted on resumed root"),
        }
        assert!(
            ctx.symmetry.is_none(),
            "PreRestartSymmetry::Absent under FirstBranch keeps symmetry deferred until FirstBranch"
        );
    }

    #[test]
    fn remap_restarted_frontier_preserves_depth_parent_and_lineage() {
        use milp_core::problem;

        let mip = policy::MipPolicy::default();
        let mut src = store::FrontierQueue::new(mip.branch.node_selection);
        let root_id = space::node::NodeId::new(0, 1);
        let c1_id = space::node::NodeId::new(0, 2);
        let c2_id = space::node::NodeId::new(0, 3);
        let root_lin = space::node::Lineage::root(root_id);
        let c1_lin = root_lin.child(c1_id);
        let c2_lin = root_lin.child(c2_id);
        let col0 = problem::column::Id::new(0);
        let col1 = problem::column::Id::new(1);

        src.push(store::StoredNode::new(
            c1_id,
            store::NodeTreeMeta {
                depth: 1,
                generation: 0,
                lineage: c1_lin,
                parent: Some(root_id),
                last_branch_col: Some(col0),
            },
            store::NodeBoundMeta {
                lower: Some(number::Rational::from(2_i64)),
                estimate: number::Rational::from(2_i64),
                parent_lp_obj: None,
            },
            Vec::new(),
        ));
        src.push(store::StoredNode::new(
            c2_id,
            store::NodeTreeMeta {
                depth: 1,
                generation: 0,
                lineage: c2_lin,
                parent: Some(root_id),
                last_branch_col: Some(col1),
            },
            store::NodeBoundMeta {
                lower: Some(number::Rational::from(3_i64)),
                estimate: number::Rational::from(3_i64),
                parent_lp_obj: None,
            },
            Vec::new(),
        ));

        let mut alloc = store::NodeAllocator::new(7, 1);
        let mut remapped =
            finalize::remap_restarted_frontier(src, &mut alloc, 7, mip.branch.node_selection);
        let n1 = remapped.pop_next().expect("n1");
        let n2 = remapped.pop_next().expect("n2");
        assert!(remapped.pop_next().is_none());

        assert_eq!(n1.tree.depth, 1);
        assert_eq!(n2.tree.depth, 1);
        assert_eq!(n1.tree.generation, 7);
        assert_eq!(n2.tree.generation, 7);
        assert_eq!(n1.id.epoch(), 7);
        assert_eq!(n2.id.epoch(), 7);
        assert!(n1.tree.parent.is_some());
        assert_eq!(n1.tree.parent, n2.tree.parent);
        let shared_parent = n1.tree.parent.expect("parent");
        assert_eq!(shared_parent.epoch(), 7);
        assert!(n1.tree.lineage.holds(shared_parent));
        assert!(n1.tree.lineage.holds(n1.id));
        assert!(n2.tree.lineage.holds(shared_parent));
        assert!(n2.tree.lineage.holds(n2.id));
        assert_eq!(n1.tree.last_branch_col, Some(col0));
        assert_eq!(n2.tree.last_branch_col, Some(col1));
    }

    #[test]
    fn run_restarted_root_propagates_unbounded_with_ray() {
        let mut b = problem::builder::Builder::new();
        let x = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Finite(0),
                    problem::column::Side::Free,
                    problem::column::Integrality::Continuous,
                )
                .expect("col"),
            )
            .expect("x");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x, -1)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let mut ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip = policy::MipPolicy::default();
        let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
        frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
        let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier,
            cut_pool: pool::CutPool::with_capacity(8),
            fixings: reduced_costs::GlobalFixingTable::new(),
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: None,
            held_limits: Vec::new(),
            root_primals: None,
        });
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lowered"));
        let mut runner = barrier::BarrierRunner::new_with_lowered(
            exec::Execution::Dedicated(exec::WorkerCount::new(1).expect("workers")),
            exec::SolveId::new(1),
            &ctx,
            lowered,
            None,
            &mip,
            0,
        )
        .expect("runner");
        let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
        let mut gmet = metrics::Metrics::new();
        let mut hsched = heur::scheduler::HeurScheduler::default();
        let mut hdelta = heur::scheduler::SchedulerDelta::new();
        let mut obs = search::NullObserver;

        let out = super::root_restart::run_restarted_root(
            &mut coord,
            &mut ctx,
            &mut runner,
            &mip,
            None,
            super::root_restart::RootRestartHooks {
                global_clock: &mut gclk,
                global_metrics: &mut gmet,
                heur_scheduler: &mut hsched,
                heur_delta: &mut hdelta,
                observer: &mut obs,
            },
            super::RestartRootResume::Fresh {
                cut_schedule: root::RootCutSchedule::RunInStage3,
                symmetry_status: super::SymmetryDetectionStatus::Checked,
                pre_restart_symmetry: super::PreRestartSymmetry::Absent,
            },
        )
        .expect("unbounded restarted root");
        assert!(matches!(
            out,
            super::root_restart::RootRestartOutcome::Unbounded { ray: Some(_) }
        ));
        assert!(coord.primal_dual.best_dual_bound.is_none());
        assert!(coord.tree.frontier.is_empty());
    }

    #[test]
    fn run_restarted_root_infeasible_with_incumbent_rebuilds_worker_slots() {
        // Original problem has x >= 1, y >= 1; fixed incumbent sets x=1, y=1.
        // Calling root_restart::run_restarted_root on an infeasible ctx (x >= 2, x <= 1) with an incumbent
        // must rebuild worker slots onto the restarted formulation before returning Restarted.
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        b.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtMost(0),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtLeast(2),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("c1");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x, 1), (y, 1)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let infeas_prob = Arc::new(b.build().expect("infeas prob"));
        let mut b2 = problem::builder::Builder::new();
        let x2 = b2.add_binary().expect("x2");
        let y2 = b2.add_binary().expect("y2");
        let z2 = b2.add_binary().expect("z2");
        b2.add_level(
            problem::objective::Sense::Minimize,
            vec![(x2, 1), (y2, 1), (z2, 1)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj2");
        let old_prob = Arc::new(b2.build().expect("old prob"));

        let old_ctx = Arc::new(state::LevelContext::new(
            state::ProblemBundle::unreduced(Arc::clone(&old_prob)).expect("old bundle"),
            0,
            None,
        ));
        let mut new_ctx = Arc::new(state::LevelContext::new(
            state::ProblemBundle::unreduced(Arc::clone(&infeas_prob)).expect("new bundle"),
            0,
            None,
        ));
        let mip = policy::MipPolicy::default();
        let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
        frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
        let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier,
            cut_pool: pool::CutPool::with_capacity(8),
            fixings: reduced_costs::GlobalFixingTable::new(),
            incumbent: Some(crate::test_support::incumbent(
                heur::PrimalCandidate {
                    values: vec![number::Rational::from(1_i64), number::Rational::from(1_i64)],
                    objective: number::Rational::from(2_i64),
                    source: heur::CandidateSource::Rounding,
                    rule: None,
                },
                vec![number::Rational::from(2_i64)],
            )),
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(number::Rational::zero()),
            held_limits: Vec::new(),
            root_primals: None,
        });
        coord.restart.generation = 2;
        let lowered_old =
            Arc::new(direct::lower_kernel_model(&old_ctx.problems.kernel_model).expect("lowered"));
        let mut runner = barrier::BarrierRunner::new_with_lowered(
            exec::Execution::Dedicated(exec::WorkerCount::new(1).expect("workers")),
            exec::SolveId::new(1),
            &old_ctx,
            lowered_old,
            None,
            &mip,
            0,
        )
        .expect("runner");
        let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
        let mut gmet = metrics::Metrics::new();
        let mut hsched = heur::scheduler::HeurScheduler::default();
        let mut hdelta = heur::scheduler::SchedulerDelta::new();
        let mut obs = search::NullObserver;

        let out = super::root_restart::run_restarted_root(
            &mut coord,
            &mut new_ctx,
            &mut runner,
            &mip,
            None,
            super::root_restart::RootRestartHooks {
                global_clock: &mut gclk,
                global_metrics: &mut gmet,
                heur_scheduler: &mut hsched,
                heur_delta: &mut hdelta,
                observer: &mut obs,
            },
            super::RestartRootResume::Fresh {
                cut_schedule: root::RootCutSchedule::RunInStage3,
                symmetry_status: super::SymmetryDetectionStatus::Checked,
                pre_restart_symmetry: super::PreRestartSymmetry::Absent,
            },
        )
        .expect("infeasible with incumbent restarted root");
        assert!(matches!(
            out,
            super::root_restart::RootRestartOutcome::Restarted(_)
        ));
        assert_eq!(
            coord.primal_dual.best_dual_bound,
            Some(number::Rational::from(2_i64))
        );
        assert!(coord.tree.frontier.is_empty());
        // Verify worker slot was rebuilt to the 2-column restarted problem, not the stale 3-col one.
        let slot_cols = runner.worker_slot_num_cols(0);
        assert_eq!(slot_cols, Some(2));
    }

    #[test]
    fn finalize_tree_search_without_identity_preserves_pool_capacities() {
        let mut b = problem::builder::Builder::new();
        let _x = b.add_binary().expect("x");
        b.add_level(
            problem::objective::Sense::Minimize,
            Vec::<(problem::column::Id, i64)>::new(),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let mut mip = policy::MipPolicy::default();
        mip.kernel.max_clauses =
            policy::PositiveCount::new(96, "max_clauses").expect("max_clauses");
        mip.kernel.max_clause_width =
            policy::PositiveCount::new(12, "max_clause_width").expect("max_width");
        mip.cuts.pool_capacity = policy::PositiveCount::new(48, "pool_capacity").expect("pool_cap");

        let ps = postsolve::Postsolve::from_map(
            postsolve::PostsolveMap {
                orig_cols: 1,
                reduced_cols: 0,
                col_fates: vec![postsolve::Fate::Fixed {
                    value: 0,
                    fixing: presolve_record::Fixing::FixedInitially,
                }],
                row_fates: Vec::new(),
                reduced_to_orig: Vec::new(),
                substitutions: Vec::new(),
                transforms: Vec::new(),
                obj_offsets: vec![0],
                runs: Vec::new(),
            },
            Vec::new(),
        );
        let st = structure::Structure::default();
        let ctx = Arc::new(
            super::root_restart::build_level_ctx(Arc::clone(&prob), Arc::clone(&prob), ps, st, 0)
                .expect("ctx"),
        );
        let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier: store::FrontierQueue::new(mip.branch.node_selection),
            cut_pool: pool::CutPool::with_capacity(48),
            fixings: reduced_costs::GlobalFixingTable::new(),
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: None,
            held_limits: Vec::new(),
            root_primals: None,
        });
        coord.tables.clauses.table = Arc::new(
            milp_model::kernel::conflict::ConflictStore::from_policy(&mip.kernel),
        );
        let res = super::finalize::finalize_tree_search(
            super::finalize::TreeFinalizeInput {
                ctx: &ctx,
                #[cfg(feature = "vipr")]
                prob: &prob,
                active_level: problem::objective::LevelId::new(0),
                mip_policy: &mip,
                root: super::finalize::TreeRootState {
                    basis: None,
                    postsolve: None,
                    reduced_costs: None,
                    dual_bound: None,
                },
                exit: Some(super::finalize::TreeExit::Infeasible),
                candidate_ray: None,
                #[cfg(not(feature = "vipr"))]
                cert_pol: milp_model::kernel::cert_policy::CertificationPolicy::default(),
                table_retention: super::finalize::TableRetention::OnlyWhenIdentity,
                cancel: None,
            },
            coord,
            clock::GlobalClock::new(mip.execution.family_weights()),
            metrics::Metrics::new(),
            (
                heur::scheduler::HeurScheduler::default(),
                heur::scheduler::SchedulerDelta::new(),
            ),
            #[cfg(feature = "vipr")]
            None,
            &mut search::NullObserver,
        )
        .expect("finalize");
        assert_eq!(res.carryover.surviving_cuts.capacity(), 48);
        assert_eq!(res.carryover.surviving_clauses.max_clauses(), 96);
        assert_eq!(res.carryover.surviving_clauses.max_width(), 12);
    }

    #[test]
    fn exhausted_tree_with_unproved_leaf_closure_never_reports_infeasible() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        b.add_linear_domain(
            vec![(x0, 1)],
            domain::Range::AtLeast(0),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let mip = policy::MipPolicy::default();
        let ps = postsolve::Postsolve::identity();
        let st = structure::Structure::default();
        let ctx = Arc::new(
            super::root_restart::build_level_ctx(Arc::clone(&prob), Arc::clone(&prob), ps, st, 0)
                .expect("ctx"),
        );
        let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier: store::FrontierQueue::new(mip.branch.node_selection),
            cut_pool: pool::CutPool::with_capacity(8),
            fixings: reduced_costs::GlobalFixingTable::new(),
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: None,
            held_limits: Vec::new(),
            root_primals: None,
        });
        coord.tree.leaf_closure_proof = branch::eval::LeafClosureProof::Unproved;

        let res = super::finalize::finalize_tree_search(
            super::finalize::TreeFinalizeInput {
                ctx: &ctx,
                #[cfg(feature = "vipr")]
                prob: &prob,
                active_level: problem::objective::LevelId::new(0),
                mip_policy: &mip,
                root: super::finalize::TreeRootState {
                    basis: None,
                    postsolve: None,
                    reduced_costs: None,
                    dual_bound: None,
                },
                exit: None,
                candidate_ray: None,
                #[cfg(not(feature = "vipr"))]
                cert_pol: milp_model::kernel::cert_policy::CertificationPolicy::default(),
                table_retention: super::finalize::TableRetention::OnlyWhenIdentity,
                cancel: None,
            },
            coord,
            clock::GlobalClock::new(mip.execution.family_weights()),
            metrics::Metrics::new(),
            (
                heur::scheduler::HeurScheduler::default(),
                heur::scheduler::SchedulerDelta::new(),
            ),
            #[cfg(feature = "vipr")]
            None,
            &mut search::NullObserver,
        )
        .expect("finalize");
        assert_eq!(
            res.outcome.status,
            search::SolveStatus::UnsettledStopped {
                reason: clock::StopReason::Fault,
            }
        );
        assert!(res.optimality.is_none());
    }
}
