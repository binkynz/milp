//! Sequential steering heuristics that run while the opening root LP is paused.

use std::ops::ControlFlow;
use std::sync::Arc;

use milp_core::{clock, space, util};
use milp_exact::number;
use milp_heur::{self as heur, adapter, scheduler, suite};
use milp_model::kernel::{metrics, regime};
use milp_model::policy;

use super::budgets;
use crate::branch::state;
use crate::node_tasks::candidates;
use crate::{self as search, clock_merge, commit, node_tasks};

mod schedule;

pub(super) struct SteeringRequest<'a> {
    pub(super) ctx: &'a Arc<state::LevelContext>,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) steering_primals: Option<&'a [f64]>,
    pub(super) pre_lp_seed: Option<&'a [i64]>,
    pub(super) exact_held: &'a [number::Rational],
    pub(super) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

// Keeps and announces the best point an episode verifies.
struct SteeringVerifyHost<'a> {
    ctx: &'a state::LevelContext,
    mip_policy: &'a policy::MipPolicy,
    exact_held: &'a [number::Rational],
    cancel: Option<&'a clock::CancelToken>,
    global_clock: &'a mut clock::GlobalClock,
    delta: &'a mut metrics::MetricsDelta,
    observer: &'a mut dyn search::SearchObserver,
    found: &'a mut Option<search::IncumbentRecord>,
}

impl candidates::VerifyHost for SteeringVerifyHost<'_> {
    fn remaining(&self, _clk: &clock::DetClock) -> Option<u64> {
        search::remaining_work_sub_ticks(self.mip_policy, self.global_clock)
    }

    fn input(&self) -> node_tasks::HeurEvalInput<'_> {
        node_tasks::HeurEvalInput {
            ctx: self.ctx,
            mip_policy: self.mip_policy,
            incumbent_bound: self.found.as_ref().map(|b| &b.point.objective),
            incumbent_rank: None,
            held_limits: self.exact_held,
            found_at_node: 0,
            found_work_sub_ticks: self.global_clock.level_sub_ticks(),
            discovery: search::Discovery::new(
                heur::ExecutionStage::Root,
                metrics::Phase::RootHeuristics,
                self.global_clock.cumulative_sub_ticks(),
            ),
            cancel: self.cancel,
        }
    }

    fn charge(&mut self, clk: &mut clock::DetClock) {
        clock_merge::charge_phase(
            clk,
            self.global_clock,
            self.delta,
            metrics::Phase::RootHeuristics,
        );
    }

    fn accept(&mut self, record: search::IncumbentRecord) -> ControlFlow<()> {
        if self
            .found
            .as_ref()
            .is_none_or(|old| record.point.objective < old.point.objective)
        {
            commit::announce_incumbent(
                self.observer,
                self.ctx.objective.active_level,
                &record,
                self.global_clock.cumulative_sub_ticks(),
            );
            search::adopt_incumbent(self.found, record);
        }
        ControlFlow::Continue(())
    }
}

/// Runs one steering episode until a pass finds a point, sized by the root LP work so far up
/// to the schedule's flat cap (`>= 550` LP ticks, rounded to the `1_100`-tick bucket).
///
/// Call it only while no incumbent is known.
pub(super) fn run_episode(
    req: SteeringRequest<'_>,
    targets: (
        &mut clock::DetClock,
        &mut clock::GlobalClock,
        &mut metrics::MetricsDelta,
        &mut scheduler::HeurScheduler,
        &mut scheduler::SchedulerDelta,
        &mut dyn search::SearchObserver,
    ),
) -> Result<Option<search::IncumbentRecord>, search::SearchError> {
    let SteeringRequest {
        ctx,
        mip_policy,
        pre_lp_seed,
        root_prop,
        cancel,
        ..
    } = req;
    let (det_clock, global_clock, delta, heur_scheduler, heur_delta, observer) = targets;
    if mip_policy.heur.enabled.is_off() {
        return Ok(None);
    }
    let mut found: Option<search::IncumbentRecord> = None;
    let km = &ctx.problems.kernel_model;
    let relaxed = req
        .steering_primals
        .map(|p| space::Relaxed::new(p.to_vec()));
    let mut suite_driver = suite::HeurSuite::new_boxed(mip_policy.heur, mip_policy.lp_bridge);
    suite_driver.set_ablation_overrides(heur_scheduler.ablation_overrides().clone());
    suite_driver.set_shared_model(Some(Arc::clone(km)));
    suite_driver.set_root_propagation(root_prop.map(Arc::clone));

    let root_lp_spent = delta
        .phase_sub_ticks
        .get(metrics::Phase::RootLp.index())
        .copied()
        .unwrap_or(0);
    let mut m_snap = metrics::Metrics::new();
    m_snap.record_phase(metrics::Phase::RootLp, root_lp_spent);

    let mut budget = EpisodeBudget::new(&req, root_lp_spent, &m_snap);
    let mut lock_seed: Option<Vec<i64>> = None;
    for &(pass, per_mille) in &schedule::STEERING.passes {
        if budget.steering_rem == 0 || found.is_some() {
            break;
        }
        if !pass.is_on(&mip_policy.search.root_roles)
            || !load_pass_seed(pass, &mut suite_driver, pre_lp_seed, &mut lock_seed)
        {
            continue;
        }
        let rem_opt = search::remaining_work_sub_ticks(mip_policy, global_clock);
        if rem_opt == Some(0) {
            break;
        }
        let caps = budget.pass_caps(pass, per_mille);
        let t_h = det_clock.spent_sub_ticks();
        let mut h_frame = det_clock.push_bounded_frame_sub_ticks(caps.frame, rem_opt);
        let sub_solver =
            crate::sub_solve::SUB_SOLVER.with_ablation(heur_scheduler.ablation_overrides());
        let stage_req = suite::SuiteStageRequest {
            stage: heur::ExecutionStage::Root,
            model: km,
            relaxation: relaxed.as_ref().filter(|_| pass.reads_lp()),
            structure: Some(&ctx.problems.structure),
            regime: regime::SearchRegime::default(),
            metrics: &m_snap,
            stage_budget_sub_ticks: Some(caps.stage),
            cancel,
            selected_rules: Some(pass.rules()),
            active_slot: ctx.objective.active_slot,
            sub_presolver: None,
            sub_solver: Some(&sub_solver),
        };
        let cands = suite_driver.run_stage(stage_req, h_frame.clock_mut())?;
        let _ = h_frame.finish();
        let stage_delta = suite_driver.take_last_delta();
        heur_scheduler.merge_delta(&stage_delta);
        heur_delta.merge(&stage_delta);
        let spent_h = det_clock.spent_sub_ticks().saturating_sub(t_h);
        if pass == schedule::SteeringPass::LockSeed {
            lock_seed = suite_driver.take_pre_lp_seed();
        }
        let heur_lp_spent = suite_driver.last_stage_work().heur_lp_sub_ticks;
        budget.charge(spent_h, heur_lp_spent, caps);
        delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, spent_h);
        delta.heur_lp_sub_ticks = delta.heur_lp_sub_ticks.saturating_add(heur_lp_spent);
        global_clock.absorb(det_clock);
        let mut host = SteeringVerifyHost {
            ctx,
            mip_policy,
            exact_held: req.exact_held,
            cancel,
            global_clock,
            delta,
            observer,
            found: &mut found,
        };
        candidates::verify_candidates_bounded(det_clock, cands, cancel, &mut host);
        if matches!(
            search::check_budget(mip_policy, global_clock, cancel),
            clock::CheckOutcome::Stop(_)
        ) {
            break;
        }
    }

    Ok(found)
}

/// Work left to the passes of one episode.
struct EpisodeBudget {
    allowance: u64,
    /// Setup work of one propagating rule, granted on top of its search share.
    rule_setup: u64,
    steering_rem: u64,
    /// Part of the allowance passes may add to complete integer points with an LP.
    completion_rem: u64,
}

/// Work one pass may plan with and the frame around it, which also covers LP completions.
#[derive(Clone, Copy)]
struct PassCaps {
    stage: u64,
    frame: u64,
}

impl EpisodeBudget {
    fn new(req: &SteeringRequest<'_>, root_lp_spent: u64, m_snap: &metrics::Metrics) -> Self {
        let km = &req.ctx.problems.kernel_model;
        let limits = &schedule::STEERING;
        let allowance = limits.allowance(root_lp_spent);
        let completion_rem = if km.has_continuous_columns() {
            adapter::sibling_completion_cap_for_policy(km, m_snap, &req.mip_policy.lp_bridge, None)
                .min(budgets::share(allowance, limits.completion_per_mille))
        } else {
            0
        };
        Self {
            allowance,
            rule_setup: budgets::rule_setup(
                &req.mip_policy.execution.family_weights(),
                km,
                req.ctx.objective.active_slot,
                req.root_prop,
            ),
            steering_rem: allowance,
            completion_rem,
        }
    }

    fn pass_caps(&self, pass: schedule::SteeringPass, per_mille: u64) -> PassCaps {
        let search_cap = budgets::share(self.allowance, per_mille).max(1);
        let setup = self
            .rule_setup
            .saturating_mul(util::sat_u64(pass.propagating_rules()));
        let stage = search_cap.saturating_add(setup).min(self.steering_rem);
        let completion = self
            .completion_rem
            .min(self.steering_rem.saturating_sub(stage));
        PassCaps {
            stage,
            frame: stage.saturating_add(completion).max(1),
        }
    }

    fn charge(&mut self, spent: u64, heur_lp_spent: u64, caps: PassCaps) {
        self.steering_rem = self.steering_rem.saturating_sub(spent);
        self.completion_rem = self
            .completion_rem
            .saturating_sub(heur_lp_spent.max(spent.saturating_sub(caps.stage)));
    }
}

/// Hands `pass` the partial point it starts from. Returns `false` when the pass has none, or only
/// one an earlier pass already tried.
fn load_pass_seed(
    pass: schedule::SteeringPass,
    suite_driver: &mut suite::HeurSuite,
    pre_lp_seed: Option<&[i64]>,
    lock_seed: &mut Option<Vec<i64>>,
) -> bool {
    match pass {
        schedule::SteeringPass::BeforeLpSeedJump => {
            let Some(seed) = pre_lp_seed else {
                return false;
            };
            suite_driver.set_pre_lp_seed(Some(seed.to_vec()));
        }
        schedule::SteeringPass::LockSeedJump => {
            let Some(seed) = lock_seed.take().or_else(|| suite_driver.take_pre_lp_seed()) else {
                return false;
            };
            if pre_lp_seed == Some(seed.as_slice()) {
                return false;
            }
            suite_driver.set_pre_lp_seed(Some(seed));
        }
        schedule::SteeringPass::Clique
        | schedule::SteeringPass::LpJump
        | schedule::SteeringPass::LockSeed
        | schedule::SteeringPass::Constructive
        | schedule::SteeringPass::Dive => {
            let _ = suite_driver.take_pre_lp_seed();
        }
    }

    true
}

#[cfg(test)]
mod tests;
