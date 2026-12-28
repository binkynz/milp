use std::sync::Arc;

use milp_core::{clock, domain, exec, problem, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, direct};
use milp_model::policy;

use crate::branch::{self, reduced_costs, state, store};
use crate::{self as search, barrier, commit, coordinator, root};

pub(super) struct RestartFixture {
    pub(super) ctx: Arc<state::LevelContext>,
    pub(super) coord: commit::CoordinatorState,
    pub(super) runner: barrier::BarrierRunner,
    pub(super) steering: branch::pseudocost::SteeringTable,
    pub(super) cols: Vec<problem::column::Id>,
}

/// Covering model `sum x >= n / 4` with costs `1..=n`, an all-ones incumbent and an observed
/// pseudocost on every column; `fix` lists the committed global fixings.
pub(super) fn restart_fixture(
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
    restart_fixture_on(b.build().expect("prob"), fix)
}

/// Restart fixture on a binary model that all ones satisfy.
pub(super) fn restart_fixture_on(
    prob: problem::Problem,
    fix: impl Fn(&[problem::column::Id]) -> Vec<reduced_costs::GlobalFixing>,
) -> RestartFixture {
    let prob = Arc::new(prob);
    let cols: Vec<_> = prob.columns().iter().map(|(id, _)| id).collect();
    let n = cols.len();
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();

    let mut fixings = reduced_costs::GlobalFixingTable::new();
    let _ = fixings.merge_fixings(&fix(&cols));
    let total: i64 = ctx
        .problems
        .kernel_model
        .level_terms(0)
        .iter()
        .map(|term| term.coeff)
        .sum();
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
    coord.tables.pseudocosts.mutate(None, |table| {
        for &c in &cols {
            table.record_observation(c, branch::BranchDirection::Up, 1_000, 1);
        }
    });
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
        steering: branch::pseudocost::SteeringTable::new(),
        cols,
    }
}

pub(super) fn run_restart(
    fx: &mut RestartFixture,
) -> super::super::root_restart::RootRestartOutcome {
    run_restart_from(fx, None, &policy::MipPolicy::default()).0
}

/// Restarts from `root_basis` and also returns the metrics of the restart.
pub(super) fn run_restart_from(
    fx: &mut RestartFixture,
    root_basis: Option<&basis::BasisState>,
    mip: &policy::MipPolicy,
) -> (
    super::super::root_restart::RootRestartOutcome,
    metrics::Metrics,
) {
    let mut clock = clock::GlobalClock::new(mip.execution.family_weights());
    let mut metrics = metrics::Metrics::new();
    let mut heur_scheduler = heur::scheduler::HeurScheduler::default();
    let mut heur_delta = heur::scheduler::SchedulerDelta::new();
    let mut observer = search::NullObserver;
    let outcome = super::super::root_restart::apply_root_restart(
        &mut fx.coord,
        &mut fx.ctx,
        &mut fx.runner,
        mip,
        None,
        coordinator::SearchAccounting {
            global_clock: &mut clock,
            global_metrics: &mut metrics,
            heur_scheduler: &mut heur_scheduler,
            heur_delta: &mut heur_delta,
            observer: &mut observer,
        },
        super::super::root_restart::RestartLaunch {
            root_basis,
            steering: &mut fx.steering,
            cut_schedule: root::RootCutSchedule::RunInStage3,
        },
    )
    .expect("restart");
    (outcome, metrics)
}
