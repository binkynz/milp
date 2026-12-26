//! Unit tests for the LP presolve gate and the stopped-bound certification of the opening LP.

use std::sync::Arc;

use milp_core::problem::{self, builder, column, constraint, objective};
use milp_core::{clock, domain, exec, space};
use milp_heur::scheduler;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{direct, session};
use milp_model::{ablation, policy};
use milp_presolve::record as presolve_record;

use super::lp_presolve;
use crate::branch::{reduced_costs, state};
use crate::{self as search, restart};

#[test]
fn certify_stopped_bound_with_zero_remaining_uses_expired_stop_frame() {
    let mut mb = builder::Builder::new();
    let x = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).expect("x"))
        .expect("x");
    let y = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).expect("y"))
        .expect("y");
    mb.add_linear_domain(
        vec![(x, 1), (y, 1)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .expect("r0");
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x, 2), (y, 3)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = mb.build().expect("prob");
    let mip_pol = policy::MipPolicy::default();

    let make_stopped_lp = || {
        let mut lp = session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
        let req = session::LpRequest::from_policy(&mip_pol.lp_bridge).with_budget(
            policy::PositiveCount::const_new(1),
            policy::DetBudget::from_ticks(8),
        );
        let _ = lp.solve(req, None, &mut clk).expect("solve");
        (lp, clk)
    };

    let (mut lp_helper, mut clk_helper) = make_stopped_lp();
    let (mut lp_direct, mut clk_direct) = make_stopped_lp();
    let before_helper = clk_helper.spent_sub_ticks();
    let before_direct = clk_direct.spent_sub_ticks();

    let got =
        super::certify_stopped_bound_with_budget(&mut lp_helper, Some(0), None, &mut clk_helper)
            .expect("helper");
    let mut frame = clk_direct.push_stop_frame_sub_ticks(0);
    let want = lp_direct
        .certify_stopped_bound(None, frame.clock_mut())
        .expect("direct");
    let _ = frame.finish();

    assert_eq!(got, want);
    assert_eq!(
        clk_helper.spent_sub_ticks().saturating_sub(before_helper),
        clk_direct.spent_sub_ticks().saturating_sub(before_direct)
    );
}

/// A path of covering rows `x_i + x_{i + 1} >= 1`, the first `slacks` of them each with a
/// continuous column of its own. The two ends of the path are singleton columns as well.
fn covering_path(rows: usize, slacks: usize) -> Arc<problem::Problem> {
    let mut mb = builder::Builder::new();
    let xs: Vec<_> = (0..=rows).map(|_| mb.add_binary().unwrap()).collect();
    let mut cost: Vec<_> = (2_i64..).zip(&xs).map(|(c, &x)| (x, c)).collect();
    for (at, pair) in xs.windows(2).enumerate() {
        let mut terms: Vec<_> = pair.iter().map(|&x| (x, 1)).collect();
        if at < slacks {
            let s = mb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Continuous).unwrap())
                .unwrap();
            terms.push((s, 1));
            cost.push((s, 3));
        }
        mb.add_linear_domain(
            terms,
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    }
    mb.add_level(
        objective::Sense::Minimize,
        cost,
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    Arc::new(mb.build().unwrap())
}

fn context(
    prob: &Arc<problem::Problem>,
    linear_presolve: state::LinearPresolve,
) -> Arc<state::LevelContext> {
    let bundle = state::ProblemBundle::unreduced(Arc::clone(prob)).unwrap();
    Arc::new(
        state::LevelContext::new(bundle, 0, None)
            .unwrap()
            .with_linear_presolve(linear_presolve),
    )
}

#[test]
fn an_lp_presolve_is_spent_only_after_a_linear_pass_that_left_few_singletons() {
    for rows in [100_usize, 400, 1_600] {
        // A twentieth of the rows is the bar, and the ends of the path count towards it.
        let bar = rows / 20 - 2;
        for (slacks, left_few) in [(0, true), (bar - 1, true), (bar, false), (rows, false)] {
            let prob = covering_path(rows, slacks);
            for linear in [
                state::LinearPresolve::Partial,
                state::LinearPresolve::Complete,
            ] {
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let spent = lp_presolve::is_spent(&context(&prob, linear), &mut clk);
                assert_eq!(
                    spent,
                    linear == state::LinearPresolve::Complete && left_few,
                    "rows={rows} slacks={slacks} {linear:?}"
                );
                let scanned = match linear {
                    state::LinearPresolve::Partial => 0,
                    state::LinearPresolve::Complete => clock::DetClock::work_units_to_sub_ticks(
                        u64::try_from(rows + 1 + slacks).unwrap(),
                    ),
                };
                assert_eq!(clk.spent_sub_ticks(), scanned);
            }
        }
    }
}

#[test]
fn linear_presolve_is_complete_once_presolve_ends_a_linear_pass() {
    let prob = covering_path(400, 0);
    let run = |presolve_pol: policy::PresolvePolicy, limit: Option<u64>| {
        let mut mip = policy::MipPolicy::default();
        mip.execution.work_limit = limit.map(policy::DetBudget::from_sub_ticks);
        let weights = mip.execution.family_weights();
        let (outcome, _) = restart::execute::run_bounded_presolve(
            &prob,
            presolve_pol,
            space::Acceptance::Every,
            &mip,
            &ablation::AblationOverrides::default(),
            (
                &mut clock::GlobalClock::new(weights),
                &mut clock::DetClock::new(clock::WorkerId::MAIN, weights),
            ),
            None,
        )
        .unwrap();
        outcome
    };
    let on = policy::MipPolicy::default().presolve;
    let mut off = on;
    off.enabled = policy::Switch::Off;

    let whole = run(on, None);
    assert_eq!(
        state::LinearPresolve::of(&whole),
        state::LinearPresolve::Complete
    );
    assert_eq!(
        state::LinearPresolve::of(&run(off, None)),
        state::LinearPresolve::Partial
    );
    // A limit met inside the first clean-up stops short of the other linear reductions.
    let stopped = run(on, Some(1));
    assert!(!matches!(stopped, presolve_record::Outcome::Reduced(_)));
    assert_eq!(
        state::LinearPresolve::of(&stopped),
        state::LinearPresolve::Partial
    );
}

#[test]
fn the_opening_presolves_the_relaxation_only_when_that_is_not_spent() {
    let prob = covering_path(200, 0);
    let open = |linear| {
        let ctx = context(&prob, linear);
        let mip_policy = policy::MipPolicy::default();
        let weights = mip_policy.execution.family_weights();
        let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).unwrap());
        let mut primary_lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);
        let mut delta = metrics::MetricsDelta::new();
        let out = super::super::run_opening_stage(
            &super::super::ParRootRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                execution: &exec::Execution::Inline,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                root_prop: None,
                cancel: None,
            },
            &mut super::super::ParRootTargets {
                primary_lp: &mut primary_lp,
                cut_pool: &mut milp_cuts::pool::CutPool::with_capacity(16),
                fixings: &mut reduced_costs::GlobalFixingTable::new(),
                global_clock: &mut clock::GlobalClock::new(weights),
                det_clock: &mut clock::DetClock::new(clock::WorkerId::MAIN, weights),
                delta: &mut delta,
                heur_scheduler: &mut scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur),
                heur_delta: &mut scheduler::SchedulerDelta::new(),
                observer: &mut search::NullObserver,
            },
        )
        .unwrap();
        let super::super::OpeningStageOutcome::Done(super::super::ParRootOutcome::ContinueToCuts(
            settled,
        )) = out
        else {
            panic!("the opening LP did not settle");
        };
        (
            delta
                .phase_sub_ticks
                .get(metrics::Phase::Presolve.index())
                .copied()
                .unwrap(),
            settled.safe_bound,
        )
    };

    let (presolved, with_bound) = open(state::LinearPresolve::Partial);
    let (skipped, bound) = open(state::LinearPresolve::Complete);
    assert!(presolved > 0);
    assert_eq!(skipped, 0);
    assert!(bound.is_some());
    assert_eq!(bound, with_bound);
}
