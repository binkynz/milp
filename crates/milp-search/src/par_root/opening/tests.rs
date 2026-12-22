//! Unit tests for sequential opening root LP pass-2 resume and stopped-bound certification.

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{builder, column, constraint, objective};
use milp_model::kernel::metrics;
use milp_model::lp_bridge::session;
use milp_model::policy;

use super::super::steering;
use crate::root_cuts;

#[test]
fn opening_pass2_request_with_none_rem_is_prefix_deterministic_across_stop_limits() {
    let mut mb = builder::Builder::new();
    let mut obj = Vec::new();
    let mut coupling = Vec::new();
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let blocks = 8_usize;
    for b_idx in 0..blocks {
        let x = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).expect("x"))
            .expect("x");
        let y = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).expect("y"))
            .expect("y");
        let p1 = mb
            .add_column(column::Column::bounded(0, 4, column::Integrality::Continuous).expect("p1"))
            .expect("p1");
        let p2 = mb
            .add_column(column::Column::bounded(0, 4, column::Integrality::Continuous).expect("p2"))
            .expect("p2");
        let free_s = mb
            .add_column(
                column::Column::bounded(-50, 50, column::Integrality::Continuous).expect("free"),
            )
            .expect("free");
        mb.add_linear_domain(
            vec![(x, 2)],
            domain::Range::AtMost(14),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r0");
        mb.add_linear_domain(
            vec![(free_s, 1), (x, 1)],
            domain::Range::Equal(8),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("r1");
        mb.add_linear_domain(
            vec![(x, 1), (p1, 1), (p2, 1)],
            domain::Range::AtLeast(5),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .expect("r2");
        mb.add_linear_domain(
            vec![(y, 1), (p1, 2), (p2, 2)],
            domain::Range::AtLeast(7),
            constraint::Origin::Model(constraint::Tag::new(3)),
        )
        .expect("r3");
        let w = i64::try_from(b_idx + 1).unwrap_or(1);
        obj.extend([(x, 3 + w), (y, 5), (p1, 2), (p2, 2), (free_s, 1)]);
        coupling.push((x, 1));
        coupling.push((y, 1));
        xs.push(x);
        ys.push(y);
    }
    for win in xs.windows(2).chain(ys.windows(2)) {
        if let [a, b] = *win {
            mb.add_linear_domain(
                vec![(a, 1), (b, 1)],
                domain::Range::AtLeast(5),
                constraint::Origin::Model(constraint::Tag::new(4)),
            )
            .expect("w");
        }
    }
    mb.add_linear_domain(
        coupling,
        domain::Range::AtLeast(i64::try_from(blocks * 4).unwrap_or(1)),
        constraint::Origin::Model(constraint::Tag::new(5)),
    )
    .expect("c");
    mb.add_level(
        objective::Sense::Minimize,
        obj,
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = mb.build().expect("prob");
    let mip_pol = policy::MipPolicy::default();
    assert!(mip_pol.search.budgets.root_stage_cap.is_none());
    let req2 = root_cuts::purge::root_lp_request(&mip_pol, prob.constraints().len(), None);
    assert!(req2.work.sub_ticks() >= u64::MAX / 4);

    let mut fw_lp = session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
    let mut fw_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
    let fw_out = fw_lp
        .presolve_warm_start(req2, 0, None, &mut fw_clk)
        .expect("warm");
    let red_ticks = fw_clk
        .spent_sub_ticks()
        .saturating_sub(fw_out.presolve_sub_ticks);
    let tight_sub = fw_out
        .presolve_sub_ticks
        .saturating_add((red_ticks / 2).max(1));
    let tight_req = session::LpRequest {
        work: policy::DetBudget::from_sub_ticks(tight_sub),
        ..req2
    };

    let run_pass2 = |rem_after: Option<u64>| {
        let mut lp = session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
        let _ = lp
            .presolve_warm_start(tight_req, 0, None, &mut clk)
            .expect("warm");
        let t0 = clk.spent_sub_ticks();
        let mut delta = metrics::MetricsDelta::new();
        let pass2 = steering::solve_pass2_with_optional_presolve_resume(
            &mut lp, req2, rem_after, None, &mut clk, &mut delta,
        )
        .expect("pass2");
        let spent = clk.spent_sub_ticks().saturating_sub(t0);
        (pass2, delta, spent, lp.has_pending_presolve_warm())
    };

    let (p_unlim, d_unlim, s_unlim, pend_unlim) = run_pass2(None);
    assert!(!pend_unlim);
    let l2 = s_unlim.saturating_mul(2).max(1);
    let (p_l2, d_l2, s_l2, pend_l2) = run_pass2(Some(l2));
    assert!(!pend_l2);
    assert_eq!(p_l2.mode, p_unlim.mode);
    assert_eq!(p_l2.outcome, p_unlim.outcome);
    assert_eq!(d_l2.lp_solves, d_unlim.lp_solves);
    assert_eq!(d_l2.simplex_pivots, d_unlim.simplex_pivots);
    assert_eq!(s_l2, s_unlim);

    let (p_l1, d_l1, _s_l1, pend_l1) = run_pass2(Some(1));
    assert!(!pend_l1);
    assert!(matches!(
        p_l1.outcome,
        session::LpOutcome::Unsolved {
            cause: milp_simplex::solve::Cause::Budget,
            bound: None,
        }
    ));
    assert_eq!(d_l1.lp_solves, 0);
}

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
