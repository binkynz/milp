//! Unit and continuity tests for LP presolve warm-starting and stopped-bound certification.

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{self, builder, column, constraint, objective};
use milp_simplex::{model as simplex_model, presolve as simplex_presolve, solve};

use crate::lp_bridge::{basis, direct, session};
use crate::policy;

#[test]
fn settled_presolve_propagates_a_fault_and_declines_unsettled_outcomes() {
    let mut b = builder::Builder::new();
    let x = b.add_binary().unwrap();
    b.add_linear_domain(
        vec![(x, 1)],
        domain::Range::AtLeast(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    b.add_level(
        objective::Sense::Minimize,
        vec![(x, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = b.build().unwrap();
    let optimal = || {
        let mut lp =
            session::LpSession::from_problem(&prob, policy::LpBridgePolicy::default()).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let request = session::LpRequest::from_policy(&policy::LpBridgePolicy::default());
        assert!(matches!(
            lp.solve(request, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        lp
    };

    // Reading one engine's tableau at another engine's basis position breaks an invariant.
    let (mut one, mut other) = (optimal(), optimal());
    let foreign = other.simplex.tableau().unwrap();
    let (position, _) = foreign.header().into_iter().next().unwrap();
    let mut row: Vec<(simplex_model::row::Id, f64)> = Vec::new();
    let fault = one
        .simplex
        .tableau()
        .unwrap()
        .inverse_row(&position, &mut row)
        .unwrap_err();

    let err = super::presolve::settled_presolve(simplex_presolve::Outcome::Fault(fault));
    assert_eq!(
        err,
        Err(session::SessionError::Direct {
            error: direct::DirectError::Simplex {
                error: solve::Error::Invariant(fault),
            },
        })
    );
    for unsettled in [
        simplex_presolve::Outcome::Infeasible,
        simplex_presolve::Outcome::Cancelled,
    ] {
        assert_eq!(super::presolve::settled_presolve(unsettled), Ok(None));
    }
}

#[test]
fn presolve_warm_start_uncrushes_and_certifies_exact_safe_bound_across_ladder() {
    for blocks in [1_usize, 2, 4] {
        let mut mb = builder::Builder::new();
        let mut obj_terms = Vec::new();
        let mut cross_terms = Vec::new();

        for b_idx in 0..blocks {
            let x = mb
                .add_column(
                    column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                )
                .unwrap();
            let y = mb
                .add_column(
                    column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                )
                .unwrap();
            let p1 = mb
                .add_column(column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap())
                .unwrap();
            let p2 = mb
                .add_column(column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap())
                .unwrap();
            let s_dual = mb
                .add_column(
                    column::Column::bounded(0, 100, column::Integrality::Continuous).unwrap(),
                )
                .unwrap();

            // Singleton row: 2*x <= 12
            mb.add_linear_domain(
                vec![(x, 2)],
                domain::Range::AtMost(12),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            // Parallel pair + dual singleton + core rows.
            mb.add_linear_domain(
                vec![(x, 1), (p1, 1), (p2, 1)],
                domain::Range::AtLeast(5),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .unwrap();
            mb.add_linear_domain(
                vec![(y, 1), (p1, 2), (p2, 2)],
                domain::Range::AtLeast(6),
                constraint::Origin::Model(constraint::Tag::new(2)),
            )
            .unwrap();
            mb.add_linear_domain(
                vec![(s_dual, 1), (y, 1)],
                domain::Range::AtLeast(8),
                constraint::Origin::Model(constraint::Tag::new(3)),
            )
            .unwrap();

            let w = i64::try_from(b_idx + 1).unwrap();
            obj_terms.extend([(x, 3 + w), (y, 5), (p1, 2), (p2, 2), (s_dual, 4)]);
            cross_terms.push((x, 1));
            cross_terms.push((y, 1));
        }
        if blocks > 1 {
            mb.add_linear_domain(
                cross_terms,
                domain::Range::AtLeast(i64::try_from(blocks * 3).unwrap()),
                constraint::Origin::Model(constraint::Tag::new(99)),
            )
            .unwrap();
        }
        mb.add_level(
            objective::Sense::Minimize,
            obj_terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let req = session::LpRequest::from_policy(&lp_pol);

        let mut direct_lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut direct_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let session::LpOutcome::Optimal {
            safe_bound: direct_safe,
            ..
        } = direct_lp.solve(req, None, &mut direct_clk).unwrap()
        else {
            panic!("expected direct Optimal");
        };
        assert!(direct_lp.last_solve_pivots() > 0);

        let mut warm_lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut warm_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let warm_out = warm_lp
            .presolve_warm_start(req, 0, None, &mut warm_clk)
            .unwrap();
        assert!(
            warm_out.applied_warm,
            "expected presolve_warm_start for blocks={blocks}"
        );
        assert!(warm_out.red_pivots > 0 || blocks == 1);

        let session::LpOutcome::Optimal {
            safe_bound: warm_safe,
            ..
        } = warm_lp.solve(req, None, &mut warm_clk).unwrap()
        else {
            panic!("expected warm Optimal");
        };
        assert_eq!(warm_safe.unwrap().value(), direct_safe.unwrap().value());
        assert!(
            warm_lp.last_solve_pivots() <= 2,
            "blocks={blocks} polish pivots = {}",
            warm_lp.last_solve_pivots()
        );

        // Second call after solve must be a no-op (session already ran pivots).
        let second_warm = warm_lp
            .presolve_warm_start(req, 0, None, &mut warm_clk)
            .unwrap();
        assert!(!second_warm.applied_warm);
    }
}

#[test]
fn presolve_warm_start_uncrushes_partial_budget_basis_and_supports_active_obj_slot() {
    for blocks in [6_usize, 10] {
        let mut mb = builder::Builder::new();
        let mut obj0 = Vec::new();
        let mut obj1 = Vec::new();
        let mut coupling = Vec::new();
        let mut xs = Vec::new();
        let mut ys = Vec::new();

        for b_idx in 0..blocks {
            let x = mb
                .add_column(
                    column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                )
                .unwrap();
            let y = mb
                .add_column(
                    column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                )
                .unwrap();
            let p1 = mb
                .add_column(column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap())
                .unwrap();
            let p2 = mb
                .add_column(column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap())
                .unwrap();
            let free_s = mb
                .add_column(
                    column::Column::bounded(-50, 50, column::Integrality::Continuous).unwrap(),
                )
                .unwrap();

            // Singleton + parallel + coupling so presolve shrinks the LP meaningfully while
            // keeping a multi-pivot reduced model.
            mb.add_linear_domain(
                vec![(x, 2)],
                domain::Range::AtMost(14),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            mb.add_linear_domain(
                vec![(free_s, 1), (x, 1)],
                domain::Range::Equal(8),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .unwrap();
            mb.add_linear_domain(
                vec![(x, 1), (p1, 1), (p2, 1)],
                domain::Range::AtLeast(5),
                constraint::Origin::Model(constraint::Tag::new(2)),
            )
            .unwrap();
            mb.add_linear_domain(
                vec![(y, 1), (p1, 2), (p2, 2)],
                domain::Range::AtLeast(7),
                constraint::Origin::Model(constraint::Tag::new(3)),
            )
            .unwrap();
            let w = i64::try_from(b_idx + 1).unwrap();
            obj0.extend([(x, 3 + w), (y, 5), (p1, 2), (p2, 2), (free_s, 1)]);
            obj1.extend([(x, 2), (y, 7 + w), (p1, 4), (p2, 4), (free_s, 1)]);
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
                .unwrap();
            }
        }
        mb.add_linear_domain(
            coupling,
            domain::Range::AtLeast(i64::try_from(blocks * 4).unwrap()),
            constraint::Origin::Model(constraint::Tag::new(5)),
        )
        .unwrap();

        mb.add_level(
            objective::Sense::Minimize,
            obj0,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            obj1,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let full_req = session::LpRequest::from_policy(&lp_pol);

        // (a) Full reduced warm start on `active_obj_slot = 1`.
        let mut direct_s1 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        direct_s1.activate_objective(1).unwrap();
        let mut d_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let session::LpOutcome::Optimal {
            safe_bound: direct_safe_s1,
            ..
        } = direct_s1.solve(full_req, None, &mut d_clk).unwrap()
        else {
            panic!("expected direct slot-1 Optimal");
        };

        let mut full_warm = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        full_warm.activate_objective(1).unwrap();
        let mut fw_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let fw_out = full_warm
            .presolve_warm_start(full_req, 1, None, &mut fw_clk)
            .unwrap();
        assert!(fw_out.applied_warm, "blocks={blocks} slot 1 warm start");
        assert!(
            fw_out.red_pivots >= 2,
            "blocks={blocks} red_pivots={}",
            fw_out.red_pivots
        );
        let session::LpOutcome::Optimal {
            safe_bound: fw_safe,
            ..
        } = full_warm.solve(full_req, None, &mut fw_clk).unwrap()
        else {
            panic!("expected warm slot-1 Optimal");
        };
        assert_eq!(fw_safe.unwrap().value(), direct_safe_s1.unwrap().value());
        assert!(full_warm.last_solve_pivots() <= 2);

        // (b) Budget-stopped partial uncrushing: cap `red_sess` mid-solve (`Cause::Budget`
        // after `>= 1` pivot) and confirm uncrushed partial basis still lets `primary_lp.solve`
        // certify exact slot-1 optimality.
        let total_warm_ticks = fw_clk.spent_sub_ticks();
        let red_ticks = total_warm_ticks.saturating_sub(fw_out.presolve_sub_ticks);
        // Sweep tight caps near `presolve_sub_ticks + red_ticks / 2` to catch mid-solve Budget.
        let mut observed_partial = false;
        for num in [1_u64, 2, 3] {
            let tight_sub = fw_out
                .presolve_sub_ticks
                .saturating_add((red_ticks.saturating_mul(num) / 4).max(1));
            let tight_req = session::LpRequest {
                work: policy::DetBudget::from_sub_ticks(tight_sub),
                ..full_req
            };
            let mut part_lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            part_lp.activate_objective(1).unwrap();
            let mut p_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let part_out = part_lp
                .presolve_warm_start(tight_req, 1, None, &mut p_clk)
                .unwrap();
            if part_out.applied_warm
                && part_out.red_pivots > 0
                && part_out.red_pivots < fw_out.red_pivots
            {
                observed_partial = true;
            }
            let session::LpOutcome::Optimal {
                safe_bound: p_safe, ..
            } = part_lp.solve(full_req, None, &mut p_clk).unwrap()
            else {
                panic!("expected partial warm polish Optimal");
            };
            assert_eq!(p_safe.unwrap().value(), direct_safe_s1.unwrap().value());
        }
        assert!(
            observed_partial,
            "blocks={blocks} never hit Budget mid-red_sess (full red_pivots={})",
            fw_out.red_pivots
        );
    }
}

#[test]
fn presolve_warm_start_skips_negligible_reduction_and_certifies_stopped_bound_ladder() {
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::{clock, domain};

    for k in [20_usize, 40, 80] {
        // Build an LP where only 1 column/row out of `k` reduces (< 5% reduction, 0 activity
        // tightenings) and confirm `presolve_warm_start` skips duplicate `red_sess` solving.
        let mut mb = builder::Builder::new();
        let mut vars = Vec::with_capacity(k + 1);
        for idx in 0..=k {
            let col = if idx == 0 {
                column::Column::bounded(3, 3, column::Integrality::Continuous).unwrap()
            } else {
                column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap()
            };
            vars.push(mb.add_column(col).unwrap());
        }
        for win in vars.get(1..).unwrap_or(&[]).windows(2) {
            if let [a, b] = *win {
                mb.add_linear_domain(
                    vec![(a, 1), (b, 2)],
                    domain::Range::AtLeast(3),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .unwrap();
            }
        }
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(1 + (i % 5)).unwrap_or(1)))
            .collect();
        mb.add_level(
            objective::Sense::Minimize,
            obj,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let req = session::LpRequest::from_policy(&lp_pol);
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        // Cold session with no iterate must return `Ok(None)` without factoring LU.
        assert!(lp.certify_stopped_bound(None, &mut clk).unwrap().is_none());
        assert_eq!(clk.spent_sub_ticks(), 0);

        let out = lp.presolve_warm_start(req, 0, None, &mut clk).unwrap();
        assert!(
            !out.applied_warm,
            "k={k}: <5% reduction must skip duplicate red_sess"
        );
        assert_eq!(out.red_pivots, 0);
        let spent_after_first = clk.spent_sub_ticks();
        let out2 = lp.presolve_warm_start(req, 0, None, &mut clk).unwrap();
        assert!(!out2.applied_warm);
        assert_eq!(out2.presolve_sub_ticks, 0);
        assert_eq!(clk.spent_sub_ticks(), spent_after_first);

        // Also verify `certify_stopped_bound` recovers an exact safe dual bound when `solve`
        // stops short at a tight pivot cap under `Direct` mode, and aborts cleanly on cancel.
        let tight_req = session::LpRequest {
            pivots: policy::PositiveCount::const_new(1),
            bound_mode: policy::BoundEvalMode::Direct,
            ..req
        };
        let lp_out = lp.solve(tight_req, None, &mut clk).unwrap();
        assert!(matches!(lp_out, session::LpOutcome::Unsolved { .. }));

        let cancelled = clock::CancelToken::new();
        cancelled.cancel();
        let before_cancel = clk.spent_sub_ticks();
        assert!(
            lp.certify_stopped_bound(Some(&cancelled), &mut clk)
                .unwrap()
                .is_none()
        );
        assert_eq!(clk.spent_sub_ticks(), before_cancel);

        let certified = lp.certify_stopped_bound(None, &mut clk).unwrap();
        assert!(
            certified.is_some(),
            "k={k}: certify_stopped_bound must yield an exact safe dual bound"
        );
    }

    // Verify `remaining_sub_ticks == Some(0)` prevents auxiliary `root_bound_with_clock`
    // execution past exhausted budget when free-column steering refuses direct correction.
    let mut fb = builder::Builder::new();
    let f0 = fb
        .add_column(
            column::Column::sided(
                column::Side::Free,
                column::Side::Free,
                column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    let f1 = fb
        .add_column(
            column::Column::sided(
                column::Side::Free,
                column::Side::Free,
                column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    let b2 = fb
        .add_column(column::Column::bounded(0, 5, column::Integrality::Continuous).unwrap())
        .unwrap();
    fb.add_linear_domain(
        vec![(f0, 1), (f1, 1), (b2, 1)],
        domain::Range::Equal(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    fb.add_level(
        objective::Sense::Minimize,
        vec![(f0, 1), (f1, 2), (b2, 3)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let fprob = fb.build().unwrap();
    let flp_pol = policy::LpBridgePolicy::default();
    let freq = session::LpRequest {
        pivots: policy::PositiveCount::const_new(1),
        bound_mode: policy::BoundEvalMode::Direct,
        ..session::LpRequest::from_policy(&flp_pol)
    };
    let mut flp = session::LpSession::from_problem(&fprob, flp_pol).unwrap();
    let mut fclk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let fout = flp.solve(freq, None, &mut fclk).unwrap();
    if matches!(fout, session::LpOutcome::Unsolved { bound: None, .. }) {
        let before = fclk.spent_sub_ticks();
        let mut stop_frame = fclk.push_stop_frame_sub_ticks(0);
        assert!(
            flp.certify_stopped_bound(None, stop_frame.clock_mut())
                .unwrap()
                .is_none()
        );
        let _ = stop_frame.finish();
        assert!(fclk.spent_sub_ticks() >= before);
    }
}

#[test]
fn certify_stopped_bound_enforces_aux_cap_and_prefix_invariance_across_ladder() {
    for n in [8_usize, 16, 32] {
        let mut fb = builder::Builder::new();
        let mut free_vars = Vec::with_capacity(n);
        for _ in 0..n {
            free_vars.push(
                fb.add_column(
                    column::Column::sided(
                        column::Side::Free,
                        column::Side::Free,
                        column::Integrality::Continuous,
                    )
                    .unwrap(),
                )
                .unwrap(),
            );
        }
        let b = fb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        for i in 0..n {
            let v0 = *free_vars.get(i).unwrap();
            let v1 = *free_vars.get((i + 1) % n).unwrap();
            fb.add_linear_domain(
                vec![(v0, 3), (v1, 2), (b, 1)],
                domain::Range::Equal(i64::try_from(i + 2).unwrap()),
                constraint::Origin::Model(constraint::Tag::new(u32::try_from(i).unwrap())),
            )
            .unwrap();
        }
        let mut obj: Vec<_> = free_vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from((i % 5) + 1).unwrap()))
            .collect();
        obj.push((b, 2));
        fb.add_level(
            objective::Sense::Minimize,
            obj,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = fb.build().unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let req = session::LpRequest {
            pivots: policy::PositiveCount::const_new(1),
            bound_mode: policy::BoundEvalMode::Direct,
            ..session::LpRequest::from_policy(&lp_pol)
        };

        let run_once = |rem: Option<u64>| {
            let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let out = lp.solve(req, None, &mut clk).unwrap();
            assert!(matches!(
                out,
                session::LpOutcome::Unsolved { bound: None, .. }
            ));
            let before = clk.spent_sub_ticks();
            let certified = match rem {
                Some(limit) => {
                    let mut stop = clk.push_stop_frame_sub_ticks(limit);
                    let res = lp.certify_stopped_bound(None, stop.clock_mut()).unwrap();
                    let _ = stop.finish();
                    res
                }
                None => lp.certify_stopped_bound(None, &mut clk).unwrap(),
            };
            let spent = clk.spent_sub_ticks().saturating_sub(before);
            (certified.map(|s| s.value()), spent)
        };

        let large_1 = Some(policy::DetBudget::from_ticks(1_024).sub_ticks());
        let large_2 = Some(policy::DetBudget::from_ticks(4_096).sub_ticks());
        let (val_1, spent_1) = run_once(large_1);
        let (val_2, spent_2) = run_once(large_2);
        let (val_unlim, spent_unlim) = run_once(None);

        assert_eq!(val_1, val_2, "n={n}: L vs 4L bound mismatch");
        assert_eq!(val_1, val_unlim, "n={n}: L vs Unlimited bound mismatch");
        assert_eq!(spent_1, spent_2, "n={n}: L vs 4L work mismatch");
        assert_eq!(spent_1, spent_unlim, "n={n}: L vs Unlimited work mismatch");

        let aux_cap = policy::DetBudget::from_ticks(256).sub_ticks();
        let slack = policy::DetBudget::from_ticks(32).sub_ticks();
        assert!(
            spent_1 <= aux_cap.saturating_add(slack),
            "n={n}: certify_stopped_bound spent {spent_1} above 256-tick cap {aux_cap} + slack {slack}"
        );

        // An outer stop frame smaller than `aux_cap` must terminate the auxiliary shift early.
        let tight_stop = policy::DetBudget::from_ticks(16).sub_ticks();
        let (_val_tight, spent_tight) = run_once(Some(tight_stop));
        assert!(
            spent_tight <= tight_stop.saturating_add(slack),
            "n={n}: outer stop frame 16 ticks was ignored (spent {spent_tight})"
        );
    }
}

#[test]
fn presolve_warm_start_persists_pending_resumes_uncrushes_primals_and_invalidates_ladder() {
    for blocks in [6_usize, 10, 14] {
        let mut mb = builder::Builder::new();
        let mut obj0 = Vec::new();
        let mut obj1 = Vec::new();
        let mut coupling = Vec::new();
        let mut xs = Vec::new();
        let mut ys = Vec::new();

        for b_idx in 0..blocks {
            let x = mb
                .add_column(
                    column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                )
                .unwrap();
            let y = mb
                .add_column(
                    column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                )
                .unwrap();
            let p1 = mb
                .add_column(column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap())
                .unwrap();
            let p2 = mb
                .add_column(column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap())
                .unwrap();
            let free_s = mb
                .add_column(
                    column::Column::bounded(-50, 50, column::Integrality::Continuous).unwrap(),
                )
                .unwrap();

            mb.add_linear_domain(
                vec![(x, 2)],
                domain::Range::AtMost(14),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            mb.add_linear_domain(
                vec![(free_s, 1), (x, 1)],
                domain::Range::Equal(8),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .unwrap();
            mb.add_linear_domain(
                vec![(x, 1), (p1, 1), (p2, 1)],
                domain::Range::AtLeast(5),
                constraint::Origin::Model(constraint::Tag::new(2)),
            )
            .unwrap();
            mb.add_linear_domain(
                vec![(y, 1), (p1, 2), (p2, 2)],
                domain::Range::AtLeast(7),
                constraint::Origin::Model(constraint::Tag::new(3)),
            )
            .unwrap();
            let w = i64::try_from(b_idx + 1).unwrap();
            obj0.extend([(x, 3 + w), (y, 5), (p1, 2), (p2, 2), (free_s, 1)]);
            obj1.extend([(x, 2), (y, 7 + w), (p1, 4), (p2, 4), (free_s, 1)]);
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
                .unwrap();
            }
        }
        mb.add_linear_domain(
            coupling,
            domain::Range::AtLeast(i64::try_from(blocks * 4).unwrap()),
            constraint::Origin::Model(constraint::Tag::new(5)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            obj0,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            obj1,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let full_req = session::LpRequest::from_policy(&lp_pol);
        let mut ref_lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        ref_lp.activate_objective(1).unwrap();
        let mut ref_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let session::LpOutcome::Optimal {
            safe_bound: Some(ref_sb),
            ..
        } = ref_lp.solve(full_req, None, &mut ref_clk).unwrap()
        else {
            panic!("expected optimal reference LP for blocks={blocks}");
        };

        let mut fw_lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        fw_lp.activate_objective(1).unwrap();
        let mut fw_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let fw_out = fw_lp
            .presolve_warm_start(full_req, 1, None, &mut fw_clk)
            .unwrap();
        assert!(fw_out.applied_warm && fw_out.red_pivots >= 2);
        assert!(!fw_lp.has_pending_presolve_warm());
        let red_ticks = fw_clk
            .spent_sub_ticks()
            .saturating_sub(fw_out.presolve_sub_ticks);

        let mut observed_pending_resume = false;
        let mut pending_req = None;
        for num in [1_u64, 2, 3] {
            let tight_sub = fw_out
                .presolve_sub_ticks
                .saturating_add((red_ticks.saturating_mul(num) / 4).max(1));
            let tight_req = session::LpRequest {
                work: policy::DetBudget::from_sub_ticks(tight_sub),
                ..full_req
            };
            let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            lp.activate_objective(1).unwrap();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let warm_out = lp
                .presolve_warm_start(tight_req, 1, None, &mut clk)
                .unwrap();
            if lp.has_pending_presolve_warm() {
                observed_pending_resume = true;
                pending_req = Some(tight_req);
                assert!(warm_out.red_pivots < fw_out.red_pivots);

                // Uncrushed primals and emergency bound are available before full-model solve.
                let primals = lp.primal_iterate().expect("uncrushed steering primals");
                assert_eq!(primals.len(), prob.columns().len());
                if let Some(em_sb) = lp.certify_pending_presolve_bound(None, &mut clk).unwrap() {
                    assert!(matches!(
                        em_sb.compare(&ref_sb.value()),
                        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                    ));
                }

                let resume_out = lp
                    .resume_presolve_warm(full_req.pivots, full_req.work, None, &mut clk)
                    .unwrap();
                assert!(resume_out.applied_warm, "blocks={blocks}");
                assert_eq!(
                    resume_out.status,
                    session::PresolveWarmStatus::Settled,
                    "blocks={blocks}"
                );
                assert!(!lp.has_pending_presolve_warm(), "blocks={blocks}");

                let session::LpOutcome::Optimal {
                    safe_bound: Some(resumed_sb),
                    ..
                } = lp.solve(full_req, None, &mut clk).unwrap()
                else {
                    panic!("expected optimal resumed LP for blocks={blocks}");
                };
                assert_eq!(resumed_sb.value(), ref_sb.value(), "blocks={blocks}");
                assert!(lp.last_solve_pivots() <= 2);
                break;
            }
        }
        assert!(
            observed_pending_resume,
            "blocks={blocks}: expected partial warm solve to retain PendingPresolveWarm"
        );
        let tight_req = pending_req.expect("pending tight_req");

        let make_pending = || {
            let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            lp.activate_objective(1).unwrap();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let _ = lp
                .presolve_warm_start(tight_req, 1, None, &mut clk)
                .unwrap();
            assert!(lp.has_pending_presolve_warm());
            (lp, clk)
        };

        // Budget-paused resume uncrushes basis while retaining `Pending` for bound certification.
        let (mut lp_budget, mut clk_budget) = make_pending();
        let budget_out = lp_budget
            .resume_presolve_warm(
                policy::PositiveCount::const_new(1),
                full_req.work,
                None,
                &mut clk_budget,
            )
            .unwrap();
        assert!(budget_out.applied_warm, "blocks={blocks}");
        assert_eq!(budget_out.red_pivots, 1, "blocks={blocks}");
        assert_eq!(
            budget_out.status,
            session::PresolveWarmStatus::BudgetPaused,
            "blocks={blocks}"
        );
        assert!(lp_budget.has_pending_presolve_warm(), "blocks={blocks}");
        let budget_sb = lp_budget
            .certify_pending_presolve_bound(None, &mut clk_budget)
            .unwrap()
            .expect("lifted bound after budget-paused resume");
        assert!(matches!(
            budget_sb.compare(&ref_sb.value()),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        ));
        lp_budget.discard_pending_presolve_warm();
        assert!(!lp_budget.has_pending_presolve_warm());

        // Invalidation via solve (without resuming), activate_objective, tighten, restrict, undo,
        // resume, load_basis, load_basis_or_adapt, reseat, and cut append/deactivate.
        let (mut lp_solve, mut clk_solve) = make_pending();
        let session::LpOutcome::Optimal {
            safe_bound: Some(direct_sb),
            ..
        } = lp_solve.solve(full_req, None, &mut clk_solve).unwrap()
        else {
            panic!("expected solve after pending warm");
        };
        assert_eq!(direct_sb.value(), ref_sb.value());
        assert!(!lp_solve.has_pending_presolve_warm());

        let (mut lp_obj, _) = make_pending();
        lp_obj.activate_objective(0).unwrap();
        assert!(!lp_obj.has_pending_presolve_warm());

        let (mut lp_tight, _) = make_pending();
        let _ = lp_tight
            .tighten_column(*xs.first().unwrap(), domain::Side::Upper, 9)
            .unwrap();
        assert!(!lp_tight.has_pending_presolve_warm());

        let (mut lp_rest, _) = make_pending();
        let _ = lp_rest
            .restrict_linear_row(0, domain::Side::Upper, 12)
            .unwrap();
        assert!(!lp_rest.has_pending_presolve_warm());

        let (mut lp_undo, _) = make_pending();
        let mk = lp_undo.mark();
        lp_undo.undo(mk).unwrap();
        assert!(!lp_undo.has_pending_presolve_warm());

        let (mut lp_hold, _) = make_pending();
        let h = lp_hold.hold();
        lp_hold.resume(&h).unwrap();
        assert!(!lp_hold.has_pending_presolve_warm());

        let (mut lp_load, _) = make_pending();
        let mut peer =
            session::LpSession::from_lowered(std::sync::Arc::clone(lp_load.lowered()), lp_pol);
        let bas = peer.capture_basis(basis::CaptureWeights::Include);
        lp_load.load_basis(&bas).unwrap();
        assert!(!lp_load.has_pending_presolve_warm());

        let (mut lp_adapt, _) = make_pending();
        lp_adapt.load_basis_or_adapt(&bas).unwrap();
        assert!(!lp_adapt.has_pending_presolve_warm());

        let (mut lp_reseat, _) = make_pending();
        assert!(
            lp_reseat
                .reseat(milp_simplex::policy::Polish::LADDER[0], None)
                .unwrap()
        );
        assert!(!lp_reseat.has_pending_presolve_warm());

        let (mut lp_cut, _) = make_pending();
        let col_x = *xs.first().unwrap();
        let cut_id = lp_cut
            .append_integer_row(&[(col_x, 1)], domain::Range::AtLeast(1))
            .unwrap();
        assert!(!lp_cut.has_pending_presolve_warm());
        let _ = lp_cut.deactivate_dynamic_cuts(&[cut_id]).unwrap();
        assert!(!lp_cut.has_pending_presolve_warm());
    }
}

/// Blocks of two coupled columns with reducible side columns, large enough to pause mid-solve.
fn coupled_blocks_problem(blocks: usize) -> problem::Problem {
    let mut mb = builder::Builder::new();
    let mut obj = Vec::new();
    let mut coupling = Vec::new();
    let mut xs = Vec::new();
    let mut ys = Vec::new();

    for b_idx in 0..blocks {
        let x = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let y = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let p1 = mb
            .add_column(column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap())
            .unwrap();
        let p2 = mb
            .add_column(column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap())
            .unwrap();
        let free_s = mb
            .add_column(column::Column::bounded(-50, 50, column::Integrality::Continuous).unwrap())
            .unwrap();

        mb.add_linear_domain(
            vec![(x, 2)],
            domain::Range::AtMost(14),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(free_s, 1), (x, 1)],
            domain::Range::Equal(8),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x, 1), (p1, 1), (p2, 1)],
            domain::Range::AtLeast(5),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(y, 1), (p1, 2), (p2, 2)],
            domain::Range::AtLeast(7),
            constraint::Origin::Model(constraint::Tag::new(3)),
        )
        .unwrap();
        let w = i64::try_from(b_idx + 1).unwrap();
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
            .unwrap();
        }
    }
    mb.add_linear_domain(
        coupling,
        domain::Range::AtLeast(i64::try_from(blocks * 4).unwrap()),
        constraint::Origin::Model(constraint::Tag::new(5)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        obj,
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    mb.build().unwrap()
}

#[test]
fn presolve_warm_start_carries_adapted_dse_weights_across_settled_resume_and_partial_apply() {
    for blocks in [6_usize, 10, 14] {
        let prob = coupled_blocks_problem(blocks);

        let lp_pol = policy::LpBridgePolicy::default();
        let full_req = session::LpRequest::from_policy(&lp_pol);
        let mut fw_lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut fw_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let fw_out = fw_lp
            .presolve_warm_start(full_req, 0, None, &mut fw_clk)
            .unwrap();
        assert_eq!(fw_out.status, session::PresolveWarmStatus::Settled);
        assert!(fw_out.applied_warm);
        assert!(
            fw_lp.snapshot().carried_weights().is_some(),
            "blocks={blocks}: settled presolve warm should carry DSE weights"
        );
        let red_ticks = fw_clk
            .spent_sub_ticks()
            .saturating_sub(fw_out.presolve_sub_ticks);

        let mut verified_partial = false;
        for num in [1_u64, 2, 3] {
            let tight_sub = fw_out
                .presolve_sub_ticks
                .saturating_add((red_ticks.saturating_mul(num) / 4).max(1));
            let tight_req = session::LpRequest {
                work: policy::DetBudget::from_sub_ticks(tight_sub),
                ..full_req
            };
            let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let warm_out = lp
                .presolve_warm_start(tight_req, 0, None, &mut clk)
                .unwrap();
            if warm_out.status == session::PresolveWarmStatus::BudgetPaused
                && warm_out.red_pivots > 0
            {
                verified_partial = true;
                assert!(
                    lp.settle_pending_presolve_warm().unwrap(),
                    "blocks={blocks}"
                );
                assert!(!lp.has_pending_presolve_warm(), "blocks={blocks}");
                assert!(
                    lp.snapshot().carried_weights().is_some(),
                    "blocks={blocks}: partial pending warm should carry DSE weights"
                );
                let session::LpOutcome::Optimal {
                    safe_bound: Some(part_sb),
                    ..
                } = lp.solve(full_req, None, &mut clk).unwrap()
                else {
                    panic!("expected optimal after partial warm apply");
                };

                let mut lp_res = session::LpSession::from_problem(&prob, lp_pol).unwrap();
                let mut clk_res =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let _ = lp_res
                    .presolve_warm_start(tight_req, 0, None, &mut clk_res)
                    .unwrap();
                let res_out = lp_res
                    .resume_presolve_warm(full_req.pivots, full_req.work, None, &mut clk_res)
                    .unwrap();
                assert_eq!(res_out.status, session::PresolveWarmStatus::Settled);
                assert!(
                    lp_res.snapshot().carried_weights().is_some(),
                    "blocks={blocks}: resumed presolve warm should carry DSE weights"
                );
                let session::LpOutcome::Optimal {
                    safe_bound: Some(res_sb),
                    ..
                } = lp_res.solve(full_req, None, &mut clk_res).unwrap()
                else {
                    panic!("expected optimal after resumed warm");
                };
                assert_eq!(part_sb.value(), res_sb.value(), "blocks={blocks}");
                break;
            }
        }
        assert!(
            verified_partial,
            "blocks={blocks}: expected BudgetPaused with red_pivots > 0"
        );
    }
}

/// A session whose presolve warm start paused on its budget after at least one pivot.
fn paused_warm_session(prob: &problem::Problem) -> (session::LpSession, clock::DetClock) {
    let lp_pol = policy::LpBridgePolicy::default();
    let full_req = session::LpRequest::from_policy(&lp_pol);
    let start = |work: policy::DetBudget| {
        let mut lp = session::LpSession::from_problem(prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let request = session::LpRequest { work, ..full_req };
        let out = lp.presolve_warm_start(request, 0, None, &mut clk).unwrap();
        (lp, clk, out)
    };
    let (_, whole_clk, whole) = start(full_req.work);
    let reduced = whole_clk
        .spent_sub_ticks()
        .saturating_sub(whole.presolve_sub_ticks);
    for quarter in 1..4_u64 {
        let work = whole
            .presolve_sub_ticks
            .saturating_add((reduced.saturating_mul(quarter) / 4).max(1));
        let (lp, clk, out) = start(policy::DetBudget::from_sub_ticks(work));
        if out.status == session::PresolveWarmStatus::BudgetPaused && out.red_pivots > 0 {
            return (lp, clk);
        }
    }
    panic!("expected a warm start paused with pivots");
}

#[test]
fn an_interrupted_resume_keeps_the_paused_basis_for_the_retry() {
    let prob = coupled_blocks_problem(10);
    let full_req = session::LpRequest::from_policy(&policy::LpBridgePolicy::default());
    let finish = |mut lp: session::LpSession, mut clk: clock::DetClock| {
        let resumed = lp
            .resume_presolve_warm(full_req.pivots, full_req.work, None, &mut clk)
            .unwrap();
        let session::LpOutcome::Optimal { safe_bound, .. } =
            lp.solve(full_req, None, &mut clk).unwrap()
        else {
            panic!("expected an optimum after the resume");
        };
        (resumed, safe_bound.unwrap().value(), clk.spent_sub_ticks())
    };

    let (lp, clk) = paused_warm_session(&prob);
    let untouched = finish(lp, clk);
    assert_eq!(untouched.0.status, session::PresolveWarmStatus::Settled);
    assert!(untouched.0.applied_warm && untouched.0.red_pivots > 0);

    let cancelled = clock::CancelToken::new();
    cancelled.cancel();
    for (cancel, stop_sub) in [(Some(&cancelled), None), (None, Some(0))] {
        let (mut lp, mut clk) = paused_warm_session(&prob);
        let spent = clk.spent_sub_ticks();
        let held = lp.held_pending_presolve_bound();
        {
            let mut frame = clk.push_stop_frame_sub_ticks(stop_sub.unwrap_or(u64::MAX));
            let out = lp
                .resume_presolve_warm(full_req.pivots, full_req.work, cancel, frame.clock_mut())
                .unwrap();
            assert_eq!(out, session::PresolveWarmOutcome::default());
        }
        assert!(lp.has_pending_presolve_warm());
        assert_eq!(lp.held_pending_presolve_bound(), held);
        assert_eq!(clk.spent_sub_ticks(), spent);
        assert_eq!(finish(lp, clk), untouched);
    }
}

#[test]
fn certify_pending_presolve_bound_certifies_directly_when_frame_expired() {
    let prob = coupled_blocks_problem(10);
    let full_req = session::LpRequest::from_policy(&policy::LpBridgePolicy::default());
    let paused_after_pivot = || {
        let (mut lp, mut clk) = paused_warm_session(&prob);
        let out = lp
            .resume_presolve_warm(
                policy::PositiveCount::const_new(1),
                full_req.work,
                None,
                &mut clk,
            )
            .unwrap();
        assert_eq!(out.status, session::PresolveWarmStatus::BudgetPaused);
        assert!(lp.has_pending_presolve_warm());
        (lp, clk)
    };

    let (mut lp_open, mut clk_open) = paused_after_pivot();
    let before_open = clk_open.spent_sub_ticks();
    let open_bound = lp_open
        .certify_pending_presolve_bound(None, &mut clk_open)
        .unwrap();
    let spent_open = clk_open.spent_sub_ticks().saturating_sub(before_open);
    assert!(open_bound.is_some());

    let (mut lp_expired, mut clk_expired) = paused_after_pivot();
    let before_expired = clk_expired.spent_sub_ticks();
    let mut stop = clk_expired.push_stop_frame_sub_ticks(0);
    assert!(stop.clock_mut().is_frame_expired());
    let expired_bound = lp_expired
        .certify_pending_presolve_bound(None, stop.clock_mut())
        .unwrap();
    let _ = stop.finish();
    let spent_expired = clk_expired.spent_sub_ticks().saturating_sub(before_expired);

    assert_eq!(expired_bound, open_bound);
    assert_eq!(spent_expired, spent_open);

    // Cancellation still returns only the held bound without running a new evaluation pass.
    let cancelled = clock::CancelToken::new();
    cancelled.cancel();
    let (mut lp_cancel, mut clk_cancel) = paused_after_pivot();
    let held = lp_cancel.held_pending_presolve_bound();
    let before_cancel = clk_cancel.spent_sub_ticks();
    let mut stop = clk_cancel.push_stop_frame_sub_ticks(0);
    let cancel_bound = lp_cancel
        .certify_pending_presolve_bound(Some(&cancelled), stop.clock_mut())
        .unwrap();
    let _ = stop.finish();
    assert_eq!(cancel_bound, held);
    assert_eq!(clk_cancel.spent_sub_ticks(), before_cancel);
}

#[test]
fn a_reduced_solve_tells_cancellation_from_numerical_trouble() {
    let prob = coupled_blocks_problem(6);
    let mut lp =
        session::LpSession::from_problem(&prob, policy::LpBridgePolicy::default()).unwrap();
    let request = session::LpRequest::from_policy(&policy::LpBridgePolicy::default());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let cancelled = clock::CancelToken::new();
    cancelled.cancel();
    let mut stop = |cancel| {
        session::warm::presolve::solve_steering(
            &mut lp.simplex,
            request.pivots,
            request.work.as_cap(),
            cancel,
            &mut clk,
        )
        .unwrap()
    };
    assert_eq!(
        stop(Some(&cancelled)),
        session::warm::presolve::Stop::Cancelled
    );
    assert_eq!(stop(None), session::warm::presolve::Stop::Optimal);
}
