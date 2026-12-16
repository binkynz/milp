//! Unit and continuity tests for LP presolve warm-starting and stopped-bound certification.

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{builder, column, constraint, objective};

use crate::lp_bridge::session;
use crate::policy;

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
        assert!(
            lp.certify_stopped_bound(None, None, &mut clk)
                .unwrap()
                .is_none()
        );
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

        let cancelled = std::sync::atomic::AtomicBool::new(true);
        let before_cancel = clk.spent_sub_ticks();
        assert!(
            lp.certify_stopped_bound(None, Some(&cancelled), &mut clk)
                .unwrap()
                .is_none()
        );
        assert_eq!(clk.spent_sub_ticks(), before_cancel);

        let certified = lp.certify_stopped_bound(None, None, &mut clk).unwrap();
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
        assert!(
            flp.certify_stopped_bound(Some(0), None, &mut fclk)
                .unwrap()
                .is_none()
        );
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
            let certified = lp.certify_stopped_bound(rem, None, &mut clk).unwrap();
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
    }
}
