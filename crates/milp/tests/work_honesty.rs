#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Work accounting honesty tests verifying `1 WorkUnit == 1,024 sub-ticks`, `DummyClockGuard`
//! zero-leak isolation, consistent MILP/LP work scaling, and honest `Budget::Work` bounding.

use milp::{check, lp, model, options};
use milp_core::clock;

mod support;

#[test]
fn work_unit_constant_matches_1024_sub_ticks_and_dummy_clock_guard_never_leaks() {
    assert_eq!(clock::DetClock::WORK_UNIT_SHIFT, 10);
    assert_eq!(clock::DetClock::SUB_TICKS_PER_WORK_UNIT, 1_024);
    assert_eq!(clock::DetClock::SUB_TICKS_PER_TICK, 1_048_576);
    assert_eq!(clock::DetClock::work_units_to_sub_ticks(1), 1_024);
    assert_eq!(clock::DetClock::work_units_to_sub_ticks(7), 7 * 1_024);
    assert_eq!(clock::DetClock::sub_ticks_to_work_units(1_024), 1);
    assert_eq!(clock::DetClock::sub_ticks_to_work_units(1_023), 0);

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    clk.charge_sub_ticks(3 * 1_024);
    assert_eq!(clk.spent_sub_ticks(), 3_072);
    let base_delta = clk.take_delta();
    assert_eq!(base_delta.sub_ticks(), 3_072);
    assert_eq!(
        clock::DetClock::sub_ticks_to_work_units(base_delta.sub_ticks()),
        3
    );

    // Enter outer and nested inner DummyClockGuard probes: ZERO leakage to active clock!
    {
        let mut outer = clk.enter_dummy();
        assert!(outer.clock_mut().is_dummy());
        outer.clock_mut().charge_sub_ticks(50_000);
        assert_eq!(outer.elapsed_sub_ticks(), 50_000);
        // Taking delta while dummy is active must return zero delta
        assert_eq!(outer.clock_mut().take_delta().sub_ticks(), 0);

        {
            let mut inner = outer.enter_dummy();
            assert_eq!(inner.clock_mut().dummy_depth(), 2);
            inner.clock_mut().record(clock::CounterFamily::Engine, 500);
            let inner_spent = inner.finish();
            assert!(inner_spent > 0);
        }

        // Dropping `outer` via RAII without calling `.finish()` must also restore cleanly!
        outer.clock_mut().tick(4, 12);
    }

    assert!(!clk.is_dummy());
    assert_eq!(clk.dummy_depth(), 0);
    assert_eq!(
        clk.spent_sub_ticks(),
        3_072,
        "DummyClockGuard leaked sub-ticks onto main DetClock lane!"
    );
    assert!(clk.dummy_sub_ticks_total() >= 50_000);
    assert_eq!(clk.take_delta().sub_ticks(), 0);
}

#[test]
fn milp_and_lp_share_consistent_work_unit_scale() {
    // 1. MILP 0-1 knapsack work scale
    let mut m = model::Model::new();
    let xs: Vec<_> = (0..12).map(|_| m.bin_var().unwrap()).collect();
    let weights: Vec<_> = (0..12).map(|i| i64::from(7 + ((i * 5) % 11))).collect();
    let profits: Vec<_> = (0..12).map(|i| i64::from(10 + ((i * 7) % 13))).collect();
    let w_expr: model::LinearExpr = xs.iter().copied().zip(weights).collect();
    let p_expr: model::LinearExpr = xs.iter().copied().zip(profits).collect();
    m.constrain(w_expr.le(41)).unwrap();
    m.maximize(p_expr).unwrap();

    let built = m.build().unwrap();
    let tiny_out = built
        .solve(&options::Options::new().with_budget(options::Budget::Work(milp::work_units!(1))))
        .unwrap();
    assert!(
        tiny_out.stats().work_units <= 50_000,
        "1 WorkUnit budget should stay bounded in WorkUnits, got {}",
        tiny_out.stats().work_units
    );

    let full_out = built
        .solve(
            &options::Options::new().with_budget(options::Budget::Work(milp::work_units!(500_000))),
        )
        .unwrap();
    assert!(full_out.is_optimal());
    assert!(
        full_out.stats().work_units < 500_000,
        "small knapsack should solve well under 500k WorkUnits, got {}",
        full_out.stats().work_units
    );
    check::check_outcome(&built, &full_out).unwrap();

    // 2. Incremental LP solver shares the exact same WorkUnits cadence and honors Budget
    let mut lm = lp::LpModel::new();
    let lv: Vec<lp::Var> = (0..12).map(|_| lm.real_var(0.0..=1.0).unwrap()).collect();
    for r in 0..8 {
        let mut row = lp::LpExpr::zero();
        for (i, &v) in lv.iter().enumerate() {
            row = row + i64::try_from(1 + ((r * 3 + i) % 9)).unwrap() * v;
        }
        lm.constrain(row.le(20)).unwrap();
    }
    let mut obj = lp::LpExpr::zero();
    for (i, &v) in lv.iter().enumerate() {
        obj = obj + i64::try_from(4 + (i % 7)).unwrap() * v;
    }
    lm.maximize(obj).unwrap();

    let mut s_full = lm.build().unwrap();
    let full_lp = s_full.solve().unwrap();
    assert_eq!(full_lp.status(), lp::Status::Optimal);
    assert!(full_lp.work_units() < 500_000);
    assert_eq!(full_lp.work_units(), s_full.work_units());

    // Build identical LP capped at 1 work unit and verify honest stopping / bounded work
    let mut lm_cap = lp::LpModel::new();
    let lvc: Vec<lp::Var> = (0..12)
        .map(|_| lm_cap.real_var(0.0..=1.0).unwrap())
        .collect();
    for r in 0..8 {
        let mut row = lp::LpExpr::zero();
        for (i, &v) in lvc.iter().enumerate() {
            row = row + i64::try_from(1 + ((r * 3 + i) % 9)).unwrap() * v;
        }
        lm_cap.constrain(row.le(20)).unwrap();
    }
    let mut objc = lp::LpExpr::zero();
    for (i, &v) in lvc.iter().enumerate() {
        objc = objc + i64::try_from(4 + (i % 7)).unwrap() * v;
    }
    lm_cap.maximize(objc).unwrap();

    let mut s_cap = lm_cap.build().unwrap();
    let cap_lp = s_cap
        .solve_with(&lp::LpOptions::new().with_work_limit(milp::work_units!(1)))
        .unwrap();
    assert!(matches!(
        cap_lp.status(),
        lp::Status::Optimal | lp::Status::Unsolved
    ));
    assert!(cap_lp.work_units() <= 50_000);
}

#[test]
fn work_budget_monotonicity_and_zero_leak_on_verification_helpers() {
    let mut m = model::Model::new();
    let xs: Vec<_> = (0..18).map(|_| m.bin_var().unwrap()).collect();
    let w_expr: model::LinearExpr = xs
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(11 + ((i * 3) % 13)).unwrap()))
        .collect();
    let p_expr: model::LinearExpr = xs
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(17 + ((i * 5) % 11)).unwrap()))
        .collect();
    m.constrain(w_expr.le(89)).unwrap();
    m.maximize(p_expr).unwrap();
    let built = m.build().unwrap();

    let mut prev_wu = 0_u64;
    for cap in [50_u64, 200, 1_000, 10_000] {
        let out = built
            .solve(
                &options::Options::new()
                    .with_effort(options::Effort::SearchOnly)
                    .with_budget(options::Budget::Work(options::WorkUnits::new(cap).unwrap())),
            )
            .unwrap();
        support::assert_outcome_valid(&format!("wu_cap_{cap}"), &built, &out);
        let used = out.stats().work_units;
        assert!(
            used >= prev_wu,
            "work_units decreased from {prev_wu} to {used} when budget increased to {cap}"
        );
        // Repeated verification via check_outcome does NOT alter stats or solver work.
        check::check_outcome(&built, &out).unwrap();
        assert_eq!(out.stats().work_units, used);
        prev_wu = used;
    }
}
