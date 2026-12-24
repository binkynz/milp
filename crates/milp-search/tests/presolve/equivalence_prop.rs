use proptest::prelude::*;

use milp_core::{check, clock, domain, exec, problem, space};
use milp_exact::number;
use milp_model::policy;
use milp_presolve as presolve;
use milp_search as search;
use milp_search::SolveDriver as _;

type RawRowSpec = (Vec<(usize, i64)>, u8, i64);

struct ProptestMipSpec<'a> {
    n_cols: usize,
    is_int: &'a [bool],
    bounds: &'a [(i64, i64)],
    rows: &'a [RawRowSpec],
    ind_spec: Option<(usize, usize, i64, i64)>,
    card_cols: &'a [usize],
    obj1: &'a [i64],
    obj2: &'a [i64],
}

fn build_proptest_mip(spec: &ProptestMipSpec<'_>) -> Option<problem::Problem> {
    let ProptestMipSpec {
        n_cols,
        is_int,
        bounds,
        rows,
        ind_spec,
        card_cols,
        obj1,
        obj2,
    } = *spec;
    let mut b = problem::builder::Builder::new();
    let mut cols = Vec::with_capacity(n_cols);
    for i in 0..n_cols {
        let &(lo, hi) = bounds.get(i)?;
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        let col = if *is_int.get(i)? {
            b.add_integer(lo, hi).ok()?
        } else {
            b.add_continuous(lo, hi).ok()?
        };
        cols.push(col);
    }
    for (r_idx, (r_terms, sense, rhs)) in rows.iter().enumerate() {
        let mut terms = Vec::new();
        for &(c_idx, coeff) in r_terms {
            if coeff != 0
                && let Some(&col) = cols.get(c_idx)
            {
                terms.push((col, coeff));
            }
        }
        if terms.is_empty() {
            continue;
        }
        let range = match sense % 3 {
            0 => domain::Range::AtMost(*rhs),
            1 => domain::Range::AtLeast(*rhs),
            _ => domain::Range::Equal(*rhs),
        };
        let _ = b.add_linear_domain(
            terms,
            range,
            super::model_origin(u32::try_from(r_idx).ok()?),
        );
    }
    if let Some((bin_idx, pay_idx, coeff, rhs)) = ind_spec
        && let (Some(&bcol), Some(&pcol)) = (cols.get(bin_idx), cols.get(pay_idx))
        && *is_int.get(bin_idx)?
        && bounds.get(bin_idx) == Some(&(0, 1))
        && coeff != 0
    {
        let _ = b.add_indicator_domain(
            bcol,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(pcol, coeff)],
            domain::Range::AtMost(rhs),
            super::model_origin(10_000),
        );
    }
    let mut uniq_bins = Vec::new();
    for &c_idx in card_cols {
        if let Some(&col) = cols.get(c_idx)
            && *is_int.get(c_idx)?
            && bounds.get(c_idx) == Some(&(0, 1))
            && !uniq_bins.contains(&col)
        {
            uniq_bins.push(col);
        }
    }
    if uniq_bins.len() >= 2 {
        let _ = b.add_cardinality(
            uniq_bins,
            problem::constraint::CardinalitySense::AtMost,
            1,
            super::model_origin(10_001),
        );
    }
    let o1_terms: Vec<_> = cols
        .iter()
        .enumerate()
        .filter_map(|(i, &c)| Some((c, *obj1.get(i)?)))
        .collect();
    let o2_terms: Vec<_> = cols
        .iter()
        .enumerate()
        .filter_map(|(i, &c)| Some((c, *obj2.get(i)?)))
        .collect();
    let id1 = b.objective(o1_terms).ok()?;
    let id2 = b.objective(o2_terms).ok()?;
    b.level(problem::objective::Level::new(
        id1,
        0,
        None,
        problem::objective::HoldRule::Exact,
        None,
        problem::objective::Position::Earlier,
    ))
    .ok()?;
    b.level(problem::objective::Level::new(
        id2,
        0,
        None,
        problem::objective::HoldRule::Exact,
        None,
        problem::objective::Position::Last,
    ))
    .ok()?;

    b.build().ok()
}

fn check_presolve_equivalence_and_determinism(spec: &ProptestMipSpec<'_>) {
    let Some(prob) = build_proptest_mip(spec) else {
        return;
    };

    // 1. Verify strict determinism across identical presolve runs and verify_replay soundness.
    let mut clk1 = super::test_clock();
    let mut clk2 = super::test_clock();
    let out1 = presolve::Presolve::run(
        &prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk1,
    )
    .unwrap();
    let out2 = presolve::Presolve::run(
        &prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk2,
    )
    .unwrap();
    assert_eq!(clk1.spent_sub_ticks(), clk2.spent_sub_ticks());
    match (&out1, &out2) {
        (presolve::record::Outcome::Reduced(r1), presolve::record::Outcome::Reduced(r2)) => {
            assert_eq!(&r1.records, &r2.records);
            let mut vclk = super::test_clock();
            presolve::replay::verify_replay(&prob, &r1.records, None, &mut vclk).unwrap();
        }
        (
            presolve::record::Outcome::Infeasible {
                records,
                contradiction,
                ..
            },
            presolve::record::Outcome::Infeasible { .. },
        ) => {
            let mut vclk = super::test_clock();
            let rep =
                presolve::replay::verify_replay(&prob, records, Some(contradiction), &mut vclk)
                    .unwrap();
            assert!(rep.contradiction_confirmed);
        }
        _ => {}
    }

    // 2. Compare full MIP solve with presolve OFF vs default presolve ON.
    let mut pol_off = policy::MipPolicy::default();
    pol_off.presolve.enabled = policy::Switch::Off;
    let pol_on = policy::MipPolicy::default();

    let mut drv_off = search::KernelSearchDriver::new();
    let mut drv_on = search::KernelSearchDriver::new();
    let mut obs_off = search::NullObserver;
    let mut obs_on = search::NullObserver;
    let res_off = drv_off
        .solve(
            search::SearchRequest::new(&prob, &pol_off, exec::Execution::Inline),
            &mut obs_off,
        )
        .unwrap();
    let res_on = drv_on
        .solve(
            search::SearchRequest::new(&prob, &pol_on, exec::Execution::Inline),
            &mut obs_on,
        )
        .unwrap();

    let work_stopped = |st: search::SolveStatus| {
        matches!(
            st,
            search::SolveStatus::FeasibleStopped {
                reason: clock::StopReason::WorkLimit
            } | search::SolveStatus::UnsettledStopped {
                reason: clock::StopReason::WorkLimit
            }
        )
    };
    if !work_stopped(res_off.status) && !work_stopped(res_on.status) {
        assert_eq!(res_off.status, res_on.status);
    } else {
        assert!(
            res_off.status != search::SolveStatus::Infeasible
                && res_on.status != search::SolveStatus::Infeasible,
            "WorkLimit stop must not coexist with Infeasible: off={:?}, on={:?}",
            res_off.status,
            res_on.status
        );
    }
    if let Some(inc_off) = res_off.incumbent.as_ref() {
        check::check_problem(&prob, &inc_off.point.values, check::CheckMode::Integral).unwrap();
    }
    if let Some(inc_on) = res_on.incumbent.as_ref() {
        check::check_problem(&prob, &inc_on.point.values, check::CheckMode::Integral).unwrap();
    }
    if res_off.status == search::SolveStatus::Optimal
        && res_on.status == search::SolveStatus::Optimal
    {
        let inc_off = res_off.incumbent.as_ref().unwrap();
        let inc_on = res_on.incumbent.as_ref().unwrap();
        assert_eq!(&inc_off.point.objective, &inc_on.point.objective);
        let rank_on =
            check::check_problem(&prob, &inc_on.point.values, check::CheckMode::Integral).unwrap();
        let rank_off =
            check::check_problem(&prob, &inc_off.point.values, check::CheckMode::Integral).unwrap();
        assert_eq!(rank_on, rank_off);
    }
}

#[test]
fn regression_presolve_equivalence_case_1() {
    let is_int = [false, true, true, false, false, true, false];
    let bounds = [(0, 0), (-1, 0), (1, -1), (0, 0), (0, 0), (0, 3), (0, 0)];
    let raw_rows = [
        (vec![(2, 5), (5, -7), (1, -6)], 2, -11),
        (vec![(0, 0)], 0, 0),
    ];
    let obj1 = [0, 0, 0, 0, 0, 0, 0];
    let obj2 = [0, 0, 0, 0, 0, 3, 10];
    check_presolve_equivalence_and_determinism(&ProptestMipSpec {
        n_cols: 6,
        is_int: &is_int,
        bounds: &bounds,
        rows: &raw_rows,
        ind_spec: Some((0, 0, 1, 0)),
        card_cols: &[],
        obj1: &obj1,
        obj2: &obj2,
    });
}

#[test]
fn regression_presolve_equivalence_case_2() {
    let is_int = [false, false, false, false, true, true, false];
    let bounds = [(0, 0), (2, 0), (0, 0), (0, 0), (0, 1), (0, 0), (0, 0)];
    let raw_rows = [(vec![(4, 1)], 1, 1), (vec![(0, 0)], 0, 0)];
    let obj1 = [0, 0, 0, 0, 0, 0, 0];
    let obj2 = [0, 0, 0, 0, 0, 0, 1];
    check_presolve_equivalence_and_determinism(&ProptestMipSpec {
        n_cols: 6,
        is_int: &is_int,
        bounds: &bounds,
        rows: &raw_rows,
        ind_spec: Some((4, 0, 1, -1)),
        card_cols: &[],
        obj1: &obj1,
        obj2: &obj2,
    });
}

#[test]
fn regression_presolve_equivalence_case_3() {
    let is_int = [false, true, false, false, false, false, false];
    let bounds = [(0, 0), (0, 1), (1, 1), (0, 0), (0, 0), (-1, 0), (0, 0)];
    let raw_rows = [
        (vec![(5, 13), (2, -6), (1, 14)], 1, -6),
        (vec![(0, 0)], 0, 0),
    ];
    let obj1 = [0, 0, 0, 0, 0, 0, 0];
    let obj2 = [0, 5, 5, -2, -2, 6, -12];
    check_presolve_equivalence_and_determinism(&ProptestMipSpec {
        n_cols: 6,
        is_int: &is_int,
        bounds: &bounds,
        rows: &raw_rows,
        ind_spec: Some((2, 0, 1, 0)),
        card_cols: &[],
        obj1: &obj1,
        obj2: &obj2,
    });
}

// Level 0 presolve merges the parallel `x0` and `x3` and fixes their sum at -1. Pinning `x0`
// itself there left the level 0 optimal face, whose only values are `x0 = -2` and `x3 = 1`.
#[test]
fn fixed_sum_of_merged_columns_does_not_pin_the_representative() {
    let obj1 = [20, 0, 0, 20];
    let obj2 = [-2, 0, 0, -2];
    let spec = ProptestMipSpec {
        n_cols: 4,
        is_int: &[true, false, false, true],
        bounds: &[(-2, -1), (0, 0), (-3, 0), (1, 2)],
        rows: &[(vec![(3, 8), (0, 4)], 0, 8)],
        ind_spec: None,
        card_cols: &[],
        obj1: &obj1,
        obj2: &obj2,
    };
    let prob = build_proptest_mip(&spec).unwrap();
    let res = search::KernelSearchDriver::new()
        .solve(
            search::SearchRequest::new(
                &prob,
                &policy::MipPolicy::default(),
                exec::Execution::Inline,
            ),
            &mut search::NullObserver,
        )
        .unwrap();
    assert_eq!(res.status, search::SolveStatus::Optimal);
    let values = &res.incumbent.as_ref().unwrap().point.values;
    let rank = check::check_problem(&prob, values, check::CheckMode::Integral).unwrap();
    assert_eq!(
        rank,
        [
            number::Rational::from(-20_i64),
            number::Rational::from(2_i64)
        ]
    );
    check_presolve_equivalence_and_determinism(&spec);
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(32))]

    // Every column comes with a parallel twin, so presolve merges runs in most cases.
    #[test]
    fn parallel_columns_keep_every_level_optimal(
        n_groups in 1_usize..=3,
        is_int in prop::collection::vec(any::<bool>(), 3),
        bounds in prop::collection::vec((-3_i64..=2, -2_i64..=3), 6),
        group_rows in prop::collection::vec(
            (prop::collection::vec(-8_i64..=8, 3), 0_u8..=2, -12_i64..=12),
            1..=3,
        ),
        group_obj1 in prop::collection::vec(-5_i64..=5, 3),
        group_obj2 in prop::collection::vec(-5_i64..=5, 3),
    ) {
        let twins = |vals: &[i64]| -> Vec<i64> { vals.iter().flat_map(|&v| [v, v]).collect() };
        let rows: Vec<RawRowSpec> = group_rows
            .iter()
            .map(|(coeffs, sense, rhs)| {
                (twins(coeffs).into_iter().enumerate().collect(), *sense, *rhs)
            })
            .collect();
        let is_int: Vec<bool> = is_int.iter().flat_map(|&kind| [kind, kind]).collect();
        check_presolve_equivalence_and_determinism(&ProptestMipSpec {
            n_cols: 2 * n_groups,
            is_int: &is_int,
            bounds: &bounds,
            rows: &rows,
            ind_spec: None,
            card_cols: &[],
            obj1: &twins(&group_obj1),
            obj2: &twins(&group_obj2),
        });
    }
    #[test]
    fn presolve_exact_equivalence_and_determinism(
        n_cols in 3_usize..=7,
        is_int in prop::collection::vec(any::<bool>(), 7),
        bounds in prop::collection::vec((-4_i64..=2, -2_i64..=6), 7),
        raw_rows in prop::collection::vec(
            (
                prop::collection::vec((0_usize..7, -15_i64..=15), 1..=4),
                0_u8..=2,
                -20_i64..=20,
            ),
            2..=8,
        ),
        ind_bin in 0_usize..7,
        ind_pay in 0_usize..7,
        ind_coeff in 1_i64..=10,
        ind_rhs in -10_i64..=20,
        card_cols in prop::collection::vec(0_usize..7, 0..=4),
        obj1 in prop::collection::vec(-20_i64..=20, 7),
        obj2 in prop::collection::vec(-20_i64..=20, 7),
    ) {
        check_presolve_equivalence_and_determinism(&ProptestMipSpec {
            n_cols,
            is_int: &is_int,
            bounds: &bounds,
            rows: &raw_rows,
            ind_spec: Some((ind_bin, ind_pay, ind_coeff, ind_rhs)),
            card_cols: &card_cols,
            obj1: &obj1,
            obj2: &obj2,
        });
    }
}
