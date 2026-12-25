#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::num::NonZeroU64;
use std::sync::Arc;

use milp_core::{clock, exec, raw, scale as core_scale};
use milp_exact::{number, value};
use milp_simplex::{
    model as simplex_model, policy as simplex_policy, presolve as simplex_presolve,
    solve as simplex_solve,
};

use crate::polish;

#[test]
fn remaining_presolve_budget_reports_none_when_exhausted_and_zero_budget_blocks_polish() {
    let opts = crate::LpOptions::new().with_pivot_limit(5);
    let clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    assert!(super::remaining_presolve_budget_after_pivots(&opts, 4, &clk, 0).is_some());
    assert!(super::remaining_presolve_budget_after_pivots(&opts, 5, &clk, 0).is_none());
    assert!(super::remaining_presolve_budget_after_pivots(&opts, 9, &clk, 0).is_none());

    let work_opts = crate::LpOptions::new().with_work_limit(1);
    let mut spent_clk =
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    spent_clk.record(
        clock::CounterFamily::Scan,
        clock::DetClock::work_units_to_sub_ticks(1),
    );
    assert!(super::remaining_presolve_budget_after_pivots(&work_opts, 0, &spent_clk, 0).is_none());

    // Reusing a clock that already spent 50 work units with a per-call limit of 40 must still
    // grant the full 40-unit call budget relative to `call_start_sub`.
    let mut reused_clk =
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    reused_clk.record(
        clock::CounterFamily::Scan,
        clock::DetClock::work_units_to_sub_ticks(50),
    );
    let call_start_sub = reused_clk.spent_sub_ticks();
    let per_call_opts = crate::LpOptions::new().with_work_limit(40);
    let budget = super::remaining_presolve_budget_after_pivots(
        &per_call_opts,
        0,
        &reused_clk,
        call_start_sub,
    )
    .expect("per-call budget must ignore prior clock spend");
    assert_eq!(
        budget.work,
        clock::QuantizedCap::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(40))
    );
    reused_clk.record(
        clock::CounterFamily::Scan,
        clock::DetClock::work_units_to_sub_ticks(40),
    );
    assert!(
        super::remaining_presolve_budget_after_pivots(
            &per_call_opts,
            0,
            &reused_clk,
            call_start_sub
        )
        .is_none()
    );

    assert_eq!(polish::ZERO_BUDGET.pivots.get(), 0);
    assert_eq!(polish::ZERO_BUDGET.work, clock::QuantizedCap::ZERO);
}

#[test]
fn unscale_point_returns_overflow_on_zero_col_scale() {
    let empty_terms = simplex_model::term::Terms::new([]).expect("empty terms");
    let (builder, _) = simplex_model::builder::Builder::new()
        .objective(empty_terms)
        .expect("objective");
    let model = builder.build();
    let obj = crate::MirrorObjective {
        sense: crate::LpSense::Minimize,
        terms: Vec::new(),
        rescale: core_scale::ObjectiveRescale::new(
            raw::RawSense::Minimize,
            number::Rational::one(),
            number::Rational::zero(),
        ),
    };
    let col_scales = [number::Rational::zero()];
    let input = super::PresolveInput {
        model: &model,
        policy: simplex_policy::SimplexPolicy::default(),
        execution: &exec::Execution::Inline,
        prime_bounds: &[(Some(0), Some(1))],
        rows: &[],
        objective: &obj,
        col_scales: &col_scales,
    };
    let err = super::unscale_point(
        &input,
        &number::Rational::zero(),
        &[number::Rational::one()],
    )
    .expect_err("zero col scale must fail closed with Overflow");
    assert_eq!(err, crate::LpError::Overflow);
}

fn term_coeff(val: i64) -> simplex_model::term::Coefficient {
    simplex_model::term::Coefficient::new(val).unwrap()
}

fn col_bounds(lo: i64, hi: i64) -> simplex_model::column::Bounds {
    simplex_model::column::Bounds::new(lo, hi).unwrap()
}

fn terms(
    pairs: impl IntoIterator<Item = (simplex_model::column::Id, i64)>,
) -> simplex_model::term::Terms {
    simplex_model::term::Terms::new(pairs.into_iter().map(|(c, v)| (c, term_coeff(v)))).unwrap()
}

#[test]
fn abs_rem_and_reduce_quotient_handle_i64_min_and_negative_values() {
    let min_u64 = NonZeroU64::new(i64::MIN.unsigned_abs()).unwrap();
    let six = NonZeroU64::new(6).unwrap();
    assert_eq!(
        super::postsolve::abs_rem_u64(&num_bigint::BigInt::from(0), min_u64),
        0
    );
    assert_eq!(
        super::postsolve::abs_rem_u64(&num_bigint::BigInt::from(-1), min_u64),
        1
    );
    assert_eq!(
        super::postsolve::abs_rem_u64(&num_bigint::BigInt::from(i64::MIN), min_u64),
        0
    );

    let neg_half = -(num_bigint::BigInt::from(3_u64) * num_bigint::BigInt::from(1_u64 << 62));
    let (acc_red, k_red) = super::postsolve::reduce_quotient(neg_half.clone(), min_u64);
    assert_eq!(acc_red, num_bigint::BigInt::from(-3_i64));
    assert_eq!(k_red, 2);
    assert_eq!(
        num_rational::BigRational::new(acc_red, num_bigint::BigInt::from(k_red)),
        num_rational::BigRational::new(neg_half, num_bigint::BigInt::from(min_u64.get()))
    );

    let neg_two_sixths = num_bigint::BigInt::from(-10_i64);
    let (red_n, red_d) = super::postsolve::reduce_quotient(neg_two_sixths, six);
    assert_eq!(red_n, num_bigint::BigInt::from(-5_i64));
    assert_eq!(red_d, 3);

    let wide = -(num_bigint::BigInt::from(1_u64) << 130_u32) - num_bigint::BigInt::from(2_u64);
    let (wide_n, wide_d) = super::postsolve::reduce_quotient(wide.clone(), six);
    assert_eq!(wide_d, 1);
    assert_eq!(wide_n * 6_u64, wide);

    let wide_part =
        -((num_bigint::BigInt::from(1_u64) << 130_u32) + num_bigint::BigInt::from(6_u64));
    let (wp_n, wp_d) = super::postsolve::reduce_quotient(wide_part.clone(), six);
    assert_eq!(wp_d, 3);
    assert_eq!(
        num_rational::BigRational::new(wp_n, num_bigint::BigInt::from(wp_d)),
        num_rational::BigRational::new(wide_part, num_bigint::BigInt::from(6_u64))
    );
}

#[test]
fn postsolve_substituted_scaled_col_reduces_gcd_and_matches_exact_fraction() {
    let mut b = simplex_model::builder::Builder::new();
    let s = b.column(col_bounds(-10, 10)).unwrap();
    let x = b.column(col_bounds(0, 10)).unwrap();
    let y = b.column(col_bounds(0, 10)).unwrap();
    // 6 s + x + y = 3 -> s = (3 - x - y) / 6; with x = 4, y = 1 -> acc = -2, gcd(|-2|, 6) = 2.
    b.row(
        terms([(s, 6), (x, 1), (y, 1)]),
        simplex_model::row::Range::Equal(3),
    )
    .unwrap();
    b.row(
        terms([(x, 1), (y, 1)]),
        simplex_model::row::Range::AtLeast(1),
    )
    .unwrap();
    b.row(
        terms([(x, 1), (y, -1)]),
        simplex_model::row::Range::AtMost(5),
    )
    .unwrap();
    let (b, _) = b.objective(terms([(s, 6), (x, 2), (y, 3)])).unwrap();
    let model = Arc::new(b.build());
    let simplex_presolve::Outcome::Presolved(presolved) = simplex_presolve::presolve(&model) else {
        panic!("expected presolved");
    };
    assert!(presolved.stack().steps().iter().any(|step| matches!(
        step,
        simplex_presolve::Reduction::SubstitutedScaledCol { coeff: 6, .. }
    )));

    let rows = [
        crate::MirrorRow {
            terms: vec![(0, 6), (1, 1), (2, 1)],
            range: Some(simplex_model::row::Range::Equal(3)),
            scale: number::Rational::one(),
        },
        crate::MirrorRow {
            terms: vec![(1, 1), (2, 1)],
            range: Some(simplex_model::row::Range::AtLeast(1)),
            scale: number::Rational::one(),
        },
        crate::MirrorRow {
            terms: vec![(1, 1), (2, -1)],
            range: Some(simplex_model::row::Range::AtMost(5)),
            scale: number::Rational::one(),
        },
    ];
    let objective = crate::MirrorObjective {
        sense: crate::LpSense::Minimize,
        terms: vec![(0, 6), (1, 2), (2, 3)],
        rescale: core_scale::ObjectiveRescale::new(
            raw::RawSense::Minimize,
            number::Rational::one(),
            number::Rational::zero(),
        ),
    };
    let col_scales = [const { number::Rational::one() }; 3];
    let input = super::PresolveInput {
        model: &model,
        policy: simplex_policy::SimplexPolicy::default(),
        execution: &exec::Execution::Inline,
        prime_bounds: &[
            (Some(-10), Some(10)),
            (Some(0), Some(10)),
            (Some(0), Some(10)),
        ],
        rows: &rows,
        objective: &objective,
        col_scales: &col_scales,
    };
    let stack = presolved.stack();
    let red_len = stack.col_map().iter().filter(|m| m.is_some()).count();
    let red_for = |x_val: i64, y_val: i64| -> Vec<num_bigint::BigInt> {
        let mut v = vec![num_bigint::BigInt::from(0_i64); red_len];
        if let Some(rc) = stack.col_map().get(1).copied().flatten()
            && let Some(slot) = v.get_mut(rc.get() as usize)
        {
            *slot = num_bigint::BigInt::from(x_val);
        }
        if let Some(rc) = stack.col_map().get(2).copied().flatten()
            && let Some(slot) = v.get_mut(rc.get() as usize)
        {
            *slot = num_bigint::BigInt::from(y_val);
        }
        v
    };
    let expected_red_obj = |orig_obj: i64| -> num_bigint::BigInt {
        (num_bigint::BigInt::from(orig_obj) - num_bigint::BigInt::from(stack.objective_offset()))
            / num_bigint::BigInt::from(stack.objective_gcd())
    };
    // Positive acc: (x, y) = (0, 1) -> acc = 2, k = 6, gcd(2, 6) = 2, k_red = 3, s = 1/3.
    let red_nums_pos = red_for(0, 1);
    let common_den = num_bigint::BigInt::from(1_i64);
    let (obj_pos, primals_pos) = super::postsolve::postsolve_and_verify(
        &input,
        stack,
        &red_nums_pos,
        &expected_red_obj(5),
        &common_den,
    )
    .expect("postsolve must succeed with gcd(2, 6) = 2");
    assert_eq!(
        primals_pos.first(),
        Some(&number::Rational::new(1, 3).unwrap())
    );
    assert_eq!(primals_pos.get(1), Some(&number::Rational::from(0_i128)));
    assert_eq!(primals_pos.get(2), Some(&number::Rational::from(1_i128)));
    assert_eq!(obj_pos, number::Rational::from(5_i128));

    // Negative acc: (x, y) = (4, 1) -> acc = -2, k = 6, gcd(|-2|, 6) = 2, k_red = 3, s = -1/3.
    let red_nums_neg = red_for(4, 1);
    let (obj_neg, primals_neg) = super::postsolve::postsolve_and_verify(
        &input,
        stack,
        &red_nums_neg,
        &expected_red_obj(9),
        &common_den,
    )
    .expect("postsolve must succeed with negative acc and gcd(|-2|, 6) = 2");
    assert_eq!(
        primals_neg.first(),
        Some(&number::Rational::new(-1, 3).unwrap())
    );
    assert_eq!(primals_neg.get(1), Some(&number::Rational::from(4_i128)));
    assert_eq!(primals_neg.get(2), Some(&number::Rational::from(1_i128)));
    assert_eq!(obj_neg, number::Rational::from(9_i128));
}

#[test]
fn postsolve_parallel_scaled_merged_reduces_gcd_and_matches_exact_fraction() {
    let run_case = |x_hi: i64, y_lo: i64, expected_x: i128, expected_y: (i128, i128)| {
        let mut b = simplex_model::builder::Builder::new();
        let x = b.column(col_bounds(0, x_hi)).unwrap();
        let y = b.column(col_bounds(y_lo, 4)).unwrap();
        let w = b.column(col_bounds(0, 5)).unwrap();
        // A_y = 6 * A_x and c_y = 6 * c_x.
        b.row(
            terms([(x, 2), (y, 12), (w, 1)]),
            simplex_model::row::Range::AtLeast(6),
        )
        .unwrap();
        b.row(
            terms([(x, -1), (y, -6), (w, 1)]),
            simplex_model::row::Range::AtMost(1),
        )
        .unwrap();
        let (b, _) = b.objective(terms([(x, 2), (y, 12), (w, 1)])).unwrap();
        let model = Arc::new(b.build());
        let simplex_presolve::Outcome::Presolved(presolved) = simplex_presolve::presolve(&model)
        else {
            panic!("expected presolved");
        };
        assert!(presolved.stack().steps().iter().any(|step| matches!(
            step,
            simplex_presolve::Reduction::ParallelScaledMerged { scale, .. } if scale.get() == 6
        )));

        let rows = [
            crate::MirrorRow {
                terms: vec![(0, 2), (1, 12), (2, 1)],
                range: Some(simplex_model::row::Range::AtLeast(6)),
                scale: number::Rational::one(),
            },
            crate::MirrorRow {
                terms: vec![(0, -1), (1, -6), (2, 1)],
                range: Some(simplex_model::row::Range::AtMost(1)),
                scale: number::Rational::one(),
            },
        ];
        let objective = crate::MirrorObjective {
            sense: crate::LpSense::Minimize,
            terms: vec![(0, 2), (1, 12), (2, 1)],
            rescale: core_scale::ObjectiveRescale::new(
                raw::RawSense::Minimize,
                number::Rational::one(),
                number::Rational::zero(),
            ),
        };
        let col_scales = [const { number::Rational::one() }; 3];
        let input = super::PresolveInput {
            model: &model,
            policy: simplex_policy::SimplexPolicy::default(),
            execution: &exec::Execution::Inline,
            prime_bounds: &[
                (Some(0), Some(x_hi)),
                (Some(y_lo), Some(4)),
                (Some(0), Some(5)),
            ],
            rows: &rows,
            objective: &objective,
            col_scales: &col_scales,
        };
        let red_nums = [
            num_bigint::BigInt::from(3_i64),
            num_bigint::BigInt::from(4_i64),
        ];
        let common_den = num_bigint::BigInt::from(1_i64);
        let red_obj = num_bigint::BigInt::from(10_i64);
        let (obj, primals) = super::postsolve::postsolve_and_verify(
            &input,
            presolved.stack(),
            &red_nums,
            &red_obj,
            &common_den,
        )
        .expect("postsolve must succeed with gcd(|rem|, 6) = 2");
        assert_eq!(primals.first(), Some(&number::Rational::from(expected_x)));
        assert_eq!(
            primals.get(1),
            Some(&number::Rational::new(expected_y.0, expected_y.1).unwrap())
        );
        assert_eq!(primals.get(2), Some(&number::Rational::from(4_i128)));
        assert_eq!(obj, number::Rational::from(10_i128));
    };

    // Positive rem: (z, w) = (3, 4), x in [0, 1], y in [0, 4] -> x = 1, rem = 2, y = 1/3.
    run_case(1, 0, 1, (1, 3));
    // Negative rem: (z, w) = (3, 4), x in [0, 5], y in [-1, 4] -> x = 5, rem = -2, y = -1/3.
    run_case(5, -1, 5, (-1, 3));
}

#[test]
fn reduced_lp_uncrushes_iterate_onto_the_exact_postsolved_point() {
    // `f` is fixed, `y` merges into `x` at scale 6, and the merged column substitutes out of the
    // covering row at 7, which fills `x` first and spills into `y` only when `x_hi` is 1.
    for (x_hi, expected) in [
        (1_i64, [1.0, 1.0, 0.0, -1.0, 2.0]),
        (40, [7.0, 0.0, 0.0, -1.0, 2.0]),
    ] {
        let mut b = simplex_model::builder::Builder::new();
        let x = b.column(col_bounds(0, x_hi)).unwrap();
        let y = b.column(col_bounds(0, 4)).unwrap();
        let w = b.column(col_bounds(0, 5)).unwrap();
        let s = b.column(col_bounds(-100, 100)).unwrap();
        let f = b.column(col_bounds(2, 2)).unwrap();
        b.row(
            terms([(x, 2), (y, 12), (w, 1), (f, 1)]),
            simplex_model::row::Range::AtLeast(16),
        )
        .unwrap();
        b.row(
            terms([(x, -1), (y, -6), (w, 1)]),
            simplex_model::row::Range::AtMost(1),
        )
        .unwrap();
        b.row(
            terms([(s, -3), (w, 1), (f, 1)]),
            simplex_model::row::Range::Equal(5),
        )
        .unwrap();
        let (b, _) = b
            .objective(terms([(x, 2), (y, 12), (w, 2), (s, 1)]))
            .unwrap();
        let model = b.build();
        let simplex_presolve::Outcome::Presolved(presolved) = simplex_presolve::presolve(&model)
        else {
            panic!("expected presolved");
        };
        let steps = presolved.stack().steps();
        assert!(steps.iter().any(|step| matches!(
            step,
            simplex_presolve::Reduction::SubstitutedScaledCol { coeff: 2, .. }
        )));
        assert!(steps.iter().any(|step| matches!(
            step,
            simplex_presolve::Reduction::ParallelScaledMerged { scale, .. } if scale.get() == 6
        )));
        let mut reduced = super::ReducedLp::new(
            *presolved,
            simplex_policy::SimplexPolicy::default(),
            exec::Execution::Inline,
        );
        assert_eq!(reduced.uncrush_iterate(), None, "x_hi={x_hi}: no solve yet");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let request = simplex_solve::Request::new(simplex_solve::Budget::new(
            simplex_solve::Pivots::new(1_000),
        ));
        assert!(matches!(
            reduced.session.solve_with_clock(request, None, &mut clk),
            Ok(simplex_solve::Outcome::Optimal(_))
        ));

        let iterate = reduced.session.iterate().unwrap();
        let reduced_point: Vec<_> = (0..reduced.session.model().columns())
            .map(|slot| {
                let col = reduced.session.model().column_id(slot).unwrap();
                value::Value::from_i128(iterate.value(col).unwrap().round() as i128)
            })
            .collect();
        let exact: Vec<_> = reduced
            .stack
            .restore_dyadic(&reduced_point)
            .unwrap()
            .iter()
            .map(value::Value::approximate)
            .collect();
        assert_eq!(exact, expected, "x_hi={x_hi}");
        let steering = reduced.uncrush_iterate().unwrap();
        assert_eq!(steering.len(), exact.len(), "x_hi={x_hi}");
        for (slot, (got, want)) in steering.iter().zip(&exact).enumerate() {
            assert!((got - want).abs() < 1e-9, "x_hi={x_hi} slot={slot}");
        }
        assert!(reduced.restore_basis(&model).is_ok());
    }
}

fn parallel_merged_model(x_hi: i64) -> simplex_presolve::Presolved {
    let mut b = simplex_model::builder::Builder::new();
    let x = b.column(col_bounds(0, x_hi)).unwrap();
    let y = b.column(col_bounds(0, 4)).unwrap();
    let w = b.column(col_bounds(0, 5)).unwrap();
    b.row(
        terms([(x, 2), (y, 12), (w, 1)]),
        simplex_model::row::Range::AtLeast(6),
    )
    .unwrap();
    b.row(
        terms([(x, -1), (y, -6), (w, 1)]),
        simplex_model::row::Range::AtMost(1),
    )
    .unwrap();
    let (b, _) = b.objective(terms([(x, 2), (y, 12), (w, 1)])).unwrap();
    let model = b.build();
    let simplex_presolve::Outcome::Presolved(presolved) = simplex_presolve::presolve(&model) else {
        panic!("expected presolved");
    };
    assert!(presolved.stack().steps().iter().any(|step| matches!(
        step,
        simplex_presolve::Reduction::ParallelScaledMerged { scale, .. } if scale.get() == 6
    )));
    *presolved
}

#[test]
fn uncrush_interior_primal_uses_basic_branch_for_parallel_scaled_merged() {
    // x_hi = 1: merged sum 3.0 fills x to 1.0 and spills 2.0 / 6.0 into y = 1/3.
    let spill = parallel_merged_model(1);
    let got_spill = super::postsolve::uncrush_interior_primal(spill.stack(), &[3.0, 4.0]).unwrap();
    assert_eq!(got_spill.len(), 3);
    assert!((got_spill.first().copied().unwrap() - 1.0).abs() < 1e-12);
    assert!((got_spill.get(1).copied().unwrap() - (1.0 / 3.0)).abs() < 1e-12);
    assert!((got_spill.get(2).copied().unwrap() - 4.0).abs() < 1e-12);

    // x_hi = 5: merged sum 3.0 fits wholly inside x = 3.0 with y = 0.0.
    let fit = parallel_merged_model(5);
    let got_fit = super::postsolve::uncrush_interior_primal(fit.stack(), &[3.0, 4.0]).unwrap();
    assert_eq!(got_fit, vec![3.0, 0.0, 4.0]);
}

#[test]
fn uncrush_interior_primal_rejects_empty_wrong_length_and_non_finite() {
    let presolved = parallel_merged_model(1);
    let stack = presolved.stack();
    assert_eq!(super::postsolve::uncrush_interior_primal(stack, &[]), None);
    assert_eq!(
        super::postsolve::uncrush_interior_primal(stack, &[1.0]),
        None
    );
    assert_eq!(
        super::postsolve::uncrush_interior_primal(stack, &[1.0, 2.0, 3.0]),
        None
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            super::postsolve::uncrush_interior_primal(stack, &[bad, 1.0]),
            None
        );
        assert_eq!(
            super::postsolve::uncrush_interior_primal(stack, &[1.0, bad]),
            None
        );
    }

    // Overflow during reverse substitution must return None instead of Inf.
    let mut b = simplex_model::builder::Builder::new();
    let s = b.column(col_bounds(-10, 10)).unwrap();
    let x = b.column(col_bounds(0, 10)).unwrap();
    let y = b.column(col_bounds(0, 10)).unwrap();
    b.row(
        terms([(s, 2), (x, 1_000_000), (y, 1)]),
        simplex_model::row::Range::Equal(3),
    )
    .unwrap();
    b.row(
        terms([(x, 1), (y, 1)]),
        simplex_model::row::Range::AtLeast(1),
    )
    .unwrap();
    let (b, _) = b.objective(terms([(s, 2), (x, 2), (y, 3)])).unwrap();
    let model = b.build();
    let simplex_presolve::Outcome::Presolved(sub) = simplex_presolve::presolve(&model) else {
        panic!("expected presolved");
    };
    assert_eq!(
        super::postsolve::uncrush_interior_primal(sub.stack(), &[1e308, 0.0]),
        None
    );
}

#[test]
fn reduced_lp_uncrush_interior_primal_is_none_when_unsolved() {
    let presolved = parallel_merged_model(1);
    let reduced = super::ReducedLp::new(
        presolved,
        simplex_policy::SimplexPolicy::default(),
        exec::Execution::Inline,
    );
    assert_eq!(reduced.uncrush_interior_primal(), None);
}

#[test]
fn uncrush_interior_primal_splits_merged_then_fixed_unmapped_partner() {
    let mut b = simplex_model::builder::Builder::new();
    let x = b.column(col_bounds(0, 4)).unwrap();
    let y = b.column(col_bounds(0, 5)).unwrap();
    let w = b.column(col_bounds(0, 5)).unwrap();
    let z = b.column(col_bounds(0, 5)).unwrap();
    // x and y are parallel with equal costs and appear together in two rows; merging yields
    // partner p = x + y, which the equality row then fixes to p = 3 (leaving p unmapped).
    b.row(terms([(x, 1), (y, 1)]), simplex_model::row::Range::Equal(3))
        .unwrap();
    b.row(
        terms([(x, 1), (y, 1), (w, 1), (z, 1)]),
        simplex_model::row::Range::AtLeast(4),
    )
    .unwrap();
    b.row(
        terms([(w, 1), (z, -1)]),
        simplex_model::row::Range::AtMost(2),
    )
    .unwrap();
    let (b, _) = b
        .objective(terms([(x, 1), (y, 1), (w, 2), (z, 3)]))
        .unwrap();
    let model = b.build();
    let simplex_presolve::Outcome::Presolved(presolved) = simplex_presolve::presolve(&model) else {
        panic!("expected presolved");
    };
    let steps = presolved.stack().steps();
    assert!(
        steps
            .iter()
            .any(|step| matches!(step, simplex_presolve::Reduction::ParallelMerged { .. })),
        "expected ParallelMerged reduction, got {steps:?}"
    );
    assert!(
        steps.iter().any(|step| matches!(
            step,
            simplex_presolve::Reduction::FixedVar { value: 3, .. }
                | simplex_presolve::Reduction::ParallelFixed { value: 3, .. }
        )),
        "expected fixed merged column reduction, got {steps:?}"
    );
    let red_len = presolved.stack().col_map().iter().flatten().count();
    let reduced_x = vec![1.0; red_len];
    let got = super::postsolve::uncrush_interior_primal(presolved.stack(), &reduced_x).unwrap();
    let gx = got.first().copied().unwrap();
    let gy = got.get(1).copied().unwrap();
    assert!(
        (gx + gy - 3.0).abs() < 1e-12,
        "expected x + y == 3, got ({gx}, {gy})"
    );
    assert!((0.0..=4.0).contains(&gx), "x out of bounds: {gx}");
    assert!((0.0..=5.0).contains(&gy), "y out of bounds: {gy}");
}
