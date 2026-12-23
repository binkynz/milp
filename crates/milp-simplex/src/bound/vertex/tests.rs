use milp_exact::wide;

use crate::bound::vertex;
use crate::model::{self, builder, fixture};
use crate::{scale, state};

impl vertex::Vertex {
    // A finite f64 on the grid, rounded down and up; None if it is not finite or too large.
    fn grid(value: f64) -> Option<vertex::Interval> {
        vertex::Vertex::grid_classified(value).map(|c| match c {
            vertex::ClassifiedGrid::Split { whole, frac, .. } => {
                let wide = wide::Wide::from_split(whole, frac);
                vertex::Interval {
                    lower: wide,
                    upper: wide,
                }
            }
            vertex::ClassifiedGrid::Exact { interval, .. } => interval,
            vertex::ClassifiedGrid::Range(interval) => interval,
        })
    }
}

// x0 ∈ [0, 2^50] and x1 ∈ [0, 1] in one row x0 + x1 ∈ [lower, upper], checked on the slack
// basis, where both columns rest at 0 and so does the row's activity.
fn checked(lower: i64, upper: i64) -> vertex::Fit {
    let mut builder = builder::Builder::new();
    let wide = builder.column(fixture::bounds(0, 1 << 50)).unwrap();
    let unit = builder.column(fixture::bounds(0, 1)).unwrap();
    builder
        .row(
            fixture::terms([(wide, 1), (unit, 1)]),
            fixture::between(lower, upper),
        )
        .unwrap();
    let (builder, _) = builder.objective(fixture::terms([(unit, 1)])).unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::new(&model);
    let state = state::State::slack(&model, &scaling);

    vertex::Vertex::new()
        .check(&model, &scaling, &state)
        .unwrap()
}

#[test]
fn a_vertex_within_every_box_fits() {
    assert_eq!(checked(0, 1), vertex::Fit::Within);
}

// Columns in [0, 1] and as many rows over the first of them, none of which the origin violates.
fn boxed(columns: u32, rows: u32) -> model::Model {
    let mut builder = builder::Builder::new();
    let columns: Vec<_> = (0..columns)
        .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
        .collect();
    let first = *columns.first().unwrap();
    for _ in 0..rows {
        builder
            .row(fixture::terms([(first, 1)]), fixture::between(0, 1))
            .unwrap();
    }
    let (builder, _) = builder.objective(fixture::terms([(first, 1)])).unwrap();
    builder.build()
}

#[test]
fn a_scaling_short_of_the_models_columns_or_rows_is_an_invariant_error() {
    let model = boxed(2, 2);
    let state = state::State::slack(&model, &scale::Scaling::new(&model));
    let check = |columns, rows| {
        let scaling = scale::Scaling::new(&boxed(columns, rows));
        vertex::Vertex::new().check(&model, &scaling, &state)
    };

    assert_eq!(check(2, 2), Ok(vertex::Fit::Within));
    for (columns, rows) in [(1, 2), (2, 1)] {
        let fault = check(columns, rows).unwrap_err();
        assert_eq!(fault.at(), "vertex::check", "{columns} by {rows}");
    }
}

// The basic logical's own value is not consulted: the activity comes from the structurals.
#[test]
fn a_vertex_a_unit_outside_its_row_does_not_fit() {
    assert_eq!(checked(1, 2), vertex::Fit::Outside);
}

#[test]
fn a_dyadic_value_is_on_the_grid_exactly() {
    let interval = vertex::Vertex::grid(-0.75).unwrap();

    assert_eq!(interval.lower, vertex::Vertex::point(-3, -2).unwrap());
    assert_eq!(interval.upper, interval.lower);
}

#[test]
fn a_value_finer_than_the_grid_is_rounded_down_and_up() {
    let step = vertex::Vertex::point(1, -vertex::Vertex::GRID).unwrap();
    let tiny = scale::Scaling::power(-200);

    let interval = vertex::Vertex::grid(tiny).unwrap();
    assert_eq!((interval.lower, interval.upper), (wide::Wide::ZERO, step));

    let interval = vertex::Vertex::grid(-tiny).unwrap();
    assert_eq!(
        (interval.lower, interval.upper),
        (step.checked_neg().unwrap(), wide::Wide::ZERO)
    );
}

#[test]
fn a_value_that_is_not_finite_has_no_place_on_the_grid() {
    assert!(vertex::Vertex::grid(f64::NAN).is_none());
    assert!(vertex::Vertex::grid(f64::INFINITY).is_none());
}

// A value whole·2^128 + fraction on the grid, built from its parts.
fn joined(whole: i128, fraction: u128) -> wide::Wide {
    let wide = wide::Wide::from_i128;
    let high = wide(whole).checked_shl(128).unwrap();
    let half = wide((fraction >> 1) as i128).checked_shl(1).unwrap();

    high.checked_add(half)
        .unwrap()
        .checked_add(wide((fraction & 1) as i128))
        .unwrap()
}

// The fit read on whole parts and fractions agrees with the fit on ends built on the grid, for
// values at, next to and away from both ends, at every tolerance either reads, and the split of
// a value gives back its parts.
#[test]
fn the_fit_on_whole_parts_agrees_with_the_fit_on_the_grid() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let (mut near, mut within) = (0, 0);
    for _ in 0..20_000 {
        let lower = match next() % 8 {
            0 => i64::MIN,
            1 => i64::MAX,
            _ => (next() % 2_001) as i64 - 1_000,
        };
        let upper = lower.saturating_add((next() % 5) as i64);
        let exponent = (next() % 140) as i32 - 134;
        let shift = 128 + exponent;
        let step = u32::try_from(shift)
            .ok()
            .and_then(|shift| 1_u128.checked_shl(shift))
            .unwrap_or(1);
        let pick = |end: i128, fraction: u128, roll: u64| -> (i128, u128) {
            let (fraction, carry) = match roll % 4 {
                0 => fraction.overflowing_add(1),
                1 => {
                    let (value, borrow) = fraction.overflowing_sub(1);
                    (value, borrow)
                }
                2 => (fraction, false),
                _ => (
                    u128::from(roll) << 64 | u128::from(roll.rotate_left(17)),
                    false,
                ),
            };
            let whole = match (roll % 4, carry) {
                (0, true) => end + 1,
                (1, true) => end - 1,
                _ => end,
            };
            (whole, fraction)
        };
        let (lw, lf) = pick(i128::from(lower) - 1, 0_u128.wrapping_sub(step), next());
        let (hw, hf) = pick(i128::from(upper), step, next());
        let (low, high) = (joined(lw, lf), joined(hw, hf));
        assert_eq!(low.split(), Some((lw, lf)));
        assert_eq!(high.split(), Some((hw, hf)));

        let interval = vertex::Interval {
            lower: low,
            upper: high,
        };
        let far = vertex::Vertex::far(interval, (lower, upper), exponent);
        if let Some(fit) =
            vertex::Vertex::near_sides(interval, (lower, upper), super::BoundSides::Both, exponent)
        {
            assert_eq!(fit, far, "{lower} {upper} {exponent} {lw} {lf} {hw} {hf}");
            near += 1;
            within += usize::from(fit == vertex::Fit::Within);
        }
    }
    assert!(near > 10_000 && within > 1_000, "{near} {within}");
}

#[test]
fn zero_of_either_sign_is_on_the_grid_at_zero() {
    let zero = vertex::Interval {
        lower: wide::Wide::ZERO,
        upper: wide::Wide::ZERO,
    };

    assert_eq!(vertex::Vertex::grid(0.0), Some(zero));
    assert_eq!(vertex::Vertex::grid(-0.0), Some(zero));
}

// A narrow LP's vertex is checked only when asked for every vertex, as on a solve whose
// objective exponent was lowered, and then its pass is counted.
#[test]
fn a_narrow_vertex_is_checked_when_every_vertex_is() {
    let mut builder = builder::Builder::new();
    let x = builder.column(fixture::bounds(0, 4)).unwrap();
    let y = builder.column(fixture::bounds(0, 1)).unwrap();
    builder
        .row(fixture::terms([(x, 1), (y, 1)]), fixture::between(1, 2))
        .unwrap();
    let (builder, _) = builder.objective(fixture::terms([(y, 1)])).unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::new(&model);
    assert_eq!(scaling.width(), crate::scale::Width::Narrow);
    // On the slack basis the row's activity is 0, outside [1, 2].
    let state = state::State::slack(&model, &scaling);
    let mut proof = crate::bound::proof::Proof::new();
    let mut counters = crate::counter::Counters::default();

    let by_width = proof
        .confirm(
            &model,
            &scaling,
            &state,
            &mut counters,
            vertex::Scope::ByWidth,
        )
        .unwrap();
    assert_eq!(
        (by_width, counters.touched.passes.recomputed),
        (vertex::Fit::Within, 0)
    );
    let always = proof
        .confirm(
            &model,
            &scaling,
            &state,
            &mut counters,
            vertex::Scope::Always,
        )
        .unwrap();
    assert_eq!(always, vertex::Fit::Outside);
    assert_eq!(counters.touched.passes.recomputed, model.pass().count());
}

#[test]
fn steering_bounds_on_basic_and_free_interior_nonbasic_pass_vertex_check() {
    let mut b = builder::Builder::new();
    let one_sided = b
        .steered(
            crate::model::column::Bounds::new(0, 1_000_000).unwrap(),
            crate::model::column::Steering::of(
                crate::model::column::SideRole::Owned,
                crate::model::column::SideRole::Steering,
            ),
        )
        .unwrap();
    let free = b
        .steered(
            crate::model::column::Bounds::new(-1_000_000, 1_000_000).unwrap(),
            crate::model::column::Steering::of(
                crate::model::column::SideRole::Steering,
                crate::model::column::SideRole::Steering,
            ),
        )
        .unwrap();
    b.row(
        fixture::terms([(one_sided, 1), (free, 1)]),
        crate::model::row::Range::Equal(2_000_000),
    )
    .unwrap();
    let (b, _) = b.objective(fixture::terms([(one_sided, 1)])).unwrap();
    let model = b.build();
    let scaling = scale::Scaling::new(&model);
    let mut state = state::State::slack(&model, &scaling);
    let mut basis = crate::basis::Basis::new(&scaling, crate::policy::SimplexPolicy::default());
    let mut counters = crate::counter::Counters::default();
    let mut pricing = crate::primal::pricing::Pricing::new(
        state.partition().vars(),
        crate::policy::PrimalPricing::Auto,
    );
    let mut adapter =
        crate::primal::acceptance::PricingAdapter::new(&mut pricing, state.partition().vars());
    basis
        .refactor(
            &mut state,
            &scaling,
            &mut counters,
            &mut adapter,
            None,
            None,
        )
        .unwrap();

    let one_var: crate::slot::Var = one_sided.into();
    let free_var: crate::slot::Var = free.into();
    let pos0 = <crate::slot::Position as milp_core::index::Key>::from_slot(0);
    basis.ftran_column(&scaling, one_var).unwrap();
    state
        .placement()
        .pivot(
            pos0,
            one_var,
            basis.workspace().column(),
            crate::state::partition::Status::Lower,
        )
        .unwrap();
    state
        .primal_mut()
        .set(one_var, 2_000_000.0 / scaling.column_factor(one_var))
        .unwrap();
    state.primal_mut().set(free_var, 0.0).unwrap();

    assert_eq!(
        vertex::Vertex::new()
            .check(&model, &scaling, &state)
            .unwrap(),
        vertex::Fit::Within
    );

    // Violating the owned lower bound (`< 0`) must still be rejected as `Fit::Outside`.
    state.primal_mut().set(one_var, -1.0).unwrap();
    assert_eq!(
        vertex::Vertex::new()
            .check(&model, &scaling, &state)
            .unwrap(),
        vertex::Fit::Outside
    );
}

#[test]
fn specialized_vertex_check_matches_reference_grid_across_row_widths() {
    for width in [4_usize, 16, 64] {
        let mut b = builder::Builder::new();
        let mut vars = Vec::with_capacity(width);
        let mut terms = Vec::with_capacity(width);
        for i in 0..width {
            let v = b
                .steered(
                    crate::model::column::Bounds::new(-10_000, 10_000).unwrap(),
                    crate::model::column::Steering::of(
                        crate::model::column::SideRole::Steering,
                        crate::model::column::SideRole::Steering,
                    ),
                )
                .unwrap();
            let coeff = if i % 2 == 0 { 3 } else { -2 };
            vars.push((v, coeff));
            terms.push((v, coeff));
        }
        // Compute exact reference row sum for mix of zero, integer, point, and tiny range values.
        let mut vals = Vec::with_capacity(width);
        let tiny = scale::Scaling::power(-150);
        for i in 0..width {
            let val = match i % 4 {
                0 => 0.0,
                1 => 7.0,
                2 => -3.25,
                _ => tiny,
            };
            vals.push(val);
        }
        let ref_intervals: Vec<_> = vals
            .iter()
            .map(|&v| vertex::Vertex::grid(v).unwrap())
            .collect();
        let mut ref_lo = wide::Wide::ZERO;
        let mut ref_hi = wide::Wide::ZERO;
        for (&(_, coeff), &iv) in vars.iter().zip(ref_intervals.iter()) {
            let c = i128::from(coeff);
            let (from, to) = if c < 0 {
                (iv.upper, iv.lower)
            } else {
                (iv.lower, iv.upper)
            };
            ref_lo = ref_lo
                .checked_add(from.checked_mul_i128(c).unwrap())
                .unwrap();
            ref_hi = ref_hi.checked_add(to.checked_mul_i128(c).unwrap()).unwrap();
        }
        let (whole_lo, _) = ref_lo.split().unwrap();
        let (whole_hi, frac_hi) = ref_hi.split().unwrap();
        let lo_bound = i64::try_from(whole_lo).unwrap();
        let hi_bound = i64::try_from(whole_hi + i128::from(frac_hi > 0)).unwrap();

        b.row(fixture::terms(terms), fixture::between(lo_bound, hi_bound))
            .unwrap();
        let first = vars.first().expect("v0").0;
        let (b, _) = b.objective(fixture::terms([(first, 1)])).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        for (&(var, _), &v) in vars.iter().zip(vals.iter()) {
            let svar: crate::slot::Var = var.into();
            state
                .primal_mut()
                .set(svar, v / scaling.column_factor(svar))
                .unwrap();
        }
        assert_eq!(
            vertex::Vertex::new()
                .check(&model, &scaling, &state)
                .unwrap(),
            vertex::Fit::Within,
            "width={width}"
        );

        // Shifting an integer column so the row exceeds hi_bound by 1 unit must fail.
        let second = vars.get(1).expect("v1").0;
        let s1: crate::slot::Var = second.into();
        state
            .primal_mut()
            .set(
                s1,
                (vals.get(1).copied().unwrap_or(0.0)
                    - ((lo_bound.abs() + hi_bound.abs() + 100) as f64))
                    / scaling.column_factor(s1),
            )
            .unwrap();
        assert_eq!(
            vertex::Vertex::new()
                .check(&model, &scaling, &state)
                .unwrap(),
            vertex::Fit::Outside,
            "width={width}"
        );
    }
}

#[test]
fn near_sides_and_fits_interval_match_far_across_exponents_and_sides() {
    let exponents = [-129, -128, -64, -1, 0, 1, 16, 63, 125, 126];
    let side_cases = [
        super::BoundSides::Both,
        super::BoundSides::LowerOnly,
        super::BoundSides::UpperOnly,
    ];
    let bound_pairs = [(-10_i64, 10_i64), (i64::MIN, i64::MAX), (0, 0)];
    let tiny = scale::Scaling::power(-130);
    let sample_vals = [
        -10.0 - tiny,
        -10.0,
        -10.0 + tiny,
        -1e18,
        0.0,
        10.0 - tiny,
        10.0,
        10.0 + tiny,
        1e18,
    ];
    for &(lower, upper) in &bound_pairs {
        for &exponent in &exponents {
            for &sides in &side_cases {
                for &val in &sample_vals {
                    let Some(iv) = vertex::Vertex::grid(val) else {
                        continue;
                    };
                    let reference = match sides {
                        super::BoundSides::Both => {
                            vertex::Vertex::far(iv, (lower, upper), exponent)
                        }
                        super::BoundSides::LowerOnly | super::BoundSides::UpperOnly => {
                            vertex::Vertex::far_sides(iv, (lower, upper), sides, exponent)
                        }
                        super::BoundSides::None => vertex::Fit::Within,
                    };
                    if let Some(near) =
                        vertex::Vertex::near_sides(iv, (lower, upper), sides, exponent)
                    {
                        assert_eq!(
                            near, reference,
                            "near_sides mismatch: bounds=({lower},{upper}) exp={exponent} sides={sides:?} val={val}"
                        );
                    }
                    assert_eq!(
                        vertex::Vertex::fits_interval((lower, upper), sides, exponent, iv),
                        reference,
                        "fits_interval mismatch: bounds=({lower},{upper}) exp={exponent} sides={sides:?} val={val}"
                    );
                }
            }
        }
    }
}

#[test]
fn activity_handles_mixed_int_point_range_and_overflow_fallback() {
    for width in [6_usize, 18] {
        let mut b = builder::Builder::new();
        let mut terms = Vec::with_capacity(width);
        for i in 0..width {
            let v = b
                .steered(
                    crate::model::column::Bounds::new(-10_000_000, 10_000_000).unwrap(),
                    crate::model::column::Steering::of(
                        crate::model::column::SideRole::Steering,
                        crate::model::column::SideRole::Steering,
                    ),
                )
                .unwrap();
            let coeff = if i % 3 == 0 && i > 0 {
                if (i / 3) % 2 == 1 {
                    5_000_000_000_i64
                } else {
                    -5_000_000_000_i64
                }
            } else if i % 2 == 0 {
                -3
            } else {
                7
            };
            terms.push((v, coeff));
        }
        let tiny = scale::Scaling::power(-140);
        let mut vals = Vec::with_capacity(width);
        for i in 0..width {
            let val = match i {
                0 => 0.0,
                1 => tiny,
                2 => -2.25,
                _ if i % 3 == 0 => 1_000_000.0,
                _ => 11.0,
            };
            vals.push(val);
        }
        let mut ref_lo = wide::Wide::ZERO;
        let mut ref_hi = wide::Wide::ZERO;
        for (&(_, coeff), &v) in terms.iter().zip(vals.iter()) {
            let iv = vertex::Vertex::grid(v).unwrap();
            let c = i128::from(coeff);
            let (from, to) = if c < 0 {
                (iv.upper, iv.lower)
            } else {
                (iv.lower, iv.upper)
            };
            ref_lo = ref_lo
                .checked_add(from.checked_mul_i128(c).unwrap())
                .unwrap();
            ref_hi = ref_hi.checked_add(to.checked_mul_i128(c).unwrap()).unwrap();
        }
        let (whole_lo, _) = ref_lo.split().unwrap();
        let (whole_hi, frac_hi) = ref_hi.split().unwrap();
        let lo_bound = i64::try_from(whole_lo).unwrap();
        let hi_bound = i64::try_from(whole_hi + i128::from(frac_hi > 0)).unwrap();

        let row_terms = terms.clone();
        b.row(
            fixture::terms(row_terms),
            fixture::between(lo_bound, hi_bound),
        )
        .unwrap();
        let first = terms.first().expect("t0").0;
        let (b, _) = b.objective(fixture::terms([(first, 1)])).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        for (&(var, _), &v) in terms.iter().zip(vals.iter()) {
            let svar: crate::slot::Var = var.into();
            state
                .primal_mut()
                .set(svar, v / scaling.column_factor(svar))
                .unwrap();
        }
        assert_eq!(
            vertex::Vertex::new()
                .check(&model, &scaling, &state)
                .unwrap(),
            vertex::Fit::Within
        );
    }

    // Exercise `i128` overflow flushing inside `Vertex::activity` (`ColTag::Int` + fallback).
    let n_large = 5_000_usize;
    let v = vertex::Vertex {
        tags: vec![super::ColTag::Int, super::ColTag::Int, super::ColTag::Point],
        vals: vec![1_i64 << 52, -(1_i64 << 52), 0],
        points: vec![super::DyadicPoint {
            mantissa: (1_u64 << 52) + 1,
            shift: 76,
            negative: false,
        }],
        ranges: Vec::new(),
    };
    let mut vars = Vec::with_capacity(n_large + 1);
    let mut coeffs = Vec::with_capacity(n_large + 1);
    for _ in 0..n_large {
        vars.push(<crate::slot::Var as milp_core::index::Key>::from_slot(0));
        coeffs.push(1_i64 << 62);
    }
    for _ in 0..n_large {
        vars.push(<crate::slot::Var as milp_core::index::Key>::from_slot(1));
        coeffs.push(1_i64 << 62);
    }
    vars.push(<crate::slot::Var as milp_core::index::Key>::from_slot(2));
    coeffs.push(1);
    let act = v.activity((&vars, &coeffs)).unwrap().unwrap();
    let expected_point = wide::Wide::from_u64_shl_signed((1_u64 << 52) + 1, 76, false).unwrap();
    match act {
        super::RowActivity::Interval(iv) => {
            assert_eq!(iv.lower, expected_point);
            assert_eq!(iv.upper, iv.lower);
        }
        super::RowActivity::Split(w, f) => {
            assert_eq!(wide::Wide::from_split(w, f), expected_point);
        }
        super::RowActivity::Whole(_) => panic!("expected Interval or Split due to Point term"),
    }
}

#[test]
fn exact_i64_and_split_accumulation_match_wide_reference() {
    let two_53 = 9_007_199_254_740_992.0_f64;
    assert_eq!(vertex::Vertex::exact_i64(0.0), Some(0));
    assert_eq!(vertex::Vertex::exact_i64(-0.0), Some(0));
    assert_eq!(vertex::Vertex::exact_i64(two_53), Some(1_i64 << 53));
    assert_eq!(vertex::Vertex::exact_i64(-two_53), Some(-(1_i64 << 53)));
    assert_eq!(vertex::Vertex::exact_i64(1.5), None);
    assert_eq!(vertex::Vertex::exact_i64(-1.5), None);
    assert_eq!(vertex::Vertex::exact_i64(f64::NAN), None);
    assert_eq!(vertex::Vertex::exact_i64(f64::INFINITY), None);
    assert_eq!(vertex::Vertex::exact_i64(f64::NEG_INFINITY), None);

    // Borrow/carry across `frac` boundary and mixed `Int` + `Point` returning `Split`.
    let mut v = vertex::Vertex::new();
    v.tags.push(super::ColTag::Int);
    v.vals.push(3);
    for val in [0.75_f64, -1.25_f64, 0.25_f64, scale::Scaling::power(-128)] {
        match vertex::Vertex::grid_classified(val).unwrap() {
            super::ClassifiedGrid::Split { point, .. }
            | super::ClassifiedGrid::Exact { point, .. } => {
                let idx = i64::try_from(v.points.len()).unwrap();
                v.points.push(point);
                v.tags.push(super::ColTag::Point);
                v.vals.push(idx);
            }
            super::ClassifiedGrid::Range(_) => panic!("expected exact dyadic"),
        }
    }
    let vars: Vec<_> = (0..5_u32)
        .map(<crate::slot::Var as milp_core::index::Key>::from_slot)
        .collect();
    let coeffs = [2_i64, -3, -2, 5, -7];
    let act = v.activity((&vars, &coeffs)).unwrap().unwrap();
    let super::RowActivity::Split(w, f) = act else {
        panic!("expected Split row activity");
    };
    let mut expected = wide::Wide::from_i128_shl128(6);
    for (&val, &c) in [0.75_f64, -1.25_f64, 0.25_f64, scale::Scaling::power(-128)]
        .iter()
        .zip(&coeffs[1..])
    {
        let term = vertex::Vertex::grid(val)
            .unwrap()
            .lower
            .checked_mul_i128(i128::from(c))
            .unwrap();
        expected = expected.checked_add(term).unwrap();
    }
    assert_eq!(wide::Wide::from_split(w, f), expected);
}

#[test]
fn activity_dyadic_point_matches_wide_reference_across_scales_and_coeffs() {
    let values = [
        -1.25_f64,
        0.375,
        scale::Scaling::power(-128) * 3.0,
        scale::Scaling::power(-130) * -4.0,
        scale::Scaling::power(-140),
        scale::Scaling::power(200) * 1.5,
        scale::Scaling::power(200) * -1.75,
    ];
    let coeffs = [0_i64, 1, -1, 7, -13, i64::MAX, i64::MIN];
    for &a in &values {
        for &b in &values {
            for &ca in &coeffs {
                for &cb in &coeffs {
                    let mut v = vertex::Vertex::new();
                    let mut expected = Some(super::Interval {
                        lower: wide::Wide::ZERO,
                        upper: wide::Wide::ZERO,
                    });
                    for (val, coeff) in [(a, ca), (b, cb)] {
                        let iv = vertex::Vertex::grid(val).unwrap();
                        let classified = vertex::Vertex::grid_classified(val).unwrap();
                        match classified {
                            super::ClassifiedGrid::Split { point, .. }
                            | super::ClassifiedGrid::Exact { point, .. } => {
                                let idx = i64::try_from(v.points.len()).unwrap();
                                v.points.push(point);
                                v.tags.push(super::ColTag::Point);
                                v.vals.push(idx);
                            }
                            super::ClassifiedGrid::Range(range_iv) => {
                                let idx = i64::try_from(v.ranges.len()).unwrap();
                                v.ranges.push(range_iv);
                                v.tags.push(super::ColTag::Range);
                                v.vals.push(idx);
                            }
                        }
                        if coeff != 0 {
                            let c = i128::from(coeff);
                            let (from, to) = if c < 0 {
                                (iv.upper, iv.lower)
                            } else {
                                (iv.lower, iv.upper)
                            };
                            expected = expected.and_then(|acc| {
                                let f = from.checked_mul_i128(c)?;
                                let t = to.checked_mul_i128(c)?;
                                Some(super::Interval {
                                    lower: acc.lower.checked_add(f)?,
                                    upper: acc.upper.checked_add(t)?,
                                })
                            });
                        }
                    }
                    let vars = [
                        <crate::slot::Var as milp_core::index::Key>::from_slot(0),
                        <crate::slot::Var as milp_core::index::Key>::from_slot(1),
                    ];
                    let row_coeffs = [ca, cb];
                    let got = v
                        .activity((&vars, &row_coeffs))
                        .unwrap()
                        .map(|act| match act {
                            super::RowActivity::Whole(w) => {
                                let wide = wide::Wide::from_i128_shl128(w);
                                super::Interval {
                                    lower: wide,
                                    upper: wide,
                                }
                            }
                            super::RowActivity::Split(w, f) => {
                                let wide = wide::Wide::from_split(w, f);
                                super::Interval {
                                    lower: wide,
                                    upper: wide,
                                }
                            }
                            super::RowActivity::Interval(iv) => iv,
                        });
                    assert_eq!(got, expected, "a={a} ca={ca} b={b} cb={cb}");
                }
            }
        }
    }
}
