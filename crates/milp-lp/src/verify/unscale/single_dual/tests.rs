#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use num_traits::{One as _, Zero as _};
use proptest::prelude::*;

use milp_core::scale as core_scale;
use milp_exact::number;

use crate::verify::{dual, unscale};

fn big(v: i128) -> num_bigint::BigInt {
    num_bigint::BigInt::from(v)
}

fn shared_den() -> num_bigint::BigInt {
    ((num_bigint::BigInt::one() << 127_u32) - 1_i32) * 1_152_i32
}

fn mirror_rows(terms: &[Vec<(usize, i64)>], scales: &[number::Rational]) -> Vec<crate::MirrorRow> {
    terms
        .iter()
        .zip(scales)
        .map(|(t, s)| crate::MirrorRow {
            terms: t.clone(),
            range: None,
            scale: s.clone(),
        })
        .collect()
}

/// `rc_num_j = c_j D - sum_r a_rj y_num_r`, matching the exact dual verifier.
fn rc_numerators(
    rows: &[crate::MirrorRow],
    y_nums: &[num_bigint::BigInt],
    costs: &[i64],
    den: &num_bigint::BigInt,
) -> Vec<num_bigint::BigInt> {
    let mut out: Vec<num_bigint::BigInt> = costs.iter().map(|&c| den * c).collect();
    for (row, y) in rows.iter().zip(y_nums) {
        for &(c_idx, coeff) in &row.terms {
            out[c_idx] -= y * coeff;
        }
    }
    out
}

/// Independent reference: `num / den * scale * sign / sigma` reduced by `num-rational`.
fn reference(
    num: &num_bigint::BigInt,
    den: &num_bigint::BigInt,
    scale: &number::Rational,
    sign: i128,
    sigma: &number::Rational,
) -> num_rational::BigRational {
    num_rational::BigRational::new(num.clone(), den.clone())
        * scale.to_big_rational()
        * num_rational::BigRational::from_integer(big(sign))
        / sigma.to_big_rational()
}

fn assert_canonical_eq(got: &number::Rational, expected: &num_rational::BigRational, label: &str) {
    let g = got.to_big_rational();
    assert_eq!(g.numer(), expected.numer(), "{label} numer");
    assert_eq!(g.denom(), expected.denom(), "{label} denom");
    assert_eq!(
        got,
        &number::Rational::from_big(expected.clone()),
        "{label} repr"
    );
}

struct Case {
    terms: Vec<Vec<(usize, i64)>>,
    row_scales: Vec<number::Rational>,
    col_scales: Vec<number::Rational>,
    y_nums: Vec<num_bigint::BigInt>,
    costs: Vec<i64>,
    sense: crate::LpSense,
    sigma: number::Rational,
}

fn check_case(case: &Case) {
    let den = shared_den();
    let rows = mirror_rows(&case.terms, &case.row_scales);
    let rc_nums = rc_numerators(&rows, &case.y_nums, &case.costs, &den);
    let cols = case.costs.len();
    let duals = dual::DeferredDuals::Big {
        y_nonbasic: case
            .y_nums
            .iter()
            .enumerate()
            .filter(|(_, y)| !y.is_zero())
            .map(|(r, y)| (r, y.clone()))
            .collect(),
        rc_nums: rc_nums
            .iter()
            .map(|n| {
                if n.is_zero() {
                    dual::RcEntry::Zero
                } else {
                    dual::RcEntry::Scaled(n.clone())
                }
            })
            .collect(),
        y_den: den.clone(),
    };
    let primal = unscale::DeferredPrimal::Small {
        nonbasic_vals: vec![0; cols],
        col_to_basic: vec![u32::MAX; cols],
        x_b_nums: Vec::new(),
        objective_min_num: 0,
        x_den: 1,
    };
    let rescale = core_scale::ObjectiveRescale::new(
        case.sense.to_raw(),
        case.sigma.clone(),
        number::Rational::zero(),
    );
    let got = unscale::unscale_and_reduce_basis(
        primal,
        duals,
        case.sense,
        &rescale,
        &rows,
        &case.col_scales,
    )
    .unwrap();
    let sign = match case.sense {
        crate::LpSense::Minimize => 1,
        crate::LpSense::Maximize => -1,
    };
    for (r, (y, row)) in case.y_nums.iter().zip(&rows).enumerate() {
        let expected = reference(y, &den, &row.scale, sign, &case.sigma);
        assert_canonical_eq(&got.duals[r], &expected, &format!("dual[{r}]"));
    }
    for (j, (n, cs)) in rc_nums.iter().zip(&case.col_scales).enumerate() {
        let expected = reference(n, &den, cs, sign, &case.sigma);
        assert_canonical_eq(&got.reduced_costs[j], &expected, &format!("rc[{j}]"));
    }
}

fn odd_numerators() -> Vec<num_bigint::BigInt> {
    let den = shared_den();
    vec![
        (&den / 1_152_i32) * 7_i32 + 3_i32,
        den.clone() * 4_i32,
        big(0),
        (&den / 9_i32) * -5_i32 + 11_i32,
    ]
}

#[test]
fn single_dual_columns_match_reference_bit_for_bit() {
    let row_scales = vec![
        number::Rational::from(1_i128),
        number::Rational::new(2, 3).unwrap(),
        number::Rational::from(4_i128),
        number::Rational::new(5, 8).unwrap(),
    ];
    // Column 0: one non-integral row (0). Column 1: non-integral row 0 twice plus integral row 1.
    // Column 2: two non-integral rows (0 and 3). Column 3: only the integral row 1.
    // Column 4: non-integral row 3 with a coefficient sharing factors with its denominator.
    let terms = vec![
        vec![(0, 3), (1, 2), (1, 4), (2, -1)],
        vec![(1, -7), (3, 5)],
        vec![(4, 2)],
        vec![(2, 6), (4, -12)],
    ];
    for sense in [crate::LpSense::Minimize, crate::LpSense::Maximize] {
        for sigma in [
            number::Rational::from(1_i128),
            number::Rational::new(4, 9).unwrap(),
        ] {
            check_case(&Case {
                terms: terms.clone(),
                row_scales: row_scales.clone(),
                col_scales: vec![
                    number::Rational::from(1_i128),
                    number::Rational::new(3, 7).unwrap(),
                    number::Rational::from(2_i128),
                    number::Rational::new(9, 2).unwrap(),
                    number::Rational::from(1_i128),
                ],
                y_nums: odd_numerators(),
                costs: vec![5, -3, 0, 8, 1],
                sense,
                sigma,
            });
        }
    }
}

#[test]
fn links_certify_single_dual_columns_and_reject_forged_numerators() {
    let den = shared_den();
    let row_scales = vec![number::Rational::from(1_i128); 4];
    let terms = vec![
        vec![(0, 3), (1, 2)],
        vec![(1, -7), (3, 5)],
        vec![(4, 2)],
        vec![(2, 6)],
    ];
    let rows = mirror_rows(&terms, &row_scales);
    let y_nums = odd_numerators();
    let costs = [5, -3, 0, 8, 1];
    let rc_nums = rc_numerators(&rows, &y_nums, &costs, &den);
    let one = number::Rational::one();
    let out_duals: Vec<number::Rational> = y_nums
        .iter()
        .map(|y| number::Rational::from_bigint_parts(y.clone(), den.clone()).unwrap())
        .collect();
    let links = super::Links::build(&rows, &out_duals, costs.len(), &one);
    let y_num = |row: usize| y_nums.get(row);

    let pinned = links
        .reduce(0, &rc_nums[0], &den, y_num, &one, &one)
        .expect("column 0 meets only row 0");
    assert_canonical_eq(
        &pinned,
        &num_rational::BigRational::new(rc_nums[0].clone(), den.clone()),
        "rc[0]",
    );
    assert!(
        links
            .reduce(2, &rc_nums[2], &den, y_num, &one, &one)
            .is_some()
    );
    assert!(
        links
            .reduce(3, &rc_nums[3], &den, y_num, &one, &one)
            .is_none(),
        "column 3 meets only the integral dual row"
    );
    let forged = &rc_nums[0] + 1_i32;
    assert!(
        links.reduce(0, &forged, &den, y_num, &one, &one).is_none(),
        "a numerator off by one must fail the certificate"
    );
}

#[test]
fn pinned_rc_divides_out_shared_word_factor() {
    // y = 7/12, k = 3, coeff = -8: rc = 3 + 8 * 7/12 = 92/12 = 23/3.
    let y = num_rational::BigRational::new(big(7), big(12));
    let rc = super::pinned_rc(&big(3), -8, &y).unwrap();
    assert_eq!(rc, number::Rational::new(23, 3).unwrap());
    // y = -5/9, k = 0, coeff = 9: rc = 5 (integral).
    let y = num_rational::BigRational::new(big(-5), big(9));
    assert_eq!(
        super::pinned_rc(&big(0), 9, &y).unwrap(),
        number::Rational::from(5_i128)
    );
    assert!(super::pinned_rc(&big(1), 0, &y).is_none());
}

fn scale_strategy() -> impl Strategy<Value = number::Rational> {
    prop_oneof![
        Just(number::Rational::from(1_i128)),
        Just(number::Rational::from(2_i128)),
        Just(number::Rational::new(1, 3).unwrap()),
        Just(number::Rational::new(5, 4).unwrap()),
    ]
}

fn numerator_strategy() -> impl Strategy<Value = num_bigint::BigInt> {
    let den = shared_den();
    prop_oneof![
        Just(big(0)),
        (-4_i64..=4).prop_map({
            let den = den.clone();
            move |m| &den * m
        }),
        (any::<i128>(), 1_u32..=1_152).prop_map(move |(v, part)| (&den / part) * 3_i32 + v),
    ]
}

proptest! {
    #[test]
    fn prop_single_dual_reduced_costs_match_reference(
        y_nums in prop::collection::vec(numerator_strategy(), 1..6),
        raw_terms in prop::collection::vec(
            prop::collection::vec((0_usize..6, -6_i64..=6), 0..5),
            6,
        ),
        row_scales in prop::collection::vec(scale_strategy(), 6),
        col_scales in prop::collection::vec(scale_strategy(), 6),
        costs in prop::collection::vec(-9_i64..=9, 6),
        maximize in any::<bool>(),
        sigma in prop_oneof![
            Just(number::Rational::from(1_i128)),
            Just(number::Rational::new(4, 9).unwrap()),
        ],
    ) {
        let r_count = y_nums.len();
        check_case(&Case {
            terms: raw_terms.into_iter().take(r_count).collect(),
            row_scales: row_scales.into_iter().take(r_count).collect(),
            col_scales,
            y_nums,
            costs,
            sense: if maximize { crate::LpSense::Maximize } else { crate::LpSense::Minimize },
            sigma,
        });
    }
}
