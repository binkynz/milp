#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use proptest::prelude::*;
use proptest::test_runner::{Config, FileFailurePersistence, RngSeed};

use milp_core::{raw as core_raw, scale};
use milp_exact::{decimal, number};
use milp_format::mps;

const SEED: u64 = 0x5EED_0000_0000_001F;

fn config() -> Config {
    Config {
        cases: std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|cases| cases.parse().ok())
            .unwrap_or(128),
        rng_seed: RngSeed::Fixed(SEED),
        failure_persistence: Some(Box::new(FileFailurePersistence::WithSource("regressions"))),
        source_file: Some(file!()),
        ..Config::default()
    }
}

fn assert_scales_compat_cleanly(model: &mps::Mps) {
    let raw = mps::to_raw(model).expect("valid MPS lowers to RawModel");
    let has_infeasible_box = raw.columns.iter().any(|col| {
        matches!(
            (col.bounds.lower(), col.bounds.upper()),
            (Some(lo), Some(hi))
                if lo.rational() > hi.rational() && !(lo.is_zero() && hi.is_negative())
        )
    });
    let spec_res =
        scale::ExactScaler::new(scale::ScalePolicy::Compat(scale::CompatPolicy::standard()))
            .scale(&raw, None);

    if has_infeasible_box {
        assert!(
            matches!(spec_res, Err(scale::ScaleError::TriviallyInfeasible { .. })),
            "expected TriviallyInfeasible, got {spec_res:?}"
        );
    } else {
        let spec = spec_res.expect("comprehensive RawModel scales cleanly under CompatPolicy");
        assert!(spec.columns.len() >= raw.columns.len());
        assert_eq!(spec.rows.len(), raw.rows.len());
        assert_eq!(spec.objectives.len(), raw.objectives.len());
    }
}

#[test]
fn scaler_handles_comprehensive_mps_constructs() {
    let text = "\
NAME          EQUIV
OBJSENSE
    MAX
ROWS
 N  OBJ
 N  EXTRA_N
 E  R_EQ
 E  R_EQ_POS
 E  R_EQ_NEG
 L  R_LE
 G  R_GE
COLUMNS
    X_FREE    OBJ       0.25   EXTRA_N   5.0    R_EQ      1.5
    X_FREE    R_EQ_POS  2.0    R_LE      0.0
    X_NEGLO   OBJ       -1.5   R_EQ_NEG  3.0    R_GE      -0.25
    MARK0000  'MARKER'         'INTORG'
    X_INT     OBJ       4      R_LE      1.25   R_GE      2.5
    MARK0001  'MARKER'         'INTEND'
    X_BIN     OBJ       0.125  R_EQ      -1     R_EQ_POS  1
    X_LIUI    R_EQ_NEG  1      R_LE      2
    X_FX      R_GE      1
    X_PLMI    R_EQ      2
RHS
    RHS1      OBJ       10.0   EXTRA_N   99.0   R_EQ      7.0
    RHS1      OBJ       -3.5   R_EQ      8.0
    RHS1      R_EQ_POS  1.0    R_EQ_NEG  5.0
    RHS1      R_LE      12.0   R_GE      -4.0
RANGES
    RNG1      R_EQ_POS  2.5
    RNG1      R_EQ_NEG  -1.5
    RNG1      R_LE      -3.0
    RNG1      R_GE      6.5
BOUNDS
 FR BND       X_FREE
 UP BND       X_NEGLO   -2.5
 UP BND       X_INT     5
 BV BND       X_BIN
 LI BND       X_LIUI    -3
 UI BND       X_LIUI    4
 FX BND       X_FX      7.25
 MI BND       X_PLMI
 PL BND       X_PLMI
ENDATA
";
    let parsed = mps::Mps::parse(text).unwrap();
    assert_scales_compat_cleanly(&parsed);

    let inv_lo = mps::Mps::parse(
        "NAME INV\nROWS\n N OBJ\n L R\nCOLUMNS\n X OBJ 1 R 1\nRHS\n RHS R 1\nBOUNDS\n UP BND X -3\n LO BND X 0\nENDATA\n",
    )
    .unwrap();
    assert_scales_compat_cleanly(&inv_lo);

    let high_prec = "\
NAME          HIGHPREC
ROWS
 N  OBJ
 L  R1
COLUMNS
    X1        OBJ       0.000000000125  R1  0.00000000025
    X2        OBJ       1.5             R1  0.375
RHS
    RHS1      R1        1.125
BOUNDS
 LO BND       X1        0.0000000005
 UP BND       X1        2.0
 UP BND       X2        4.0
ENDATA
";
    let parsed_hp = mps::Mps::parse(high_prec).unwrap();
    assert_scales_compat_cleanly(&parsed_hp);
}

#[test]
fn permuted_raw_model_preserves_scaled_semantics() {
    let text = "\
NAME          PERM_TEST
OBJSENSE
    MAX
ROWS
 N  OBJ
 E  R1
 L  R2
 G  R3
COLUMNS
    X1        OBJ       2.5    R1        1.0    R2        0.5
    MARK0000  'MARKER'         'INTORG'
    X2        OBJ       -1.25  R1        2.0    R3        3.0
    MARK0001  'MARKER'         'INTEND'
    X3        OBJ       4.0    R2        -1.0   R3        1.5
RHS
    RHS       OBJ       -1.5   R1        5.0    R2        6.0    R3  2.0
RANGES
    RNG       R2        2.0
BOUNDS
 FR BND       X1
 BV BND       X2
 UP BND       X3        -1.0
ENDATA
";
    let parsed = mps::Mps::parse(text).unwrap();
    let base = mps::to_raw(&parsed).unwrap();
    let p1 = mps::to_raw_permuted(&parsed, 12345).unwrap();
    let p1_repeat = mps::to_raw_permuted(&parsed, 12345).unwrap();
    let p2 = mps::to_raw_permuted(&parsed, 67890).unwrap();

    assert_eq!(p1, p1_repeat);
    assert_ne!(p1, p2);
    assert_ne!(p1, base);

    let base_spec = scale::ExactScaler::exact().scale(&base, None).unwrap();
    let perm_spec = scale::ExactScaler::exact().scale(&p1, None).unwrap();

    let eval_pt = |spec: &scale::ScaledSpec, values: &[(&str, number::Rational)]| {
        let orig_vec: Vec<number::Rational> = spec
            .columns
            .iter()
            .filter(|c| matches!(c.role, scale::ColumnRole::Original(_)))
            .map(|c| {
                values
                    .iter()
                    .find(|(name, _)| *name == c.name)
                    .map(|(_, v)| v.clone())
                    .unwrap()
            })
            .collect();
        let scaled_vec = spec.rescale.scale_primal(&orig_vec).unwrap();
        let obj = spec.objectives.first().unwrap();
        let scaled_obj = obj
            .terms
            .iter()
            .map(|(c, coeff)| scaled_vec.get(*c).unwrap() * number::Rational::from(coeff.get()))
            .fold(number::Rational::zero(), |acc, t| acc + t);

        spec.rescale.unscale_objective(0, &scaled_obj).unwrap()
    };

    let point = [
        ("X1", number::Rational::from(3)),
        ("X2", number::Rational::one()),
        ("X3", number::Rational::from(-1)),
    ];
    let base_val = eval_pt(&base_spec, &point);
    let perm_val = eval_pt(&perm_spec, &point);
    assert_eq!(base_val, perm_val);
    assert_eq!(base_val, number::Rational::new(15, 4).unwrap());
}

fn decimal_strategy() -> BoxedStrategy<decimal::Decimal> {
    (prop_oneof![-999i64..=999, -99_999i64..=99_999], -4i32..=2)
        .prop_map(|(mantissa, places)| decimal::Decimal::integer(mantissa).shifted(places).unwrap())
        .boxed()
}

fn raw_model_strategy() -> BoxedStrategy<core_raw::RawModel> {
    (0usize..=4, 0usize..=4, 0usize..=1)
        .prop_flat_map(|(ncols, nrows, nobjs)| {
            let bounds = prop_oneof![
                Just(core_raw::RawBounds::free()),
                Just(core_raw::RawBounds::nonnegative()),
                Just(core_raw::RawBounds::binary()),
                decimal_strategy().prop_map(core_raw::RawBounds::fixed),
                (decimal_strategy(), decimal_strategy()).prop_map(|(a, b)| {
                    if a.rational() <= b.rational() {
                        core_raw::RawBounds::new(Some(a), Some(b))
                    } else {
                        core_raw::RawBounds::new(Some(b), Some(a))
                    }
                }),
                decimal_strategy().prop_map(|lo| core_raw::RawBounds::new(Some(lo), None)),
                decimal_strategy().prop_map(|hi| core_raw::RawBounds::new(None, Some(hi))),
                (-99i64..=-1).prop_map(|neg| core_raw::RawBounds::new(
                    Some(decimal::Decimal::integer(0)),
                    Some(decimal::Decimal::integer(neg))
                )),
            ];
            let var_kind = prop_oneof![
                Just(core_raw::RawVarKind::Continuous),
                Just(core_raw::RawVarKind::Integer),
            ];
            let cols = prop::collection::vec((var_kind, bounds), ncols);
            let row_terms = prop::collection::vec(prop::option::of(decimal_strategy()), ncols);
            let row_sides = prop_oneof![
                decimal_strategy().prop_map(|v| (Some(v.clone()), Some(v))),
                decimal_strategy().prop_map(|v| (Some(v), None)),
                decimal_strategy().prop_map(|v| (None, Some(v))),
                (decimal_strategy(), decimal_strategy()).prop_map(|(a, b)| {
                    if a.rational() <= b.rational() {
                        (Some(a), Some(b))
                    } else {
                        (Some(b), Some(a))
                    }
                }),
            ];
            let rows = prop::collection::vec((row_terms, row_sides), nrows);
            let sense = prop_oneof![
                Just(core_raw::RawSense::Minimize),
                Just(core_raw::RawSense::Maximize),
            ];
            let obj_terms = prop::collection::vec(prop::option::of(decimal_strategy()), ncols);
            let objs = prop::collection::vec((sense, obj_terms, decimal_strategy()), nobjs);

            (cols, rows, objs)
        })
        .prop_map(|(cols, rows, objs)| {
            let columns: Vec<core_raw::RawColumn> = cols
                .into_iter()
                .enumerate()
                .map(|(i, (kind, bounds))| core_raw::RawColumn::new(format!("c{i}"), kind, bounds))
                .collect();
            let raw_rows: Vec<core_raw::RawRow> = rows
                .into_iter()
                .enumerate()
                .map(|(i, (coeffs, (lo, hi)))| {
                    let terms = coeffs
                        .into_iter()
                        .enumerate()
                        .filter_map(|(c, v)| v.filter(|d| !d.is_zero()).map(|d| (c, d)))
                        .collect();
                    core_raw::RawRow::new(format!("r{i}"), terms, lo, hi).unwrap()
                })
                .collect();
            let raw_objs: Vec<core_raw::RawObjective> = objs
                .into_iter()
                .enumerate()
                .map(|(i, (sense, coeffs, constant))| {
                    let terms = coeffs
                        .into_iter()
                        .enumerate()
                        .filter_map(|(c, v)| v.filter(|d| !d.is_zero()).map(|d| (c, d)))
                        .collect();
                    core_raw::RawObjective::new(format!("o{i}"), sense, terms, constant)
                })
                .collect();

            core_raw::RawModel::new("prop", columns, raw_rows, raw_objs).unwrap()
        })
        .boxed()
}

proptest! {
    #![proptest_config(config())]

    #[test]
    fn raw_model_round_trips_through_mps(raw in raw_model_strategy(), seed in any::<u64>()) {
        let mps_model = mps::from_raw(&raw).unwrap();
        let round_tripped = mps::to_raw(&mps_model).unwrap();
        prop_assert_eq!(&round_tripped, &raw);

        let permuted_a = mps::to_raw_permuted(&mps_model, seed).unwrap();
        let permuted_b = mps::to_raw_permuted(&mps_model, seed).unwrap();
        prop_assert_eq!(&permuted_a, &permuted_b);
        prop_assert_eq!(permuted_a.columns.len(), raw.columns.len());
        prop_assert_eq!(permuted_a.rows.len(), raw.rows.len());
        prop_assert_eq!(permuted_a.objectives.len(), raw.objectives.len());
    }
}
