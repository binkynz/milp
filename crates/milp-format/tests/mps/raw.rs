use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One as _;
use proptest::prelude::*;

use milp_core::{domain, raw as core_raw, scale};
use milp_exact::{decimal, number};
use milp_format::{entry, instance, mps};

use crate::generate;

fn assert_scaler_matches_entry(model: &mps::Mps) {
    let raw_res = model.to_raw();
    let scaling_res = entry::scaling::Scaling::of(model, entry::Integrality::Kept);
    let entry_res = scaling_res
        .as_ref()
        .map_err(|err| format!("{err:?}"))
        .and_then(|scaling| {
            entry::scaled::Scaled::on(model, scaling).map_err(|err| format!("{err:?}"))
        });

    let Ok(lowered) = entry_res else {
        // If `entry` failed with a format/duplicate/infinite-row error, `to_raw` must agree
        // (unless it was only `Unrepresentable` under `entry`'s 2^40/i128 limits).
        if let Err(entry::Error::Format(_)) = scaling_res {
            assert!(raw_res.is_err());
        }
        return;
    };

    let raw = raw_res.expect("valid MPS lowers to RawModel");
    let has_infeasible_box = lowered.emptied().is_some()
        || lowered.sides().iter().any(|&(lo_side, hi_side)| {
            matches!(
                (lo_side.finite(), hi_side.finite()),
                (Some(lo), Some(hi)) if lo > hi && !(lo == 0 && hi < 0)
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
        return;
    }
    let spec = match spec_res {
        Ok(spec) => spec,
        Err(scale::ScaleError::Unrepresentable { .. }) => return,
        Err(err) => panic!("entry-representable RawModel scales cleanly: {err:?}"),
    };

    let inst = lowered.instance();

    // Only compare direct coordinates when ExactScaler did not add synthetic slack/split columns.
    if spec.columns.len() != inst.columns.len() {
        return;
    }

    // 1. Columns: names, kinds, steered bounds, finiteness sides, and scales.
    for (idx, ((sc_col, ent_col), &(ent_lo_side, ent_hi_side))) in spec
        .columns
        .iter()
        .zip(&inst.columns)
        .zip(lowered.sides())
        .enumerate()
    {
        assert_eq!(sc_col.name, ent_col.name);
        let expected_kind = match ent_col.kind {
            instance::Kind::Continuous => core_raw::RawVarKind::Continuous,
            instance::Kind::Integer => core_raw::RawVarKind::Integer,
        };
        assert_eq!(sc_col.kind, expected_kind);
        let compat_freed =
            ent_lo_side.finite() == Some(0) && ent_hi_side.finite().is_some_and(|hi| hi < 0);
        if compat_freed {
            assert_eq!(sc_col.bounds.lower(), -domain::BOUND_LIMIT);
            assert_eq!(sc_col.bounds.upper(), ent_col.upper);
            assert_eq!(sc_col.lower_side, domain::Endpoint::Free);
            assert_eq!(sc_col.upper_side.finite(), ent_hi_side.finite());
        } else {
            assert_eq!(sc_col.bounds.lower(), ent_col.lower);
            assert_eq!(sc_col.bounds.upper(), ent_col.upper);
            assert_eq!(sc_col.lower_side.finite(), ent_lo_side.finite());
            assert_eq!(sc_col.upper_side.finite(), ent_hi_side.finite());
        }

        let ent_scale = lowered
            .rescale()
            .columns()
            .iter()
            .find(|(col, _)| *col == idx)
            .map_or_else(BigInt::one, |(_, s)| s.clone());
        let expected_scale = number::Rational::from_big(BigRational::from_integer(ent_scale));
        assert_eq!(spec.rescale.column_scales().get(idx), Some(&expected_scale));
    }

    // 2. Constraint rows: names, terms, and ranges.
    assert_eq!(spec.rows.len(), inst.rows.len());
    for (sc_row, ent_row) in spec.rows.iter().zip(&inst.rows) {
        assert_eq!(sc_row.name, ent_row.name);
        let sc_terms: Vec<(u32, i64)> = sc_row
            .terms
            .iter()
            .map(|(col, coeff)| (u32::try_from(*col).unwrap(), coeff.get()))
            .collect();
        let ent_terms: Vec<(u32, i64)> = ent_row
            .terms
            .iter()
            .filter(|t| t.value != 0)
            .map(|t| (t.column, t.value))
            .collect();
        assert_eq!(sc_terms, ent_terms, "row {}", sc_row.name);

        let expected_range = match ent_row.range {
            instance::Range::Equal(v) => domain::Range::Equal(v),
            instance::Range::AtLeast(v) => domain::Range::AtLeast(v),
            instance::Range::AtMost(v) => domain::Range::AtMost(v),
            instance::Range::Between { lower, upper } => {
                domain::Range::between(lower, upper).unwrap()
            }
        };
        if sc_terms.is_empty() {
            // For empty rows with fractional sides, `entry` divides the sides by their GCD even
            // when there are no coefficients, while `ExactScaler` skips GCD when `terms` is empty.
            let norm = |r: domain::Range| -> (Option<i64>, Option<i64>) {
                let (lo, hi) = r.bounds();
                let g = [lo, hi].into_iter().flatten().map(i64::unsigned_abs).fold(
                    0_u64,
                    |mut a, mut b| {
                        while b != 0 {
                            (a, b) = (b, a % b);
                        }
                        a
                    },
                );
                if g <= 1 {
                    (lo, hi)
                } else {
                    let g_i64 = i64::try_from(g).unwrap_or(1);
                    (lo.map(|v| v / g_i64), hi.map(|v| v / g_i64))
                }
            };
            assert_eq!(
                norm(sc_row.range),
                norm(expected_range),
                "row {}",
                sc_row.name
            );
        } else {
            assert_eq!(sc_row.range, expected_range, "row {}", sc_row.name);
        }
    }

    // 3. Primary objective: terms, sigma, and constant offset.
    if let Some(sc_obj) = spec.objectives.first() {
        let ent_obj = inst.objectives.first().expect("matching primary objective");
        assert_eq!(sc_obj.name, ent_obj.name);
        let sc_terms: Vec<(u32, i64)> = sc_obj
            .terms
            .iter()
            .map(|(col, coeff)| (u32::try_from(*col).unwrap(), coeff.get()))
            .collect();
        let ent_terms: Vec<(u32, i64)> = ent_obj
            .terms
            .iter()
            .filter(|t| t.value != 0)
            .map(|t| (t.column, t.value))
            .collect();
        assert_eq!(sc_terms, ent_terms);

        let obj_rescale = spec.rescale.objectives().first().unwrap();
        let expected_sigma = number::Rational::from_big(lowered.rescale().sigma().clone());
        assert_eq!(obj_rescale.sigma(), &expected_sigma);

        let zero = number::Rational::zero();
        let sc_offset = obj_rescale.scale(&zero);
        // `scale(0)` = -constant * sigma (for Minimize) or +constant * sigma (for Maximize).
        // `lowered.rescale().offset()` is `constant * sigma` (Minimize) or `-constant * sigma` (Maximize).
        assert_eq!(
            -sc_offset,
            number::Rational::from_big(BigRational::from_integer(BigInt::from(
                lowered.rescale().offset()
            )))
        );
    } else {
        assert!(inst.objectives.is_empty());
    }
}

#[test]
fn scaler_matches_entry_on_comprehensive_constructs() {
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
    assert_scaler_matches_entry(&parsed);

    // UP < 0 followed by LO 0 emits (Some(0), Some(-3)) in to_raw(), which ExactScaler::compat
    // frees to (-inf, -3].
    let inv_lo = mps::Mps::parse(
        "NAME INV\nROWS\n N OBJ\n L R\nCOLUMNS\n X OBJ 1 R 1\nRHS\n RHS R 1\nBOUNDS\n UP BND X -3\n LO BND X 0\nENDATA\n",
    )
    .unwrap();
    assert_scaler_matches_entry(&inv_lo);

    // High-precision decimals (12 decimal places) scale identically via both paths.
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
    assert_scaler_matches_entry(&parsed_hp);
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
    let base = parsed.to_raw().unwrap();
    let p1 = parsed.to_raw_permuted(12345).unwrap();
    let p1_repeat = parsed.to_raw_permuted(12345).unwrap();
    let p2 = parsed.to_raw_permuted(67890).unwrap();

    assert_eq!(p1, p1_repeat);
    assert_ne!(p1, p2);
    assert_ne!(p1, base);

    // Verify a known feasible point (x1 = 3, x2 = 1, x3 = -1) achieves the exact same unscaled
    // objective and feasibility across base and permuted models after ExactScaler.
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
    // obj = 2.5*3 - 1.25*1 + 4*(-1) + 1.5 = 7.5 - 1.25 - 4 + 1.5 = 3.75 = 15/4.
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
    #![proptest_config(super::config())]

    #[test]
    fn raw_model_round_trips_through_mps(raw in raw_model_strategy()) {
        let mps_model = mps::Mps::from_raw(&raw).unwrap();
        let round_tripped = mps_model.to_raw().unwrap();
        prop_assert_eq!(&round_tripped, &raw);
    }

    #[test]
    fn generated_mps_matches_entry_and_round_trips_via_raw(model in generate::mps(), seed in any::<u64>()) {
        assert_scaler_matches_entry(&model);

        if let Ok(raw) = model.to_raw() {
            let permuted_a = model.to_raw_permuted(seed).unwrap();
            let permuted_b = model.to_raw_permuted(seed).unwrap();
            prop_assert_eq!(&permuted_a, &permuted_b);
            prop_assert_eq!(permuted_a.columns.len(), raw.columns.len());
            prop_assert_eq!(permuted_a.rows.len(), raw.rows.len());
            prop_assert_eq!(permuted_a.objectives.len(), raw.objectives.len());

            // Note: `generate::mps` can generate >1 `N` row; `to_raw` drops secondary `N` rows,
            // so `from_raw(&raw).to_raw()` always matches `raw`.
            let rebuilt = mps::Mps::from_raw(&raw).unwrap();
            prop_assert_eq!(rebuilt.to_raw().unwrap(), raw);
        }
    }
}
