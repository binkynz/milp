//! Direct conversion between [`mps::Mps`] and [`core_raw::RawModel`].
//!
//! Translates MPS rows, columns, bounds, right-hand sides, ranges, `INTORG`/`INTEND` integrality
//! markers, `OBJSENSE`, and objective constants into unscaled exact-decimal [`core_raw::RawModel`]
//! coordinates, provides deterministic row/column permutation via [`clock::DeterministicRng`], and
//! reconstructs canonical [`mps::Mps`] models from validated single-objective [`core_raw::RawModel`]
//! inputs.

use std::collections::BTreeSet;

use milp_core::{clock, raw as core_raw};
use milp_exact::decimal;

use crate::mps::lowering::threshold;
use crate::{instance, mps};

pub(super) fn to_raw(model: &mps::Mps) -> Result<core_raw::RawModel, mps::Error> {
    validate_column_entries(model)?;

    let boxes = model.boxes()?;
    let kinds = model.kinds();
    let sides = model.sides()?;

    let columns: Vec<core_raw::RawColumn> = model
        .columns()
        .iter()
        .zip(boxes)
        .zip(kinds)
        .map(|((column, (lower, upper)), kind)| {
            let var_kind = match kind {
                instance::Kind::Continuous => core_raw::RawVarKind::Continuous,
                instance::Kind::Integer => core_raw::RawVarKind::Integer,
            };

            core_raw::RawColumn::new(
                column.name.clone(),
                var_kind,
                core_raw::RawBounds::new(lower, upper),
            )
        })
        .collect();

    let objective_row = model.objective();
    let ranged: BTreeSet<usize> = model.ranges().iter().map(|entry| entry.row).collect();
    let mut row_slot: Vec<Option<usize>> = vec![None; model.rows().len()];
    let mut constraint_meta = Vec::new();

    for (index, (row, (lower, upper))) in model.rows().iter().zip(sides).enumerate() {
        if row.kind == mps::Kind::Free {
            continue;
        }
        let is_ranged = ranged.contains(&index);
        let finite = match (&lower, &upper) {
            (Some(_), Some(_)) => true,
            (Some(_), None) | (None, Some(_)) => !is_ranged,
            (None, None) => false,
        };
        if !finite {
            return Err(mps::Error::InfiniteRow {
                row: row.name.clone(),
            });
        }
        if let Some(slot) = row_slot.get_mut(index) {
            *slot = Some(constraint_meta.len());
        }
        constraint_meta.push((row.name.as_str(), lower, upper));
    }

    let mut row_terms: Vec<Vec<(usize, decimal::Decimal)>> =
        vec![Vec::new(); constraint_meta.len()];
    let mut obj_terms: Vec<(usize, decimal::Decimal)> = Vec::new();

    for (col_idx, column) in model.columns().iter().enumerate() {
        for entry in column.entries.iter().filter(|entry| !entry.value.is_zero()) {
            if Some(entry.row) == objective_row {
                obj_terms.push((col_idx, entry.value.clone()));
            } else if let Some(Some(slot)) = row_slot.get(entry.row)
                && let Some(terms) = row_terms.get_mut(*slot)
            {
                terms.push((col_idx, entry.value.clone()));
            }
        }
    }

    let rows = constraint_meta
        .into_iter()
        .zip(row_terms)
        .map(|((name, lower, upper), terms)| core_raw::RawRow::new(name, terms, lower, upper))
        .collect::<Result<Vec<_>, _>>()?;

    let objectives = match objective_row.and_then(|index| model.rows().get(index)) {
        Some(obj_row) => {
            let sense = match model.sense() {
                mps::Sense::Minimise => core_raw::RawSense::Minimize,
                mps::Sense::Maximise => core_raw::RawSense::Maximize,
            };

            vec![core_raw::RawObjective::new(
                obj_row.name.clone(),
                sense,
                obj_terms,
                model.constant(),
            )]
        }
        None => Vec::new(),
    };

    Ok(core_raw::RawModel::new(
        model.name().to_owned(),
        columns,
        rows,
        objectives,
    )?)
}

pub(super) fn to_raw_permuted(
    model: &mps::Mps,
    seed: u64,
) -> Result<core_raw::RawModel, mps::Error> {
    let raw = to_raw(model)?;
    let mut rng = clock::DeterministicRng::new(seed, 0, 0, clock::WorkerId::MAIN);

    let mut new_to_old_row: Vec<usize> = (0..raw.rows.len()).collect();
    shuffle(&mut rng, &mut new_to_old_row);

    let mut new_to_old_col: Vec<usize> = (0..raw.columns.len()).collect();
    shuffle(&mut rng, &mut new_to_old_col);

    let mut old_to_new_col = vec![0_usize; raw.columns.len()];
    for (new_idx, &old_idx) in new_to_old_col.iter().enumerate() {
        if let Some(slot) = old_to_new_col.get_mut(old_idx) {
            *slot = new_idx;
        }
    }

    let columns = new_to_old_col
        .iter()
        .filter_map(|&old_idx| raw.columns.get(old_idx).cloned())
        .collect();

    let rows = new_to_old_row
        .iter()
        .filter_map(|&old_idx| raw.rows.get(old_idx))
        .map(|row| {
            let terms = remap_and_sort_terms(&row.terms, &old_to_new_col);

            core_raw::RawRow::new(
                row.name.clone(),
                terms,
                row.lower.clone(),
                row.upper.clone(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;

    let objectives = raw
        .objectives
        .into_iter()
        .map(|obj| {
            let terms = remap_and_sort_terms(&obj.terms, &old_to_new_col);

            core_raw::RawObjective::new(obj.name, obj.sense, terms, obj.constant)
        })
        .collect();

    Ok(core_raw::RawModel::new(
        raw.name, columns, rows, objectives,
    )?)
}

pub(super) fn from_raw(raw: &core_raw::RawModel) -> Result<mps::Mps, mps::Error> {
    raw.validate()?;
    if raw.objectives.len() > 1 {
        return Err(mps::Error::MultipleObjectives {
            count: raw.objectives.len(),
        });
    }

    let primary_obj = raw.objectives.first();
    let sense = match primary_obj.map(|obj| obj.sense) {
        Some(core_raw::RawSense::Maximize) => mps::Sense::Maximise,
        Some(core_raw::RawSense::Minimize) | None => mps::Sense::Minimise,
    };

    let offset = raw.objectives.len();
    let mut rows = Vec::with_capacity(offset.saturating_add(raw.rows.len()));
    let mut rhs = Vec::new();
    let mut ranges = Vec::new();
    let mut max_magnitude: Option<decimal::Decimal> = None;

    if let Some(obj) = primary_obj {
        rows.push(mps::Row {
            name: obj.name.clone(),
            kind: mps::Kind::Free,
        });
        if !obj.constant.is_zero() {
            rhs.push(mps::Entry {
                row: 0,
                value: obj.constant.negated(),
            });
        }
    }

    let mut col_entries: Vec<Vec<mps::Entry>> = vec![Vec::new(); raw.columns.len()];
    if let Some(obj) = primary_obj {
        push_row_entries(0, &obj.terms, &mut col_entries);
    }

    for (index, row) in raw.rows.iter().enumerate() {
        let row_idx = offset.saturating_add(index);
        let (kind, side, range) = match (&row.lower, &row.upper) {
            (Some(lo), Some(hi)) if lo == hi => (mps::Kind::Equal, Some(lo.clone()), None),
            (Some(lo), Some(hi)) => {
                let width = hi.add(&lo.negated())?;
                (mps::Kind::Greater, Some(lo.clone()), Some(width))
            }
            (Some(lo), None) => (mps::Kind::Greater, Some(lo.clone()), None),
            (None, Some(hi)) => (mps::Kind::Less, Some(hi.clone()), None),
            (None, None) => {
                return Err(mps::Error::InfiniteRow {
                    row: row.name.clone(),
                });
            }
        };

        for value in [row.lower.as_ref(), row.upper.as_ref(), range.as_ref()]
            .into_iter()
            .flatten()
        {
            track_max_magnitude(&mut max_magnitude, value);
        }

        rows.push(mps::Row {
            name: row.name.clone(),
            kind,
        });
        if let Some(side) = side
            && !side.is_zero()
        {
            rhs.push(mps::Entry {
                row: row_idx,
                value: side,
            });
        }
        if let Some(range) = range
            && !range.is_zero()
        {
            ranges.push(mps::Entry {
                row: row_idx,
                value: range,
            });
        }

        push_row_entries(row_idx, &row.terms, &mut col_entries);
    }

    let mut bounds = Vec::new();
    let mut columns = Vec::with_capacity(raw.columns.len());
    for (col_idx, (col, entries)) in raw.columns.iter().zip(col_entries).enumerate() {
        let kind = match col.kind {
            core_raw::RawVarKind::Continuous => instance::Kind::Continuous,
            core_raw::RawVarKind::Integer => instance::Kind::Integer,
        };
        columns.push(mps::Column {
            name: col.name.clone(),
            kind,
            entries,
        });

        let lower = col.bounds.lower().cloned();
        let upper = col.bounds.upper().cloned();
        for bound_val in [&lower, &upper].into_iter().flatten() {
            track_max_magnitude(&mut max_magnitude, bound_val);
        }

        match (lower, upper) {
            (Some(lo), Some(hi)) if lo.is_zero() && hi.is_negative() => {
                // Emitting UP before LO 0 preserves `(Some(0), Some(neg))` in `Mps::boxes()`.
                bounds.push(mps::Bound {
                    column: col_idx,
                    kind: mps::Limit::Upper,
                    value: Some(hi),
                });
                bounds.push(mps::Bound {
                    column: col_idx,
                    kind: mps::Limit::Lower,
                    value: Some(lo),
                });
            }
            (lo, hi) => bounds.extend(mps::Bound::boxing(col_idx, lo, hi)),
        }
    }

    let mps_model = mps::Mps::new(
        raw.name.clone(),
        sense,
        mps::Sections::new(rows, columns, rhs, ranges, bounds),
    );
    let default_threshold = threshold::Threshold::new(mps_model.infinity());
    let custom_infinity = match max_magnitude {
        Some(ref max_val) if default_threshold.reaches(max_val) => {
            Some(max_val.add(&decimal::Decimal::integer(1))?)
        }
        _ => None,
    };

    Ok(match custom_infinity {
        Some(infinity) => mps_model.with_infinity(infinity),
        None => mps_model,
    })
}

fn validate_column_entries(model: &mps::Mps) -> Result<(), mps::Error> {
    let row_count = model.rows().len();
    for column in model.columns() {
        let mut seen_rows = BTreeSet::new();
        for entry in &column.entries {
            if entry.row >= row_count {
                return Err(mps::Error::Dangling {
                    what: "row",
                    index: entry.row,
                });
            }
            if !entry.value.is_zero() && !seen_rows.insert(entry.row) {
                return Err(mps::Error::DuplicateEntry {
                    column: column.name.clone(),
                });
            }
        }
    }

    Ok(())
}

fn shuffle(rng: &mut clock::DeterministicRng, values: &mut [usize]) {
    for i in (1..values.len()).rev() {
        let bound = u64::try_from(i.saturating_add(1)).unwrap_or(u64::MAX);
        let j = usize::try_from(rng.next_bounded(bound)).unwrap_or(0);
        values.swap(i, j);
    }
}

fn remap_and_sort_terms(
    terms: &[(usize, decimal::Decimal)],
    old_to_new_col: &[usize],
) -> Vec<(usize, decimal::Decimal)> {
    let mut remapped: Vec<(usize, decimal::Decimal)> = terms
        .iter()
        .map(|(old_col, value)| {
            let new_col = old_to_new_col.get(*old_col).copied().unwrap_or(*old_col);
            (new_col, value.clone())
        })
        .collect();
    remapped.sort_by_key(|(col, _)| *col);

    remapped
}

fn push_row_entries(
    row_idx: usize,
    terms: &[(usize, decimal::Decimal)],
    col_entries: &mut [Vec<mps::Entry>],
) {
    for (col_idx, value) in terms {
        if value.is_zero() {
            continue;
        }
        if let Some(entries) = col_entries.get_mut(*col_idx) {
            entries.push(mps::Entry {
                row: row_idx,
                value: value.clone(),
            });
        }
    }
}

fn track_max_magnitude(max_abs: &mut Option<decimal::Decimal>, candidate: &decimal::Decimal) {
    let abs = candidate.abs();
    let replace = match max_abs {
        Some(current) => abs.rational() > current.rational(),
        None => true,
    };
    if replace {
        *max_abs = Some(abs);
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{raw as core_raw, scale};
    use milp_exact::decimal;

    use crate::{instance, mps};

    fn dec(text: &str) -> decimal::Decimal {
        text.parse().unwrap()
    }

    #[test]
    fn converts_all_mps_constructs_into_raw_model_and_round_trips() {
        let text = "\
NAME          CONSTRUCTS
OBJSENSE
    MAX
ROWS
 N  OBJ
 N  EXTRA_N
 E  R_EQ
 E  R_EQ_POS
 E  R_EQ_NEG
 L  R_LE_RNG
 G  R_GE_RNG
COLUMNS
    X_FREE    OBJ       1.5    EXTRA_N   99.0   R_EQ      2.0
    X_FREE    R_EQ_POS  1.0    R_LE_RNG  0.0
    X_NEG     OBJ       -2.25  R_EQ_NEG  3.0    R_GE_RNG  -0.5
    MARK0000  'MARKER'         'INTORG'
    X_INT     OBJ       4      R_LE_RNG  1.25   R_GE_RNG  2.5
    MARK0001  'MARKER'         'INTEND'
    X_BIN     OBJ       0.125  R_EQ      -1     R_EQ_POS  1
    X_LIUI    R_EQ_NEG  1      R_LE_RNG  2
    X_FX      R_GE_RNG  1
RHS
    RHS1      OBJ       10.0   EXTRA_N   50.0   R_EQ      7.0
    RHS1      OBJ       -3.5   R_EQ      8.0
    RHS1      R_EQ_POS  1.0    R_EQ_NEG  5.0
    RHS1      R_LE_RNG  12.0   R_GE_RNG  -4.0
RANGES
    RNG1      R_EQ_POS  2.5
    RNG1      R_EQ_NEG  -1.5
    RNG1      R_LE_RNG  -3.0
    RNG1      R_GE_RNG  6.5
BOUNDS
 FR BND       X_FREE
 MI BND       X_NEG
 UP BND       X_NEG     -2.5
 UP BND       X_INT     5
 BV BND       X_BIN
 LI BND       X_LIUI    -3
 UI BND       X_LIUI    4
 FX BND       X_FX      7.25
 PL BND       X_FREE
ENDATA
";
        let parsed = mps::Mps::parse(text).unwrap();
        let raw = parsed.to_raw().unwrap();

        assert_eq!(raw.name, "CONSTRUCTS");
        assert_eq!(raw.objectives.len(), 1);
        let obj = raw.objectives.first().unwrap();
        assert_eq!(obj.name, "OBJ");
        assert_eq!(obj.sense, core_raw::RawSense::Maximize);
        assert_eq!(obj.constant, dec("3.5"));
        assert_eq!(
            obj.terms,
            vec![
                (0, dec("1.5")),
                (1, dec("-2.25")),
                (2, dec("4")),
                (3, dec("0.125")),
            ]
        );

        // X_FREE had FR then PL -> (None, Some?) Wait: FR sets (None, None), PL sets upper = None -> (None, None).
        assert_eq!(
            raw.columns.first().unwrap().bounds,
            core_raw::RawBounds::free()
        );
        // X_NEG had MI then UP -2.5 -> (None, Some(-2.5)).
        assert_eq!(
            raw.columns.get(1).unwrap().bounds,
            core_raw::RawBounds::new(None, Some(dec("-2.5")))
        );
        // X_INT via INTORG/INTEND + UP 5 -> [0, 5] Integer.
        let c_int = raw.columns.get(2).unwrap();
        assert_eq!(c_int.kind, core_raw::RawVarKind::Integer);
        assert_eq!(
            c_int.bounds,
            core_raw::RawBounds::new(Some(dec("0")), Some(dec("5")))
        );
        // X_BIN via BV -> [0, 1] Integer.
        let c_bin = raw.columns.get(3).unwrap();
        assert_eq!(c_bin.kind, core_raw::RawVarKind::Integer);
        assert_eq!(c_bin.bounds, core_raw::RawBounds::binary());
        // X_LIUI via LI/UI -> [-3, 4] Integer.
        let c_liui = raw.columns.get(4).unwrap();
        assert_eq!(c_liui.kind, core_raw::RawVarKind::Integer);
        assert_eq!(
            c_liui.bounds,
            core_raw::RawBounds::new(Some(dec("-3")), Some(dec("4")))
        );
        // X_FX via FX 7.25 -> [7.25, 7.25] Continuous.
        let c_fx = raw.columns.get(5).unwrap();
        assert_eq!(c_fx.kind, core_raw::RawVarKind::Continuous);
        assert_eq!(c_fx.bounds, core_raw::RawBounds::fixed(dec("7.25")));

        // Extra N row is dropped; remaining 5 constraint rows preserve RHS merge & RANGES signs.
        assert_eq!(raw.rows.len(), 5);
        assert_eq!(raw.rows.first().unwrap().lower, Some(dec("8")));
        assert_eq!(raw.rows.first().unwrap().upper, Some(dec("8")));
        assert_eq!(raw.rows.get(1).unwrap().lower, Some(dec("1")));
        assert_eq!(raw.rows.get(1).unwrap().upper, Some(dec("3.5")));
        assert_eq!(raw.rows.get(2).unwrap().lower, Some(dec("3.5")));
        assert_eq!(raw.rows.get(2).unwrap().upper, Some(dec("5")));
        assert_eq!(raw.rows.get(3).unwrap().lower, Some(dec("9")));
        assert_eq!(raw.rows.get(3).unwrap().upper, Some(dec("12")));
        assert_eq!(raw.rows.get(4).unwrap().lower, Some(dec("-4")));
        assert_eq!(raw.rows.get(4).unwrap().upper, Some(dec("2.5")));

        // Round-trip back via from_raw -> to_raw.
        let rebuilt = mps::Mps::from_raw(&raw).unwrap();
        assert_eq!(rebuilt.to_raw().unwrap(), raw);
    }

    #[test]
    fn handles_negative_upper_without_lo_and_inverted_zero_lo_order() {
        // UP -5 with no LO => (-inf, -5]; LO 0 followed by UP -5 => (-inf, -5].
        let implicit_lo = mps::Mps::parse(
            "NAME T\nROWS\n N OBJ\n L R\nCOLUMNS\n X OBJ 1 R 1\n Y OBJ 1 R 1\nRHS\n RHS R 1\nBOUNDS\n UP BND X -5\n LO BND Y 0\n UP BND Y -5\nENDATA\n",
        )
        .unwrap();
        let raw = implicit_lo.to_raw().unwrap();
        assert_eq!(
            raw.columns.first().unwrap().bounds,
            core_raw::RawBounds::new(None, Some(dec("-5")))
        );
        assert_eq!(
            raw.columns.get(1).unwrap().bounds,
            core_raw::RawBounds::new(None, Some(dec("-5")))
        );
        assert!(scale::ExactScaler::exact().scale(&raw, None).is_ok());

        // UP -5 followed by LO 0 => (Some(0), Some(-5)): Compat accepts, Exact refuses.
        let inverted = mps::Mps::parse(
            "NAME T\nROWS\n N OBJ\n L R\nCOLUMNS\n X OBJ 1 R 1\nRHS\n RHS R 1\nBOUNDS\n UP BND X -5\n LO BND X 0\nENDATA\n",
        )
        .unwrap();
        let inv_raw = inverted.to_raw().unwrap();
        assert_eq!(
            inv_raw.columns.first().unwrap().bounds,
            core_raw::RawBounds::new(Some(dec("0")), Some(dec("-5")))
        );
        assert!(matches!(
            scale::ExactScaler::exact().scale(&inv_raw, None),
            Err(scale::ScaleError::TriviallyInfeasible { .. })
        ));
        let compat =
            scale::ExactScaler::new(scale::ScalePolicy::Compat(scale::CompatPolicy::standard()))
                .scale(&inv_raw, None)
                .unwrap();
        assert_eq!(compat.columns.first().unwrap().bounds.upper(), -5);

        // Round-trip inverted bounds through from_raw preserves (Some(0), Some(-5)).
        let rebuilt = mps::Mps::from_raw(&inv_raw).unwrap();
        assert_eq!(rebuilt.to_raw().unwrap(), inv_raw);
    }

    #[test]
    fn rejects_duplicate_entries_infinite_rows_and_multi_objective_from_raw() {
        let dup_mps = mps::Mps::parse(
            "NAME DUP\nROWS\n N OBJ\n L R\nCOLUMNS\n X R 1\n X R 2\nRHS\n RHS R 5\nENDATA\n",
        )
        .unwrap();
        assert!(matches!(
            dup_mps.to_raw(),
            Err(mps::Error::DuplicateEntry { ref column }) if column == "X"
        ));

        // Zero duplicate on same row is ignored cleanly.
        let dup_zero = mps::Mps::new(
            String::from("ZERO"),
            mps::Sense::Minimise,
            mps::Sections::new(
                vec![mps::Row {
                    name: String::from("R"),
                    kind: mps::Kind::Less,
                }],
                vec![mps::Column {
                    name: String::from("X"),
                    kind: instance::Kind::Continuous,
                    entries: vec![
                        mps::Entry {
                            row: 0,
                            value: dec("2"),
                        },
                        mps::Entry {
                            row: 0,
                            value: dec("0"),
                        },
                    ],
                }],
                vec![mps::Entry {
                    row: 0,
                    value: dec("5"),
                }],
                Vec::new(),
                Vec::new(),
            ),
        );
        assert!(dup_zero.to_raw().is_ok());

        let inf_row = mps::Mps::parse(
            "NAME INF\nROWS\n N OBJ\n L R\nCOLUMNS\n X R 1\nRHS\n RHS R 1e20\nENDATA\n",
        )
        .unwrap();
        assert!(matches!(
            inf_row.to_raw(),
            Err(mps::Error::InfiniteRow { ref row }) if row == "R"
        ));

        let multi_obj = core_raw::RawModel::new(
            "multi",
            vec![core_raw::RawColumn::new(
                "x",
                core_raw::RawVarKind::Continuous,
                core_raw::RawBounds::nonnegative(),
            )],
            Vec::new(),
            vec![
                core_raw::RawObjective::minimize("o1", vec![(0, dec("1"))]),
                core_raw::RawObjective::maximize("o2", vec![(0, dec("2"))]),
            ],
        )
        .unwrap();
        assert!(matches!(
            mps::Mps::from_raw(&multi_obj),
            Err(mps::Error::MultipleObjectives { count: 2 })
        ));
    }

    #[test]
    fn from_raw_preserves_values_at_or_above_default_infinity_and_permuted_determinism() {
        let cols = vec![
            core_raw::RawColumn::new(
                "x0",
                core_raw::RawVarKind::Continuous,
                core_raw::RawBounds::new(Some(dec("0")), Some(dec("1e20"))),
            ),
            core_raw::RawColumn::new(
                "x1",
                core_raw::RawVarKind::Integer,
                core_raw::RawBounds::free(),
            ),
        ];
        let rows = vec![
            core_raw::RawRow::at_most("r0", vec![(0, dec("1")), (1, dec("2"))], dec("1e25")),
            core_raw::RawRow::between(
                "r1",
                vec![(0, dec("-1")), (1, dec("3"))],
                dec("-5"),
                dec("7"),
            )
            .unwrap(),
        ];
        let objs = vec![core_raw::RawObjective::new(
            "obj",
            core_raw::RawSense::Maximize,
            vec![(0, dec("0.000000000001")), (1, dec("4"))],
            dec("-12.5"),
        )];
        let model = core_raw::RawModel::new("huge", cols, rows, objs).unwrap();
        let mps_model = mps::Mps::from_raw(&model).unwrap();
        assert_eq!(mps_model.to_raw().unwrap(), model);

        let p1_a = mps_model.to_raw_permuted(42).unwrap();
        let p1_b = mps_model.to_raw_permuted(42).unwrap();
        let p2 = mps_model.to_raw_permuted(43).unwrap();
        assert_eq!(p1_a, p1_b);
        assert_ne!(p1_a, p2);
        assert_eq!(p1_a.objectives.len(), 1);
        for row in &p1_a.rows {
            assert!(row.terms.is_sorted_by_key(|(col, _)| *col));
        }
        for obj in &p1_a.objectives {
            assert!(obj.terms.is_sorted_by_key(|(col, _)| *col));
        }
    }
}
