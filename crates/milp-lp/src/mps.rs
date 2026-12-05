//! Direct conversion between [`format_mps::Mps`] and [`raw::RawModel`].
//!
//! Translates MPS rows, columns, bounds, right-hand sides, ranges, `INTORG`/`INTEND` integrality
//! markers, `OBJSENSE`, `OBJNAME`, and objective constants into unscaled exact-decimal
//! [`raw::RawModel`] coordinates, provides deterministic row/column permutation via
//! [`clock::DeterministicRng`], and reconstructs canonical [`format_mps::Mps`] models from
//! validated single-objective [`raw::RawModel`] inputs.

use std::collections::BTreeSet;

use thiserror::Error;

use milp_core::{clock, raw};
use milp_exact::decimal;
use milp_format::{instance, mps as format_mps};

/// Errors returned while converting between [`format_mps::Mps`] and [`raw::RawModel`].
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum MpsRawError {
    /// MPS parsing, bound, or row validation failure.
    #[error(transparent)]
    Mps(#[from] format_mps::Error),
    /// Validation failure from [`raw::RawModel`].
    #[error(transparent)]
    Raw(#[from] raw::RawError),
    /// Multi-objective [`raw::RawModel`] cannot be represented as a single-sense MPS model.
    #[error("MPS conversion supports at most one objective, got {count}")]
    MultipleObjectives {
        /// Number of objectives present in the raw model.
        count: usize,
    },
    /// Decimal arithmetic overflow while computing a range width or infinity threshold.
    #[error(transparent)]
    Decimal(#[from] decimal::Error),
    /// Constraint row became infinite under the MPS infinity threshold.
    #[error("row {row} has an infinite bound under the MPS infinity threshold")]
    InfiniteRow {
        /// Offending row name.
        row: String,
    },
    /// A column appeared more than once with non-zero coefficients on the same row.
    #[error("column {column} appears twice in one row")]
    DuplicateEntry {
        /// Offending column name.
        column: String,
    },
    /// Internal row or column index out of bounds during conversion.
    #[error("the model refers to {what} {index}, which it does not have")]
    Dangling {
        /// Entity kind (`"row"` or `"column"`).
        what: &'static str,
        /// Out-of-range index.
        index: usize,
    },
}

/// Lowers a parsed [`format_mps::Mps`] model into an unscaled exact-decimal [`raw::RawModel`].
///
/// Preserves free variable sides, exact decimal literals, `INTORG`/`INTEND` and `LI`/`UI`/`BV`
/// integrality, `OBJSENSE`, `OBJNAME` selection (or the first `N` row) and its constant offset,
/// and `RHS`/`RANGES` constraint bounds. Secondary `N` rows are ignored.
///
/// Fails with [`MpsRawError`] if any column contains duplicate non-zero entries on the same row,
/// a bound or row side places an infinite value on an infeasible side, a constraint row becomes
/// infinite under [`format_mps::Mps::infinity`], or a row index is out of bounds.
pub fn to_raw(model: &format_mps::Mps) -> Result<raw::RawModel, MpsRawError> {
    validate_column_entries(model)?;

    let boxes = resolve_raw_boxes(model)?;
    let kinds = model.kinds();
    let sides = model.sides()?;

    let columns: Vec<raw::RawColumn> = model
        .columns()
        .iter()
        .zip(boxes)
        .zip(kinds)
        .map(|((column, (lower, upper)), kind)| {
            let var_kind = match kind {
                instance::Kind::Continuous => raw::RawVarKind::Continuous,
                instance::Kind::Integer => raw::RawVarKind::Integer,
            };

            raw::RawColumn::new(
                column.name.clone(),
                var_kind,
                raw::RawBounds::new(lower, upper),
            )
        })
        .collect();

    let objective_row = model.objective();
    let ranged: BTreeSet<usize> = model.ranges().iter().map(|entry| entry.row).collect();
    let mut row_slot: Vec<Option<usize>> = vec![None; model.rows().len()];
    let mut constraint_meta = Vec::new();

    for (index, (row, (lower, upper))) in model.rows().iter().zip(sides).enumerate() {
        if row.kind == format_mps::Kind::Free {
            continue;
        }
        let is_ranged = ranged.contains(&index);
        let finite = match (&lower, &upper) {
            (Some(_), Some(_)) => true,
            (Some(_), None) | (None, Some(_)) => !is_ranged,
            (None, None) => false,
        };
        if !finite {
            return Err(MpsRawError::InfiniteRow {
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
        .map(|((name, lower, upper), terms)| raw::RawRow::new(name, terms, lower, upper))
        .collect::<Result<Vec<_>, _>>()?;

    let objectives = match objective_row.and_then(|index| model.rows().get(index)) {
        Some(obj_row) => {
            let sense = match model.sense() {
                format_mps::Sense::Minimise => raw::RawSense::Minimize,
                format_mps::Sense::Maximise => raw::RawSense::Maximize,
            };

            vec![raw::RawObjective::new(
                obj_row.name.clone(),
                sense,
                obj_terms,
                model.constant(),
            )]
        }
        None => Vec::new(),
    };

    Ok(raw::RawModel::new(
        model.name().to_owned(),
        columns,
        rows,
        objectives,
    )?)
}

/// Lowers `model` into an unscaled [`raw::RawModel`] with constraint rows and variable columns
/// deterministically permuted via [`clock::DeterministicRng`] seeded by `seed`.
///
/// Preserves objective priority order and exact mathematical equivalence, sorting remapped row
/// and objective terms by the new column order. Returns the same errors as [`to_raw`].
pub fn to_raw_permuted(model: &format_mps::Mps, seed: u64) -> Result<raw::RawModel, MpsRawError> {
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

            raw::RawRow::new(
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

            raw::RawObjective::new(obj.name, obj.sense, terms, obj.constant)
        })
        .collect();

    Ok(raw::RawModel::new(raw.name, columns, rows, objectives)?)
}

/// Reconstructs a canonical [`format_mps::Mps`] model from an unscaled [`raw::RawModel`].
///
/// Maps at most one objective (`raw.objectives`) to the primary `N` row with matching `OBJSENSE`
/// and negated `RHS` constant offset, maps constraint rows to `E`/`L`/`G` + `RANGES`, preserves
/// continuous/integer variable kinds and exact decimal bounds, and raises the `Mps` infinity
/// threshold above the largest finite value when any bound, side, or range width reaches `10^20`.
///
/// Fails with [`MpsRawError`] if `raw` fails [`raw::RawModel::validate`], `raw.objectives`
/// contains more than one objective, or a range width or threshold calculation overflows
/// [`decimal::Decimal`] exponent limits.
pub fn from_raw(raw: &raw::RawModel) -> Result<format_mps::Mps, MpsRawError> {
    raw.validate()?;
    if raw.objectives.len() > 1 {
        return Err(MpsRawError::MultipleObjectives {
            count: raw.objectives.len(),
        });
    }

    let primary_obj = raw.objectives.first();
    let sense = match primary_obj.map(|obj| obj.sense) {
        Some(raw::RawSense::Maximize) => format_mps::Sense::Maximise,
        Some(raw::RawSense::Minimize) | None => format_mps::Sense::Minimise,
    };

    let offset = raw.objectives.len();
    let mut rows = Vec::with_capacity(offset.saturating_add(raw.rows.len()));
    let mut rhs = Vec::new();
    let mut ranges = Vec::new();
    let mut max_magnitude: Option<decimal::Decimal> = None;

    if let Some(obj) = primary_obj {
        rows.push(format_mps::Row {
            name: obj.name.clone(),
            kind: format_mps::Kind::Free,
        });
        if !obj.constant.is_zero() {
            rhs.push(format_mps::Entry {
                row: 0,
                value: obj.constant.negated(),
            });
        }
    }

    let mut col_entries: Vec<Vec<format_mps::Entry>> = vec![Vec::new(); raw.columns.len()];
    if let Some(obj) = primary_obj {
        push_row_entries(0, &obj.terms, &mut col_entries);
    }

    for (index, row) in raw.rows.iter().enumerate() {
        let row_idx = offset.saturating_add(index);
        let (kind, side, range) = match (&row.lower, &row.upper) {
            (Some(lo), Some(hi)) if lo == hi => (format_mps::Kind::Equal, Some(lo.clone()), None),
            (Some(lo), Some(hi)) => {
                let width = hi.add(&lo.negated())?;
                (format_mps::Kind::Greater, Some(lo.clone()), Some(width))
            }
            (Some(lo), None) => (format_mps::Kind::Greater, Some(lo.clone()), None),
            (None, Some(hi)) => (format_mps::Kind::Less, Some(hi.clone()), None),
            (None, None) => {
                return Err(MpsRawError::InfiniteRow {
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

        rows.push(format_mps::Row {
            name: row.name.clone(),
            kind,
        });
        if let Some(side) = side
            && !side.is_zero()
        {
            rhs.push(format_mps::Entry {
                row: row_idx,
                value: side,
            });
        }
        if let Some(range) = range
            && !range.is_zero()
        {
            ranges.push(format_mps::Entry {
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
            raw::RawVarKind::Continuous => instance::Kind::Continuous,
            raw::RawVarKind::Integer => instance::Kind::Integer,
        };
        columns.push(format_mps::Column {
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
                bounds.push(format_mps::Bound {
                    column: col_idx,
                    kind: format_mps::Limit::Upper,
                    value: Some(hi),
                });
                bounds.push(format_mps::Bound {
                    column: col_idx,
                    kind: format_mps::Limit::Lower,
                    value: Some(lo),
                });
            }
            (lo, hi) => bounds.extend(format_mps::Bound::boxing(col_idx, lo, hi)),
        }
    }

    let mps_model = format_mps::Mps::new(
        raw.name.clone(),
        sense,
        format_mps::Sections::new(rows, columns, rhs, ranges, bounds),
    );
    let custom_infinity = match max_magnitude {
        Some(ref max_val) if max_val.rational() >= mps_model.infinity().rational() => {
            Some(max_val.add(&decimal::Decimal::integer(1))?)
        }
        _ => None,
    };

    Ok(match custom_infinity {
        Some(infinity) => mps_model.with_infinity(infinity),
        None => mps_model,
    })
}

fn resolve_raw_boxes(
    model: &format_mps::Mps,
) -> Result<Vec<(Option<decimal::Decimal>, Option<decimal::Decimal>)>, MpsRawError> {
    let mut boxes = model.boxes()?;
    let mut has_explicit_zero_lo = vec![false; model.columns().len()];
    let mut has_neg_up_after_explicit_zero = vec![false; model.columns().len()];

    // Detect columns where an explicit `LO 0` / `LI 0` was cleared by a subsequent negative
    // `UP` / `UI` in `Mps::boxes()`, and restore `Some(0)` unless overridden by `FR`/`MI`/`FX`/etc.
    for bound in model.bounds() {
        let Some(exp_zero) = has_explicit_zero_lo.get_mut(bound.column) else {
            continue;
        };
        let Some(cleared) = has_neg_up_after_explicit_zero.get_mut(bound.column) else {
            continue;
        };
        match (bound.kind, &bound.value) {
            (format_mps::Limit::Lower | format_mps::Limit::IntegerLower, Some(val)) => {
                *exp_zero = val.is_zero() && val.rational() < model.infinity().rational();
                *cleared = false;
            }
            (format_mps::Limit::Upper | format_mps::Limit::IntegerUpper, Some(val)) => {
                if val.is_negative() && *exp_zero {
                    *cleared = true;
                }
            }
            (
                format_mps::Limit::Fixed
                | format_mps::Limit::Free
                | format_mps::Limit::Minus
                | format_mps::Limit::Binary,
                _,
            ) => {
                *exp_zero = false;
                *cleared = false;
            }
            (format_mps::Limit::Plus, _) | (_, None) => {}
        }
    }

    for (slot, restored) in boxes.iter_mut().zip(has_neg_up_after_explicit_zero) {
        if restored && slot.0.is_none() {
            slot.0 = Some(decimal::Decimal::integer(0));
        }
    }

    Ok(boxes)
}

fn validate_column_entries(model: &format_mps::Mps) -> Result<(), MpsRawError> {
    let row_count = model.rows().len();
    for column in model.columns() {
        let mut seen_rows = BTreeSet::new();
        for entry in &column.entries {
            if entry.row >= row_count {
                return Err(MpsRawError::Dangling {
                    what: "row",
                    index: entry.row,
                });
            }
            if !entry.value.is_zero() && !seen_rows.insert(entry.row) {
                return Err(MpsRawError::DuplicateEntry {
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
    col_entries: &mut [Vec<format_mps::Entry>],
) {
    for (col_idx, value) in terms {
        if value.is_zero() {
            continue;
        }
        if let Some(entries) = col_entries.get_mut(*col_idx) {
            entries.push(format_mps::Entry {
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
    use milp_core::{raw, scale};
    use milp_exact::decimal;
    use milp_format::{instance, mps as format_mps};

    use crate::mps;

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
        let parsed = format_mps::Mps::parse(text).unwrap();
        let raw_model = mps::to_raw(&parsed).unwrap();

        assert_eq!(raw_model.name, "CONSTRUCTS");
        assert_eq!(raw_model.objectives.len(), 1);
        let obj = raw_model.objectives.first().unwrap();
        assert_eq!(obj.name, "OBJ");
        assert_eq!(obj.sense, raw::RawSense::Maximize);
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

        assert_eq!(
            raw_model.columns.first().unwrap().bounds,
            raw::RawBounds::free()
        );
        assert_eq!(
            raw_model.columns.get(1).unwrap().bounds,
            raw::RawBounds::new(None, Some(dec("-2.5")))
        );
        let c_int = raw_model.columns.get(2).unwrap();
        assert_eq!(c_int.kind, raw::RawVarKind::Integer);
        assert_eq!(
            c_int.bounds,
            raw::RawBounds::new(Some(dec("0")), Some(dec("5")))
        );
        let c_bin = raw_model.columns.get(3).unwrap();
        assert_eq!(c_bin.kind, raw::RawVarKind::Integer);
        assert_eq!(c_bin.bounds, raw::RawBounds::binary());
        let c_liui = raw_model.columns.get(4).unwrap();
        assert_eq!(c_liui.kind, raw::RawVarKind::Integer);
        assert_eq!(
            c_liui.bounds,
            raw::RawBounds::new(Some(dec("-3")), Some(dec("4")))
        );
        let c_fx = raw_model.columns.get(5).unwrap();
        assert_eq!(c_fx.kind, raw::RawVarKind::Continuous);
        assert_eq!(c_fx.bounds, raw::RawBounds::fixed(dec("7.25")));

        assert_eq!(raw_model.rows.len(), 5);
        assert_eq!(raw_model.rows.first().unwrap().lower, Some(dec("8")));
        assert_eq!(raw_model.rows.first().unwrap().upper, Some(dec("8")));
        assert_eq!(raw_model.rows.get(1).unwrap().lower, Some(dec("1")));
        assert_eq!(raw_model.rows.get(1).unwrap().upper, Some(dec("3.5")));
        assert_eq!(raw_model.rows.get(2).unwrap().lower, Some(dec("3.5")));
        assert_eq!(raw_model.rows.get(2).unwrap().upper, Some(dec("5")));
        assert_eq!(raw_model.rows.get(3).unwrap().lower, Some(dec("9")));
        assert_eq!(raw_model.rows.get(3).unwrap().upper, Some(dec("12")));
        assert_eq!(raw_model.rows.get(4).unwrap().lower, Some(dec("-4")));
        assert_eq!(raw_model.rows.get(4).unwrap().upper, Some(dec("2.5")));

        let rebuilt = mps::from_raw(&raw_model).unwrap();
        assert_eq!(mps::to_raw(&rebuilt).unwrap(), raw_model);
    }

    #[test]
    fn handles_negative_upper_with_implicit_vs_explicit_zero_lo() {
        // UP -5 with no LO => (-inf, -5].
        let implicit_lo = format_mps::Mps::parse(
            "NAME T\nROWS\n N OBJ\n L R\nCOLUMNS\n X OBJ 1 R 1\nRHS\n RHS R 1\nBOUNDS\n UP BND X -5\nENDATA\n",
        )
        .unwrap();
        let raw_model = mps::to_raw(&implicit_lo).unwrap();
        assert_eq!(
            raw_model.columns.first().unwrap().bounds,
            raw::RawBounds::new(None, Some(dec("-5")))
        );
        assert!(scale::ExactScaler::exact().scale(&raw_model, None).is_ok());

        // Both `UP -5; LO 0` and `LO 0; UP -5` preserve explicit `[0, -5]`: Exact refuses, Compat frees.
        for bounds_text in [" UP BND X -5\n LO BND X 0", " LO BND X 0\n UP BND X -5"] {
            let text = format!(
                "NAME T\nROWS\n N OBJ\n L R\nCOLUMNS\n X OBJ 1 R 1\nRHS\n RHS R 1\nBOUNDS\n{bounds_text}\nENDATA\n"
            );
            let inverted = format_mps::Mps::parse(&text).unwrap();
            let inv_raw = mps::to_raw(&inverted).unwrap();
            assert_eq!(
                inv_raw.columns.first().unwrap().bounds,
                raw::RawBounds::new(Some(dec("0")), Some(dec("-5")))
            );
            assert!(matches!(
                scale::ExactScaler::exact().scale(&inv_raw, None),
                Err(scale::ScaleError::TriviallyInfeasible { .. })
            ));
            let compat = scale::ExactScaler::new(scale::ScalePolicy::Compat(
                scale::CompatPolicy::standard(),
            ))
            .scale(&inv_raw, None)
            .unwrap();
            assert_eq!(compat.columns.first().unwrap().bounds.upper(), -5);

            let rebuilt = mps::from_raw(&inv_raw).unwrap();
            assert_eq!(mps::to_raw(&rebuilt).unwrap(), inv_raw);
        }
    }

    #[test]
    fn respects_objname_when_converting_to_raw() {
        let text = "\
NAME          OBJSEL
OBJNAME
    SECOND
ROWS
 N  FIRST
 N  SECOND
 L  R1
COLUMNS
    X         FIRST     9     SECOND    2     R1        1
RHS
    RHS       FIRST     5     SECOND    -3    R1        4
ENDATA
";
        let parsed = format_mps::Mps::parse(text).unwrap();
        let raw_model = mps::to_raw(&parsed).unwrap();
        assert_eq!(raw_model.objectives.len(), 1);
        let obj = raw_model.objectives.first().unwrap();
        assert_eq!(obj.name, "SECOND");
        assert_eq!(obj.terms, vec![(0, dec("2"))]);
        assert_eq!(obj.constant, dec("3"));
    }

    #[test]
    fn rejects_duplicate_entries_infinite_rows_and_multi_objective_from_raw() {
        let dup_mps = format_mps::Mps::parse(
            "NAME DUP\nROWS\n N OBJ\n L R\nCOLUMNS\n X R 1\n X R 2\nRHS\n RHS R 5\nENDATA\n",
        )
        .unwrap();
        assert!(matches!(
            mps::to_raw(&dup_mps),
            Err(mps::MpsRawError::DuplicateEntry { ref column }) if column == "X"
        ));

        let dup_zero = format_mps::Mps::new(
            String::from("ZERO"),
            format_mps::Sense::Minimise,
            format_mps::Sections::new(
                vec![format_mps::Row {
                    name: String::from("R"),
                    kind: format_mps::Kind::Less,
                }],
                vec![format_mps::Column {
                    name: String::from("X"),
                    kind: instance::Kind::Continuous,
                    entries: vec![
                        format_mps::Entry {
                            row: 0,
                            value: dec("2"),
                        },
                        format_mps::Entry {
                            row: 0,
                            value: dec("0"),
                        },
                    ],
                }],
                vec![format_mps::Entry {
                    row: 0,
                    value: dec("5"),
                }],
                Vec::new(),
                Vec::new(),
            ),
        );
        assert!(mps::to_raw(&dup_zero).is_ok());

        let inf_row = format_mps::Mps::parse(
            "NAME INF\nROWS\n N OBJ\n L R\nCOLUMNS\n X R 1\nRHS\n RHS R 1e20\nENDATA\n",
        )
        .unwrap();
        assert!(matches!(
            mps::to_raw(&inf_row),
            Err(mps::MpsRawError::InfiniteRow { ref row }) if row == "R"
        ));

        let multi_obj = raw::RawModel::new(
            "multi",
            vec![raw::RawColumn::new(
                "x",
                raw::RawVarKind::Continuous,
                raw::RawBounds::nonnegative(),
            )],
            Vec::new(),
            vec![
                raw::RawObjective::minimize("o1", vec![(0, dec("1"))]),
                raw::RawObjective::maximize("o2", vec![(0, dec("2"))]),
            ],
        )
        .unwrap();
        assert!(matches!(
            mps::from_raw(&multi_obj),
            Err(mps::MpsRawError::MultipleObjectives { count: 2 })
        ));
    }

    #[test]
    fn from_raw_preserves_values_at_or_above_default_infinity_and_permuted_determinism() {
        let cols = vec![
            raw::RawColumn::new(
                "x0",
                raw::RawVarKind::Continuous,
                raw::RawBounds::new(Some(dec("0")), Some(dec("1e20"))),
            ),
            raw::RawColumn::new("x1", raw::RawVarKind::Integer, raw::RawBounds::free()),
        ];
        let rows = vec![
            raw::RawRow::at_most("r0", vec![(0, dec("1")), (1, dec("2"))], dec("1e25")),
            raw::RawRow::between(
                "r1",
                vec![(0, dec("-1")), (1, dec("3"))],
                dec("-5"),
                dec("7"),
            )
            .unwrap(),
        ];
        let objs = vec![raw::RawObjective::new(
            "obj",
            raw::RawSense::Maximize,
            vec![(0, dec("0.000000000001")), (1, dec("4"))],
            dec("-12.5"),
        )];
        let model = raw::RawModel::new("huge", cols, rows, objs).unwrap();
        let mps_model = mps::from_raw(&model).unwrap();
        assert_eq!(mps::to_raw(&mps_model).unwrap(), model);

        let p1_a = mps::to_raw_permuted(&mps_model, 42).unwrap();
        let p1_b = mps::to_raw_permuted(&mps_model, 42).unwrap();
        let p2 = mps::to_raw_permuted(&mps_model, 43).unwrap();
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
