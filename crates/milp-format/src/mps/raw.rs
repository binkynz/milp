//! Direct conversion between [`mps::Mps`] and [`core_raw::RawModel`], plus canonical [`mps::Mps`]
//! reconstruction from [`core_raw::RawModel`] and [`problem::Problem`].

use std::collections::BTreeSet;

use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_core::problem::{self, column, constraint, metadata};
use milp_core::{clock, domain, raw as core_raw, scale};
use milp_exact::{decimal, number};

use crate::mps::{self, lowering, permute};

pub(super) fn to_raw(model: &mps::Mps) -> Result<core_raw::RawModel, mps::MpsRawError> {
    if !model.indicators().is_empty() {
        return Err(mps::MpsRawError::UnsupportedConstruct { what: "INDICATORS" });
    }
    if !model.sos().is_empty() {
        return Err(mps::MpsRawError::UnsupportedConstruct { what: "SOS" });
    }
    lowering::validate_column_entries(model).map_err(|(column, index, dangling)| {
        if dangling {
            mps::MpsRawError::Dangling { what: "row", index }
        } else {
            mps::MpsRawError::DuplicateEntry { column }
        }
    })?;

    let boxes = lowering::resolve_boxes(model)?;
    let kinds = model.kinds();
    let sides = model.sides()?;

    let columns: Vec<core_raw::RawColumn> = model
        .columns()
        .iter()
        .zip(boxes)
        .zip(kinds)
        .map(|((column, (lower, upper)), kind)| {
            core_raw::RawColumn::new(
                column.name.clone(),
                kind,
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
            return Err(mps::MpsRawError::InfiniteRow {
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
) -> Result<core_raw::RawModel, mps::MpsRawError> {
    let raw = to_raw(model)?;
    let mut rng = clock::DeterministicRng::new(seed, 0, 0, clock::WorkerId::MAIN);

    let mut new_to_old_row: Vec<usize> = (0..raw.rows.len()).collect();
    permute::shuffle(&mut rng, &mut new_to_old_row);

    let mut new_to_old_col: Vec<usize> = (0..raw.columns.len()).collect();
    permute::shuffle(&mut rng, &mut new_to_old_col);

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

pub(super) fn from_raw(raw: &core_raw::RawModel) -> Result<mps::Mps, mps::MpsRawError> {
    raw.validate()?;
    if raw.objectives.len() > 1 {
        return Err(mps::MpsRawError::MultipleObjectives {
            count: raw.objectives.len(),
        });
    }

    let primary_obj = raw.objectives.first();
    let sense = match primary_obj.map(|obj| obj.sense) {
        Some(core_raw::RawSense::Maximize) => mps::Sense::Maximise,
        Some(core_raw::RawSense::Minimize) | None => mps::Sense::Minimise,
    };

    let mut out = MpsAssembler::new(raw.columns.len());
    if let Some(obj) = primary_obj {
        out.push_objective(
            obj.name.clone(),
            obj.constant.clone(),
            obj.terms.iter().cloned(),
        );
    }

    for row in &raw.rows {
        let lower = row.lower.clone();
        let upper = row.upper.clone();
        if lower.is_none() && upper.is_none() {
            return Err(mps::MpsRawError::InfiniteRow {
                row: row.name.clone(),
            });
        }
        out.push_row(row.name.clone(), lower, upper, row.terms.iter().cloned())?;
    }

    for (col_idx, col) in raw.columns.iter().enumerate() {
        out.push_column(
            col_idx,
            col.name.clone(),
            col.kind,
            col.bounds.lower().cloned(),
            col.bounds.upper().cloned(),
        );
    }

    Ok(out.finish(raw.name.clone(), sense)?)
}

pub(super) fn from_problem_with_labels(
    problem: &problem::Problem,
    col_names: Option<&[String]>,
    row_names: Option<&[String]>,
) -> Result<mps::Mps, mps::MpsProblemError> {
    let levels: Vec<_> = problem.objectives().levels().collect();
    if levels.len() > 1 {
        return Err(mps::MpsProblemError::MultipleObjectives {
            count: levels.len(),
        });
    }
    if levels.is_empty() && problem.objectives().objectives().len() > 1 {
        return Err(mps::MpsProblemError::MultipleObjectives {
            count: problem.objectives().objectives().len(),
        });
    }

    let rescale = problem.rescale();
    let col_scale = |slot: usize| -> number::Rational {
        rescale
            .and_then(|r| r.column_scales().get(slot))
            .cloned()
            .unwrap_or_else(number::Rational::one)
    };

    let obj_spec = if let Some((_, lvl)) = levels.first() {
        let obj = problem.objectives().objective(lvl.objective()).ok_or(
            mps::MpsProblemError::Dangling {
                what: "objective",
                index: lvl.objective().slot(),
            },
        )?;
        Some((
            obj,
            lvl.offset(),
            rescale.and_then(|r| r.objectives().get(lvl.objective().slot())),
        ))
    } else {
        problem
            .objectives()
            .objectives()
            .first()
            .map(|obj| (obj, 0_i128, rescale.and_then(|r| r.objectives().first())))
    };

    let sense = match obj_spec.and_then(|(_, _, r)| r.map(scale::ObjectiveRescale::sense)) {
        Some(core_raw::RawSense::Maximize) => mps::Sense::Maximise,
        Some(core_raw::RawSense::Minimize) | None => mps::Sense::Minimise,
    };

    let mut out = MpsAssembler::new(problem.columns().len());

    if let Some((obj, offset, obj_rescale)) = obj_spec {
        let sigma = obj_rescale
            .map(|r| r.sigma().clone())
            .unwrap_or_else(number::Rational::one);
        let constant = obj_rescale
            .map(|r| r.constant().clone())
            .unwrap_or_else(|| number::Rational::from(offset));
        let const_dec = rational_to_decimal(&constant)?;
        let mut obj_terms = Vec::with_capacity(obj.terms().len());
        for &(col_id, coeff) in obj.terms() {
            if coeff == 0 {
                continue;
            }
            let mut raw_coeff = (number::Rational::from(coeff) * col_scale(col_id.slot()))
                .checked_div(&sigma)
                .ok_or(mps::MpsProblemError::Scale(
                    scale::ScaleError::ZeroObjectiveScale,
                ))?;
            if sense == mps::Sense::Maximise {
                raw_coeff = raw_coeff.negated();
            }
            obj_terms.push((col_id.slot(), rational_to_decimal(&raw_coeff)?));
        }
        out.push_objective(String::from("obj"), const_dec, obj_terms);
    }

    for (cid, item) in problem.constraints().iter() {
        let name = row_names
            .and_then(|ns| ns.get(cid.slot()))
            .cloned()
            .unwrap_or_else(|| format!("c{}", cid.slot()));

        match item.kind() {
            constraint::ConstraintKind::Linear(lin) => {
                let (lo, hi) = range_to_decimal_bounds(lin.range())?;
                let terms = unscale_terms(lin.terms(), &col_scale)?;
                out.push_row(name, lo, hi, terms)?;
            }
            constraint::ConstraintKind::Indicator(ind) => {
                if ind.mode() != constraint::IndicatorMode::If {
                    return Err(mps::MpsProblemError::UnsupportedIndicatorMode {
                        mode: ind.mode(),
                    });
                }
                let (lo, hi) = range_to_decimal_bounds(ind.range())?;
                let terms = unscale_terms(ind.terms(), &col_scale)?;
                let row_idx = out.push_row(name, lo, hi, terms)?;
                out.indicators.push(mps::Indicator {
                    row: row_idx,
                    column: ind.literal().slot(),
                    active_on: ind.active_on(),
                });
            }
            constraint::ConstraintKind::Cardinality(card) => {
                let unit_scales = card
                    .columns()
                    .iter()
                    .all(|c| col_scale(c.slot()) == number::Rational::one());
                if card.sense() == constraint::CardinalitySense::AtMost
                    && card.rhs() == 1
                    && unit_scales
                {
                    let entries = card
                        .columns()
                        .iter()
                        .enumerate()
                        .map(|(idx, &c)| {
                            let weight = i64::try_from(idx.saturating_add(1)).unwrap_or(i64::MAX);
                            mps::SosEntry {
                                column: c.slot(),
                                weight: Some(decimal::Decimal::integer(weight)),
                            }
                        })
                        .collect();
                    out.sos.push(mps::Sos {
                        name,
                        kind: mps::SosKind::S1,
                        priority: None,
                        entries,
                    });
                } else {
                    let terms: Vec<(column::Id, i64)> =
                        card.columns().iter().map(|&c| (c, 1_i64)).collect();
                    let (lo, hi) = range_to_decimal_bounds(card.range())?;
                    let dec_terms = unscale_terms(&terms, &col_scale)?;
                    out.push_row(name, lo, hi, dec_terms)?;
                }
            }
            _ => return Err(mps::MpsProblemError::UnsupportedConstraintKind),
        }
    }

    for (col_id, col) in problem.columns().iter() {
        let slot = col_id.slot();
        let name = col_names
            .and_then(|ns| ns.get(slot))
            .cloned()
            .unwrap_or_else(|| format!("x{slot}"));
        let kind = match col.integrality() {
            column::Integrality::Integer => core_raw::RawVarKind::Integer,
            column::Integrality::Continuous => core_raw::RawVarKind::Continuous,
        };
        let scale = col_scale(slot);
        let lower = unscale_col_side(col.lower(), &scale, slot)?;
        let upper = unscale_col_side(col.upper(), &scale, slot)?;
        out.push_column(slot, name, kind, lower, upper);
    }

    Ok(out.finish(String::from("problem"), sense)?)
}

pub(super) fn from_labelled_problem(
    labelled: &metadata::Labelled<String, String>,
) -> Result<mps::Mps, mps::MpsProblemError> {
    let col_labels: Vec<String> = labelled
        .columns()
        .map(|(_, _, label)| label.clone())
        .collect();
    let constraint_labels: Vec<String> = labelled
        .constraints()
        .map(|(_, _, label)| label.clone())
        .collect();

    from_problem_with_labels(
        labelled.problem(),
        Some(&col_labels),
        Some(&constraint_labels),
    )
}

struct MpsAssembler {
    rows: Vec<mps::Row>,
    rhs: Vec<mps::Entry>,
    ranges: Vec<mps::Entry>,
    col_entries: Vec<Vec<mps::Entry>>,
    bounds: Vec<mps::Bound>,
    columns: Vec<mps::Column>,
    indicators: Vec<mps::Indicator>,
    sos: Vec<mps::Sos>,
    max_magnitude: Option<decimal::Decimal>,
}

impl MpsAssembler {
    fn new(num_cols: usize) -> MpsAssembler {
        MpsAssembler {
            rows: Vec::new(),
            rhs: Vec::new(),
            ranges: Vec::new(),
            col_entries: vec![Vec::new(); num_cols],
            bounds: Vec::new(),
            columns: Vec::with_capacity(num_cols),
            indicators: Vec::new(),
            sos: Vec::new(),
            max_magnitude: None,
        }
    }

    fn push_objective(
        &mut self,
        name: String,
        constant: decimal::Decimal,
        terms: impl IntoIterator<Item = (usize, decimal::Decimal)>,
    ) {
        let row_idx = self.rows.len();
        self.rows.push(mps::Row {
            name,
            kind: mps::Kind::Free,
        });
        if !constant.is_zero() {
            self.rhs.push(mps::Entry {
                row: row_idx,
                value: constant.negated(),
            });
        }
        self.push_entries(row_idx, terms);
    }

    fn push_row(
        &mut self,
        name: String,
        lower: Option<decimal::Decimal>,
        upper: Option<decimal::Decimal>,
        terms: impl IntoIterator<Item = (usize, decimal::Decimal)>,
    ) -> Result<usize, decimal::Error> {
        let row_idx = self.rows.len();
        let (kind, side, range) = match (&lower, &upper) {
            (Some(lo), Some(hi)) if lo == hi => (mps::Kind::Equal, Some(lo.clone()), None),
            (Some(lo), Some(hi)) => {
                let width = hi.add(&lo.negated())?;
                (mps::Kind::Greater, Some(lo.clone()), Some(width))
            }
            (Some(lo), None) => (mps::Kind::Greater, Some(lo.clone()), None),
            (None, Some(hi)) => (mps::Kind::Less, Some(hi.clone()), None),
            (None, None) => (mps::Kind::Free, None, None),
        };

        for value in [lower.as_ref(), upper.as_ref(), range.as_ref()]
            .into_iter()
            .flatten()
        {
            track_max_magnitude(&mut self.max_magnitude, value);
        }

        self.rows.push(mps::Row { name, kind });
        if let Some(side_val) = side
            && !side_val.is_zero()
        {
            self.rhs.push(mps::Entry {
                row: row_idx,
                value: side_val,
            });
        }
        if let Some(range_val) = range
            && !range_val.is_zero()
        {
            self.ranges.push(mps::Entry {
                row: row_idx,
                value: range_val,
            });
        }

        self.push_entries(row_idx, terms);
        Ok(row_idx)
    }

    fn push_column(
        &mut self,
        col_idx: usize,
        name: String,
        kind: core_raw::RawVarKind,
        lower: Option<decimal::Decimal>,
        upper: Option<decimal::Decimal>,
    ) {
        let entries = self
            .col_entries
            .get_mut(col_idx)
            .map(std::mem::take)
            .unwrap_or_default();
        self.columns.push(mps::Column {
            name,
            kind,
            entries,
        });

        for bound_val in [&lower, &upper].into_iter().flatten() {
            track_max_magnitude(&mut self.max_magnitude, bound_val);
        }

        match (lower, upper) {
            (Some(lo), Some(hi)) if lo.is_zero() && hi.is_negative() => {
                // Emitting UP before LO 0 preserves `(Some(0), Some(neg))` in `Mps::boxes()`.
                self.bounds.push(mps::Bound {
                    column: col_idx,
                    kind: mps::Limit::Upper,
                    value: Some(hi),
                });
                self.bounds.push(mps::Bound {
                    column: col_idx,
                    kind: mps::Limit::Lower,
                    value: Some(lo),
                });
            }
            (lo, hi) => self.bounds.extend(mps::Bound::boxing(col_idx, lo, hi)),
        }
    }

    fn push_entries(
        &mut self,
        row_idx: usize,
        terms: impl IntoIterator<Item = (usize, decimal::Decimal)>,
    ) {
        for (col_idx, value) in terms {
            if value.is_zero() {
                continue;
            }
            if let Some(entries) = self.col_entries.get_mut(col_idx) {
                entries.push(mps::Entry {
                    row: row_idx,
                    value,
                });
            }
        }
    }

    fn finish(self, name: String, sense: mps::Sense) -> Result<mps::Mps, decimal::Error> {
        let mps_model = mps::Mps::new(
            name,
            sense,
            mps::Sections::new(self.rows, self.columns, self.rhs, self.ranges, self.bounds)
                .with_indicators(self.indicators)
                .with_sos(self.sos),
        );
        let custom_infinity = match self.max_magnitude {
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
}

fn range_to_decimal_bounds(
    range: domain::Range,
) -> Result<(Option<decimal::Decimal>, Option<decimal::Decimal>), mps::MpsProblemError> {
    let (lo, hi) = range.bounds();

    Ok((
        lo.map(decimal::Decimal::integer),
        hi.map(decimal::Decimal::integer),
    ))
}

fn unscale_terms(
    terms: &[(column::Id, i64)],
    col_scale: &dyn Fn(usize) -> number::Rational,
) -> Result<Vec<(usize, decimal::Decimal)>, mps::MpsProblemError> {
    let mut out = Vec::with_capacity(terms.len());
    for &(col_id, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let raw_coeff = number::Rational::from(coeff) * col_scale(col_id.slot());
        out.push((col_id.slot(), rational_to_decimal(&raw_coeff)?));
    }

    Ok(out)
}

fn unscale_col_side(
    side: column::Side,
    scale: &number::Rational,
    slot: usize,
) -> Result<Option<decimal::Decimal>, mps::MpsProblemError> {
    match side {
        column::Side::Free => Ok(None),
        column::Side::Finite(v) => {
            let rat =
                number::Rational::from(v)
                    .checked_div(scale)
                    .ok_or(mps::MpsProblemError::Scale(scale::ScaleError::ZeroScale {
                        column: slot,
                    }))?;
            Ok(Some(rational_to_decimal(&rat)?))
        }
    }
}

fn rational_to_decimal(rat: &number::Rational) -> Result<decimal::Decimal, mps::MpsProblemError> {
    if let Some(whole) = rat.as_i128() {
        return Ok(decimal::Decimal::integer(whole));
    }
    let big = rat.to_big_rational();
    let numer = big.numer();
    let mut denom = big.denom().clone();
    let two = num_bigint::BigInt::from(2_u8);
    let five = num_bigint::BigInt::from(5_u8);
    let mut pow2 = 0_u32;
    let mut pow5 = 0_u32;

    while (&denom % &two).is_zero() {
        denom /= &two;
        pow2 = pow2.saturating_add(1);
    }
    while (&denom % &five).is_zero() {
        denom /= &five;
        pow5 = pow5.saturating_add(1);
    }
    if !denom.is_one() {
        return Err(mps::MpsProblemError::NonDecimalRational {
            value: rat.to_string(),
        });
    }

    let shift = pow2.max(pow5);
    let extra2 = shift - pow2;
    let extra5 = shift - pow5;
    let scaled = numer * two.pow(extra2) * five.pow(extra5);
    let exp = -i32::try_from(shift).map_err(|_| mps::MpsProblemError::NonDecimalRational {
        value: rat.to_string(),
    })?;
    if let Some(small) = scaled.to_i128() {
        return Ok(decimal::Decimal::integer(small).shifted(exp)?);
    }

    Ok(format!("{scaled}e{exp}").parse()?)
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
        let parsed = mps::Mps::parse(text).unwrap();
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
        let implicit_lo = mps::Mps::parse(
            "NAME T\nROWS\n N OBJ\n L R\nCOLUMNS\n X OBJ 1 R 1\nRHS\n RHS R 1\nBOUNDS\n UP BND X -5\nENDATA\n",
        )
        .unwrap();
        let raw_model = mps::to_raw(&implicit_lo).unwrap();
        assert_eq!(
            raw_model.columns.first().unwrap().bounds,
            raw::RawBounds::new(None, Some(dec("-5")))
        );
        assert!(scale::ExactScaler::exact().scale(&raw_model, None).is_ok());

        for bounds_text in [" UP BND X -5\n LO BND X 0", " LO BND X 0\n UP BND X -5"] {
            let text = format!(
                "NAME T\nROWS\n N OBJ\n L R\nCOLUMNS\n X OBJ 1 R 1\nRHS\n RHS R 1\nBOUNDS\n{bounds_text}\nENDATA\n"
            );
            let inverted = mps::Mps::parse(&text).unwrap();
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
        let parsed = mps::Mps::parse(text).unwrap();
        let raw_model = mps::to_raw(&parsed).unwrap();
        assert_eq!(raw_model.objectives.len(), 1);
        let obj = raw_model.objectives.first().unwrap();
        assert_eq!(obj.name, "SECOND");
        assert_eq!(obj.terms, vec![(0, dec("2"))]);
        assert_eq!(obj.constant, dec("3"));
    }

    #[test]
    fn rejects_duplicate_entries_infinite_rows_and_multi_objective_from_raw() {
        let dup_mps = mps::Mps::parse(
            "NAME DUP\nROWS\n N OBJ\n L R\nCOLUMNS\n X R 1\n X R 2\nRHS\n RHS R 5\nENDATA\n",
        )
        .unwrap();
        assert!(matches!(
            mps::to_raw(&dup_mps),
            Err(mps::MpsRawError::DuplicateEntry { ref column }) if column == "X"
        ));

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
                    kind: raw::RawVarKind::Continuous,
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
        assert!(mps::to_raw(&dup_zero).is_ok());

        let inf_row = mps::Mps::parse(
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

    #[test]
    fn from_problem_indexes_rescale_objectives_by_objective_slot() {
        use milp_core::problem;
        use milp_exact::number;

        // Case 1: unused ObjectiveId(0) + active Maximize ObjectiveId(1) with sigma != 1 and constant != 0.
        let mut b = problem::builder::Builder::new();
        let x = b.add_continuous(0_i64, 4_i64).unwrap();
        let _unused = b.objective(vec![(x, 1)]).unwrap();
        let _lvl = b
            .add_level(
                problem::objective::Sense::Maximize,
                vec![(x, number::Rational::new(1, 2).unwrap())],
                number::Rational::new(7, 2).unwrap(),
                problem::objective::HoldRule::Exact,
            )
            .unwrap();
        let prob = b.build().unwrap();
        let (_, lvl0) = prob.objectives().levels().next().unwrap();
        assert_eq!(lvl0.objective().slot(), 1);
        let exported = mps::from_problem(&prob).unwrap();
        let raw_exported = mps::to_raw(&exported).unwrap();
        assert_eq!(raw_exported.objectives.len(), 1);
        let obj = raw_exported.objectives.first().unwrap();
        assert_eq!(obj.sense, raw::RawSense::Maximize);
        assert_eq!(obj.constant, dec("3.5"));
        assert_eq!(obj.terms, vec![(0, dec("0.5"))]);

        // Case 2: unused ObjectiveId(0) + rescaled PendingLevel::Raw on ObjectiveId(1) with non-zero offset.
        let mut b_raw = problem::builder::Builder::new();
        let y = b_raw
            .add_continuous(
                number::Rational::new(0, 1).unwrap(),
                number::Rational::new(3, 2).unwrap(),
            )
            .unwrap();
        let _unused_raw = b_raw.objective(vec![(y, 1)]).unwrap();
        let obj1 = b_raw.objective(vec![(y, 2)]).unwrap();
        assert_eq!(obj1.slot(), 1);
        b_raw
            .level(problem::objective::Level::new(
                obj1,
                11,
                None,
                problem::objective::HoldRule::Exact,
                None,
                problem::objective::Position::Last,
            ))
            .unwrap();
        let prob_raw = b_raw.build().unwrap();
        let (_, lvl0_raw) = prob_raw.objectives().levels().next().unwrap();
        assert_eq!(lvl0_raw.offset(), 0);
        let col_scale = prob_raw
            .rescale()
            .unwrap()
            .column_scales()
            .first()
            .unwrap()
            .clone();
        let exported_raw = mps::from_problem(&prob_raw).unwrap();
        let back_raw = mps::to_raw(&exported_raw).unwrap();
        assert_eq!(back_raw.objectives.len(), 1);
        let obj_raw = back_raw.objectives.first().unwrap();
        assert_eq!(obj_raw.sense, raw::RawSense::Minimize);
        assert_eq!(obj_raw.constant, dec("11"));
        let expected_coeff = number::Rational::from(2_i128) * col_scale;
        assert_eq!(obj_raw.terms.len(), 1);
        assert_eq!(
            obj_raw.terms.first().unwrap().1,
            super::rational_to_decimal(&expected_coeff).unwrap()
        );
    }
}
