//! Direct [`problem::Problem`] IR lowering from parsed [`mps::Mps`], preserving `INDICATORS` as
//! native indicator constraints and binary `SOS` `S1` sets (and optionally matching unit-weight
//! binary linear rows) as native cardinality constraints.

use std::collections::BTreeSet;

use num_bigint::BigInt;

use milp_core::problem::{self, builder, column, constraint, objective, scalar};
use milp_core::{domain, raw as core_raw, scale};
use milp_exact::{decimal, number};

use super::{resolve_boxes, validate_column_entries};
use crate::mps::{self, raw};

pub(super) fn lower_to_problem(
    model: &mps::Mps,
    options: mps::LoweringOptions,
) -> Result<(problem::Problem, Vec<String>, Vec<String>), mps::MpsProblemError> {
    let linear_only = model.indicators().is_empty() && model.sos().is_empty();
    if matches!(options.scale, scale::ScalePolicy::Snap) && linear_only {
        return lower_via_scaler(model, options.scale);
    }

    match try_direct_problem(model, options) {
        Ok(result) => Ok(result),
        Err(err) if linear_only && is_direct_scaling_overflow(&err) => {
            lower_via_scaler(model, options.scale)
        }
        Err(err) => Err(err),
    }
}

fn is_direct_scaling_overflow(err: &mps::MpsProblemError) -> bool {
    matches!(
        err,
        mps::MpsProblemError::Build(
            builder::Error::BoundOutOfRange
                | builder::Error::CoefficientOutOfRange
                | builder::Error::Overflow
                | builder::Error::Scalar(
                    scalar::ScalarError::Overflow
                        | scalar::ScalarError::CoefficientLimitExceeded { .. }
                )
        )
    )
}

fn lower_via_scaler(
    model: &mps::Mps,
    scale_policy: scale::ScalePolicy,
) -> Result<(problem::Problem, Vec<String>, Vec<String>), mps::MpsProblemError> {
    let raw_model = raw::to_raw(model).map_err(map_raw_err)?;
    let spec = scale::ExactScaler::new(scale_policy).scale(&raw_model, None)?;
    let problem = problem::Problem::from_scaled_spec(&spec)?;
    let col_labels = spec.columns.iter().map(|col| col.name.clone()).collect();
    let constraint_labels = spec.rows.iter().map(|row| row.name.clone()).collect();

    Ok((problem, col_labels, constraint_labels))
}

fn map_raw_err(err: mps::MpsRawError) -> mps::MpsProblemError {
    match err {
        mps::MpsRawError::Mps(e) => mps::MpsProblemError::Mps(e),
        mps::MpsRawError::Raw(e) => mps::MpsProblemError::Raw(e),
        mps::MpsRawError::MultipleObjectives { count } => {
            mps::MpsProblemError::MultipleObjectives { count }
        }
        mps::MpsRawError::Decimal(e) => mps::MpsProblemError::Decimal(e),
        mps::MpsRawError::InfiniteRow { row } => mps::MpsProblemError::InfiniteRow { row },
        mps::MpsRawError::DuplicateEntry { column } => {
            mps::MpsProblemError::DuplicateEntry { column }
        }
        mps::MpsRawError::Dangling { what, index } => {
            mps::MpsProblemError::Dangling { what, index }
        }
        mps::MpsRawError::UnsupportedConstruct { what } => mps::MpsProblemError::InvalidIndicator {
            row: String::from(what),
            reason: "construct cannot be lowered via RawModel",
        },
    }
}

fn try_direct_problem(
    model: &mps::Mps,
    options: mps::LoweringOptions,
) -> Result<(problem::Problem, Vec<String>, Vec<String>), mps::MpsProblemError> {
    if let Err((col_name, row_idx, dangling)) = validate_column_entries(model) {
        return Err(if dangling {
            mps::MpsProblemError::Dangling {
                what: "row",
                index: row_idx,
            }
        } else {
            mps::MpsProblemError::DuplicateEntry { column: col_name }
        });
    }
    if u32::try_from(model.columns().len()).is_err() {
        return Err(mps::MpsProblemError::TooLarge);
    }

    let mut boxes = resolve_boxes(model)?;
    if let scale::ScalePolicy::Compat(compat) = options.scale
        && compat.zero_lower_neg_upper == scale::ZeroLowerNegUpper::FreeLower
    {
        for (lower, upper) in &mut boxes {
            if lower.as_ref().is_some_and(decimal::Decimal::is_zero)
                && upper.as_ref().is_some_and(decimal::Decimal::is_negative)
            {
                *lower = None;
            }
        }
    }

    let kinds = model.kinds();
    let sides = model.sides()?;
    let row_count = model.rows().len();
    let col_count = model.columns().len();

    let mut row_indicators: Vec<Vec<&mps::Indicator>> = vec![Vec::new(); row_count];
    for ind in model.indicators() {
        if ind.column >= col_count {
            return Err(mps::MpsProblemError::Dangling {
                what: "column",
                index: ind.column,
            });
        }
        let Some(row) = model.rows().get(ind.row) else {
            return Err(mps::MpsProblemError::Dangling {
                what: "row",
                index: ind.row,
            });
        };
        if row.kind == mps::Kind::Free {
            return Err(mps::MpsProblemError::InvalidIndicator {
                row: row.name.clone(),
                reason: "indicator cannot target an N (free) row",
            });
        }
        if let Some(list) = row_indicators.get_mut(ind.row) {
            list.push(ind);
        }
    }

    for sos in model.sos() {
        for entry in &sos.entries {
            if entry.column >= col_count {
                return Err(mps::MpsProblemError::Dangling {
                    what: "column",
                    index: entry.column,
                });
            }
        }
    }

    let mut builder = builder::Builder::new();
    let mut col_ids = Vec::with_capacity(col_count);
    let mut is_binary = Vec::with_capacity(col_count);
    let mut col_labels = Vec::with_capacity(col_count);

    for ((col, (lower, upper)), kind) in model.columns().iter().zip(boxes).zip(kinds) {
        let integrality = match kind {
            core_raw::RawVarKind::Integer => column::Integrality::Integer,
            core_raw::RawVarKind::Continuous => column::Integrality::Continuous,
        };
        let bounds =
            scalar::Bounds::new(lower.clone(), upper.clone()).map_err(builder::Error::from)?;
        let col_binary = is_binary_box(lower.as_ref(), upper.as_ref(), integrality);
        let id = builder.add_var(bounds, integrality)?;
        col_ids.push(id);
        is_binary.push(col_binary);
        col_labels.push(col.name.clone());
    }

    let objective_row = model.objective();
    let ranged: BTreeSet<usize> = model.ranges().iter().map(|entry| entry.row).collect();
    let mut row_slot: Vec<Option<usize>> = vec![None; row_count];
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
            return Err(mps::MpsProblemError::InfiniteRow {
                row: row.name.clone(),
            });
        }
        if let Some(slot) = row_slot.get_mut(index) {
            *slot = Some(constraint_meta.len());
        }
        constraint_meta.push((index, row.name.as_str(), lower, upper));
    }

    let mut row_terms: Vec<Vec<(column::Id, decimal::Decimal)>> =
        vec![Vec::new(); constraint_meta.len()];
    let mut obj_terms: Vec<(column::Id, decimal::Decimal)> = Vec::new();

    for (col_idx, column) in model.columns().iter().enumerate() {
        let Some(&col_id) = col_ids.get(col_idx) else {
            continue;
        };
        for entry in column.entries.iter().filter(|entry| !entry.value.is_zero()) {
            if Some(entry.row) == objective_row {
                obj_terms.push((col_id, entry.value.clone()));
            } else if let Some(Some(slot)) = row_slot.get(entry.row)
                && let Some(terms) = row_terms.get_mut(*slot)
            {
                terms.push((col_id, entry.value.clone()));
            }
        }
    }

    let mut constraint_labels = Vec::with_capacity(constraint_meta.len() + model.sos().len());
    let mut tag_counter = 0_u32;

    for ((row_idx, row_name, lower, upper), terms) in constraint_meta.into_iter().zip(row_terms) {
        let range = decimal_bounds_to_range(lower, upper).ok_or_else(|| {
            mps::MpsProblemError::InfiniteRow {
                row: row_name.to_owned(),
            }
        })?;
        let indicators_for_row = row_indicators.get(row_idx).map_or(&[][..], Vec::as_slice);
        if !indicators_for_row.is_empty() {
            for ind in indicators_for_row {
                let Some(&lit) = col_ids.get(ind.column) else {
                    return Err(mps::MpsProblemError::Dangling {
                        what: "column",
                        index: ind.column,
                    });
                };
                let origin = next_origin(&mut tag_counter)?;
                builder
                    .add_indicator(
                        lit,
                        ind.active_on,
                        constraint::IndicatorMode::If,
                        terms.clone(),
                        range.clone(),
                        origin,
                    )
                    .map_err(|err| match err {
                        builder::Error::InvalidIndicator { reason } => {
                            mps::MpsProblemError::InvalidIndicator {
                                row: row_name.to_owned(),
                                reason,
                            }
                        }
                        other => mps::MpsProblemError::Build(other),
                    })?;
                constraint_labels.push(row_name.to_owned());
            }
            continue;
        }

        let origin = next_origin(&mut tag_counter)?;
        let promoted = if options.cardinality == mps::CardinalityLowering::SosAndLinear {
            try_cardinality_from_linear(&terms, &range, &is_binary)?
        } else {
            None
        };
        if let Some((cols, sense, rhs)) = promoted {
            builder.add_cardinality(cols, sense, rhs, origin)?;
        } else {
            builder.add_linear(terms, range, origin)?;
        }
        constraint_labels.push(row_name.to_owned());
    }

    for (sos_idx, sos) in model.sos().iter().enumerate() {
        if sos.kind == mps::SosKind::S2 {
            return Err(mps::MpsProblemError::UnsupportedSos {
                name: sos.name.clone(),
                kind: mps::SosKind::S2,
                reason: "SOS2 constraints cannot be represented natively as Cardinality",
            });
        }
        let mut member_cols = Vec::with_capacity(sos.entries.len());
        for entry in &sos.entries {
            if is_binary.get(entry.column).copied() != Some(true) {
                return Err(mps::MpsProblemError::UnsupportedSos {
                    name: sos.name.clone(),
                    kind: mps::SosKind::S1,
                    reason: "SOS1 requires binary [0, 1] integer columns for native Cardinality lowering",
                });
            }
            let Some(&col_id) = col_ids.get(entry.column) else {
                return Err(mps::MpsProblemError::Dangling {
                    what: "column",
                    index: entry.column,
                });
            };
            member_cols.push(col_id);
        }
        let origin = next_origin(&mut tag_counter)?;
        builder
            .add_cardinality(member_cols, constraint::CardinalitySense::AtMost, 1, origin)
            .map_err(|err| match err {
                builder::Error::InvalidCardinality { reason } => {
                    mps::MpsProblemError::UnsupportedSos {
                        name: sos.name.clone(),
                        kind: mps::SosKind::S1,
                        reason,
                    }
                }
                other => mps::MpsProblemError::Build(other),
            })?;
        constraint_labels.push(if sos.name.is_empty() {
            format!("sos_{sos_idx}")
        } else {
            sos.name.clone()
        });
    }

    if objective_row.is_some() {
        let sense = match model.sense() {
            mps::Sense::Minimise => objective::Sense::Minimize,
            mps::Sense::Maximise => objective::Sense::Maximize,
        };
        builder.add_level(
            sense,
            obj_terms,
            model.constant(),
            objective::HoldRule::Exact,
        )?;
    }

    Ok((builder.build()?, col_labels, constraint_labels))
}

fn next_origin(tag_counter: &mut u32) -> Result<constraint::Origin, mps::MpsProblemError> {
    let origin = constraint::Origin::Model(constraint::Tag::new(*tag_counter));
    *tag_counter = tag_counter
        .checked_add(1)
        .ok_or(mps::MpsProblemError::TooLarge)?;

    Ok(origin)
}

fn decimal_bounds_to_range(
    lower: Option<decimal::Decimal>,
    upper: Option<decimal::Decimal>,
) -> Option<scalar::LinearRange<decimal::Decimal>> {
    match (lower, upper) {
        (Some(lo), Some(hi)) if lo == hi => Some(scalar::LinearRange::eq(lo)),
        (Some(lo), Some(hi)) => scalar::LinearRange::between(lo, hi).ok(),
        (Some(lo), None) => Some(scalar::LinearRange::ge(lo)),
        (None, Some(hi)) => Some(scalar::LinearRange::le(hi)),
        (None, None) => None,
    }
}

fn is_binary_box(
    lower: Option<&decimal::Decimal>,
    upper: Option<&decimal::Decimal>,
    integrality: column::Integrality,
) -> bool {
    if integrality != column::Integrality::Integer {
        return false;
    }
    let (Some(lo), Some(hi)) = (lower, upper) else {
        return false;
    };
    let lo_int = number::Rational::from_decimal(lo).ceil_bigint();
    let hi_int = number::Rational::from_decimal(hi).floor_bigint();

    lo_int >= BigInt::from(0) && hi_int <= BigInt::from(1) && lo_int <= hi_int
}

fn try_cardinality_from_linear(
    terms: &[(column::Id, decimal::Decimal)],
    range: &scalar::LinearRange<decimal::Decimal>,
    is_binary: &[bool],
) -> Result<Option<(Vec<column::Id>, constraint::CardinalitySense, u32)>, mps::MpsProblemError> {
    if terms.len() < 2
        || !terms
            .iter()
            .all(|&(id, _)| is_binary.get(id.slot()).copied() == Some(true))
    {
        return Ok(None);
    }

    let (lo_rat, hi_rat) = range
        .clone()
        .into_rationals()
        .map_err(builder::Error::from)?;
    let rat_terms: Vec<(column::Id, number::Rational)> = terms
        .iter()
        .filter(|(_, val)| !val.is_zero())
        .map(|(id, val)| (*id, number::Rational::from_decimal(val)))
        .collect();
    let cleared =
        scalar::clear_rational_linear(rat_terms, lo_rat, hi_rat).map_err(builder::Error::from)?;
    if cleared.terms.len() < 2 {
        return Ok(None);
    }
    let all_pos_one = cleared.terms.iter().all(|&(_, coeff)| coeff == 1);
    let all_neg_one = !all_pos_one && cleared.terms.iter().all(|&(_, coeff)| coeff == -1);
    if !all_pos_one && !all_neg_one {
        return Ok(None);
    }

    let (sense, raw_k) = match (all_pos_one, cleared.range) {
        (true, domain::Range::AtMost(k)) => (constraint::CardinalitySense::AtMost, k),
        (true, domain::Range::AtLeast(k)) => (constraint::CardinalitySense::AtLeast, k),
        (true, domain::Range::Equal(k)) => (constraint::CardinalitySense::Equal, k),
        (false, domain::Range::AtMost(k)) => {
            let Some(neg) = k.checked_neg() else {
                return Ok(None);
            };
            (constraint::CardinalitySense::AtLeast, neg)
        }
        (false, domain::Range::AtLeast(k)) => {
            let Some(neg) = k.checked_neg() else {
                return Ok(None);
            };
            (constraint::CardinalitySense::AtMost, neg)
        }
        (false, domain::Range::Equal(k)) => {
            let Some(neg) = k.checked_neg() else {
                return Ok(None);
            };
            (constraint::CardinalitySense::Equal, neg)
        }
        (_, domain::Range::Between(_)) => return Ok(None),
    };

    let Ok(rhs) = u32::try_from(raw_k) else {
        return Ok(None);
    };
    let cols = cleared.terms.into_iter().map(|(id, _)| id).collect();

    Ok(Some((cols, sense, rhs)))
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{column, scalar};
    use milp_exact::decimal;

    #[test]
    fn try_cardinality_from_linear_handles_min_signed_rhs() {
        // domain::Range stores i64, so i64::MIN is the minimum representable RHS hitting checked_neg() == None.
        let c0 = column::Id::new(0);
        let c1 = column::Id::new(1);
        let neg_one = decimal::Decimal::integer(-1_i128);
        let min_rhs = decimal::Decimal::integer(i128::from(i64::MIN));
        let terms = vec![(c0, neg_one.clone()), (c1, neg_one)];
        let is_binary = [true, true];
        for range in [
            scalar::LinearRange::le(min_rhs.clone()),
            scalar::LinearRange::ge(min_rhs.clone()),
            scalar::LinearRange::eq(min_rhs),
        ] {
            assert!(
                super::try_cardinality_from_linear(&terms, &range, &is_binary)
                    .expect("no error")
                    .is_none()
            );
        }
    }
}
