//! Direct [`problem::Problem`] IR lowering from parsed [`mps::Mps`], preserving `INDICATORS` as
//! native indicator constraints and binary `SOS` `S1` sets (and optionally matching unit-weight
//! binary linear rows) as native cardinality constraints.

use std::collections::BTreeSet;

use milp_core::problem::{self, builder, column, constraint, objective, scalar};
use milp_core::{domain, raw as core_raw, scale};
use milp_exact::{decimal, number};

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

type DecimalTerms = Vec<(column::Id, decimal::Decimal)>;

/// One non-free row awaiting its terms.
struct PendingRow<'a> {
    index: usize,
    name: &'a str,
    sides: mps::DecimalBounds,
    terms: DecimalTerms,
}

/// Builder state shared by the stages of [`try_direct_problem`].
struct DirectLowering<'a> {
    model: &'a mps::Mps,
    builder: builder::Builder,
    col_ids: Vec<column::Id>,
    is_binary: Vec<bool>,
    constraint_labels: Vec<String>,
    tag_counter: u32,
}

fn try_direct_problem(
    model: &mps::Mps,
    options: mps::LoweringOptions,
) -> Result<(problem::Problem, Vec<String>, Vec<String>), mps::MpsProblemError> {
    if let Err((col_name, row_idx, dangling)) = super::validate_column_entries(model) {
        return Err(if dangling {
            dangling_index("row", row_idx)
        } else {
            mps::MpsProblemError::DuplicateEntry { column: col_name }
        });
    }
    let col_count = model.columns().len();
    if u32::try_from(col_count).is_err() {
        return Err(mps::MpsProblemError::TooLarge);
    }

    let mut boxes = super::resolve_boxes(model)?;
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
    let sides = model.sides()?;
    let row_indicators = indicators_by_row(model)?;
    for entry in model.sos().iter().flat_map(|sos| &sos.entries) {
        if entry.column >= col_count {
            return Err(dangling_index("column", entry.column));
        }
    }

    let mut lowering = DirectLowering {
        model,
        builder: builder::Builder::new(),
        col_ids: Vec::with_capacity(col_count),
        is_binary: Vec::with_capacity(col_count),
        constraint_labels: Vec::with_capacity(model.rows().len() + model.sos().len()),
        tag_counter: 0,
    };
    lowering.add_columns(boxes)?;
    let (rows, obj_terms) = lowering.pending_rows(sides)?;
    for row in rows {
        match row_indicators.get(row.index).map(Vec::as_slice) {
            None | Some([]) => lowering.add_row(row, options.cardinality)?,
            Some(indicators) => lowering.add_indicators(row, indicators)?,
        }
    }
    for (sos_idx, sos) in model.sos().iter().enumerate() {
        lowering.add_sos(sos_idx, sos)?;
    }
    if model.objective().is_some() {
        let sense = match model.sense() {
            mps::Sense::Minimise => objective::Sense::Minimize,
            mps::Sense::Maximise => objective::Sense::Maximize,
        };
        lowering.builder.add_level(
            sense,
            obj_terms,
            model.constant(),
            objective::HoldRule::Exact,
        )?;
    }
    let col_labels = model.columns().iter().map(|col| col.name.clone()).collect();

    Ok((
        lowering.builder.build()?,
        col_labels,
        lowering.constraint_labels,
    ))
}

const fn dangling_index(what: &'static str, index: usize) -> mps::MpsProblemError {
    mps::MpsProblemError::Dangling { what, index }
}

/// Groups the indicators by target row, refusing dangling references and free target rows.
fn indicators_by_row(model: &mps::Mps) -> Result<Vec<Vec<&mps::Indicator>>, mps::MpsProblemError> {
    let mut by_row: Vec<Vec<&mps::Indicator>> = vec![Vec::new(); model.rows().len()];
    for ind in model.indicators() {
        if ind.column >= model.columns().len() {
            return Err(dangling_index("column", ind.column));
        }
        let (Some(row), Some(list)) = (model.rows().get(ind.row), by_row.get_mut(ind.row)) else {
            return Err(dangling_index("row", ind.row));
        };
        if row.kind == mps::Kind::Free {
            return Err(mps::MpsProblemError::InvalidIndicator {
                row: row.name.clone(),
                reason: "indicator cannot target an N (free) row",
            });
        }
        list.push(ind);
    }

    Ok(by_row)
}

impl<'a> DirectLowering<'a> {
    fn add_columns(&mut self, boxes: Vec<mps::DecimalBounds>) -> Result<(), mps::MpsProblemError> {
        for ((lower, upper), kind) in boxes.into_iter().zip(self.model.kinds()) {
            let integrality = match kind {
                core_raw::RawVarKind::Integer => column::Integrality::Integer,
                core_raw::RawVarKind::Continuous => column::Integrality::Continuous,
            };
            let col_binary = is_binary_box(lower.as_ref(), upper.as_ref(), integrality);
            let bounds = scalar::Bounds::new(lower, upper).map_err(builder::Error::from)?;
            self.col_ids
                .push(self.builder.add_var(bounds, integrality)?);
            self.is_binary.push(col_binary);
        }

        Ok(())
    }

    /// Collects every non-free row with its nonzero terms, plus the objective's terms.
    fn pending_rows(
        &self,
        sides: Vec<mps::DecimalBounds>,
    ) -> Result<(Vec<PendingRow<'a>>, DecimalTerms), mps::MpsProblemError> {
        let ranged: BTreeSet<usize> = self.model.ranges().iter().map(|entry| entry.row).collect();
        let mut row_slot: Vec<Option<usize>> = vec![None; self.model.rows().len()];
        let mut rows: Vec<PendingRow<'a>> = Vec::new();
        for ((index, row), sides) in self.model.rows().iter().enumerate().zip(sides) {
            if row.kind == mps::Kind::Free {
                continue;
            }
            let finite = match &sides {
                (Some(_), Some(_)) => true,
                (Some(_), None) | (None, Some(_)) => !ranged.contains(&index),
                (None, None) => false,
            };
            if !finite {
                return Err(mps::MpsProblemError::InfiniteRow {
                    row: row.name.clone(),
                });
            }
            if let Some(slot) = row_slot.get_mut(index) {
                *slot = Some(rows.len());
            }
            rows.push(PendingRow {
                index,
                name: row.name.as_str(),
                sides,
                terms: Vec::new(),
            });
        }

        let objective_row = self.model.objective();
        let mut obj_terms = Vec::new();
        for (column, &col_id) in self.model.columns().iter().zip(&self.col_ids) {
            for entry in column.entries.iter().filter(|entry| !entry.value.is_zero()) {
                if Some(entry.row) == objective_row {
                    obj_terms.push((col_id, entry.value.clone()));
                } else if let Some(Some(slot)) = row_slot.get(entry.row)
                    && let Some(row) = rows.get_mut(*slot)
                {
                    row.terms.push((col_id, entry.value.clone()));
                }
            }
        }

        Ok((rows, obj_terms))
    }

    /// Adds `row` as a linear constraint, or as a cardinality constraint when `lowering` promotes it.
    fn add_row(
        &mut self,
        row: PendingRow<'_>,
        lowering: mps::CardinalityLowering,
    ) -> Result<(), mps::MpsProblemError> {
        let range = row_range(row.name, row.sides)?;
        let origin = next_origin(&mut self.tag_counter)?;
        let promoted = if lowering == mps::CardinalityLowering::SosAndLinear {
            try_cardinality_from_linear(&row.terms, &range, &self.is_binary)?
        } else {
            None
        };
        if let Some((cols, sense, rhs)) = promoted {
            self.builder.add_cardinality(cols, sense, rhs, origin)?;
        } else {
            self.builder.add_linear(row.terms, range, origin)?;
        }
        self.constraint_labels.push(row.name.to_owned());

        Ok(())
    }

    /// Adds one indicator constraint over `row` per entry of `indicators`.
    fn add_indicators(
        &mut self,
        row: PendingRow<'_>,
        indicators: &[&mps::Indicator],
    ) -> Result<(), mps::MpsProblemError> {
        let range = row_range(row.name, row.sides)?;
        for ind in indicators {
            let Some(&lit) = self.col_ids.get(ind.column) else {
                return Err(dangling_index("column", ind.column));
            };
            let origin = next_origin(&mut self.tag_counter)?;
            self.builder
                .add_indicator(
                    lit,
                    ind.active_on,
                    constraint::IndicatorMode::If,
                    row.terms.clone(),
                    range.clone(),
                    origin,
                )
                .map_err(|err| match err {
                    builder::Error::InvalidIndicator { reason } => {
                        mps::MpsProblemError::InvalidIndicator {
                            row: row.name.to_owned(),
                            reason,
                        }
                    }
                    other => mps::MpsProblemError::Build(other),
                })?;
            self.constraint_labels.push(row.name.to_owned());
        }

        Ok(())
    }

    /// Adds a binary SOS1 set as an at-most-one cardinality constraint.
    fn add_sos(&mut self, sos_idx: usize, sos: &mps::Sos) -> Result<(), mps::MpsProblemError> {
        let unsupported = |kind, reason| mps::MpsProblemError::UnsupportedSos {
            name: sos.name.clone(),
            kind,
            reason,
        };
        if sos.kind == mps::SosKind::S2 {
            return Err(unsupported(
                mps::SosKind::S2,
                "SOS2 constraints cannot be represented natively as Cardinality",
            ));
        }
        let mut member_cols = Vec::with_capacity(sos.entries.len());
        for entry in &sos.entries {
            if self.is_binary.get(entry.column).copied() != Some(true) {
                return Err(unsupported(
                    mps::SosKind::S1,
                    "SOS1 requires binary [0, 1] integer columns for native Cardinality lowering",
                ));
            }
            let Some(&col_id) = self.col_ids.get(entry.column) else {
                return Err(dangling_index("column", entry.column));
            };
            member_cols.push(col_id);
        }
        let origin = next_origin(&mut self.tag_counter)?;
        self.builder
            .add_cardinality(member_cols, constraint::CardinalitySense::AtMost, 1, origin)
            .map_err(|err| match err {
                builder::Error::InvalidCardinality { reason } => {
                    unsupported(mps::SosKind::S1, reason)
                }
                other => mps::MpsProblemError::Build(other),
            })?;
        self.constraint_labels.push(if sos.name.is_empty() {
            format!("sos_{sos_idx}")
        } else {
            sos.name.clone()
        });

        Ok(())
    }
}

fn next_origin(tag_counter: &mut u32) -> Result<constraint::Origin, mps::MpsProblemError> {
    let origin = constraint::Origin::Model(constraint::Tag::new(*tag_counter));
    *tag_counter = tag_counter
        .checked_add(1)
        .ok_or(mps::MpsProblemError::TooLarge)?;

    Ok(origin)
}

fn row_range(
    name: &str,
    sides: mps::DecimalBounds,
) -> Result<scalar::LinearRange<decimal::Decimal>, mps::MpsProblemError> {
    let range = match sides {
        (Some(lo), Some(hi)) if lo == hi => Some(scalar::LinearRange::eq(lo)),
        (Some(lo), Some(hi)) => scalar::LinearRange::between(lo, hi).ok(),
        (Some(lo), None) => Some(scalar::LinearRange::ge(lo)),
        (None, Some(hi)) => Some(scalar::LinearRange::le(hi)),
        (None, None) => None,
    };

    range.ok_or_else(|| mps::MpsProblemError::InfiniteRow {
        row: name.to_owned(),
    })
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

    lo_int >= num_bigint::BigInt::from(0)
        && hi_int <= num_bigint::BigInt::from(1)
        && lo_int <= hi_int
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
