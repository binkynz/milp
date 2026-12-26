//! Canonical [`mps::Mps`] reconstruction from [`problem::Problem`] and [`metadata::Labelled`].

use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_core::problem::{self, column, constraint, metadata, objective};
use milp_core::{domain, raw as core_raw, scale};
use milp_exact::{decimal, number};

use crate::mps::{self, raw};

pub(crate) fn from_problem_with_labels(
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

    let obj_spec = active_objective(problem, levels.first().map(|(_, lvl)| *lvl))?;
    let sense = match obj_spec.and_then(|(_, _, r)| r.map(scale::ObjectiveRescale::sense)) {
        Some(core_raw::RawSense::Maximize) => mps::Sense::Maximise,
        Some(core_raw::RawSense::Minimize) | None => mps::Sense::Minimise,
    };

    let mut out = raw::MpsAssembler::new(problem.columns().len());

    if let Some(spec) = obj_spec {
        push_objective(&mut out, spec, sense, &col_scale)?;
    }

    for (cid, item) in problem.constraints().iter() {
        let name = row_names
            .and_then(|ns| ns.get(cid.slot()))
            .cloned()
            .unwrap_or_else(|| format!("c{}", cid.slot()));

        push_constraint(&mut out, name, item, &col_scale)?;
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

/// Objective row to export: its terms, offset, and rescale.
type ObjectiveSpec<'a> = (
    &'a objective::Objective,
    i128,
    Option<&'a scale::ObjectiveRescale>,
);

/// Returns the objective of `level`, or the first objective when no level is registered.
fn active_objective<'a>(
    problem: &'a problem::Problem,
    level: Option<&objective::Level>,
) -> Result<Option<ObjectiveSpec<'a>>, mps::MpsProblemError> {
    let objectives = problem.objectives();
    let (obj, slot, offset) = match level {
        Some(lvl) => {
            let slot = lvl.objective().slot();
            let obj =
                objectives
                    .objective(lvl.objective())
                    .ok_or(mps::MpsProblemError::Dangling {
                        what: "objective",
                        index: slot,
                    })?;
            (obj, slot, lvl.offset())
        }
        None => match objectives.objectives().first() {
            Some(obj) => (obj, 0, 0),
            None => return Ok(None),
        },
    };
    let rescale = problem.rescale().and_then(|r| r.objectives().get(slot));

    Ok(Some((obj, offset, rescale)))
}

fn push_objective(
    out: &mut raw::MpsAssembler,
    (obj, offset, rescale): ObjectiveSpec<'_>,
    sense: mps::Sense,
    col_scale: &dyn Fn(usize) -> number::Rational,
) -> Result<(), mps::MpsProblemError> {
    let sigma = rescale.map_or_else(number::Rational::one, |r| r.sigma().clone());
    let constant = rescale.map_or_else(|| number::Rational::from(offset), |r| r.constant().clone());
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

    Ok(())
}

fn push_constraint(
    out: &mut raw::MpsAssembler,
    name: String,
    item: &constraint::Constraint,
    col_scale: &dyn Fn(usize) -> number::Rational,
) -> Result<(), mps::MpsProblemError> {
    match item.kind() {
        constraint::ConstraintKind::Linear(lin) => {
            let (lo, hi) = range_to_decimal_bounds(lin.range())?;
            let terms = unscale_terms(lin.terms(), col_scale)?;
            out.push_row(name, lo, hi, terms)?;
        }
        constraint::ConstraintKind::Indicator(ind) => {
            if ind.mode() != constraint::IndicatorMode::If {
                return Err(mps::MpsProblemError::UnsupportedIndicatorMode { mode: ind.mode() });
            }
            let (lo, hi) = range_to_decimal_bounds(ind.range())?;
            let terms = unscale_terms(ind.terms(), col_scale)?;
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
                let dec_terms = unscale_terms(&terms, col_scale)?;
                out.push_row(name, lo, hi, dec_terms)?;
            }
        }
        _ => return Err(mps::MpsProblemError::UnsupportedConstraintKind),
    }

    Ok(())
}

pub(crate) fn from_labelled_problem(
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

#[cfg(test)]
mod tests {
    use milp_core::{problem, raw};
    use milp_exact::{decimal, number};

    use crate::mps;

    fn dec(text: &str) -> decimal::Decimal {
        text.parse().unwrap()
    }

    #[test]
    fn from_problem_indexes_rescale_objectives_by_objective_slot() {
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
