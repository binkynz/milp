//! Term remapping, constant folding, and empty-row contradiction scanning for emission.

use milp_core::{domain, invariant, problem};

use super::super::{math, record, working};

/// Scans live linear rows in `ws` and returns the first contradiction whose variables are all
/// eliminated/fixed (`terms.is_empty()` after folding) while the constant violates `[lower, upper]`.
pub(crate) fn first_empty_row_contradiction(
    ws: &working::Working,
) -> Result<Option<record::Contradiction>, record::PresolveError> {
    let dummy_keep = vec![None; ws.cols.num_orig_cols];
    for (r_idx, row) in ws.form.rows.iter().enumerate() {
        if !row.live {
            continue;
        }
        let all_fixed = row
            .terms
            .iter()
            .all(|&(slot, coeff)| coeff == 0 || ws.fixed_value(slot).is_some());
        if !all_fixed {
            continue;
        }
        let (terms, constant_shift) = remap_and_fold_terms(&row.terms, &dummy_keep, ws)?;
        if !terms.is_empty() {
            continue;
        }
        let rem_lo = match row.lower {
            Some(l) => Some(
                l.checked_sub(constant_shift)
                    .ok_or(record::PresolveError::ArithmeticOverflow)?,
            ),
            None => None,
        };
        let rem_hi = match row.upper {
            Some(u) => Some(
                u.checked_sub(constant_shift)
                    .ok_or(record::PresolveError::ArithmeticOverflow)?,
            ),
            None => None,
        };
        if rem_lo.is_some_and(|l| l > 0) || rem_hi.is_some_and(|u| u < 0) {
            let row_id = row
                .orig_id
                .unwrap_or_else(|| problem::constraint::Id::new(u32::try_from(r_idx).unwrap_or(0)));
            return Ok(Some(record::Contradiction::Row {
                row: row_id,
                least: constant_shift,
                most: constant_shift,
            }));
        }
    }

    for (k_idx, card) in ws.form.cardinalities.iter().enumerate() {
        if !card.live {
            continue;
        }
        let mut fixed_ones = 0_u32;
        let mut free_count = 0_u32;
        for &orig_col in &card.columns {
            match ws.fixed_value(orig_col) {
                Some(1) => {
                    fixed_ones = fixed_ones
                        .checked_add(1)
                        .ok_or(record::PresolveError::ArithmeticOverflow)?;
                }
                Some(0) => {}
                Some(_) => {
                    return Ok(Some(record::Contradiction::Column {
                        column: problem::column::Id::new(orig_col),
                        row: card.orig_id,
                    }));
                }
                None => {
                    free_count = free_count
                        .checked_add(1)
                        .ok_or(record::PresolveError::ArithmeticOverflow)?;
                }
            }
        }
        let max_sum = fixed_ones
            .checked_add(free_count)
            .ok_or(record::PresolveError::ArithmeticOverflow)?;
        let violated = match card.sense {
            problem::constraint::CardinalitySense::AtMost => fixed_ones > card.rhs,
            problem::constraint::CardinalitySense::AtLeast => max_sum < card.rhs,
            problem::constraint::CardinalitySense::Equal => {
                fixed_ones > card.rhs || max_sum < card.rhs
            }
        };
        if violated {
            let constraint = card
                .orig_id
                .unwrap_or_else(|| problem::constraint::Id::new(u32::try_from(k_idx).unwrap_or(0)));
            return Ok(Some(record::Contradiction::Cardinality {
                constraint,
                min_sum: fixed_ones,
                max_sum,
                rhs: card.rhs,
            }));
        }
    }

    Ok(None)
}

pub(super) fn remap_and_fold_terms(
    terms: &[(u32, i64)],
    orig_to_red: &[Option<problem::column::Id>],
    ws: &working::Working,
) -> Result<(Vec<(problem::column::Id, i64)>, i128), record::PresolveError> {
    let mut constant_shift = 0_i128;
    let mut remapped = Vec::with_capacity(terms.len());
    for &(orig_slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        if let Some(red_id) = orig_to_red.get(orig_slot as usize).copied().flatten() {
            remapped.push((red_id, coeff));
        } else {
            let fixed_v = ws
                .fixed_value(orig_slot)
                .ok_or(record::PresolveError::Invariant(invariant::Error::new(
                    &"emit::fold::unfixed_dropped_col",
                )))?;
            let add = i128::from(coeff)
                .checked_mul(i128::from(fixed_v))
                .ok_or(record::PresolveError::ArithmeticOverflow)?;
            constant_shift = constant_shift
                .checked_add(add)
                .ok_or(record::PresolveError::ArithmeticOverflow)?;
        }
    }

    Ok((remapped, constant_shift))
}

pub(super) fn range_from_opt_i128(
    lower: Option<i128>,
    upper: Option<i128>,
) -> Result<domain::Range, record::PresolveError> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => {
            if !math::side_fits(lo) || !math::side_fits(hi) {
                return Err(record::PresolveError::ArithmeticOverflow);
            }
            let l64 = i64::try_from(lo).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
            let u64v = i64::try_from(hi).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
            if l64 == u64v {
                Ok(domain::Range::Equal(l64))
            } else {
                Ok(domain::Range::between(l64, u64v)?)
            }
        }
        (Some(lo), None) => {
            if !math::side_fits(lo) {
                return Err(record::PresolveError::ArithmeticOverflow);
            }
            let l64 = i64::try_from(lo).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
            Ok(domain::Range::AtLeast(l64))
        }
        (None, Some(hi)) => {
            if !math::side_fits(hi) {
                return Err(record::PresolveError::ArithmeticOverflow);
            }
            let u64v = i64::try_from(hi).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
            Ok(domain::Range::AtMost(u64v))
        }
        (None, None) => Err(record::PresolveError::Invariant(invariant::Error::new(
            &"emit::fold::unbounded_row_range",
        ))),
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};

    use crate::{emit, record, working};

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform())
    }

    #[test]
    fn empty_and_over_fixed_cardinalities_are_caught_instead_of_dropped_or_clamped() {
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(1));
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        let card = b
            .add_cardinality(
                vec![x, y],
                problem::constraint::CardinalitySense::AtMost,
                1,
                tag,
            )
            .expect("card");
        b.objective(vec![(x, 1), (y, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let _ = ws.fix_column(
            u32::try_from(x.slot()).expect("x"),
            1,
            record::Fixing::FixedInitially,
            None,
        );
        let _ = ws.fix_column(
            u32::try_from(y.slot()).expect("y"),
            1,
            record::Fixing::FixedInitially,
            None,
        );

        assert!(matches!(
            super::first_empty_row_contradiction(&ws).expect("scan"),
            Some(record::Contradiction::Cardinality {
                constraint,
                min_sum: 2,
                max_sum: 2,
                rhs: 1,
            }) if constraint == card
        ));
        assert!(matches!(
            emit::emit_reduced(&ws, &prob, None, &mut clk),
            Err(record::PresolveError::Invariant(_))
        ));

        // Non-{0,1} fixed value on cardinality column is also caught.
        let mut b2 = problem::builder::Builder::new();
        let xi = b2.add_binary().expect("xi");
        let _ = b2
            .add_cardinality(
                vec![xi],
                problem::constraint::CardinalitySense::AtMost,
                1,
                tag,
            )
            .expect("card2");
        b2.objective(vec![(xi, 1)]).expect("obj");
        let prob2 = b2.build().expect("prob2");
        let mut ws2 = working::Working::from_problem(&prob2, None, &mut clk).expect("ws2");
        if let Some(bx) = ws2.cols.boxes.get_mut(xi.slot()) {
            *bx = milp_core::domain::Bounds::new(2, 2).expect("bounds");
        }
        assert!(matches!(
            super::first_empty_row_contradiction(&ws2).expect("scan2"),
            Some(record::Contradiction::Column { column, .. }) if column == xi
        ));
        assert!(matches!(
            emit::emit_reduced(&ws2, &prob2, None, &mut clk),
            Err(record::PresolveError::Invariant(_))
        ));
    }

    #[test]
    fn range_from_opt_i128_rejects_unbounded_pair() {
        assert!(matches!(
            super::range_from_opt_i128(None, None),
            Err(record::PresolveError::Invariant(_))
        ));
    }

    #[test]
    fn remap_and_fold_terms_rejects_unfixed_dropped_col_while_empty_scan_skips_it() {
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(1));
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 5).expect("x");
        b.add_linear_domain(vec![(x, 1)], milp_core::domain::Range::AtLeast(1), tag)
            .expect("r");
        b.objective(vec![(x, 1)]).expect("obj");
        let prob = b.build().expect("prob");
        let mut clk = test_clock();
        let ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");

        assert_eq!(
            super::first_empty_row_contradiction(&ws).expect("scan"),
            None
        );
        assert!(matches!(
            super::remap_and_fold_terms(&[(0, 1)], &[None], &ws),
            Err(record::PresolveError::Invariant(_))
        ));
    }
}
