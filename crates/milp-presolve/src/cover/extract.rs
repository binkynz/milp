//! Extraction of cardinality covering groups from native cardinalities and linear rows.

use milp_core::{clock, domain, problem};

use crate::working;

/// Collects all cardinality switch budgets `sum_{i} y_i <= K` (`K >= 1`) from BOTH
/// native cardinalities (`AtMost`, `AtLeast`, `Equal`) and normalized linear binary rows.
///
/// Charges scanned terms to `CounterFamily::Detection` and returns the groups collected
/// so far if the clock frame expires.
#[must_use]
pub(crate) fn extract_covering_groups(
    ws: &working::Working,
    clock: &mut clock::DetClock,
) -> Vec<super::CoveringGroup> {
    let mut groups = Vec::new();
    let mut literals_buf = Vec::new();

    for card in &ws.form.cardinalities {
        if clock.is_frame_expired() {
            break;
        }
        if !card.live || card.rhs == 0 || card.columns.len() < 2 {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(card.columns.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        literals_buf.clear();
        let lit_trig = match card.sense {
            problem::constraint::CardinalitySense::AtMost
            | problem::constraint::CardinalitySense::Equal => 1_i64,
            problem::constraint::CardinalitySense::AtLeast => 0_i64,
        };
        let mut fixed_ones = 0_u32;
        let mut fixed_zeros = 0_u32;
        let mut valid = true;
        for &s in &card.columns {
            if ws.is_binary(s) {
                literals_buf.push((s, lit_trig));
            } else if ws.fixed_value(s) == Some(1) {
                fixed_ones = fixed_ones.saturating_add(1);
            } else if ws.fixed_value(s) == Some(0) {
                fixed_zeros = fixed_zeros.saturating_add(1);
            } else {
                valid = false;
                break;
            }
        }
        let eff_rhs = card.rhs.saturating_sub(fixed_ones);
        let min_lits = if fixed_ones > 0 || fixed_zeros > 0 {
            2
        } else {
            3
        };
        if valid
            && eff_rhs >= 1
            && let Ok(rhs_usize) = usize::try_from(eff_rhs)
            && literals_buf.len() >= min_lits
            && literals_buf.len() > rhs_usize
        {
            match card.sense {
                problem::constraint::CardinalitySense::AtMost
                | problem::constraint::CardinalitySense::Equal => {
                    let sense =
                        if matches!(card.sense, problem::constraint::CardinalitySense::Equal)
                            && eff_rhs == 1
                        {
                            super::GroupSense::ExactlyOne
                        } else {
                            super::GroupSense::AtMost
                        };
                    groups.push(super::CoveringGroup {
                        literals: literals_buf.clone(),
                        budget_k: eff_rhs,
                        sense,
                        source: card.orig_id,
                    });
                }
                problem::constraint::CardinalitySense::AtLeast => {
                    if let Ok(budget_k) = u32::try_from(literals_buf.len() - rhs_usize) {
                        groups.push(super::CoveringGroup {
                            literals: literals_buf.clone(),
                            budget_k,
                            sense: super::GroupSense::AtMost,
                            source: card.orig_id,
                        });
                    }
                }
            }
        }
    }

    for row in &ws.form.rows {
        if clock.is_frame_expired() {
            break;
        }
        if !row.live || row.terms.len() < 3 || row.shadow_of_indicator.is_some() {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        if let Some(group) =
            extract_linear_covering_group_with_min_nz(ws, row, None, 3, &mut literals_buf)
        {
            groups.push(group);
        }
    }

    groups.sort_by(|a, b| {
        a.budget_k
            .cmp(&b.budget_k)
            .then_with(|| a.literals.len().cmp(&b.literals.len()))
            .then_with(|| a.sense.cmp(&b.sense))
            .then_with(|| a.literals.cmp(&b.literals))
    });

    groups
}

pub(super) fn extract_linear_covering_group_with_buf(
    ws: &working::Working,
    row: &working::WorkingRow,
    overrides: Option<&[(u32, (i64, i64))]>,
    literals_buf: &mut Vec<(u32, i64)>,
) -> Option<super::CoveringGroup> {
    extract_linear_covering_group_with_min_nz(ws, row, overrides, 2, literals_buf)
}

fn extract_linear_covering_group_with_min_nz(
    ws: &working::Working,
    row: &working::WorkingRow,
    overrides: Option<&[(u32, (i64, i64))]>,
    min_nonzero: usize,
    literals_buf: &mut Vec<(u32, i64)>,
) -> Option<super::CoveringGroup> {
    if !row.live || row.terms.len() < min_nonzero || row.shadow_of_indicator.is_some() {
        return None;
    }

    extract_linear_covering_side(
        ws,
        row,
        overrides,
        min_nonzero,
        domain::Side::Upper,
        literals_buf,
    )
    .or_else(|| {
        extract_linear_covering_side(
            ws,
            row,
            overrides,
            min_nonzero,
            domain::Side::Lower,
            literals_buf,
        )
    })
}

fn extract_linear_covering_side(
    ws: &working::Working,
    row: &working::WorkingRow,
    overrides: Option<&[(u32, (i64, i64))]>,
    min_nonzero: usize,
    side: domain::Side,
    literals: &mut Vec<(u32, i64)>,
) -> Option<super::CoveringGroup> {
    let (raw_rhs, negate) = match side {
        domain::Side::Upper => (row.upper?, false),
        domain::Side::Lower => (row.lower?, true),
    };
    let mut rhs_adj = if negate {
        raw_rhs.checked_neg()?
    } else {
        raw_rhs
    };
    let mut neg_count = 0_i128;
    let mut nonzero_terms = 0_usize;
    literals.clear();
    let mut has_new_fixing = overrides.is_none();

    for &(s, a) in &row.terms {
        if a == 0 {
            continue;
        }
        nonzero_terms = nonzero_terms.saturating_add(1);
        let idx = s as usize;
        let b = ws.cols.boxes.get(idx)?;
        let o = ws.cols.opens.get(idx)?;
        let ov_b = overrides.and_then(|mp| super::sorted_bounds_get(mp, s));
        let (eff_lo, eff_hi, closed) = match ov_b {
            Some((ol, oh)) => {
                let lo = if o.lower_open { ol } else { b.lower().max(ol) };
                let hi = if o.upper_open { oh } else { b.upper().min(oh) };
                (lo, hi, true)
            }
            None => (b.lower(), b.upper(), o.both_bounded()),
        };
        let eff_a = if negate {
            i128::from(a).checked_neg()?
        } else {
            i128::from(a)
        };
        if closed && eff_lo == eff_hi {
            if overrides.is_some() && !(o.both_bounded() && b.is_fixed()) {
                has_new_fixing = true;
            }
            rhs_adj = rhs_adj.checked_sub(eff_a.checked_mul(i128::from(eff_lo))?)?;
            continue;
        }
        if !ws.is_binary(s) || a.unsigned_abs() != 1 {
            return None;
        }
        if eff_a < 0 {
            neg_count = neg_count.checked_add(1)?;
        }
        let trig = if eff_a > 0 { 1 } else { 0 };
        literals.push((s, trig));
    }
    if !has_new_fixing || nonzero_terms < min_nonzero {
        return None;
    }

    let rhs_i128 = rhs_adj.checked_add(neg_count)?;
    let budget_k = u32::try_from(rhs_i128).ok()?;
    let budget_usize = usize::try_from(budget_k).ok()?;
    if budget_k == 0 || literals.len() <= budget_usize {
        return None;
    }

    let sense = match side {
        domain::Side::Upper if budget_k == 1 && row.lower == Some(raw_rhs) => {
            super::GroupSense::ExactlyOne
        }
        domain::Side::Upper | domain::Side::Lower => super::GroupSense::AtMost,
    };

    Some(super::CoveringGroup {
        literals: literals.clone(),
        budget_k,
        sense,
        source: row.orig_id,
    })
}
