//! Clique-group fixings, non-clique implied bounds, and literal helpers.

use milp_core::{domain, problem};
use milp_model::kernel;

use super::tighten;
use crate::{math, record, working};

/// Borrowed view of the row fields read during clique-group fixing and bound tightening.
#[derive(Clone, Copy)]
pub(super) struct RowView<'a> {
    pub(super) terms: &'a [(u32, i64)],
    pub(super) lower: Option<i128>,
    pub(super) upper: Option<i128>,
    pub(super) orig_id: Option<problem::constraint::Id>,
}

pub(super) fn apply_clique_group_fixings(
    ws: &mut working::Working,
    row: RowView<'_>,
    groups: &[tighten::CliqueRowGroup],
    clique_least: i128,
    open_least: usize,
    clique_most: i128,
    open_most: usize,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;
    for grp in groups {
        let Some(rest_least) = clique_least.checked_sub(grp.min_contrib) else {
            continue;
        };
        let Some(rest_most) = clique_most.checked_sub(grp.max_contrib) else {
            continue;
        };
        // The two extreme weights on each side give every leave-one-out extreme in `O(k)`.
        let weights = || grp.terms.iter().map(|&(_, _, _, w)| w).enumerate();
        let low = two_extremes(weights(), |a, b| a < b);
        let high = two_extremes(weights(), |a, b| a > b);
        for (pos, &(_, slot, pol, w)) in grp.terms.iter().enumerate() {
            // Check whether setting literal `L_j = 1` violates either row side.
            let mut forbid_one = false;
            if open_least == 0
                && let Some(hi) = row.upper
                && let Some(one_least) = rest_least
                    .checked_add(grp.const_offset)
                    .and_then(|v| v.checked_add(w))
                && one_least > hi
            {
                forbid_one = true;
            }
            if !forbid_one
                && open_most == 0
                && let Some(lo) = row.lower
                && let Some(one_most) = rest_most
                    .checked_add(grp.const_offset)
                    .and_then(|v| v.checked_add(w))
                && one_most < lo
            {
                forbid_one = true;
            }
            if forbid_one {
                let val = match pol {
                    kernel::structure::BinaryPolarity::One => 0,
                    kernel::structure::BinaryPolarity::Zero => 1,
                };
                if fix_clique_column(ws, slot, val, row.orig_id)? {
                    progress = true;
                }
                continue;
            }

            // Check whether setting literal `L_j = 0` violates either row side.
            let mut rem_min = leave_one_out(low, pos).unwrap_or(i128::MAX);
            let mut rem_max = leave_one_out(high, pos).unwrap_or(i128::MIN);
            if !grp.all_members_present {
                rem_min = rem_min.min(0);
                rem_max = rem_max.max(0);
            }
            let mut forbid_zero = false;
            if open_least == 0
                && let Some(hi) = row.upper
                && let Some(zero_least) = rest_least
                    .checked_add(grp.const_offset)
                    .and_then(|v| v.checked_add(rem_min))
                && zero_least > hi
            {
                forbid_zero = true;
            }
            if !forbid_zero
                && open_most == 0
                && let Some(lo) = row.lower
                && let Some(zero_most) = rest_most
                    .checked_add(grp.const_offset)
                    .and_then(|v| v.checked_add(rem_max))
                && zero_most < lo
            {
                forbid_zero = true;
            }
            if forbid_zero {
                let val = match pol {
                    kernel::structure::BinaryPolarity::One => 1,
                    kernel::structure::BinaryPolarity::Zero => 0,
                };
                if fix_clique_column(ws, slot, val, row.orig_id)? {
                    progress = true;
                }
            }
        }
    }

    Ok(progress)
}

/// First and second extreme `(position, weight)` under `better`, ties toward the lower position.
pub(super) type TwoExtremes = (Option<(usize, i128)>, Option<(usize, i128)>);

pub(super) fn two_extremes(
    weights: impl Iterator<Item = (usize, i128)>,
    better: impl Fn(i128, i128) -> bool,
) -> TwoExtremes {
    let mut first: Option<(usize, i128)> = None;
    let mut second: Option<(usize, i128)> = None;
    for (pos, w) in weights {
        if first.is_none_or(|(_, f)| better(w, f)) {
            second = first;
            first = Some((pos, w));
        } else if second.is_none_or(|(_, s)| better(w, s)) {
            second = Some((pos, w));
        }
    }
    (first, second)
}

/// Extreme weight over every position except `pos`.
pub(super) fn leave_one_out((first, second): TwoExtremes, pos: usize) -> Option<i128> {
    match first {
        Some((p, _)) if p == pos => second.map(|(_, w)| w),
        other => other.map(|(_, w)| w),
    }
}

pub(super) fn apply_non_clique_implied_bounds(
    ws: &mut working::Working,
    row: RowView<'_>,
    term_group: &[Option<usize>],
    clique_least: i128,
    open_least: usize,
    clique_most: i128,
    open_most: usize,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;
    for (t_idx, &(slot, a)) in row.terms.iter().enumerate() {
        if term_group.get(t_idx).copied().flatten().is_some() || a == 0 {
            continue;
        }
        let idx = slot as usize;
        if !ws
            .cols
            .kinds
            .get(idx)
            .is_some_and(|k| matches!(k, problem::column::Integrality::Integer))
        {
            continue;
        }
        let (Some(b), Some(o)) = (
            ws.cols.boxes.get(idx).copied(),
            ws.cols.opens.get(idx).copied(),
        ) else {
            continue;
        };
        let coeff = i128::from(a);

        // Upper row side: a^T x <= U
        if let Some(u) = row.upper {
            if a > 0 && (open_least == 0 || (open_least == 1 && o.lower_open)) {
                let min_rest = if o.lower_open {
                    Some(clique_least)
                } else {
                    coeff
                        .checked_mul(i128::from(b.lower()))
                        .and_then(|c| clique_least.checked_sub(c))
                };
                if let Some(rest) = min_rest
                    && let Some(rem) = u.checked_sub(rest)
                    && let Some(raw_ub) = math::RowMath::floor_div(rem, coeff)
                    && let Ok(val) = i64::try_from(raw_ub)
                    && domain::Bounds::admits(i128::from(val))
                    && (o.upper_open || val < b.upper())
                    && tighten_clique_column(ws, slot, domain::Side::Upper, val, row.orig_id)?
                {
                    progress = true;
                }
            } else if a < 0 && (open_least == 0 || (open_least == 1 && o.upper_open)) {
                let min_rest = if o.upper_open {
                    Some(clique_least)
                } else {
                    coeff
                        .checked_mul(i128::from(b.upper()))
                        .and_then(|c| clique_least.checked_sub(c))
                };
                if let Some(rest) = min_rest
                    && let Some(rem) = u.checked_sub(rest)
                    && let Some(raw_lb) = math::RowMath::ceil_div(rem, coeff)
                    && let Ok(val) = i64::try_from(raw_lb)
                    && domain::Bounds::admits(i128::from(val))
                    && (o.lower_open || val > b.lower())
                    && tighten_clique_column(ws, slot, domain::Side::Lower, val, row.orig_id)?
                {
                    progress = true;
                }
            }
        }

        // Refresh box/open in case upper-side check tightened this column.
        let (Some(b2), Some(o2)) = (
            ws.cols.boxes.get(idx).copied(),
            ws.cols.opens.get(idx).copied(),
        ) else {
            continue;
        };
        if let Some(l) = row.lower {
            if a > 0 && (open_most == 0 || (open_most == 1 && o2.upper_open)) {
                let max_rest = if o2.upper_open {
                    Some(clique_most)
                } else {
                    coeff
                        .checked_mul(i128::from(b2.upper()))
                        .and_then(|c| clique_most.checked_sub(c))
                };
                if let Some(rest) = max_rest
                    && let Some(rem) = l.checked_sub(rest)
                    && let Some(raw_lb) = math::RowMath::ceil_div(rem, coeff)
                    && let Ok(val) = i64::try_from(raw_lb)
                    && domain::Bounds::admits(i128::from(val))
                    && (o2.lower_open || val > b2.lower())
                    && tighten_clique_column(ws, slot, domain::Side::Lower, val, row.orig_id)?
                {
                    progress = true;
                }
            } else if a < 0 && (open_most == 0 || (open_most == 1 && o2.lower_open)) {
                let max_rest = if o2.lower_open {
                    Some(clique_most)
                } else {
                    coeff
                        .checked_mul(i128::from(b2.lower()))
                        .and_then(|c| clique_most.checked_sub(c))
                };
                if let Some(rest) = max_rest
                    && let Some(rem) = l.checked_sub(rest)
                    && let Some(raw_ub) = math::RowMath::floor_div(rem, coeff)
                    && let Ok(val) = i64::try_from(raw_ub)
                    && domain::Bounds::admits(i128::from(val))
                    && (o2.upper_open || val < b2.upper())
                    && tighten_clique_column(ws, slot, domain::Side::Upper, val, row.orig_id)?
                {
                    progress = true;
                }
            }
        }
    }

    Ok(progress)
}

pub(super) fn fix_clique_column(
    ws: &mut working::Working,
    slot: u32,
    value: i64,
    witness: Option<problem::constraint::Id>,
) -> Result<bool, record::Contradiction> {
    match ws.fix_column(slot, value, record::Fixing::Implication, witness) {
        working::BoundUpdate::Infeasible => {
            Err(ws
                .log
                .contradiction
                .clone()
                .unwrap_or(record::Contradiction::Column {
                    column: problem::column::Id::new(slot),
                    row: witness,
                }))
        }
        working::BoundUpdate::Updated => Ok(true),
        working::BoundUpdate::Unchanged => Ok(false),
    }
}

pub(super) fn tighten_clique_column(
    ws: &mut working::Working,
    slot: u32,
    side: domain::Side,
    value: i64,
    witness: Option<problem::constraint::Id>,
) -> Result<bool, record::Contradiction> {
    match ws.tighten_bound(slot, side, value, record::Fixing::Implication, witness) {
        working::BoundUpdate::Infeasible => {
            Err(ws
                .log
                .contradiction
                .clone()
                .unwrap_or(record::Contradiction::Column {
                    column: problem::column::Id::new(slot),
                    row: witness,
                }))
        }
        working::BoundUpdate::Updated => Ok(true),
        working::BoundUpdate::Unchanged => Ok(false),
    }
}

pub(super) const fn literal_node_id(lit: kernel::structure::BinaryLiteral) -> u32 {
    let base = (lit.column.get()).saturating_mul(2);
    match lit.polarity {
        kernel::structure::BinaryPolarity::One => base,
        kernel::structure::BinaryPolarity::Zero => base | 1,
    }
}

pub(super) const fn negated_literal(
    lit: kernel::structure::BinaryLiteral,
) -> kernel::structure::BinaryLiteral {
    kernel::structure::BinaryLiteral {
        column: lit.column,
        polarity: lit.polarity.negated(),
    }
}
