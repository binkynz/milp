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
                progress |= ws.try_fix(slot, val, record::Fixing::Implication, row.orig_id)?;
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
                progress |= ws.try_fix(slot, val, record::Fixing::Implication, row.orig_id)?;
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

/// Tightens every integer column outside the clique groups against both row sides.
pub(super) fn apply_non_clique_implied_bounds(
    ws: &mut working::Working,
    row: RowView<'_>,
    term_group: &[Option<usize>],
    clique_least: i128,
    open_least: usize,
    clique_most: i128,
    open_most: usize,
) -> Result<bool, record::Contradiction> {
    let span = math::Span {
        least: clique_least,
        most: clique_most,
        open_least,
        open_most,
    };
    let kind = problem::column::Integrality::Integer;
    let mut progress = false;
    for (t_idx, &(slot, a)) in row.terms.iter().enumerate() {
        if term_group.get(t_idx).copied().flatten().is_some() || a == 0 {
            continue;
        }
        let idx = slot as usize;
        if ws.cols.kinds.get(idx) != Some(&kind) {
            continue;
        }
        for (row_side, rhs) in [
            (domain::Side::Upper, row.upper),
            (domain::Side::Lower, row.lower),
        ] {
            // Re-read the box: the upper side may just have tightened this column.
            let (Some(b), Some(o), Some(rhs)) =
                (ws.cols.boxes.get(idx), ws.cols.opens.get(idx), rhs)
            else {
                continue;
            };
            let column = (b.lower(), b.upper(), o.lower_open, o.upper_open);
            if let math::SideBound::Tighter(side, value) =
                math::RowMath::bound_from_side(a, column, kind, row_side, rhs, span)
            {
                let fixing = record::Fixing::Implication;
                progress |= ws.try_tighten(slot, side, value, fixing, row.orig_id)?;
            }
        }
    }

    Ok(progress)
}

pub(super) const fn literal_node_id(lit: kernel::structure::BinaryLiteral) -> u32 {
    let base = (lit.column.get()).saturating_mul(2);
    match lit.polarity {
        kernel::structure::BinaryPolarity::One => base,
        kernel::structure::BinaryPolarity::Zero => base | 1,
    }
}
