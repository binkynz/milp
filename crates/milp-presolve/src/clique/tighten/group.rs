//! Clique-group row tightening, slack evaluation, and incremental coefficient state updates.

use milp_model::kernel;

use super::super::coeff;
use super::super::fix;
use crate::{record, working};

/// Checks `row` against its clique-partitioned span and applies the implied literal fixings
/// and integer bounds; `None` when the span overflows.
pub(super) fn tighten_row_by_groups(
    ws: &mut working::Working,
    r_idx: usize,
    row: fix::RowView<'_>,
    groups: &[super::CliqueRowGroup],
    term_group: &mut Vec<Option<usize>>,
) -> Result<Option<(bool, super::CliqueRowSpan)>, record::Contradiction> {
    term_group.clear();
    term_group.resize(row.terms.len(), None);
    for (g_idx, grp) in groups.iter().enumerate() {
        for &(t_idx, _, _, _) in &grp.terms {
            if let Some(slot) = term_group.get_mut(t_idx) {
                *slot = Some(g_idx);
            }
        }
    }

    let Some((clique_least, open_least, clique_most, open_most)) =
        coeff::compute_clique_row_span(ws, row.terms, term_group, groups)
    else {
        return Ok(None);
    };

    // Check infeasibility on upper and lower row sides.
    if open_least == 0
        && let Some(hi) = row.upper
        && clique_least > hi
    {
        let row =
            ws.row_ref(r_idx)
                .unwrap_or(record::RowRef::Synthetic(record::SyntheticRow::new(
                    u32::MAX,
                )));
        return Err(ws.reject(record::Contradiction::Row {
            row,
            least: clique_least,
            most: if open_most == 0 { clique_most } else { 0 },
        }));
    }
    if open_most == 0
        && let Some(lo) = row.lower
        && clique_most < lo
    {
        let row =
            ws.row_ref(r_idx)
                .unwrap_or(record::RowRef::Synthetic(record::SyntheticRow::new(
                    u32::MAX,
                )));
        return Err(ws.reject(record::Contradiction::Row {
            row,
            least: if open_least == 0 { clique_least } else { 0 },
            most: clique_most,
        }));
    }

    // Tighten clique literals and non-clique integer columns using clique-tightened bounds.
    let fixed = fix::apply_clique_group_fixings(
        ws,
        row,
        groups,
        clique_least,
        open_least,
        clique_most,
        open_most,
    )?;
    let bounded = fix::apply_non_clique_implied_bounds(
        ws,
        row,
        term_group,
        clique_least,
        open_least,
        clique_most,
        open_most,
    )?;

    Ok(Some((
        fixed || bounded,
        (clique_least, open_least, clique_most, open_most),
    )))
}

/// Splits term `a * x` into a constant and a literal weight for a clique member of polarity `pol`.
pub(super) fn literal_weight(
    a: i64,
    pol: kernel::structure::BinaryPolarity,
) -> Option<(i128, i128)> {
    let a_w = i128::from(a);
    match pol {
        kernel::structure::BinaryPolarity::One => Some((0, a_w)),
        kernel::structure::BinaryPolarity::Zero => Some((a_w, a_w.checked_neg()?)),
    }
}

/// Builds the clique group of `rec` from its selected row terms; `None` on overflow.
pub(super) fn finish_clique_group(
    c_idx: usize,
    rec: &kernel::structure::CliqueRecord,
    selected: Vec<(usize, u32, kernel::structure::BinaryPolarity, i128)>,
    const_offset: i128,
) -> Option<super::CliqueRowGroup> {
    let all_members_present = selected.len() == rec.members.len()
        && matches!(rec.sense, kernel::structure::CliqueSense::ExactlyOne);
    let (min_contrib, max_contrib) = contribution(&selected, all_members_present, const_offset)?;
    Some(super::CliqueRowGroup {
        c_idx,
        all_members_present,
        const_offset,
        min_contrib,
        max_contrib,
        terms: selected,
    })
}

pub(super) fn compute_clique_term_slack(
    pos: usize,
    a: i64,
    upper_side: bool,
    term_group: &[Option<usize>],
    groups: &[super::CliqueRowGroup],
    span_anchor: i128,
) -> Option<i128> {
    if let Some(g_idx) = term_group.get(pos).copied().flatten() {
        let grp = groups.get(g_idx)?;
        let (g_pos, &(_, _, pol, w)) = grp
            .terms
            .iter()
            .enumerate()
            .find(|&(_, &(t_idx, _, _, _))| t_idx == pos)?;
        let fixed_lit_one = if upper_side {
            (matches!(pol, kernel::structure::BinaryPolarity::One) && a < 0)
                || (matches!(pol, kernel::structure::BinaryPolarity::Zero) && a > 0)
        } else {
            (matches!(pol, kernel::structure::BinaryPolarity::One) && a > 0)
                || (matches!(pol, kernel::structure::BinaryPolarity::Zero) && a < 0)
        };
        let rest_anchor = span_anchor.checked_sub(if upper_side {
            grp.max_contrib
        } else {
            grp.min_contrib
        })?;
        let grp_tight = if fixed_lit_one {
            grp.const_offset.checked_add(w)
        } else if upper_side {
            let mut rem_max = if grp.all_members_present {
                i128::MIN
            } else {
                0
            };
            for (other_pos, &(_, _, _, ow)) in grp.terms.iter().enumerate() {
                if other_pos != g_pos {
                    rem_max = rem_max.max(ow);
                }
            }
            (rem_max != i128::MIN)
                .then(|| grp.const_offset.checked_add(rem_max))
                .flatten()
        } else {
            let mut rem_min = if grp.all_members_present {
                i128::MAX
            } else {
                0
            };
            for (other_pos, &(_, _, _, ow)) in grp.terms.iter().enumerate() {
                if other_pos != g_pos {
                    rem_min = rem_min.min(ow);
                }
            }
            (rem_min != i128::MAX)
                .then(|| grp.const_offset.checked_add(rem_min))
                .flatten()
        }?;

        rest_anchor.checked_add(grp_tight)
    } else if upper_side {
        if a > 0 {
            span_anchor.checked_sub(i128::from(a))
        } else {
            span_anchor.checked_add(i128::from(a))
        }
    } else if a < 0 {
        span_anchor.checked_sub(i128::from(a))
    } else {
        span_anchor.checked_add(i128::from(a))
    }
}

pub(super) fn update_tightened_clique_state(
    step: super::TermCoeffStep,
    term_group: &[Option<usize>],
    groups: &mut [super::CliqueRowGroup],
    clique_least: &mut i128,
    clique_most: &mut i128,
) -> bool {
    let (old_w, new_w) = (i128::from(step.old_a), i128::from(step.new_a));
    let ranges = if let Some(g_idx) = term_group.get(step.pos).copied().flatten() {
        groups
            .get_mut(g_idx)
            .and_then(|grp| reweight_group_term(grp, step.pos, old_w, new_w))
    } else {
        let lower = i128::from(step.col_lower);
        unit_span_range(old_w, lower).zip(unit_span_range(new_w, lower))
    };
    let Some(((old_min, old_max), (new_min, new_max))) = ranges else {
        return false;
    };
    let (Some(new_least), Some(new_most)) = (
        clique_least
            .checked_sub(old_min)
            .and_then(|v| v.checked_add(new_min)),
        clique_most
            .checked_sub(old_max)
            .and_then(|v| v.checked_add(new_max)),
    ) else {
        return false;
    };
    *clique_least = new_least;
    *clique_most = new_most;
    true
}

/// Activity range `(least, most)`.
type Range = (i128, i128);

/// Range of `w * x` over `x` in `[lower, lower + 1]`; `None` on overflow.
fn unit_span_range(w: i128, lower: i128) -> Option<Range> {
    let at_lower = w.checked_mul(lower)?;
    let at_upper = w.checked_mul(lower.checked_add(1)?)?;
    Some((at_lower.min(at_upper), at_lower.max(at_upper)))
}

/// Replaces weight `old_w` by `new_w` on the member of `grp` at row position `pos` and returns the
/// group's contribution before and after; `None` on overflow, leaving `grp` unusable.
fn reweight_group_term(
    grp: &mut super::CliqueRowGroup,
    pos: usize,
    old_w: i128,
    new_w: i128,
) -> Option<(Range, Range)> {
    let term = grp.terms.iter_mut().find(|entry| entry.0 == pos)?;
    match term.2 {
        kernel::structure::BinaryPolarity::One => term.3 = new_w,
        kernel::structure::BinaryPolarity::Zero => {
            grp.const_offset = grp.const_offset.checked_add(new_w.checked_sub(old_w)?)?;
            term.3 = new_w.checked_neg()?;
        }
    }
    let old = (grp.min_contrib, grp.max_contrib);
    let new = contribution(&grp.terms, grp.all_members_present, grp.const_offset)?;
    (grp.min_contrib, grp.max_contrib) = new;
    Some((old, new))
}

/// Contribution range of a clique group whose members sum to one exactly when `exactly_one`, and to
/// at most one otherwise.
fn contribution(
    terms: &[(usize, u32, kernel::structure::BinaryPolarity, i128)],
    exactly_one: bool,
    const_offset: i128,
) -> Option<Range> {
    let mut min_lit = if exactly_one { i128::MAX } else { 0 };
    let mut max_lit = if exactly_one { i128::MIN } else { 0 };
    for &(_, _, _, w) in terms {
        min_lit = min_lit.min(w);
        max_lit = max_lit.max(w);
    }
    Some((
        const_offset.checked_add(min_lit)?,
        const_offset.checked_add(max_lit)?,
    ))
}
