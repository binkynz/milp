//! Clique/GUB row-group indexing, slack computation, and state updates.

use milp_core::{clock, problem, space};
use milp_model::kernel;

use super::coeff;
use super::cover;
use super::fix;
use crate::{record, working};

pub(super) struct CliqueRowGroup {
    pub(super) c_idx: usize,
    pub(super) all_members_present: bool,
    pub(super) const_offset: i128,
    pub(super) min_contrib: i128,
    pub(super) max_contrib: i128,
    pub(super) terms: Vec<(usize, u32, kernel::structure::BinaryPolarity, i128)>,
}

/// Per-column clique membership lists `(clique index, member polarity)` in ascending clique order.
pub(super) type ColumnCliqueIndex = Vec<Vec<(usize, kernel::structure::BinaryPolarity)>>;

/// Whether [`index_clique_columns`] registered at least one in-range clique member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ColumnIndexCoverage {
    /// No clique member maps to a working column.
    Empty,
    /// At least one working column carries a clique membership.
    Indexed,
}

/// Working rows backing every clique in `groups`, or `None` when a clique has no supporting
/// row, is supported by `own` itself, or comes from a row that is dead or clique-weakened.
pub(super) fn clique_backing_rows(
    ws: &working::Working,
    cliques: &kernel::structure::CliqueTable,
    groups: &[CliqueRowGroup],
    own: Option<problem::constraint::Id>,
) -> Option<Vec<usize>> {
    groups
        .iter()
        .map(|g| {
            let support = cliques.records().get(g.c_idx)?.support?;
            if Some(support) == own {
                return None;
            }
            let r_idx = ws
                .form
                .orig_row_map
                .get(support.slot())
                .copied()
                .flatten()?;
            let live = ws.form.rows.get(r_idx).is_some_and(|r| r.live);
            (live && !ws.cliques.weakened_rows.contains(&r_idx)).then_some(r_idx)
        })
        .collect()
}

/// Indexes each binary column to all cliques containing it (with its polarity in that clique).
///
/// `cliques` is ordered largest-first, so smaller clique indices break ties toward larger cliques.
/// The `O(total members)` build is charged to `clock`; cancellation or frame expiry returns
/// `None` before any row tightening starts.
pub(super) fn index_clique_columns(
    num_cols: usize,
    cliques: &kernel::structure::CliqueTable,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<(ColumnCliqueIndex, ColumnIndexCoverage)> {
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(num_cols.div_ceil(8)).unwrap_or(u64::MAX),
    );
    let mut col_cliques: ColumnCliqueIndex = vec![Vec::new(); num_cols];
    let mut coverage = ColumnIndexCoverage::Empty;
    for (c_idx, rec) in cliques.records().iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return None;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(rec.members.len().div_ceil(8)).unwrap_or(u64::MAX),
        );
        for m in &rec.members {
            if let Some(entries) = col_cliques.get_mut(m.column.slot()) {
                entries.push((c_idx, m.polarity));
                coverage = ColumnIndexCoverage::Indexed;
            }
        }
    }

    Some((col_cliques, coverage))
}

pub(super) fn tighten_with_cliques(
    ws: &mut working::Working,
    cliques: &kernel::structure::CliqueTable,
    acceptance: space::Acceptance,
    mut cliques_stale: bool,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if cliques.records().is_empty() {
        return Ok(false);
    }
    let Some((col_cliques, ColumnIndexCoverage::Indexed)) =
        index_clique_columns(ws.cols.boxes.len(), cliques, cancel, clock)
    else {
        return Ok(false);
    };

    let mut progress = false;
    let mut scratch = coeff::CliqueScratch::default();
    let mut row_terms_buf: Vec<(u32, i64)> = Vec::new();
    for r_idx in 0..ws.form.rows.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        let Some(row_ref) = ws.form.rows.get(r_idx) else {
            continue;
        };
        if !row_ref.live || row_ref.terms.len() < 2 {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row_ref.terms.len().div_ceil(8)).unwrap_or(1),
        );

        let Some(groups) = coeff::assign_row_clique_groups_with_scratch(
            ws,
            row_ref.orig_id,
            &row_ref.terms,
            &col_cliques,
            cliques,
            &mut scratch,
            cancel,
            clock,
        ) else {
            continue;
        };
        if groups.is_empty() {
            continue;
        }
        let (row_orig_id, row_guard, row_lower, row_upper) = {
            let Some(row_ref) = ws.form.rows.get(r_idx) else {
                continue;
            };
            row_terms_buf.clear();
            row_terms_buf.extend_from_slice(&row_ref.terms);
            (row_ref.orig_id, row_ref.guard, row_ref.lower, row_ref.upper)
        };
        let row_meta = fix::RowView {
            terms: &row_terms_buf,
            lower: row_lower,
            upper: row_upper,
            orig_id: row_orig_id,
        };

        let Some((row_progress, (clique_least, open_least, clique_most, open_most))) =
            tighten_row_by_groups(ws, r_idx, row_meta, &groups, &mut scratch.term_group)?
        else {
            continue;
        };
        progress |= row_progress;
        // Tightened bounds or fixings can invalidate the extracted clique table
        // (e.g. reducing a knapsack RHS to zero or fixing a cardinality member to 1),
        // so defer coefficient tightening to the next fresh extraction round.
        if row_progress {
            cliques_stale = true;
        }

        // Retire redundant open rows (or drop one redundant side) only when every supporting
        // clique comes from another live row that keeps its sides: a clique derived from a row
        // this rule already weakened (or from no row) is not implied by the reduced rows, so
        // two rows could otherwise drop each other's side and the reduced model would admit
        // points the original rejects.
        let backing_rows = (row_orig_id.is_some()
            && matches!(row_guard, working::Guard::Open)
            && !matches!(acceptance, space::Acceptance::Refusing)
            && !ws.cliques.backing_rows.contains(&r_idx))
        .then(|| clique_backing_rows(ws, cliques, &groups, row_orig_id))
        .flatten();
        if let Some(backing) = backing_rows {
            let upper_redundant = row_upper.is_none_or(|hi| open_most == 0 && clique_most <= hi);
            let lower_redundant = row_lower.is_none_or(|lo| open_least == 0 && clique_least >= lo);
            let weakened = if upper_redundant && lower_redundant {
                if ws.retire_row(r_idx) {
                    ws.log.counts.rows_removed = ws.log.counts.rows_removed.saturating_add(1);
                    if let Some(id) = row_orig_id {
                        ws.log.records.push(record::Record::RowRemoved { row: id });
                    }
                    true
                } else {
                    false
                }
            } else if upper_redundant && row_upper.is_some() {
                if let Some(r_mut) = ws.form.rows.get_mut(r_idx)
                    && r_mut.live
                {
                    r_mut.upper = None;
                    ws.mark_row_dirty(r_idx);
                    true
                } else {
                    false
                }
            } else if lower_redundant
                && row_lower.is_some()
                && let Some(r_mut) = ws.form.rows.get_mut(r_idx)
                && r_mut.live
            {
                r_mut.lower = None;
                ws.mark_row_dirty(r_idx);
                true
            } else {
                false
            };
            if weakened {
                ws.cliques.weakened_rows.insert(r_idx);
                ws.cliques.backing_rows.extend(backing);
                progress = true;
                // Mark `cliques` stale before attempting coefficient tightening on this row,
                // since retiring or dropping a side changes the workspace clique extraction.
                cliques_stale = true;
            }
        }

        // Tighten one-sided open linear row coefficients using clique-partitioned activity spans.
        // Only run while `cliques` matches the current workspace state so replay re-extraction
        // reproduces the exact clique justification and step size; any mutation to this row
        // marks `cliques` stale for subsequent rows.
        if !cliques_stale
            && !clock::CancelToken::any_cancelled(cancel)
            && !clock.is_frame_expired()
            && coeff::tighten_row_coefficients_with_scratch(
                ws,
                r_idx,
                &col_cliques,
                cliques,
                &mut scratch,
                cancel,
                clock,
            )
        {
            progress = true;
            cliques_stale = true;
        }
    }

    Ok(progress)
}

/// Tightens every linear row that supports a GUB link with that link's covering clique.
///
/// Each link costs one binary search into its sorted clique per row term, charged to `clock`.
pub(super) fn tighten_with_gub_links(
    ws: &mut working::Working,
    cliques: &kernel::structure::CliqueTable,
    gubs: &kernel::structure::GubTable,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;
    let mut term_group_buf: Vec<Option<usize>> = Vec::new();
    let mut row_terms_buf: Vec<(u32, i64)> = Vec::new();
    for link in gubs.links() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        let Some(r_idx) = link
            .support
            .and_then(|id| ws.form.orig_row_map.get(id.slot()).copied().flatten())
        else {
            continue;
        };
        let (Some(row_ref), Some(rec)) = (
            ws.form.rows.get(r_idx).filter(|r| r.live),
            cliques.records().get(link.clique_index),
        ) else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(
                row_ref
                    .terms
                    .len()
                    .saturating_mul(cover::ceil_log2(rec.members.len()))
                    .div_ceil(8)
                    .max(1),
            )
            .unwrap_or(u64::MAX),
        );
        // `members` is sorted by literal, hence by column.
        let mut selected: Vec<(usize, u32, kernel::structure::BinaryPolarity, i128)> = Vec::new();
        let mut const_offset = 0_i128;
        for (t_idx, &(slot, a)) in row_ref.terms.iter().enumerate() {
            if a == 0 || !ws.is_binary(slot) {
                continue;
            }
            let Some(pol) = rec
                .members
                .binary_search_by_key(&slot, |m| m.column.get())
                .ok()
                .and_then(|pos| rec.members.get(pos))
                .map(|m| m.polarity)
            else {
                continue;
            };
            let Some((offset, lit_w)) = literal_weight(a, pol) else {
                continue;
            };
            let Some(next) = const_offset.checked_add(offset) else {
                continue;
            };
            const_offset = next;
            selected.push((t_idx, slot, pol, lit_w));
        }
        if selected.len() < 2 {
            continue;
        }
        let Some(group) = finish_clique_group(link.clique_index, rec, selected, const_offset)
        else {
            continue;
        };
        row_terms_buf.clear();
        row_terms_buf.extend_from_slice(&row_ref.terms);
        let row_meta = fix::RowView {
            terms: &row_terms_buf,
            lower: row_ref.lower,
            upper: row_ref.upper,
            orig_id: row_ref.orig_id,
        };
        if let Some((row_progress, _)) =
            tighten_row_by_groups(ws, r_idx, row_meta, &[group], &mut term_group_buf)?
        {
            progress |= row_progress;
        }
    }

    Ok(progress)
}

/// Clique-partitioned row activity `(least, open_least, most, open_most)`.
pub(super) type CliqueRowSpan = (i128, usize, i128, usize);

/// Checks `row` against its clique-partitioned span and applies the implied literal fixings
/// and integer bounds; `None` when the span overflows.
pub(super) fn tighten_row_by_groups(
    ws: &mut working::Working,
    r_idx: usize,
    row: fix::RowView<'_>,
    groups: &[CliqueRowGroup],
    term_group: &mut Vec<Option<usize>>,
) -> Result<Option<(bool, CliqueRowSpan)>, record::Contradiction> {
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
        let c = record::Contradiction::Row {
            row: ws
                .row_ref(r_idx)
                .unwrap_or(record::RowRef::Synthetic(u32::MAX)),
            least: clique_least,
            most: if open_most == 0 { clique_most } else { 0 },
        };
        ws.record_contradiction(c.clone());
        return Err(c);
    }
    if open_most == 0
        && let Some(lo) = row.lower
        && clique_most < lo
    {
        let c = record::Contradiction::Row {
            row: ws
                .row_ref(r_idx)
                .unwrap_or(record::RowRef::Synthetic(u32::MAX)),
            least: if open_least == 0 { clique_least } else { 0 },
            most: clique_most,
        };
        ws.record_contradiction(c.clone());
        return Err(c);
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
) -> Option<CliqueRowGroup> {
    let all_members_present = selected.len() == rec.members.len()
        && matches!(rec.sense, kernel::structure::CliqueSense::ExactlyOne);
    let mut min_lit = if all_members_present { i128::MAX } else { 0 };
    let mut max_lit = if all_members_present { i128::MIN } else { 0 };
    for &(_, _, _, w) in &selected {
        min_lit = min_lit.min(w);
        max_lit = max_lit.max(w);
    }
    Some(CliqueRowGroup {
        c_idx,
        all_members_present,
        const_offset,
        min_contrib: const_offset.checked_add(min_lit)?,
        max_contrib: const_offset.checked_add(max_lit)?,
        terms: selected,
    })
}

pub(super) fn compute_clique_term_slack(
    pos: usize,
    a: i64,
    upper_side: bool,
    term_group: &[Option<usize>],
    groups: &[CliqueRowGroup],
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

pub(super) struct TermCoeffStep {
    pub(super) pos: usize,
    pub(super) old_a: i64,
    pub(super) new_a: i64,
    pub(super) col_lower: i64,
}

pub(super) fn update_tightened_clique_state(
    step: TermCoeffStep,
    term_group: &[Option<usize>],
    groups: &mut [CliqueRowGroup],
    clique_least: &mut i128,
    clique_most: &mut i128,
) -> bool {
    let old_w = i128::from(step.old_a);
    let new_w = i128::from(step.new_a);
    let Some(delta_w) = new_w.checked_sub(old_w) else {
        return false;
    };

    if let Some(g_idx) = term_group.get(step.pos).copied().flatten() {
        let Some(grp) = groups.get_mut(g_idx) else {
            return false;
        };
        let Some(term_entry) = grp.terms.iter_mut().find(|entry| entry.0 == step.pos) else {
            return false;
        };
        match term_entry.2 {
            kernel::structure::BinaryPolarity::One => {
                term_entry.3 = new_w;
            }
            kernel::structure::BinaryPolarity::Zero => {
                let (Some(next_const), Some(neg_new)) =
                    (grp.const_offset.checked_add(delta_w), new_w.checked_neg())
                else {
                    return false;
                };
                grp.const_offset = next_const;
                term_entry.3 = neg_new;
            }
        }
        let mut min_lit = if grp.all_members_present {
            i128::MAX
        } else {
            0
        };
        let mut max_lit = if grp.all_members_present {
            i128::MIN
        } else {
            0
        };
        for &(_, _, _, w) in &grp.terms {
            min_lit = min_lit.min(w);
            max_lit = max_lit.max(w);
        }
        let (Some(next_min), Some(next_max)) = (
            grp.const_offset.checked_add(min_lit),
            grp.const_offset.checked_add(max_lit),
        ) else {
            return false;
        };
        let (Some(new_least), Some(new_most)) = (
            clique_least
                .checked_sub(grp.min_contrib)
                .and_then(|v| v.checked_add(next_min)),
            clique_most
                .checked_sub(grp.max_contrib)
                .and_then(|v| v.checked_add(next_max)),
        ) else {
            return false;
        };
        grp.min_contrib = next_min;
        grp.max_contrib = next_max;
        *clique_least = new_least;
        *clique_most = new_most;

        true
    } else {
        let l = i128::from(step.col_lower);
        let Some(lp1) = l.checked_add(1) else {
            return false;
        };
        let (old_min, old_max) = if step.old_a >= 0 {
            let (Some(mn), Some(mx)) = (old_w.checked_mul(l), old_w.checked_mul(lp1)) else {
                return false;
            };
            (mn, mx)
        } else {
            let (Some(mn), Some(mx)) = (old_w.checked_mul(lp1), old_w.checked_mul(l)) else {
                return false;
            };
            (mn, mx)
        };
        let (new_min, new_max) = if step.new_a >= 0 {
            let (Some(mn), Some(mx)) = (new_w.checked_mul(l), new_w.checked_mul(lp1)) else {
                return false;
            };
            (mn, mx)
        } else {
            let (Some(mn), Some(mx)) = (new_w.checked_mul(lp1), new_w.checked_mul(l)) else {
                return false;
            };
            (mn, mx)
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
}
