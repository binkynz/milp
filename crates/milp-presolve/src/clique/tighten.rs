//! Clique/GUB row-group indexing, slack computation, and state updates.

mod group;

use milp_core::{clock, domain, problem, space, util};
use milp_model::kernel;

use super::coeff;
use super::cover;
use super::fix;
use crate::{pacer, record, working};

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

/// Clique-partitioned row activity `(least, open_least, most, open_most)`.
pub(super) type CliqueRowSpan = (i128, usize, i128, usize);

pub(super) struct TermCoeffStep {
    pub(super) pos: usize,
    pub(super) old_a: i64,
    pub(super) new_a: i64,
    pub(super) col_lower: i64,
}

/// Evidence that `groups` bound a row: each clique with its supporting row, or `None` when one has
/// no support.
fn clique_supports(
    groups: &[CliqueRowGroup],
    cliques: &kernel::structure::CliqueTable,
) -> Option<Vec<record::CliqueSupport>> {
    groups
        .iter()
        .map(|g| {
            Some(record::CliqueSupport {
                row: cliques.records().get(g.c_idx)?.support?,
                members: g
                    .terms
                    .iter()
                    .map(|&(_, slot, polarity, _)| kernel::structure::BinaryLiteral {
                        column: problem::column::Id::new(slot),
                        polarity,
                    })
                    .collect(),
            })
        })
        .collect()
}

/// Drops `side` of row `r_idx` and logs it with the cliques of `groups` that make it redundant.
fn drop_side_logged(
    ws: &mut working::Working,
    r_idx: usize,
    side: domain::Side,
    groups: &[CliqueRowGroup],
    cliques: &kernel::structure::CliqueTable,
) -> bool {
    let (Some(row), Some(supports)) = (
        ws.form.rows.get(r_idx).and_then(|r| r.orig_id),
        clique_supports(groups, cliques),
    ) else {
        return false;
    };
    if !ws.drop_row_side(r_idx, side) {
        return false;
    }
    ws.log.push_bookkeeping(record::Record::RowSideDropped {
        row,
        side,
        cliques: supports,
    });
    true
}

/// Collects into `out` the working rows backing every clique in `groups`; `false` when a clique has
/// no supporting row, is supported by `own` itself, or comes from a dead or clique-weakened row.
fn clique_backing_rows_into(
    ws: &working::Working,
    cliques: &kernel::structure::CliqueTable,
    groups: &[CliqueRowGroup],
    own: Option<problem::constraint::Id>,
    out: &mut Vec<usize>,
) -> bool {
    out.clear();
    let records = cliques.records();
    for g in groups {
        let Some(support) = records.get(g.c_idx).and_then(|rec| rec.support) else {
            return false;
        };
        if Some(support) == own {
            return false;
        }
        let Some(r_idx) = ws.form.orig_row_map.get(support.slot()).copied().flatten() else {
            return false;
        };
        let live = ws.form.rows.get(r_idx).is_some_and(|r| r.live);
        if !live || ws.cliques.weakened_rows.contains(&r_idx) {
            return false;
        }
        out.push(r_idx);
    }
    true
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
        util::sat_u64(num_cols.div_ceil(8)),
    );
    let mut col_cliques: ColumnCliqueIndex = vec![Vec::new(); num_cols];
    let mut coverage = ColumnIndexCoverage::Empty;
    for (c_idx, rec) in cliques.records().iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return None;
        }
        clock.record(
            clock::CounterFamily::Detection,
            util::sat_u64(rec.members.len().div_ceil(8)),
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

/// Retires a redundant row, or drops its one redundant side, and returns whether it did.
///
/// Every supporting clique must come from another live row that keeps its sides: a clique derived
/// from a row this rule already weakened (or from no row) is not implied by the reduced rows, so
/// two rows could otherwise drop each other's side and the reduced model would admit points the
/// original rejects.
fn weaken_redundant_row(
    ws: &mut working::Working,
    r_idx: usize,
    row: fix::RowView<'_>,
    (clique_least, open_least, clique_most, open_most): CliqueRowSpan,
    groups: &[CliqueRowGroup],
    cliques: &kernel::structure::CliqueTable,
    backing: &mut Vec<usize>,
) -> bool {
    if row.orig_id.is_none()
        || ws.cliques.backing_rows.contains(&r_idx)
        || !clique_backing_rows_into(ws, cliques, groups, row.orig_id, backing)
    {
        return false;
    }
    let upper_redundant = row
        .upper
        .is_none_or(|hi| open_most == 0 && clique_most <= hi);
    let lower_redundant = row
        .lower
        .is_none_or(|lo| open_least == 0 && clique_least >= lo);
    let weakened = if upper_redundant && lower_redundant {
        ws.retire_row_logged(r_idx)
    } else {
        let side = if upper_redundant && row.upper.is_some() {
            Some(domain::Side::Upper)
        } else {
            (lower_redundant && row.lower.is_some()).then_some(domain::Side::Lower)
        };
        side.is_some_and(|side| drop_side_logged(ws, r_idx, side, groups, cliques))
    };
    if weakened {
        ws.cliques.weakened_rows.insert(r_idx);
        ws.cliques.backing_rows.extend(backing.iter().copied());
    }
    weakened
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
    let mut groups_buf: Vec<CliqueRowGroup> = Vec::new();
    let mut row_terms_buf: Vec<(u32, i64)> = Vec::new();
    let mut backing_buf: Vec<usize> = Vec::new();
    for r_idx in 0..ws.form.rows.len() {
        if pacer::interrupted(cancel, clock) {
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
        let row_orig_id = row_ref.orig_id;
        let row_guard = row_ref.guard;
        let row_lower = row_ref.lower;
        let row_upper = row_ref.upper;

        if !coeff::assign_row_clique_groups_into(
            ws,
            row_orig_id,
            &row_ref.terms,
            &col_cliques,
            cliques,
            &mut scratch,
            &mut groups_buf,
            cancel,
            clock,
        ) || groups_buf.is_empty()
        {
            continue;
        }
        row_terms_buf.clear();
        row_terms_buf.extend_from_slice(&row_ref.terms);
        let row_meta = fix::RowView {
            terms: &row_terms_buf,
            lower: row_lower,
            upper: row_upper,
            orig_id: row_orig_id,
        };

        let Some((row_progress, span)) = group::tighten_row_by_groups(
            ws,
            r_idx,
            row_meta,
            &groups_buf,
            &mut scratch.term_group,
        )?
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

        let may_weaken = matches!(row_guard, working::Guard::Open)
            && !matches!(acceptance, space::Acceptance::Refusing);
        if may_weaken
            && weaken_redundant_row(
                ws,
                r_idx,
                row_meta,
                span,
                &groups_buf,
                cliques,
                &mut backing_buf,
            )
        {
            progress = true;
            // Mark `cliques` stale before attempting coefficient tightening on this row,
            // since retiring or dropping a side changes the workspace clique extraction.
            cliques_stale = true;
        }

        // Tighten one-sided open linear row coefficients using clique-partitioned activity spans.
        // Only run while `cliques` matches the current workspace state so replay re-extraction
        // reproduces the exact clique justification and step size; any mutation to this row
        // marks `cliques` stale for subsequent rows.
        if !cliques_stale
            && !pacer::interrupted(cancel, clock)
            && coeff::tighten_row_coefficients_reusing_groups(
                ws,
                r_idx,
                &mut groups_buf,
                span,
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
    let mut selected_buf: Vec<(usize, u32, kernel::structure::BinaryPolarity, i128)> = Vec::new();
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
            cliques.record(link.clique_index),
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
        selected_buf.clear();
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
            let Some((offset, lit_w)) = group::literal_weight(a, pol) else {
                continue;
            };
            let Some(next) = const_offset.checked_add(offset) else {
                continue;
            };
            const_offset = next;
            selected_buf.push((t_idx, slot, pol, lit_w));
        }
        if selected_buf.len() < 2 {
            continue;
        }
        let selected = std::mem::take(&mut selected_buf);
        let Some(mut grp) =
            group::finish_clique_group(link.clique_index.slot(), rec, selected, const_offset)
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
        let res = group::tighten_row_by_groups(
            ws,
            r_idx,
            row_meta,
            std::slice::from_ref(&grp),
            &mut term_group_buf,
        );
        grp.terms.clear();
        selected_buf = grp.terms;
        if let Some((row_progress, _)) = res? {
            progress |= row_progress;
        }
    }

    Ok(progress)
}

pub(super) fn literal_weight(
    a: i64,
    pol: kernel::structure::BinaryPolarity,
) -> Option<(i128, i128)> {
    group::literal_weight(a, pol)
}

pub(super) fn finish_clique_group(
    c_idx: usize,
    rec: &kernel::structure::CliqueRecord,
    selected: Vec<(usize, u32, kernel::structure::BinaryPolarity, i128)>,
    const_offset: i128,
) -> Option<CliqueRowGroup> {
    group::finish_clique_group(c_idx, rec, selected, const_offset)
}

pub(super) fn compute_clique_term_slack(
    pos: usize,
    a: i64,
    upper_side: bool,
    term_group: &[Option<usize>],
    groups: &[CliqueRowGroup],
    span_anchor: i128,
) -> Option<i128> {
    group::compute_clique_term_slack(pos, a, upper_side, term_group, groups, span_anchor)
}

pub(super) fn update_tightened_clique_state(
    step: TermCoeffStep,
    term_group: &[Option<usize>],
    groups: &mut [CliqueRowGroup],
    clique_least: &mut i128,
    clique_most: &mut i128,
) -> bool {
    group::update_tightened_clique_state(step, term_group, groups, clique_least, clique_most)
}
