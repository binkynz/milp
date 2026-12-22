//! Clique-aware row coefficient tightening and verification.

use std::cmp::Reverse;

use milp_core::{clock, problem};
use milp_model::kernel;

use super::tighten;
use crate::{math, record, working};

/// Reusable scratch buffers for per-row clique group partitioning.
#[derive(Default)]
pub(super) struct CliqueScratch {
    hits: Vec<(usize, usize, kernel::structure::BinaryPolarity)>,
    runs: Vec<(usize, usize)>,
    term_assigned: Vec<bool>,
    pub(super) term_group: Vec<Option<usize>>,
}

pub(super) fn tighten_row_coefficients_with_scratch(
    ws: &mut working::Working,
    r_idx: usize,
    col_cliques: &[Vec<(usize, kernel::structure::BinaryPolarity)>],
    cliques: &kernel::structure::CliqueTable,
    scratch: &mut CliqueScratch,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let Some(row_ref) = ws.form.rows.get(r_idx) else {
        return false;
    };
    if !row_ref.live
        || !matches!(row_ref.guard, working::Guard::Open)
        || row_ref.shadow_of_indicator.is_some()
        || row_ref.terms.len() < 2
        || row_ref.lower.is_none() == row_ref.upper.is_none()
    {
        return false;
    }
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(row_ref.terms.len().div_ceil(8)).unwrap_or(u64::MAX),
    );
    let Some(mut groups) = assign_row_clique_groups_with_scratch(
        ws,
        row_ref.orig_id,
        &row_ref.terms,
        col_cliques,
        cliques,
        scratch,
        cancel,
        clock,
    ) else {
        return false;
    };
    if groups.is_empty() {
        return false;
    }
    let terms_len = row_ref.terms.len();
    let term_group = &mut scratch.term_group;
    term_group.clear();
    term_group.resize(terms_len, None);
    for (g_idx, grp) in groups.iter().enumerate() {
        for &(t_idx, _, _, _) in &grp.terms {
            if let Some(slot) = term_group.get_mut(t_idx) {
                *slot = Some(g_idx);
            }
        }
    }
    let Some((mut clique_least, open_least, mut clique_most, open_most)) =
        compute_clique_row_span(ws, &row_ref.terms, term_group, &groups)
    else {
        return false;
    };

    let upper_side = match (row_ref.lower, row_ref.upper) {
        (None, Some(_)) if open_most == 0 => true,
        (Some(_), None) if open_least == 0 => false,
        _ => return false,
    };

    let mut cur_lo = row_ref.lower;
    let mut cur_hi = row_ref.upper;
    let orig_id = row_ref.orig_id;
    let mut owned_terms: Option<Vec<(u32, i64)>> = None;
    let mut any_changed = false;

    loop {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if any_changed {
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(terms_len.div_ceil(8)).unwrap_or(u64::MAX),
            );
        }
        let mut step_applied = false;
        let mut state_ok = true;

        for pos in 0..terms_len {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                break;
            }
            let term_opt = match (&owned_terms, ws.form.rows.get(r_idx)) {
                (Some(t), _) => t.get(pos).copied(),
                (None, Some(r)) => r.terms.get(pos).copied(),
                (None, None) => None,
            };
            let Some((slot, a)) = term_opt else {
                continue;
            };
            if a.unsigned_abs() <= 1
                || !math::RowMath::is_unit_span_integer(
                    slot as usize,
                    &ws.cols.boxes,
                    &ws.cols.opens,
                    &ws.cols.kinds,
                )
            {
                continue;
            }
            let Some(&bounds) = ws.cols.boxes.get(slot as usize) else {
                continue;
            };
            // Slack evaluation and the incremental group refresh each scan the term's group once.
            let group_len = term_group
                .get(pos)
                .copied()
                .flatten()
                .and_then(|g_idx| groups.get(g_idx))
                .map_or(0, |grp| grp.terms.len());
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(group_len.div_ceil(4))
                    .unwrap_or(u64::MAX)
                    .saturating_add(1),
            );

            let span_anchor = if upper_side {
                clique_most
            } else {
                clique_least
            };
            let Some(m_slack) = tighten::compute_clique_term_slack(
                pos,
                a,
                upper_side,
                term_group,
                &groups,
                span_anchor,
            ) else {
                continue;
            };
            let Some(step) = math::RowMath::try_step_unit_span_tighten_with_slack(
                (cur_lo, cur_hi),
                m_slack,
                bounds.lower(),
                a,
            ) else {
                continue;
            };

            let terms_mut = match owned_terms {
                Some(ref mut t) => t,
                None => {
                    let Some(cloned) = ws.form.rows.get(r_idx).map(|r| r.terms.clone()) else {
                        break;
                    };
                    owned_terms.insert(cloned)
                }
            };
            if let Some(entry) = terms_mut.get_mut(pos) {
                entry.1 = step.new_coeff;
            }
            cur_lo = step.next_lower;
            cur_hi = step.next_upper;
            ws.log.counts.coeffs_tightened = ws.log.counts.coeffs_tightened.saturating_add(1);
            if let Some(id) = orig_id {
                ws.log.records.push(record::Record::CoefficientTightened {
                    row: id,
                    column: problem::column::Id::new(slot),
                    coeff: step.new_coeff,
                });
            }
            step_applied = true;

            if !tighten::update_tightened_clique_state(
                tighten::TermCoeffStep {
                    pos,
                    old_a: a,
                    new_a: step.new_coeff,
                    col_lower: bounds.lower(),
                },
                term_group,
                &mut groups,
                &mut clique_least,
                &mut clique_most,
            ) {
                state_ok = false;
                break;
            }
        }

        if !step_applied {
            break;
        }
        any_changed = true;
        if !state_ok {
            break;
        }
    }

    if any_changed && let Some(terms) = owned_terms {
        if let Some(row_mut) = ws.form.rows.get_mut(r_idx) {
            row_mut.terms = terms;
            row_mut.lower = cur_lo;
            row_mut.upper = cur_hi;
        }
        ws.mark_row_dirty(r_idx);
    }

    any_changed
}

/// Verifies whether clique-partitioned slack extracted from `ws` justifies tightening
/// `col_slot` on open linear `row` to `new_coeff`.
pub(crate) fn verify_row_coeff_tighten_with_cliques(
    ws: &working::Working,
    row: &working::WorkingRow,
    col_slot: u32,
    new_coeff: i64,
    clock: &mut clock::DetClock,
) -> bool {
    if !row.live
        || !matches!(row.guard, working::Guard::Open)
        || row.shadow_of_indicator.is_some()
        || row.terms.len() < 2
        || row.lower.is_none() == row.upper.is_none()
    {
        return false;
    }
    let Some((pos, old_a)) = row
        .terms
        .iter()
        .enumerate()
        .find_map(|(i, &(s, a))| (s == col_slot && a != 0).then_some((i, a)))
    else {
        return false;
    };
    if old_a.unsigned_abs() <= 1
        || !math::RowMath::is_unit_span_integer(
            col_slot as usize,
            &ws.cols.boxes,
            &ws.cols.opens,
            &ws.cols.kinds,
        )
    {
        return false;
    }
    let Some(&bounds) = ws.cols.boxes.get(col_slot as usize) else {
        return false;
    };
    if row
        .terms
        .iter()
        .filter(|&&(s, a)| a != 0 && ws.is_binary(s))
        .count()
        < 2
    {
        return false;
    }

    let extracted = super::extract_dedup_cliques(ws, false, None, clock);
    if extracted.cliques.records().is_empty() {
        return false;
    }
    let Some((col_cliques, tighten::ColumnIndexCoverage::Indexed)) =
        tighten::index_clique_columns(ws.cols.boxes.len(), &extracted.cliques, None, clock)
    else {
        return false;
    };
    let Some(groups) = assign_row_clique_groups(
        ws,
        row.orig_id,
        &row.terms,
        &col_cliques,
        &extracted.cliques,
        None,
        clock,
    ) else {
        return false;
    };
    if groups.is_empty() {
        return false;
    }

    let mut term_group: Vec<Option<usize>> = vec![None; row.terms.len()];
    for (g_idx, grp) in groups.iter().enumerate() {
        for &(t_idx, _, _, _) in &grp.terms {
            if let Some(slot) = term_group.get_mut(t_idx) {
                *slot = Some(g_idx);
            }
        }
    }
    let Some((clique_least, open_least, clique_most, open_most)) =
        compute_clique_row_span(ws, &row.terms, &term_group, &groups)
    else {
        return false;
    };

    let upper_side = match (row.lower, row.upper) {
        (None, Some(_)) if open_most == 0 => true,
        (Some(_), None) if open_least == 0 => false,
        _ => return false,
    };
    let span_anchor = if upper_side {
        clique_most
    } else {
        clique_least
    };
    let Some(m_slack) = tighten::compute_clique_term_slack(
        pos,
        old_a,
        upper_side,
        &term_group,
        &groups,
        span_anchor,
    ) else {
        return false;
    };
    math::RowMath::try_step_unit_span_tighten_with_slack(
        (row.lower, row.upper),
        m_slack,
        bounds.lower(),
        old_a,
    )
    .is_some_and(|step| step.new_coeff == new_coeff)
}

/// Partitions a row's binary terms into disjoint clique groups by greedy hit-count priority.
///
/// Every clique membership of every binary term is gathered once as a
/// `(clique, term, polarity)` hit and stably sorted by `(clique, term)`, so each clique's row hits
/// form one contiguous run. Runs with at least two hits are visited by descending hit count (ties
/// toward the smaller clique index, i.e. the larger clique), and each run claims its terms that
/// are still unassigned, using the polarity of the column's first membership entry for that
/// clique. The whole partition costs `O(H log H)` for `H` row-local clique memberships, all of
/// it charged to `clock`; cancellation or frame expiry returns `None` so callers skip only this
/// row while keeping every row already processed.
pub(super) fn assign_row_clique_groups(
    ws: &working::Working,
    row_orig_id: Option<problem::constraint::Id>,
    terms: &[(u32, i64)],
    col_cliques: &[Vec<(usize, kernel::structure::BinaryPolarity)>],
    cliques: &kernel::structure::CliqueTable,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<Vec<tighten::CliqueRowGroup>> {
    let mut scratch = CliqueScratch::default();
    assign_row_clique_groups_with_scratch(
        ws,
        row_orig_id,
        terms,
        col_cliques,
        cliques,
        &mut scratch,
        cancel,
        clock,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal row partitioner threads reusable scratch without extra allocation"
)]
pub(super) fn assign_row_clique_groups_with_scratch(
    ws: &working::Working,
    row_orig_id: Option<problem::constraint::Id>,
    terms: &[(u32, i64)],
    col_cliques: &[Vec<(usize, kernel::structure::BinaryPolarity)>],
    cliques: &kernel::structure::CliqueTable,
    scratch: &mut CliqueScratch,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<Vec<tighten::CliqueRowGroup>> {
    let hits = &mut scratch.hits;
    hits.clear();
    for (t_idx, &(slot, a)) in terms.iter().enumerate() {
        if a == 0 || !ws.is_binary(slot) {
            continue;
        }
        let Some(entries) = col_cliques.get(slot as usize) else {
            continue;
        };
        if entries.is_empty() {
            continue;
        }
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return None;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(entries.len().div_ceil(8)).unwrap_or(u64::MAX),
        );
        for &(c_idx, pol) in entries {
            if let Some(id) = row_orig_id
                && cliques
                    .records()
                    .get(c_idx)
                    .is_some_and(|rec| rec.support == Some(id))
            {
                continue;
            }
            hits.push((c_idx, t_idx, pol));
        }
    }
    if hits.len() < 2 {
        return Some(Vec::new());
    }
    // Price the sort, run segmentation, run ordering, and claiming pass: `H (1 + log2 H) / 8`.
    let log_hits = u64::from(usize::BITS.saturating_sub(hits.len().leading_zeros()));
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(hits.len().div_ceil(8))
            .unwrap_or(u64::MAX)
            .saturating_mul(log_hits.saturating_add(1)),
    );
    // Stable sort: equal `(clique, term)` keys keep column-entry order, so the first entry wins.
    hits.sort_by_key(|&(c_idx, t_idx, _)| (c_idx, t_idx));

    // One `(start, end)` run per clique hit at least twice by this row.
    let runs = &mut scratch.runs;
    runs.clear();
    let mut start = 0_usize;
    while let Some(&(c_idx, _, _)) = hits.get(start) {
        let len = hits
            .get(start..)
            .map_or(0, |tail| {
                tail.iter().take_while(|hit| hit.0 == c_idx).count()
            })
            .max(1);
        let end = start.saturating_add(len);
        if len >= 2 {
            runs.push((start, end));
        }
        start = end;
    }
    if runs.is_empty() {
        return Some(Vec::new());
    }
    // Larger hit count first; runs start in ascending clique order, so ties break toward the
    // smaller clique index (larger clique).
    runs.sort_by_key(|&(run_start, run_end)| {
        (Reverse(run_end.saturating_sub(run_start)), run_start)
    });

    let term_assigned = &mut scratch.term_assigned;
    term_assigned.resize(terms.len(), false);
    term_assigned.fill(false);
    let mut groups: Vec<tighten::CliqueRowGroup> = Vec::new();
    for &(run_start, run_end) in runs.iter() {
        let Some(run) = hits.get(run_start..run_end) else {
            continue;
        };
        let Some(&(c_idx, _, _)) = run.first() else {
            continue;
        };
        let Some(rec) = cliques.records().get(c_idx) else {
            continue;
        };
        let mut selected: Vec<(usize, u32, kernel::structure::BinaryPolarity, i128)> = Vec::new();
        let mut const_offset = 0_i128;
        let mut prev_term: Option<usize> = None;

        for &(_, t_idx, pol) in run {
            if prev_term == Some(t_idx) {
                continue;
            }
            prev_term = Some(t_idx);
            if term_assigned.get(t_idx).copied().unwrap_or(true) {
                continue;
            }
            let Some(&(slot, a)) = terms.get(t_idx) else {
                continue;
            };
            let (offset, lit_w) = tighten::literal_weight(a, pol)?;
            const_offset = const_offset.checked_add(offset)?;
            selected.push((t_idx, slot, pol, lit_w));
        }

        if selected.len() < 2 {
            continue;
        }
        for &(t_idx, _, _, _) in &selected {
            if let Some(flag) = term_assigned.get_mut(t_idx) {
                *flag = true;
            }
        }
        groups.push(tighten::finish_clique_group(
            c_idx,
            rec,
            selected,
            const_offset,
        )?);
    }

    Some(groups)
}

pub(super) fn compute_clique_row_span(
    ws: &working::Working,
    terms: &[(u32, i64)],
    term_group: &[Option<usize>],
    groups: &[tighten::CliqueRowGroup],
) -> Option<(i128, usize, i128, usize)> {
    let mut clique_least = 0_i128;
    let mut open_least = 0_usize;
    let mut clique_most = 0_i128;
    let mut open_most = 0_usize;

    for (t_idx, &(slot, a)) in terms.iter().enumerate() {
        if term_group.get(t_idx).copied().flatten().is_some() || a == 0 {
            continue;
        }
        let idx = slot as usize;
        let (Some(&b), Some(&o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
            continue;
        };
        let a_w = i128::from(a);
        if a > 0 {
            if o.lower_open {
                open_least = open_least.saturating_add(1);
            } else {
                let term = a_w.checked_mul(i128::from(b.lower()))?;
                clique_least = clique_least.checked_add(term)?;
            }
            if o.upper_open {
                open_most = open_most.saturating_add(1);
            } else {
                let term = a_w.checked_mul(i128::from(b.upper()))?;
                clique_most = clique_most.checked_add(term)?;
            }
        } else {
            if o.upper_open {
                open_least = open_least.saturating_add(1);
            } else {
                let term = a_w.checked_mul(i128::from(b.upper()))?;
                clique_least = clique_least.checked_add(term)?;
            }
            if o.lower_open {
                open_most = open_most.saturating_add(1);
            } else {
                let term = a_w.checked_mul(i128::from(b.lower()))?;
                clique_most = clique_most.checked_add(term)?;
            }
        }
    }

    for grp in groups {
        clique_least = clique_least.checked_add(grp.min_contrib)?;
        clique_most = clique_most.checked_add(grp.max_contrib)?;
    }

    Some((clique_least, open_least, clique_most, open_most))
}

/// Drops one side of a two-sided open linear row if proven redundant by either its
/// box span or clique-backed activity bounds (preserving backing-row guards).
pub(crate) fn drop_redundant_row_side(
    ws: &mut working::Working,
    r_idx: usize,
    clock: &mut clock::DetClock,
) -> bool {
    let Some(row_ref) = ws.form.rows.get(r_idx) else {
        return false;
    };
    if !row_ref.live
        || !matches!(row_ref.guard, working::Guard::Open)
        || row_ref.shadow_of_indicator.is_some()
        || row_ref.lower.is_none()
        || row_ref.upper.is_none()
    {
        return false;
    }
    let (Some(lo), Some(hi)) = (row_ref.lower, row_ref.upper) else {
        return false;
    };
    let row_orig_id = row_ref.orig_id;
    let terms_len = row_ref.terms.len();
    if let Some(span) = math::Span::over(&row_ref.terms, &ws.cols.boxes, &ws.cols.opens) {
        let upper_red = span.open_most == 0 && span.most <= hi;
        let lower_red = span.open_least == 0 && span.least >= lo;
        if upper_red != lower_red
            && let Some(r_mut) = ws.form.rows.get_mut(r_idx)
        {
            if upper_red {
                r_mut.upper = None;
            } else {
                r_mut.lower = None;
            }
            ws.mark_row_dirty(r_idx);
            return true;
        }
    }
    if row_orig_id.is_none() || terms_len < 2 || ws.cliques.backing_rows.contains(&r_idx) {
        return false;
    }
    let extracted = super::extract_dedup_cliques(ws, false, None, clock);
    if extracted.cliques.records().is_empty() {
        return false;
    }
    let Some((col_cliques, tighten::ColumnIndexCoverage::Indexed)) =
        tighten::index_clique_columns(ws.cols.boxes.len(), &extracted.cliques, None, clock)
    else {
        return false;
    };
    let Some(row_terms_ref) = ws.form.rows.get(r_idx).map(|r| &r.terms) else {
        return false;
    };
    let Some(groups) = assign_row_clique_groups(
        ws,
        row_orig_id,
        row_terms_ref,
        &col_cliques,
        &extracted.cliques,
        None,
        clock,
    ) else {
        return false;
    };
    if groups.is_empty() {
        return false;
    }
    let Some(backing) = tighten::clique_backing_rows(ws, &extracted.cliques, &groups, row_orig_id)
    else {
        return false;
    };
    let mut term_group: Vec<Option<usize>> = vec![None; row_terms_ref.len()];
    for (g_idx, grp) in groups.iter().enumerate() {
        for &(t_idx, _, _, _) in &grp.terms {
            if let Some(slot) = term_group.get_mut(t_idx) {
                *slot = Some(g_idx);
            }
        }
    }
    let Some((clique_least, open_least, clique_most, open_most)) =
        compute_clique_row_span(ws, row_terms_ref, &term_group, &groups)
    else {
        return false;
    };
    let upper_red = open_most == 0 && clique_most <= hi;
    let lower_red = open_least == 0 && clique_least >= lo;
    if upper_red == lower_red {
        return false;
    }
    if let Some(r_mut) = ws.form.rows.get_mut(r_idx)
        && r_mut.live
    {
        if upper_red {
            r_mut.upper = None;
        } else {
            r_mut.lower = None;
        }
        ws.mark_row_dirty(r_idx);
        ws.cliques.weakened_rows.insert(r_idx);
        ws.cliques.backing_rows.extend(backing);
        return true;
    }
    false
}
