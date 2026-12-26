//! Greedy hit-count clique partitioning for linear row terms.

use std::cmp::Reverse;

use milp_core::{clock, problem, util};
use milp_model::kernel;

use super::super::tighten;
use crate::working;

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
    let mut scratch = super::CliqueScratch::default();
    let mut groups = Vec::new();
    assign_row_clique_groups_into(
        ws,
        row_orig_id,
        terms,
        col_cliques,
        cliques,
        &mut scratch,
        &mut groups,
        cancel,
        clock,
    )
    .then_some(groups)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal row partitioner threads reusable scratch and output buffer without extra allocation"
)]
pub(super) fn assign_row_clique_groups_into(
    ws: &working::Working,
    row_orig_id: Option<problem::constraint::Id>,
    terms: &[(u32, i64)],
    col_cliques: &[Vec<(usize, kernel::structure::BinaryPolarity)>],
    cliques: &kernel::structure::CliqueTable,
    scratch: &mut super::CliqueScratch,
    groups: &mut Vec<tighten::CliqueRowGroup>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    scratch.recycle_groups(groups);
    scratch.per_term_charges.clear();
    scratch.sort_charge = 0;

    let hits = &mut scratch.hits;
    hits.clear();
    let records = cliques.records();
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
            return false;
        }
        let cost = util::sat_u64(entries.len().div_ceil(8));
        scratch.per_term_charges.push(cost);
        clock.record(clock::CounterFamily::Detection, cost);
        if let Some(id) = row_orig_id {
            for &(c_idx, pol) in entries {
                if records
                    .get(c_idx)
                    .is_some_and(|rec| rec.support == Some(id))
                {
                    continue;
                }
                hits.push((c_idx, t_idx, pol));
            }
        } else {
            for &(c_idx, pol) in entries {
                hits.push((c_idx, t_idx, pol));
            }
        }
    }
    if hits.len() < 2 {
        return true;
    }
    // Price the sort, run segmentation, run ordering, and claiming pass: `H (1 + log2 H) / 8`.
    let log_hits = u64::from(usize::BITS.saturating_sub(hits.len().leading_zeros()));
    let sort_charge = u64::try_from(hits.len().div_ceil(8))
        .unwrap_or(u64::MAX)
        .saturating_mul(log_hits.saturating_add(1));
    scratch.sort_charge = sort_charge;
    clock.record(clock::CounterFamily::Detection, sort_charge);
    // Stable sort: equal `(clique, term)` keys keep column-entry order, so the first entry wins.
    hits.sort_by_key(|&(c_idx, t_idx, _)| (c_idx, t_idx));

    let runs = &mut scratch.runs;
    collect_runs(hits, runs);
    if runs.is_empty() {
        return true;
    }

    let term_assigned = &mut scratch.term_assigned;
    term_assigned.resize(terms.len(), false);
    term_assigned.fill(false);
    for &(run_start, run_end) in runs.iter() {
        let Some(run) = hits.get(run_start..run_end) else {
            continue;
        };
        let Some(&(c_idx, _, _)) = run.first() else {
            continue;
        };
        let Some(rec) = records.get(c_idx) else {
            continue;
        };
        let mut selected = scratch.term_vec_pool.pop().unwrap_or_default();
        selected.clear();
        let Some(const_offset) = claim_terms(run, terms, term_assigned, &mut selected) else {
            selected.clear();
            scratch.term_vec_pool.push(selected);
            return false;
        };

        if selected.len() < 2 {
            selected.clear();
            scratch.term_vec_pool.push(selected);
            continue;
        }
        for &(t_idx, _, _, _) in &selected {
            if let Some(flag) = term_assigned.get_mut(t_idx) {
                *flag = true;
            }
        }
        let Some(group) = tighten::finish_clique_group(c_idx, rec, selected, const_offset) else {
            return false;
        };
        groups.push(group);
    }

    true
}

/// Collects one `(start, end)` run per clique hit at least twice, by descending hit count.
///
/// Runs start in ascending clique order, so ties break toward the smaller clique index (larger
/// clique).
fn collect_runs(
    hits: &[(usize, usize, kernel::structure::BinaryPolarity)],
    runs: &mut Vec<(usize, usize)>,
) {
    runs.clear();
    let mut start = 0_usize;
    for run in hits.chunk_by(|a, b| a.0 == b.0) {
        let end = start.saturating_add(run.len());
        if run.len() >= 2 {
            runs.push((start, end));
        }
        start = end;
    }
    runs.sort_by_key(|&(run_start, run_end)| {
        (Reverse(run_end.saturating_sub(run_start)), run_start)
    });
}

/// Moves the unassigned terms of `run` into `selected` with their literal weights and returns
/// their accumulated constant offset, or `None` on overflow.
fn claim_terms(
    run: &[(usize, usize, kernel::structure::BinaryPolarity)],
    terms: &[(u32, i64)],
    term_assigned: &[bool],
    selected: &mut super::GroupTermVec,
) -> Option<i128> {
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
    Some(const_offset)
}
