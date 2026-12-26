//! Generalized upper bound (GUB) link extraction over binary cliques.

use std::cmp;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::clock;
use milp_core::problem::{column, constraint};
use milp_core::space::validity;
use milp_core::util;

use crate::kernel::model;

pub(super) fn extract_structure_gubs(
    km: &model::Model,
    out: &mut super::Structure,
    validity: validity::Validity,
    clock: &mut clock::DetClock,
) {
    if out.cliques.records().is_empty() || clock.is_frame_expired() {
        return;
    }

    let mut seen_gubs: BTreeSet<(column::Id, super::CliqueId)> = BTreeSet::new();
    for (c_idx, rec) in out.cliques.records().iter().enumerate() {
        if clock.is_frame_expired() {
            return;
        }
        clock.record(clock::CounterFamily::Detection, 1);
        let c_id = super::CliqueId::new(c_idx);
        if rec.sense == super::CliqueSense::ExactlyOne
            && let Some(first) = rec.members.first()
            && seen_gubs.insert((first.column, c_id))
        {
            out.gubs.insert(super::GubLink {
                target: first.column,
                clique_index: c_id,
                support: rec.support,
                validity: rec.validity,
            });
        }
    }

    let cols = km.columns();
    let mut bin_terms: Vec<model::CsrTerm> = Vec::new();
    let mut non_bin: Vec<model::CsrTerm> = Vec::new();
    let mut gub_scratch = WeightedGubScratch::default();

    for (slot, row) in km.linear_rows().iter().enumerate() {
        if clock.is_frame_expired() {
            break;
        }
        let terms = km.linear_terms(slot);
        if terms.len() < 3 {
            clock.record(clock::CounterFamily::Detection, 1);
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );

        bin_terms.clear();
        non_bin.clear();
        for &t in terms {
            if t.coeff == 0 {
                continue;
            }
            let Some(spec) = cols.get(t.column.slot()) else {
                continue;
            };
            if let (Some(lo), Some(hi)) = (spec.lower.finite(), spec.upper.finite())
                && lo == hi
            {
                continue;
            }
            if spec.binary {
                bin_terms.push(t);
            } else {
                non_bin.push(t);
            }
        }
        if non_bin.len() > 1 || bin_terms.len().saturating_add(non_bin.len()) < 3 {
            continue;
        }

        if let [only_nb] = non_bin.as_slice() {
            if bin_terms.len() >= 2
                && let Some(c_idx) =
                    find_covering_clique(row.id, only_nb.column, &bin_terms, &out.cliques, clock)
                && seen_gubs.insert((only_nb.column, c_idx))
            {
                out.gubs.insert(super::GubLink {
                    target: only_nb.column,
                    clique_index: c_idx,
                    support: Some(row.id),
                    validity,
                });
            }
        } else if bin_terms.len() >= 3 {
            let (lo, hi) = row.range.bounds();
            let is_weighted_or_eq =
                bin_terms.iter().any(|t| t.coeff.unsigned_abs() != 1) || (lo.is_some() && lo == hi);
            if !is_weighted_or_eq {
                continue;
            }
            if let Some((target, c_idx)) =
                find_weighted_gub(row.id, &bin_terms, &out.cliques, &mut gub_scratch, clock)
                && seen_gubs.insert((target, c_idx))
            {
                out.gubs.insert(super::GubLink {
                    target,
                    clique_index: c_idx,
                    support: Some(row.id),
                    validity,
                });
            }
        }
    }
}

/// Reusable per-row buffers for [`find_weighted_gub`].
#[derive(Default)]
pub(super) struct WeightedGubScratch {
    /// Clique degree of each binary term, in row order.
    degrees: Vec<usize>,
    /// Binary terms as `(column, term index)` sorted by column.
    sorted_terms: Vec<(column::Id, usize)>,
    /// Per-clique verdict from [`sole_uncovered_term`], memoized for the current row.
    sole_uncovered: BTreeMap<super::CliqueId, Option<usize>>,
    /// Best covering clique per target term index.
    per_target: BTreeMap<usize, CoverChoice>,
}

/// Preference of a clique covering a target's remaining terms, compared field by field.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CoverRank {
    exactly_one: bool,
    /// Holds exactly the remaining terms.
    tight: bool,
    /// `usize::MAX - members`: smaller cliques rank higher.
    shortness: usize,
    row_supported: bool,
}

impl CoverRank {
    fn of(rec: &super::CliqueRecord, rest_len: usize) -> Self {
        Self {
            exactly_one: rec.sense == super::CliqueSense::ExactlyOne,
            tight: rec.members.len() == rest_len,
            shortness: usize::MAX.saturating_sub(rec.members.len()),
            row_supported: rec.support.is_some(),
        }
    }
}

/// Covering clique chosen for one target: the best rank, then the lowest clique index.
#[derive(Clone, Copy)]
struct CoverChoice {
    rank: CoverRank,
    clique: super::CliqueId,
}

impl CoverChoice {
    fn beats(self, other: Self) -> bool {
        self.rank > other.rank || (self.rank == other.rank && self.clique < other.clique)
    }
}

/// Selects the best `(target, clique)` GUB link for a weighted or equality row whose
/// terms are all binary.
///
/// Every binary term is a candidate target whose remaining terms must be covered by a
/// clique not supported by this row. Such a clique contains the row's rarest column
/// unless the target is that column (then the second rarest), and it covers the
/// remaining terms of exactly one target: the only term whose column it misses. One
/// sorted merge per clique of those two columns therefore finds every covering pair,
/// so the cost is the visited cliques plus one row sort, not a scan per target.
pub(super) fn find_weighted_gub(
    row_id: constraint::Id,
    bin_terms: &[model::CsrTerm],
    cliques: &super::CliqueTable,
    scratch: &mut WeightedGubScratch,
    clock: &mut clock::DetClock,
) -> Option<(column::Id, super::CliqueId)> {
    let rest_len = bin_terms.len().saturating_sub(1);
    if rest_len < 2 || clock.is_frame_expired() {
        return None;
    }
    let row_ops = u64::try_from(bin_terms.len().div_ceil(8).max(1)).unwrap_or(1);
    clock.record(clock::CounterFamily::Detection, row_ops);

    scratch.degrees.clear();
    scratch
        .degrees
        .extend(bin_terms.iter().map(|t| cliques.cliques_of(t.column).len()));
    let (rarest_idx, runner_up) = two_rarest(&scratch.degrees)?;
    // A zero-degree term must be the target; two of them leave no coverable target.
    let zero_count = scratch.degrees.iter().filter(|&&cnt| cnt == 0).count();
    if zero_count > 1 {
        return None;
    }
    let only_rarest = zero_count == 1;

    clock.record(clock::CounterFamily::Detection, row_ops);
    scratch.sorted_terms.clear();
    scratch.sorted_terms.extend(
        bin_terms
            .iter()
            .enumerate()
            .map(|(i, term)| (term.column, i)),
    );
    scratch.sorted_terms.sort_unstable();
    scratch.sole_uncovered.clear();
    scratch.per_target.clear();

    // Cliques of the rarest column cover every other target; cliques of the runner-up
    // cover the rarest term itself.
    let passes = [
        (bin_terms.get(rarest_idx), None),
        (runner_up.and_then(|i| bin_terms.get(i)), Some(rarest_idx)),
    ];
    for (pivot, required) in passes {
        let Some(pivot) = pivot else {
            continue;
        };
        if only_rarest && required.is_none() {
            continue;
        }
        for &c_idx in cliques.cliques_of(pivot.column) {
            if clock.is_frame_expired() {
                break;
            }
            let c_id = super::CliqueId::new(c_idx);
            let Some(rec) = cliques.record(c_id) else {
                continue;
            };
            if rec.support == Some(row_id) || rec.members.len() < rest_len {
                clock.record(clock::CounterFamily::Detection, 1);
                continue;
            }
            let verdict = match scratch.sole_uncovered.get(&c_id) {
                Some(&known) => {
                    clock.record(clock::CounterFamily::Detection, 1);
                    known
                }
                None => {
                    let merged = rec.members.len().saturating_add(rest_len);
                    clock.record(
                        clock::CounterFamily::Detection,
                        util::sat_u64(merged.div_ceil(8).max(1)),
                    );
                    let found = sole_uncovered_term(rec, &scratch.sorted_terms);
                    scratch.sole_uncovered.insert(c_id, found);
                    found
                }
            };
            let Some(target_idx) = verdict else {
                continue;
            };
            let covers = match required {
                Some(req) => target_idx == req,
                None => target_idx != rarest_idx,
            };
            if !covers {
                continue;
            }
            let choice = CoverChoice {
                rank: CoverRank::of(rec, rest_len),
                clique: c_id,
            };
            let slot = scratch.per_target.entry(target_idx).or_insert(choice);
            if choice.beats(*slot) {
                *slot = choice;
            }
        }
    }

    best_link(bin_terms, cliques, &scratch.per_target)
}

/// Indices of the terms with the lowest and second lowest clique degree, first index on ties.
fn two_rarest(degrees: &[usize]) -> Option<(usize, Option<usize>)> {
    let lowest = |skip: Option<usize>| {
        degrees
            .iter()
            .enumerate()
            .filter(|&(i, _)| Some(i) != skip)
            .min_by_key(|&(_, &cnt)| cnt)
            .map(|(i, _)| i)
    };
    let rarest = lowest(None)?;
    Some((rarest, lowest(Some(rarest))))
}

/// Picks the link with the best clique, then the largest target coefficient, then the lowest
/// clique and column.
fn best_link(
    bin_terms: &[model::CsrTerm],
    cliques: &super::CliqueTable,
    per_target: &BTreeMap<usize, CoverChoice>,
) -> Option<(column::Id, super::CliqueId)> {
    let rest_len = bin_terms.len().saturating_sub(1);
    per_target
        .iter()
        .filter_map(|(&target_idx, choice)| {
            let term = bin_terms.get(target_idx)?;
            let rank = CoverRank::of(cliques.record(choice.clique)?, rest_len);
            let quality = (
                rank.exactly_one,
                rank.tight,
                rank.shortness,
                term.coeff.unsigned_abs(),
            );
            Some((quality, choice.clique, term.column))
        })
        .min_by_key(|&(quality, clique, column)| (cmp::Reverse(quality), clique, column))
        .map(|(_, clique, column)| (column, clique))
}

/// Returns the index of the only term in `sorted_terms` whose column `rec` misses, or
/// `None` when `rec` repeats a column (both polarities of one variable) or misses zero
/// or several terms.
///
/// `sorted_terms` is `(column, term index)` sorted by column, and `rec.members` is in
/// canonical sorted order (columns non-decreasing), so a single merge decides coverage.
fn sole_uncovered_term(
    rec: &super::CliqueRecord,
    sorted_terms: &[(column::Id, usize)],
) -> Option<usize> {
    if rec
        .members
        .iter()
        .zip(rec.members.iter().skip(1))
        .any(|(a, b)| a.column == b.column)
    {
        return None;
    }
    let mut members = rec.members.iter().map(|m| m.column).peekable();
    let mut sole: Option<usize> = None;
    let mut uncovered = 0_usize;
    for &(col, idx) in sorted_terms {
        while members.next_if(|&m| m < col).is_some() {}
        if members.peek() != Some(&col) {
            uncovered = uncovered.saturating_add(1);
            if uncovered > 1 {
                return None;
            }
            sole = Some(idx);
        }
    }
    sole
}

/// Best clique holding every column of `bin_terms` but not `target`, no column twice, and not
/// supported by `row_id`. Members are sorted, so membership is a binary search and a repeated
/// column sits in adjacent slots.
pub(super) fn find_covering_clique(
    row_id: constraint::Id,
    target: column::Id,
    bin_terms: &[model::CsrTerm],
    cliques: &super::CliqueTable,
    clock: &mut clock::DetClock,
) -> Option<super::CliqueId> {
    if bin_terms.len() < 2 || clock.is_frame_expired() {
        return None;
    }
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(bin_terms.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut rarest: Option<(column::Id, usize)> = None;
    for t in bin_terms {
        let cnt = cliques.cliques_of(t.column).len();
        if cnt == 0 {
            return None;
        }
        if rarest.is_none_or(|(_, best_cnt)| cnt < best_cnt) {
            rarest = Some((t.column, cnt));
        }
    }
    let (rarest_col, _) = rarest?;

    let mut best: Option<(bool, bool, usize, bool, super::CliqueId)> = None;
    for &c_idx in cliques.cliques_of(rarest_col) {
        if clock.is_frame_expired() {
            break;
        }
        let c_id = super::CliqueId::new(c_idx);
        let Some(rec) = cliques.record(c_id) else {
            continue;
        };
        if rec.support == Some(row_id) || rec.members.len() < bin_terms.len() {
            clock.record(clock::CounterFamily::Detection, 1);
            continue;
        }
        let probes = bin_terms.len().saturating_add(1);
        let search = probes.saturating_mul(
            usize::try_from(usize::BITS.saturating_sub(rec.members.len().leading_zeros()))
                .unwrap_or(usize::MAX),
        );
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(rec.members.len().saturating_add(search).div_ceil(8).max(1)).unwrap_or(1),
        );
        let holds = |col: column::Id| rec.members.binary_search_by_key(&col, |m| m.column).is_ok();
        if holds(target)
            || rec
                .members
                .iter()
                .zip(rec.members.iter().skip(1))
                .any(|(a, b)| a.column == b.column)
            || !bin_terms.iter().all(|t| holds(t.column))
        {
            continue;
        }
        let key = (
            rec.sense == super::CliqueSense::ExactlyOne,
            rec.members.len() == bin_terms.len(),
            usize::MAX.saturating_sub(rec.members.len()),
            rec.support.is_some(),
            c_id,
        );
        let better = best.is_none_or(|b| {
            (key.0, key.1, key.2, key.3) > (b.0, b.1, b.2, b.3)
                || ((key.0, key.1, key.2, key.3) == (b.0, b.1, b.2, b.3) && key.4 < b.4)
        });
        if better {
            best = Some(key);
        }
    }

    best.map(|(_, _, _, _, c_id)| c_id)
}

impl super::CliqueTable {
    pub(super) fn retain_with_map<F: FnMut(validity::Validity) -> bool>(
        &mut self,
        mut pred: F,
    ) -> Vec<Option<super::CliqueId>> {
        let mut next = 0_usize;
        let mut remap = Vec::with_capacity(self.records.len());
        self.records.retain(|rec| {
            let keep = pred(rec.validity);
            remap.push(keep.then(|| {
                let id = super::CliqueId::new(next);
                next = next.saturating_add(1);
                id
            }));
            keep
        });
        self.by_col.clear();
        for (idx, rec) in self.records.iter().enumerate() {
            let mut prev_col: Option<column::Id> = None;
            for member in &rec.members {
                if prev_col != Some(member.column) {
                    super::push_column_index(&mut self.by_col, member.column, idx);
                    prev_col = Some(member.column);
                }
            }
        }
        remap
    }
}

impl super::GubTable {
    pub(super) fn retain_with_clique_map<F: FnMut(validity::Validity) -> bool>(
        &mut self,
        mut pred: F,
        map: &[Option<super::CliqueId>],
    ) {
        self.links.retain_mut(|link| {
            if !pred(link.validity) {
                return false;
            }
            match map.get(link.clique_index.slot()).copied().flatten() {
                Some(new_id) => {
                    link.clique_index = new_id;
                    true
                }
                None => false,
            }
        });
    }
}
