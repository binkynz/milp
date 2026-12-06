//! Clique-aware row activity evaluation and coefficient strengthening helpers.

use std::cmp::Reverse;

use milp_core::model::row;

use crate::clique;
use crate::working::{row as working_row, strengthen};

const MAX_PARTITION_CANDIDATES: usize = 64;

/// Evaluation mode for clique-aware row activity calculation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EvalColumnMode {
    All,
    Excluding(u32),
    Pinned { column: u32, value: i64 },
}

/// Which activity bound side(s) a caller needs from clique-partitioned evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NeedBound {
    Both,
    LeastOnly,
    MostOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SideSense {
    Upper,
    Lower,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CandidateState {
    Active,
    Retired,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColUsage {
    Free,
    Used,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExactValidity {
    Valid,
    Invalid,
}

struct CachedCliqueGroup {
    c_idx: usize,
    hits: Vec<(u32, clique::Polarity)>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct RawCliqueHit {
    c_idx: usize,
    col_slot: u32,
    pol: clique::Polarity,
}

/// Reusable flat workspace eliminating `BTreeMap` and single-hit sorting in [`RowCliqueCache`].
pub(crate) struct RowCliqueWorkspace {
    counts: Vec<u16>,
    last_col: Vec<u32>,
    touched: Vec<usize>,
    bin_slots: Vec<u32>,
    raw_hits: Vec<RawCliqueHit>,
}

impl RowCliqueWorkspace {
    /// Creates an empty [`RowCliqueWorkspace`] sized for `table.cliques().len()`.
    pub(crate) fn new(num_cliques: usize) -> Self {
        Self {
            counts: vec![0; num_cliques],
            last_col: vec![0; num_cliques],
            touched: Vec::new(),
            bin_slots: Vec::new(),
            raw_hits: Vec::new(),
        }
    }
}

/// Row-scoped index of cliques sharing at least two binary variables with a matrix row.
pub(crate) struct RowCliqueCache {
    groups: Vec<CachedCliqueGroup>,
}

impl RowCliqueCache {
    /// Scans [`clique::CliqueTable`] literal buckets once for all unit-span binary columns in
    /// `terms` and retains only cliques touching at least two distinct columns in `terms`.
    pub(crate) fn new(
        table: &clique::CliqueTable,
        terms: &[(u32, i64)],
        columns: working_row::ColumnView<'_>,
    ) -> Self {
        if table.cliques().is_empty() {
            return Self { groups: Vec::new() };
        }
        let mut ws = RowCliqueWorkspace::new(table.cliques().len());
        Self::new_with_workspace(table, terms, columns, &mut ws)
    }

    /// Reuses `ws` buffers to index row-relevant cliques without per-row workspace allocation or
    /// sorting single-hit entries.
    pub(crate) fn new_with_workspace(
        table: &clique::CliqueTable,
        terms: &[(u32, i64)],
        columns: working_row::ColumnView<'_>,
        ws: &mut RowCliqueWorkspace,
    ) -> Self {
        if table.cliques().is_empty() {
            return Self { groups: Vec::new() };
        }
        if ws.counts.len() < table.cliques().len() {
            ws.counts.resize(table.cliques().len(), 0);
            ws.last_col.resize(table.cliques().len(), 0);
        }
        ws.bin_slots.clear();
        for &(slot, a) in terms {
            if a == 0 {
                continue;
            }
            if let Ok(idx) = usize::try_from(slot)
                && strengthen::RowMath::is_unit_span_integer(
                    idx,
                    columns.boxes,
                    columns.opens,
                    columns.kinds,
                )
            {
                ws.bin_slots.push(slot);
            }
        }
        ws.bin_slots.sort_unstable();
        ws.bin_slots.dedup();
        if ws.bin_slots.len() < 2 {
            return Self { groups: Vec::new() };
        }

        ws.touched.clear();
        for idx in 0..ws.bin_slots.len() {
            let Some(&col_slot) = ws.bin_slots.get(idx) else {
                continue;
            };
            for pol in [clique::Polarity::Negated, clique::Polarity::Positive] {
                if let Some(lit) = clique::Literal::new(col_slot, pol) {
                    for &c_idx in table.by_literal(lit) {
                        let Some(cnt) = ws.counts.get_mut(c_idx) else {
                            continue;
                        };
                        if *cnt == 0 {
                            *cnt = 1;
                            if let Some(last) = ws.last_col.get_mut(c_idx) {
                                *last = col_slot;
                            }
                            ws.touched.push(c_idx);
                        } else if ws.last_col.get(c_idx).copied() != Some(col_slot) {
                            *cnt = (*cnt).saturating_add(1);
                            if let Some(last) = ws.last_col.get_mut(c_idx) {
                                *last = col_slot;
                            }
                        }
                    }
                }
            }
        }

        let has_multi = ws
            .touched
            .iter()
            .any(|&c_idx| ws.counts.get(c_idx).copied().unwrap_or(0) >= 2);
        if !has_multi {
            for &c_idx in &ws.touched {
                if let Some(cnt) = ws.counts.get_mut(c_idx) {
                    *cnt = 0;
                }
            }
            ws.touched.clear();
            return Self { groups: Vec::new() };
        }

        ws.raw_hits.clear();
        for idx in 0..ws.bin_slots.len() {
            let Some(&col_slot) = ws.bin_slots.get(idx) else {
                continue;
            };
            for pol in [clique::Polarity::Negated, clique::Polarity::Positive] {
                if let Some(lit) = clique::Literal::new(col_slot, pol) {
                    for &c_idx in table.by_literal(lit) {
                        if ws.counts.get(c_idx).copied().unwrap_or(0) >= 2 {
                            ws.raw_hits.push(RawCliqueHit {
                                c_idx,
                                col_slot,
                                pol,
                            });
                        }
                    }
                }
            }
        }
        for &c_idx in &ws.touched {
            if let Some(cnt) = ws.counts.get_mut(c_idx) {
                *cnt = 0;
            }
        }
        ws.touched.clear();
        ws.raw_hits.sort_unstable();

        let mut groups = Vec::new();
        let mut start = 0_usize;
        while start < ws.raw_hits.len() {
            let Some(first_hit) = ws.raw_hits.get(start) else {
                break;
            };
            let c_idx = first_hit.c_idx;
            let mut end = start.saturating_add(1);
            while end < ws.raw_hits.len() && ws.raw_hits.get(end).is_some_and(|h| h.c_idx == c_idx)
            {
                end = end.saturating_add(1);
            }
            if let Some(slice) = ws.raw_hits.get(start..end) {
                let hits = slice.iter().map(|h| (h.col_slot, h.pol)).collect();
                groups.push(CachedCliqueGroup { c_idx, hits });
            }
            start = end;
        }

        Self { groups }
    }

    pub(crate) const fn has_candidates(&self) -> bool {
        !self.groups.is_empty()
    }

    pub(crate) fn evaluate(
        &self,
        table: &clique::CliqueTable,
        terms: &[(u32, i64)],
        columns: working_row::ColumnView<'_>,
        mode: EvalColumnMode,
        need: NeedBound,
        allow_clique: &impl Fn(usize, u32) -> bool,
    ) -> (
        Option<i128>,
        Option<i128>,
        clique::CliqueWitness,
        clique::CliqueWitness,
    ) {
        let Some(base) = build_base(terms, columns, mode) else {
            return (
                None,
                None,
                clique::CliqueWitness::None,
                clique::CliqueWitness::None,
            );
        };
        let need_least = matches!(need, NeedBound::Both | NeedBound::LeastOnly);
        let need_most = matches!(need, NeedBound::Both | NeedBound::MostOnly);
        if self.groups.is_empty() {
            let least = (need_least && base.open_least == 0).then_some(base.base_least);
            let most = (need_most && base.open_most == 0).then_some(base.base_most);
            return (
                least,
                most,
                clique::CliqueWitness::None,
                clique::CliqueWitness::None,
            );
        }

        let bin_cols = build_bin_cols(&base.bin_terms);
        let (least, lo_wit) = if need_least && base.open_least == 0 {
            partition_side_cached(
                &self.groups,
                table,
                &base,
                &bin_cols,
                columns,
                SideSense::Lower,
                allow_clique,
            )
        } else {
            (None, clique::CliqueWitness::None)
        };
        let (most, hi_wit) = if need_most && base.open_most == 0 {
            partition_side_cached(
                &self.groups,
                table,
                &base,
                &bin_cols,
                columns,
                SideSense::Upper,
                allow_clique,
            )
        } else {
            (None, clique::CliqueWitness::None)
        };

        (least, most, lo_wit, hi_wit)
    }
}

struct PinnedBase {
    base_least: i128,
    base_most: i128,
    open_least: u32,
    open_most: u32,
    bin_terms: Vec<(u32, i64)>,
}

struct PartitionCandidate {
    c_idx: usize,
    row: row::Id,
    kind: clique::CliqueKind,
    overlap_members: Vec<(usize, i128)>,
    exact_penalties: Vec<(usize, i128)>,
    all_cols: Vec<usize>,
    state: CandidateState,
}

pub(crate) fn row_clique_bounds_filtered(
    table: &clique::CliqueTable,
    terms: &[(u32, i64)],
    columns: working_row::ColumnView<'_>,
    mode: EvalColumnMode,
    allow_clique: &impl Fn(usize, u32) -> bool,
) -> (
    Option<i128>,
    Option<i128>,
    clique::CliqueWitness,
    clique::CliqueWitness,
) {
    let cache = RowCliqueCache::new(table, terms, columns);
    cache.evaluate(table, terms, columns, mode, NeedBound::Both, allow_clique)
}

fn build_base(
    terms: &[(u32, i64)],
    columns: working_row::ColumnView<'_>,
    mode: EvalColumnMode,
) -> Option<PinnedBase> {
    let pinned = match mode {
        EvalColumnMode::Pinned { column, value } => Some((column, value)),
        EvalColumnMode::All | EvalColumnMode::Excluding(_) => None,
    };
    let excluded = match mode {
        EvalColumnMode::Excluding(col) => Some(col),
        EvalColumnMode::All | EvalColumnMode::Pinned { .. } => None,
    };
    let mut base_least = 0_i128;
    let mut base_most = 0_i128;
    let mut open_least = 0_u32;
    let mut open_most = 0_u32;
    let mut bin_terms = Vec::new();
    for &(slot, a) in terms {
        if a == 0 || excluded == Some(slot) {
            continue;
        }
        if let Some((pcol, pval)) = pinned
            && slot == pcol
        {
            let t = i128::from(a).checked_mul(i128::from(pval))?;
            base_least = base_least.checked_add(t)?;
            base_most = base_most.checked_add(t)?;
            continue;
        }
        let idx = usize::try_from(slot).ok()?;
        let bounds = *columns.boxes.get(idx)?;
        let open = *columns.opens.get(idx)?;
        let (lo_c, hi_c) = working_row::Span::reach(a, bounds, open);
        match lo_c {
            Some(v) => base_least = base_least.checked_add(v)?,
            None => open_least = open_least.saturating_add(1),
        }
        match hi_c {
            Some(v) => base_most = base_most.checked_add(v)?,
            None => open_most = open_most.saturating_add(1),
        }
        if strengthen::RowMath::is_unit_span_integer(
            idx,
            columns.boxes,
            columns.opens,
            columns.kinds,
        ) {
            bin_terms.push((slot, a));
        }
    }

    Some(PinnedBase {
        base_least,
        base_most,
        open_least,
        open_most,
        bin_terms,
    })
}

fn build_bin_cols(bin_terms: &[(u32, i64)]) -> Vec<(u32, i128)> {
    let mut bin_cols: Vec<(u32, i128)> = bin_terms
        .iter()
        .map(|&(slot, a)| (slot, i128::from(a)))
        .collect();
    bin_cols.sort_unstable_by_key(|&(slot, _)| slot);
    bin_cols.dedup_by(|right, left| {
        if left.0 == right.0 {
            left.1 = left.1.saturating_add(right.1);
            true
        } else {
            false
        }
    });
    bin_cols
}

fn partition_side_cached(
    groups: &[CachedCliqueGroup],
    table: &clique::CliqueTable,
    base: &PinnedBase,
    bin_cols: &[(u32, i128)],
    columns: working_row::ColumnView<'_>,
    sense: SideSense,
    allow_clique: &impl Fn(usize, u32) -> bool,
) -> (Option<i128>, clique::CliqueWitness) {
    let mut acc = match sense {
        SideSense::Upper => base.base_most,
        SideSense::Lower => base.base_least,
    };
    if bin_cols.len() < 2 {
        return (Some(acc), clique::CliqueWitness::None);
    }
    let find_bin =
        |slot: u32| -> Option<usize> { bin_cols.binary_search_by_key(&slot, |&(s, _)| s).ok() };
    let check_exact = table.has_exact_cliques();

    let mut candidates = Vec::new();
    for group in groups {
        if candidates.len() >= MAX_PARTITION_CANDIDATES {
            break;
        }
        let Some(clique) = table.get(group.c_idx) else {
            continue;
        };
        if !allow_clique(group.c_idx, clique.row.get()) {
            continue;
        }

        let mut overlap_members: Vec<(usize, i128)> = Vec::new();
        let mut h_idx = 0_usize;
        let mut b_idx = 0_usize;
        while h_idx < group.hits.len() && b_idx < bin_cols.len() {
            let Some(&(h_col, h_pol)) = group.hits.get(h_idx) else {
                break;
            };
            let Some(&(b_col, coeff_sum)) = bin_cols.get(b_idx) else {
                break;
            };
            if h_col < b_col {
                h_idx = h_idx.saturating_add(1);
            } else if b_col < h_col {
                b_idx = b_idx.saturating_add(1);
            } else {
                if coeff_sum != 0 {
                    let target_pol = match sense {
                        SideSense::Upper => clique::Polarity::from_coeff(coeff_sum),
                        SideSense::Lower => clique::Polarity::from_coeff(-coeff_sum),
                    };
                    if h_pol == target_pol {
                        overlap_members.push((b_idx, coeff_sum.abs()));
                    }
                }
                h_idx = h_idx.saturating_add(1);
            }
        }

        let mut exact_penalties = Vec::new();
        let mut all_cols = Vec::new();
        if check_exact && clique.kind == clique::CliqueKind::ExactlyOne {
            let mut validity = ExactValidity::Valid;
            for lit in &clique.literals {
                let (Some(active_val), Some(inactive_val)) = (
                    clique::unit_literal_value(columns, *lit),
                    clique::unit_literal_value(columns, lit.negated()),
                ) else {
                    validity = ExactValidity::Invalid;
                    break;
                };
                let Some(found_idx) = find_bin(lit.column()) else {
                    validity = ExactValidity::Invalid;
                    break;
                };
                let coeff = bin_cols.get(found_idx).map_or(0, |&(_, c)| c);
                if coeff == 0 {
                    validity = ExactValidity::Invalid;
                    break;
                }
                let val0 = coeff.saturating_mul(i128::from(inactive_val));
                let val1 = coeff.saturating_mul(i128::from(active_val));
                let penalty = match sense {
                    SideSense::Upper => val0.max(val1).saturating_sub(val1),
                    SideSense::Lower => val1.saturating_sub(val0.min(val1)),
                };
                exact_penalties.push((found_idx, penalty));
                all_cols.push(found_idx);
            }
            if validity == ExactValidity::Invalid {
                exact_penalties.clear();
                all_cols.clear();
            }
        }

        if overlap_members.len() >= 2 || !exact_penalties.is_empty() {
            candidates.push(PartitionCandidate {
                c_idx: group.c_idx,
                row: clique.row,
                kind: clique.kind,
                overlap_members,
                exact_penalties,
                all_cols,
                state: CandidateState::Active,
            });
        }
    }

    if candidates.is_empty() {
        return (Some(acc), clique::CliqueWitness::None);
    }

    let mut used_cols = vec![ColUsage::Free; bin_cols.len()];
    let mut witnesses = clique::CliqueWitness::None;
    loop {
        let mut best_idx: Option<(i128, usize, usize, usize)> = None;
        for (pos, cand) in candidates.iter_mut().enumerate() {
            if cand.state != CandidateState::Active {
                continue;
            }
            let mut sum_gains = 0_i128;
            let mut top_gain = 0_i128;
            let mut overlap = 0_usize;
            for &(b_idx, gain) in &cand.overlap_members {
                if used_cols.get(b_idx) != Some(&ColUsage::Free) {
                    continue;
                }
                sum_gains = sum_gains.saturating_add(gain);
                top_gain = top_gain.max(gain);
                overlap = overlap.saturating_add(1);
            }
            let exact_ok = cand.kind == clique::CliqueKind::ExactlyOne
                && !cand.exact_penalties.is_empty()
                && cand
                    .all_cols
                    .iter()
                    .all(|&b_idx| used_cols.get(b_idx) == Some(&ColUsage::Free));
            if overlap < 2 && !exact_ok {
                cand.state = CandidateState::Retired;
                continue;
            }
            let saving = if overlap >= 2 {
                sum_gains.saturating_sub(top_gain)
            } else {
                let mut min_penalty = i128::MAX;
                for &(_, penalty) in &cand.exact_penalties {
                    min_penalty = min_penalty.min(penalty);
                }
                if min_penalty == i128::MAX {
                    0
                } else {
                    min_penalty
                }
            };
            if saving <= 0 {
                cand.state = CandidateState::Retired;
                continue;
            }
            let replace = match best_idx {
                None => true,
                Some((best_sav, best_ov, best_c, _)) => {
                    (saving, overlap, Reverse(cand.c_idx)) > (best_sav, best_ov, Reverse(best_c))
                }
            };
            if replace {
                best_idx = Some((saving, overlap, cand.c_idx, pos));
            }
        }
        let Some((saving, overlap, _, win_pos)) = best_idx else {
            break;
        };
        let Some(winner) = candidates.get_mut(win_pos) else {
            break;
        };
        winner.state = CandidateState::Retired;
        witnesses = witnesses.add(winner.row);
        acc = match sense {
            SideSense::Upper => acc.saturating_sub(saving),
            SideSense::Lower => acc.saturating_add(saving),
        };
        if overlap >= 2 {
            for &(b_idx, _) in &winner.overlap_members {
                if let Some(flag) = used_cols.get_mut(b_idx) {
                    *flag = ColUsage::Used;
                }
            }
        } else {
            for &b_idx in &winner.all_cols {
                if let Some(flag) = used_cols.get_mut(b_idx) {
                    *flag = ColUsage::Used;
                }
            }
        }
    }

    (Some(acc), witnesses)
}
