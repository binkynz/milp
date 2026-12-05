use std::cmp::Reverse;
use std::collections::BTreeMap;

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
    let forced = BTreeMap::new();
    let Some(base) = build_base(terms, columns, mode, &forced) else {
        return (
            None,
            None,
            clique::CliqueWitness::None,
            clique::CliqueWitness::None,
        );
    };
    let (least, lo_wit) = if base.open_least == 0 {
        partition_side(
            table,
            &base,
            columns,
            &forced,
            SideSense::Lower,
            allow_clique,
        )
    } else {
        (None, clique::CliqueWitness::None)
    };
    let (most, hi_wit) = if base.open_most == 0 {
        partition_side(
            table,
            &base,
            columns,
            &forced,
            SideSense::Upper,
            allow_clique,
        )
    } else {
        (None, clique::CliqueWitness::None)
    };

    (least, most, lo_wit, hi_wit)
}

fn build_base(
    terms: &[(u32, i64)],
    columns: working_row::ColumnView<'_>,
    mode: EvalColumnMode,
    forced: &BTreeMap<u32, i64>,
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
        if let Some(&fval) = forced.get(&slot) {
            let t = i128::from(a).checked_mul(i128::from(fval))?;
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

fn partition_side(
    table: &clique::CliqueTable,
    base: &PinnedBase,
    columns: working_row::ColumnView<'_>,
    forced: &BTreeMap<u32, i64>,
    sense: SideSense,
    allow_clique: &impl Fn(usize, u32) -> bool,
) -> (Option<i128>, clique::CliqueWitness) {
    let mut acc = match sense {
        SideSense::Upper => base.base_most,
        SideSense::Lower => base.base_least,
    };
    if base.bin_terms.is_empty() {
        return (Some(acc), clique::CliqueWitness::None);
    }
    let mut bin_cols: Vec<(u32, i128)> = base
        .bin_terms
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
    let find_bin =
        |slot: u32| -> Option<usize> { bin_cols.binary_search_by_key(&slot, |&(s, _)| s).ok() };

    let mut overlap_by_clique: BTreeMap<usize, Vec<(usize, i128)>> = BTreeMap::new();
    let mut exact_candidates: Vec<usize> = Vec::new();
    for (b_idx, &(slot, coeff_sum)) in bin_cols.iter().enumerate() {
        if coeff_sum == 0 {
            continue;
        }
        let pol = match sense {
            SideSense::Upper => clique::Polarity::from_coeff(coeff_sum),
            SideSense::Lower => clique::Polarity::from_coeff(-coeff_sum),
        };
        if let Some(lit) = clique::Literal::new(slot, pol) {
            let gain = coeff_sum.abs();
            for &c_idx in table.by_literal(lit) {
                if table
                    .get(c_idx)
                    .is_some_and(|c| allow_clique(c_idx, c.row.get()))
                {
                    overlap_by_clique
                        .entry(c_idx)
                        .or_default()
                        .push((b_idx, gain));
                }
            }
        }
        for all_pol in [clique::Polarity::Negated, clique::Polarity::Positive] {
            if let Some(lit) = clique::Literal::new(slot, all_pol) {
                for &c_idx in table.by_literal(lit) {
                    if table.get(c_idx).is_some_and(|c| {
                        c.kind == clique::CliqueKind::ExactlyOne && allow_clique(c_idx, c.row.get())
                    }) {
                        exact_candidates.push(c_idx);
                    }
                }
            }
        }
    }
    exact_candidates.sort_unstable();
    exact_candidates.dedup();
    let mut candidate_indices: Vec<usize> = overlap_by_clique
        .iter()
        .filter(|(_, members)| members.len() >= 2)
        .map(|(&c_idx, _)| c_idx)
        .collect();
    candidate_indices.extend(exact_candidates);
    candidate_indices.sort_unstable();
    candidate_indices.dedup();
    candidate_indices.truncate(MAX_PARTITION_CANDIDATES);

    let mut candidates = Vec::with_capacity(candidate_indices.len());
    for c_idx in candidate_indices {
        let Some(clique) = table.get(c_idx) else {
            continue;
        };
        let mut overlap_members = overlap_by_clique.remove(&c_idx).unwrap_or_default();
        overlap_members.sort_unstable_by_key(|&(b_idx, _)| b_idx);
        let mut exact_penalties = Vec::new();
        let mut all_cols = Vec::new();
        if clique.kind == clique::CliqueKind::ExactlyOne {
            let mut validity = ExactValidity::Valid;
            for lit in &clique.literals {
                let (Some(active_val), Some(inactive_val)) = (
                    clique::unit_literal_value(columns, *lit),
                    clique::unit_literal_value(columns, lit.negated()),
                ) else {
                    validity = ExactValidity::Invalid;
                    break;
                };
                if let Some(&fval) = forced.get(&lit.column()) {
                    if fval == active_val {
                        validity = ExactValidity::Invalid;
                        break;
                    }
                    continue;
                }
                let Some(b_idx) = find_bin(lit.column()) else {
                    validity = ExactValidity::Invalid;
                    break;
                };
                let coeff = bin_cols.get(b_idx).map_or(0, |&(_, c)| c);
                let val0 = coeff.saturating_mul(i128::from(inactive_val));
                let val1 = coeff.saturating_mul(i128::from(active_val));
                let penalty = match sense {
                    SideSense::Upper => val0.max(val1).saturating_sub(val1),
                    SideSense::Lower => val1.saturating_sub(val0.min(val1)),
                };
                exact_penalties.push((b_idx, penalty));
                all_cols.push(b_idx);
            }
            if validity == ExactValidity::Invalid {
                exact_penalties.clear();
                all_cols.clear();
            }
        }
        if overlap_members.len() >= 2 || !exact_penalties.is_empty() {
            candidates.push(PartitionCandidate {
                c_idx,
                row: clique.row,
                kind: clique.kind,
                overlap_members,
                exact_penalties,
                all_cols,
                state: CandidateState::Active,
            });
        }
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
