//! Knapsack and cardinality clique extraction and subsumption checks.

use std::cmp::Reverse;

use milp_core::{clock, domain, problem};
use milp_model::kernel;

use super::cover;
use super::cover_index;
use super::fix;
use crate::working;

pub(super) struct KnapsackRowMeta {
    pub(super) orig_id: Option<problem::constraint::Id>,
    pub(super) linear_row_idx: usize,
    pub(super) flip_polarity: bool,
}

pub(super) struct CliqueSink<'a> {
    pub(super) raw: &'a mut Vec<super::RawClique>,
    pub(super) index: &'a mut cover_index::CoverIndex,
    pub(super) star_budget: &'a mut usize,
}

pub(super) fn emit_knapsack_cliques(
    bin_terms: &[(u32, i64)],
    norm_rhs: i128,
    meta: KnapsackRowMeta,
    sink: &mut CliqueSink<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) {
    let Ok(cap_u128) = u128::try_from(norm_rhs) else {
        return;
    };
    if cap_u128 == 0 {
        return;
    }
    let mut bin_weights: Vec<(kernel::structure::BinaryLiteral, u128)> = bin_terms
        .iter()
        .filter_map(|&(s, a)| {
            let abs_a = i128::from(a).unsigned_abs();
            (abs_a > 0).then(|| {
                let positive = if meta.flip_polarity { a < 0 } else { a > 0 };
                let lit = kernel::structure::BinaryLiteral {
                    column: problem::column::Id::new(s),
                    polarity: if positive {
                        kernel::structure::BinaryPolarity::One
                    } else {
                        kernel::structure::BinaryPolarity::Zero
                    },
                };
                (lit, abs_a)
            })
        })
        .collect();
    if bin_weights.len() < 2 {
        return;
    }
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(bin_weights.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    bin_weights.sort_unstable_by_key(|&(lit, w)| (Reverse(w), lit));
    let Some(&(_, first_w)) = bin_weights.first() else {
        return;
    };
    if bin_weights.iter().all(|&(_, w)| w == first_w) {
        if first_w > 0 && cap_u128 / first_w == 1 {
            let mut lits: Vec<_> = bin_weights.into_iter().map(|(lit, _)| lit).collect();
            lits.sort_unstable();
            lits.dedup();
            if lits.len() >= 2 {
                sink.raw.push(super::RawClique {
                    members: lits,
                    sense: kernel::structure::CliqueSense::AtMostOne,
                    orig_id: meta.orig_id,
                    linear_row_idx: Some(meta.linear_row_idx),
                    pure_at_most_one: false,
                    family: None,
                });
            }
        }
        return;
    }
    let mut cutoff = 0_usize;
    for idx in 1..bin_weights.len() {
        let (Some(&(_, prev)), Some(&(_, curr))) =
            (bin_weights.get(idx.saturating_sub(1)), bin_weights.get(idx))
        else {
            return;
        };
        if prev.saturating_add(curr) > cap_u128 {
            cutoff = idx;
        } else {
            break;
        }
    }
    if cutoff == 0 {
        return;
    }
    // Bound total knapsack star expansion as a pure function of `Working` so dense hub rows
    // never crowd out compact rows or exhaust the clique frame before Tarjan SCC runs; when a
    // row's tail exceeds the remaining budget, keep its primary clique as a plain record and
    // leave the budget intact for smaller rows.
    let mut star_count = 0_usize;
    if let Some(tail) = bin_weights.get(cutoff.saturating_add(1)..) {
        for &(_, w_k) in tail {
            if first_w.saturating_add(w_k) <= cap_u128 {
                break;
            }
            star_count = star_count.saturating_add(1);
            if star_count > *sink.star_budget {
                break;
            }
        }
    }
    let expand_stars = star_count <= *sink.star_budget;
    if expand_stars {
        *sink.star_budget = sink.star_budget.saturating_sub(star_count);
    }

    // Row terms are sorted by column, so strictly increasing slots mean distinct columns.
    let distinct = bin_terms
        .iter()
        .zip(bin_terms.iter().skip(1))
        .all(|(a, b)| a.0 < b.0);
    let family = (distinct && expand_stars)
        .then(|| u32::try_from(sink.index.families.len()).ok())
        .flatten();
    let tag = |member| family.map(|family| cover::FamilyTag { family, member });
    let mut reach: Vec<usize> = Vec::new();
    let mut primary: Vec<_> = bin_weights
        .iter()
        .take(cutoff.saturating_add(1))
        .map(|&(lit, _)| lit)
        .collect();
    primary.sort_unstable();
    primary.dedup();
    if primary.len() >= 2 {
        sink.raw.push(super::RawClique {
            members: primary,
            sense: kernel::structure::CliqueSense::AtMostOne,
            orig_id: meta.orig_id,
            linear_row_idx: Some(meta.linear_row_idx),
            pure_at_most_one: false,
            family: tag(cover::FamilyMember::Primary),
        });
    }
    if !expand_stars {
        return;
    }
    let mut m = cutoff;
    for &(lit_k, w_k) in bin_weights.iter().skip(cutoff.saturating_add(1)) {
        if clock::CancelToken::any_cancelled(cancel)
            || clock.is_frame_expired()
            || first_w.saturating_add(w_k) <= cap_u128
        {
            break;
        }
        while m > 0
            && bin_weights
                .get(m)
                .is_none_or(|&(_, w_m)| w_m.saturating_add(w_k) <= cap_u128)
        {
            m = m.saturating_sub(1);
        }
        if !bin_weights
            .get(m)
            .is_some_and(|&(_, w_m)| w_m.saturating_add(w_k) > cap_u128)
        {
            // Unreachable (item 0 conflicts with `k`); stopping keeps tail offsets contiguous.
            break;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(m.div_ceil(8).max(1)).unwrap_or(1),
        );
        let mut star: Vec<_> = bin_weights
            .iter()
            .take(m.saturating_add(1))
            .map(|&(lit, _)| lit)
            .collect();
        star.push(lit_k);
        star.sort_unstable();
        star.dedup();
        if star.len() >= 2 {
            sink.raw.push(super::RawClique {
                members: star,
                sense: kernel::structure::CliqueSense::AtMostOne,
                orig_id: meta.orig_id,
                linear_row_idx: Some(meta.linear_row_idx),
                pure_at_most_one: false,
                family: tag(cover::FamilyMember::Star(reach.len())),
            });
        }
        reach.push(m);
    }
    if family.is_some() {
        let lits = bin_weights
            .iter()
            .take(cutoff.saturating_add(1).saturating_add(reach.len()))
            .map(|&(lit, w)| (lit, w.saturating_mul(2) > cap_u128));
        sink.index
            .add_family(meta.orig_id, cutoff, reach, lits, clock);
    }
}

pub(super) fn extract_cardinality_cliques(
    ws: &working::Working,
    raw: &mut Vec<super::RawClique>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) {
    for card in &ws.form.cardinalities {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if !card.live || card.columns.len() < 2 || card.rhs != 1 {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(card.columns.len().div_ceil(8)).unwrap_or(1),
        );
        let sense = match card.sense {
            problem::constraint::CardinalitySense::AtMost => {
                kernel::structure::CliqueSense::AtMostOne
            }
            problem::constraint::CardinalitySense::Equal => {
                kernel::structure::CliqueSense::ExactlyOne
            }
            problem::constraint::CardinalitySense::AtLeast => continue,
        };
        let mut members: Vec<_> = Vec::with_capacity(card.columns.len());
        let mut skip = false;
        for &s in &card.columns {
            if ws.is_binary(s) {
                members.push(kernel::structure::BinaryLiteral {
                    column: problem::column::Id::new(s),
                    polarity: kernel::structure::BinaryPolarity::One,
                });
            } else if ws.fixed_value(s) != Some(0) {
                // Dropping a fixed-1 (or non-binary) member without lowering `rhs`
                // would turn `x0 + x2 + x3 = 1` into the unsound `x2 + x3 = 1`.
                skip = true;
                break;
            }
        }
        if skip {
            continue;
        }
        members.sort_unstable();
        members.dedup();
        if members.len() >= 2 {
            raw.push(super::RawClique {
                members,
                sense,
                orig_id: card.orig_id,
                linear_row_idx: None,
                pure_at_most_one: false,
                family: None,
            });
        }
    }
}

pub(super) fn literal_mask(members: &[kernel::structure::BinaryLiteral]) -> u64 {
    let mut mask = 0_u64;
    for &lit in members {
        mask |= 1_u64 << (fix::literal_node_id(lit) & 63);
    }
    mask
}

/// Finds the length of a clique in `kept` that subsumes `members`.
///
/// Requires `kept` to be appended in non-increasing `members.len()` order and each
/// `lit_to_kept` list to store ascending `kept` indices so the search can stop at
/// the first entry shorter than `members`.
pub(super) fn find_subsuming_clique(
    members: &[kernel::structure::BinaryLiteral],
    cand_mask: u64,
    kept: &[kernel::structure::CliqueRecord],
    kept_masks: &[u64],
    lit_to_kept: &[Vec<usize>],
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<usize> {
    let mut best_list: Option<&[usize]> = None;
    for &lit in members {
        let list = lit_to_kept.get(fix::literal_node_id(lit) as usize)?;
        if list.is_empty() {
            return None;
        }
        if best_list.is_none_or(|cur| list.len() < cur.len()) {
            best_list = Some(list.as_slice());
        }
    }
    let candidates = best_list?;
    let charge = u64::try_from(members.len().div_ceil(8)).unwrap_or(1);
    for &k_idx in candidates {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return None;
        }
        let Some(rec) = kept.get(k_idx) else {
            continue;
        };
        let sup = &rec.members;
        if sup.len() < members.len() {
            break;
        }
        clock.record(clock::CounterFamily::Detection, charge);
        if let Some(&sup_mask) = kept_masks.get(k_idx)
            && (cand_mask & !sup_mask) != 0
        {
            continue;
        }
        if is_sorted_subset(members, sup) {
            return Some(sup.len());
        }
    }

    None
}

/// Returns whether strictly sorted `sub` is a subset of strictly sorted `sup`.
pub(super) fn is_sorted_subset(
    sub: &[kernel::structure::BinaryLiteral],
    sup: &[kernel::structure::BinaryLiteral],
) -> bool {
    if sub.len() > sup.len() {
        return false;
    }
    let (Some(sub_first), Some(sub_last)) = (sub.first(), sub.last()) else {
        return true;
    };
    let (Some(sup_first), Some(sup_last)) = (sup.first(), sup.last()) else {
        return false;
    };
    if sub_first < sup_first || sub_last > sup_last {
        return false;
    }
    let mut j = 0_usize;
    for (i, item) in sub.iter().enumerate() {
        let sub_rem = sub.len().saturating_sub(i);
        let sup_rem = sup.len().saturating_sub(j);
        if sub_rem > sup_rem {
            return false;
        }
        if sup_rem >= sub_rem.saturating_mul(64) && sup_rem >= 16 {
            let hi = sup.len().saturating_sub(sub_rem.saturating_sub(1));
            let Some(window) = sup.get(j..hi) else {
                return false;
            };
            match window.binary_search(item) {
                Ok(off) => {
                    j = j.saturating_add(off).saturating_add(1);
                }
                Err(_) => return false,
            }
            continue;
        }
        while let Some(s) = sup.get(j) {
            if s < item {
                j = j.saturating_add(1);
            } else {
                break;
            }
        }
        if sup.get(j) != Some(item) {
            return false;
        }
        j = j.saturating_add(1);
    }

    true
}

pub(super) fn binary_literal_node(
    ws: &working::Working,
    lit: kernel::trail::Literal,
) -> Option<u32> {
    let slot = u32::try_from(lit.column.slot()).ok()?;
    if !ws.is_binary(slot) {
        return None;
    }
    match (lit.side, lit.value) {
        (domain::Side::Lower, 1) => slot.checked_mul(2),
        (domain::Side::Upper, 0) => slot.checked_mul(2).map(|v| v | 1),
        _ => None,
    }
}
