//! Exact dynamic-programming cover lifting and knapsack cut construction.

use std::collections::BTreeSet;

use milp_core::domain;
use milp_core::space::validity;
use milp_core::util;
use milp_model::kernel::{cut, cut_proof as cp, structure};

use crate::{env as separate, exact};

struct DpLiftState {
    dp: Vec<Option<i128>>,
    dp_len: usize,
    rhs: i128,
    cap_cur: i128,
    lifted: Vec<super::Item>,
}

enum UpLiftStatus {
    Completed,
    BudgetExhausted,
    CancelledOrOverflow,
}

fn up_lift_slice(
    env: &separate::SeparationEnv<'_>,
    state: &mut DpLiftState,
    items: &[super::Item],
    work: &mut u64,
) -> UpLiftStatus {
    for &(lit, w) in items {
        if env.is_cancelled() {
            return UpLiftStatus::CancelledOrOverflow;
        }
        if *work >= env.control.budget {
            return UpLiftStatus::BudgetExhausted;
        }
        let lift_cost = usize::try_from(state.rhs)
            .unwrap_or(state.dp_len)
            .min(state.dp_len)
            .div_ceil(8)
            .max(1);
        *work = work.saturating_add(u64::try_from(lift_cost).unwrap_or(1));
        let Some(alpha) = dp_up_lift(&state.dp, state.rhs, state.cap_cur, w) else {
            return UpLiftStatus::CancelledOrOverflow;
        };
        if alpha > 0 {
            state.lifted.push((lit, alpha));
            if let Ok(step) = usize::try_from(alpha) {
                if *work >= env.control.budget {
                    return UpLiftStatus::BudgetExhausted;
                }
                *work = work.saturating_add(dp_insert_grow(&mut state.dp, state.dp_len, step, w));
            }
        }
    }

    UpLiftStatus::Completed
}

pub(super) fn lift_cover(
    env: &separate::SeparationEnv<'_>,
    knapsack: &super::BinaryKnapsack,
    part: super::CoverPartition<'_>,
    capacity: i128,
    order: super::CoverOrder,
    work: &mut u64,
) -> Option<cut::Cut> {
    if capacity < 0 {
        return None;
    }
    let point = env.relaxation.point;
    let mut ordered = part.cand.to_vec();
    match order {
        super::CoverOrder::Density => ordered.sort_by(|left, right| {
            let lr = (1.0 - separate::literal_value(left.0, point)) / (left.1 as f64);
            let rr = (1.0 - separate::literal_value(right.0, point)) / (right.1 as f64);
            lr.total_cmp(&rr).then_with(|| left.0.cmp(&right.0))
        }),
        super::CoverOrder::Value => sort_by_value(point, &mut ordered),
    }

    let taken: Vec<super::Item> = ordered
        .into_iter()
        .scan(0_i128, |weight, item| {
            let before = *weight;
            *weight = weight.saturating_add(item.1);
            (before <= capacity).then_some(item)
        })
        .collect();
    let taken_sum = taken
        .iter()
        .try_fold(0_i128, |acc, &(_, w)| acc.checked_add(w))?;
    if taken_sum <= capacity {
        return None;
    }

    let minimal = minimal_cover(point, taken, capacity)?;
    let cover_lits: BTreeSet<structure::BinaryLiteral> =
        minimal.iter().map(|&(lit, _)| lit).collect();
    let mut rest: Vec<super::Item> = part
        .cand
        .iter()
        .copied()
        .filter(|(lit, _)| !cover_lits.contains(lit))
        .collect();
    sort_by_value(point, &mut rest);
    let mut f0 = part.f0.to_vec();
    sort_by_value(point, &mut f0);
    let rest = super::CoverPartition {
        cand: &rest,
        f0: &f0,
        f1: part.f1,
    };

    let cfg = env.control.settings.knapsack;
    let dp_len = if part.f1.is_empty() {
        minimal.len()
    } else {
        cfg.max_dp_rhs.as_usize()
    };
    let (lifted, rhs) = if minimal.len() <= cfg.max_dp_cover.as_usize()
        && part.f1.len() <= cfg.max_f1.as_usize()
        && (part.f1.is_empty() || minimal.len() < dp_len)
    {
        lift_by_dp(env, &minimal, rest, capacity, dp_len, work)?
    } else if part.f1.is_empty() {
        lift_by_prefix(&minimal, rest, capacity)?
    } else {
        return None;
    };

    // Literal restoration with its premise pushes, the sort-merge canonicalisation of the lifted
    // terms, the premise copies into the proof, and one finalisation sweep.
    *work = work
        .saturating_add(exact::merge_ops(lifted.len()))
        .saturating_add(util::sat_u64(lifted.len()))
        .saturating_add(util::sat_u64(
            knapsack
                .row_premises
                .len()
                .saturating_add(knapsack.bound_premises.len()),
        ));
    build_knapsack_cut(
        env,
        &knapsack.row_premises,
        &knapsack.bound_premises,
        knapsack.validity,
        lifted,
        rhs,
    )
}

/// Orders items by descending value, then descending weight, then literal.
fn sort_by_value(point: &[f64], items: &mut [super::Item]) {
    items.sort_by(|left, right| {
        separate::literal_value(right.0, point)
            .total_cmp(&separate::literal_value(left.0, point))
            .then_with(|| right.1.cmp(&left.1))
            .then_with(|| left.0.cmp(&right.0))
    });
}

/// Lifts sequentially over the exact table of minimal weights per left-hand side.
///
/// Follows the classic `N \ C \ F0 \ F1 -> F1 -> F0` order so the table avoids `F0` inflation
/// before `F1` down-lifting.
fn lift_by_dp(
    env: &separate::SeparationEnv<'_>,
    minimal: &[super::Item],
    rest: super::CoverPartition<'_>,
    capacity: i128,
    dp_len: usize,
    work: &mut u64,
) -> Option<(Vec<super::Item>, i128)> {
    let mut state = DpLiftState {
        dp: vec![Some(0); dp_len.min(1)],
        dp_len,
        rhs: i128::try_from(minimal.len()).ok()?.checked_sub(1)?,
        cap_cur: capacity,
        lifted: minimal.iter().map(|&(lit, _)| (lit, 1)).collect(),
    };
    for &(_, w) in minimal {
        if env.must_stop(*work) {
            return None;
        }
        *work = work.saturating_add(dp_insert_grow(&mut state.dp, state.dp_len, 1, w));
    }
    if matches!(
        up_lift_slice(env, &mut state, rest.cand, work),
        UpLiftStatus::CancelledOrOverflow
    ) {
        return None;
    }
    for &(lit, w) in rest.f1 {
        if env.must_stop(*work) {
            return None;
        }
        *work = work.saturating_add(dp_scan_ops(state.dp.len()));
        state.cap_cur = state.cap_cur.checked_add(w)?;
        let beta = dp_down_lift(&state.dp, state.dp_len, state.rhs, state.cap_cur)?;
        state.rhs = state.rhs.checked_add(beta)?;
        if beta > 0 {
            state.lifted.push((lit, beta));
            if let Ok(step) = usize::try_from(beta) {
                if *work >= env.control.budget {
                    return None;
                }
                *work = work.saturating_add(dp_insert_grow(&mut state.dp, state.dp_len, step, w));
            }
        }
    }
    if matches!(
        up_lift_slice(env, &mut state, rest.f0, work),
        UpLiftStatus::CancelledOrOverflow
    ) {
        return None;
    }

    Some((state.lifted, state.rhs))
}

/// Lifts every item at once by how many of the largest cover weights it outweighs.
fn lift_by_prefix(
    minimal: &[super::Item],
    rest: super::CoverPartition<'_>,
    capacity: i128,
) -> Option<(Vec<super::Item>, i128)> {
    let rhs = i128::try_from(minimal.len()).ok()?.checked_sub(1)?;
    let mut largest: Vec<i128> = minimal.iter().map(|&(_, weight)| weight).collect();
    largest.sort_unstable_by(|left, right| right.cmp(left));
    let prefix: Vec<i128> = largest
        .iter()
        .scan(0_i128, |sum, weight| {
            *sum = sum.saturating_add(*weight);
            Some(*sum)
        })
        .collect();
    let mut lifted: Vec<super::Item> = minimal.iter().map(|&(lit, _)| (lit, 1)).collect();
    for &(lit, w) in rest.cand.iter().chain(rest.f0) {
        let alpha = if w > capacity {
            rhs.checked_add(1)?
        } else {
            let reached = prefix.iter().take_while(|sum| **sum <= w).count();
            i128::try_from(reached).ok()?.min(rhs)
        };
        if alpha > 0 {
            lifted.push((lit, alpha));
        }
    }

    Some((lifted, rhs))
}

pub(super) fn build_knapsack_cut(
    env: &separate::SeparationEnv<'_>,
    row_premises: &[(cp::RowPremise, i128)],
    bound_premises: &[(cp::ColumnPremise, i128)],
    base_validity: validity::Validity,
    lifted: Vec<super::Item>,
    rhs: i128,
) -> Option<cut::Cut> {
    let mut restored_terms = Vec::with_capacity(lifted.len());
    let mut final_upper = rhs;
    let mut extra_premises = bound_premises.to_vec();
    let mut joined_validity =
        separate::join_validity(base_validity, env.scope.validity, env.scope.lineage)?;
    for (lit, coeff) in lifted {
        if coeff == 0 {
            continue;
        }
        if !separate::is_global_binary_column(env.model.problem, lit.column) {
            joined_validity =
                separate::join_validity(joined_validity, env.scope.validity, env.scope.lineage)?;
        }
        let (term, constant) = separate::literal_restore(lit, coeff)?;
        final_upper = final_upper.checked_sub(constant)?;
        let is_neg = lit.polarity == structure::BinaryPolarity::Zero;
        if is_neg {
            extra_premises.push((
                cp::ColumnPremise::new(lit.column, domain::Side::Upper, 1),
                coeff,
            ));
        }
        separate::push_local_binary_premises(
            env.model.problem,
            lit.column,
            is_neg,
            coeff,
            &mut extra_premises,
        );
        restored_terms.push(term);
    }
    if restored_terms.is_empty() {
        return None;
    }

    let deriv = exact::Derivation::raw_exact(restored_terms, final_upper)?;
    let proof = cp::CutProof::combined(
        env.scope.guard(joined_validity),
        cp::CombinedProof::new(
            row_premises.to_vec(),
            extra_premises,
            1,
            cp::RoundMode::IntegerRounded,
        ),
    );

    separate::finalize_cut_with_fallback(
        &deriv,
        cut::SeparatorSlot::Knapsack,
        env,
        separate::BaseSlices::default(),
        proof,
    )
}

pub(super) fn dp_up_lift(
    dp: &[Option<i128>],
    rhs: i128,
    cap_cur: i128,
    weight: i128,
) -> Option<i128> {
    if weight > cap_cur {
        return rhs.checked_add(1);
    }
    let rem = cap_cur.checked_sub(weight)?;
    let reachable = usize::try_from(rhs).ok()?.saturating_add(1);
    let k_max = dp
        .get(..reachable)
        .unwrap_or(dp)
        .iter()
        .rposition(|opt| opt.is_some_and(|dw| dw <= rem))?;

    rhs.checked_sub(i128::try_from(k_max).ok()?)
}

/// Coefficient of a variable restored from one, once `cap_cur` includes its weight.
///
/// `None` when a table that is already `full_len` long may be too short to bound the left side.
pub(super) fn dp_down_lift(
    dp: &[Option<i128>],
    full_len: usize,
    rhs: i128,
    cap_cur: i128,
) -> Option<i128> {
    let fits = |opt: &Option<i128>| opt.is_some_and(|dw| dw <= cap_cur);
    if dp.len() == full_len && dp.last().is_some_and(fits) {
        return None;
    }
    let k_max = dp.iter().rposition(fits)?;

    Some(i128::try_from(k_max).ok()?.saturating_sub(rhs).max(0))
}

// One op per 8 table slots swept, the rate of the other plain sweeps in the separators.
pub(super) fn dp_scan_ops(len: usize) -> u64 {
    util::sat_u64(len.div_ceil(8).max(1))
}

// Inserts an item of lifted coefficient `step` into a table that stores only reachable indices,
// growing it by at most `step` slots up to `cap_len`, and returns the ops of the sweep.
fn dp_insert_grow(dp: &mut Vec<Option<i128>>, cap_len: usize, step: usize, weight: i128) -> u64 {
    if step == 0 || step >= cap_len {
        return dp_scan_ops(dp.len());
    }
    let grown = dp.len().saturating_add(step).min(cap_len);
    if grown > dp.len() {
        dp.resize(grown, None);
    }
    dp_insert(dp, step, weight);
    dp_scan_ops(dp.len())
}

pub(super) fn dp_insert(dp: &mut [Option<i128>], step: usize, weight: i128) {
    if step == 0 || step >= dp.len() {
        return;
    }
    for k in (step..dp.len()).rev() {
        if let Some(prev) = dp.get(k - step).copied().flatten()
            && let Some(cand_w) = prev.checked_add(weight)
            && let Some(slot) = dp.get_mut(k)
            && slot.is_none_or(|old| cand_w < old)
        {
            *slot = Some(cand_w);
        }
    }
}

fn minimal_cover(
    point: &[f64],
    mut cover: Vec<super::Item>,
    capacity: i128,
) -> Option<Vec<super::Item>> {
    cover.sort_by(|left, right| {
        separate::literal_value(left.0, point)
            .total_cmp(&separate::literal_value(right.0, point))
            .then_with(|| right.1.cmp(&left.1))
            .then_with(|| left.0.cmp(&right.0))
    });
    let mut total: i128 = cover
        .iter()
        .try_fold(0_i128, |acc, &(_, w)| acc.checked_add(w))?;
    let mut kept = Vec::with_capacity(cover.len());
    for item in cover {
        let next = total.checked_sub(item.1)?;
        if next > capacity {
            total = next;
        } else {
            kept.push(item);
        }
    }

    Some(kept)
}
