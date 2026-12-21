//! Exact dynamic-programming cover lifting and knapsack cut construction.

use std::collections::BTreeSet;

use milp_core::domain;
use milp_core::space::validity;
use milp_model::kernel::{cut, cut_proof as cp, structure};

use super::{BinaryKnapsack, CoverOrder, CoverPartition};
use crate::{env as separate, exact};

struct DpLiftState {
    dp: Vec<Option<i128>>,
    dp_len: usize,
    rhs: i128,
    cap_cur: i128,
    lifted: Vec<(structure::BinaryLiteral, i128)>,
}

enum UpLiftStatus {
    Completed,
    BudgetExhausted,
    CancelledOrOverflow,
}

fn up_lift_slice(
    env: &separate::SeparationEnv<'_>,
    state: &mut DpLiftState,
    items: &[(structure::BinaryLiteral, i128)],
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
    knapsack: &BinaryKnapsack,
    part: CoverPartition<'_>,
    capacity: i128,
    order: CoverOrder,
    work: &mut u64,
) -> Option<cut::Cut> {
    if capacity < 0 {
        return None;
    }
    let cfg = env.control.settings.knapsack;
    let CoverPartition { cand, f0, f1 } = part;
    let mut ordered = cand.to_vec();
    match order {
        CoverOrder::Density => ordered.sort_by(|left, right| {
            let lr =
                (1.0 - separate::literal_value(left.0, env.relaxation.point)) / (left.1 as f64);
            let rr =
                (1.0 - separate::literal_value(right.0, env.relaxation.point)) / (right.1 as f64);
            lr.total_cmp(&rr).then_with(|| left.0.cmp(&right.0))
        }),
        CoverOrder::Value => ordered.sort_by(|left, right| {
            separate::literal_value(right.0, env.relaxation.point)
                .total_cmp(&separate::literal_value(left.0, env.relaxation.point))
                .then_with(|| right.1.cmp(&left.1))
                .then_with(|| left.0.cmp(&right.0))
        }),
    }

    let taken: Vec<(structure::BinaryLiteral, i128)> = ordered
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

    let minimal = minimal_cover(env.relaxation.point, taken, capacity)?;
    let size = i128::try_from(minimal.len()).ok()?;
    let mut rhs = size.checked_sub(1)?;
    let cover_lits: BTreeSet<structure::BinaryLiteral> =
        minimal.iter().map(|&(lit, _)| lit).collect();
    let sort_desc = |items: &mut [(structure::BinaryLiteral, i128)]| {
        items.sort_by(|left, right| {
            separate::literal_value(right.0, env.relaxation.point)
                .total_cmp(&separate::literal_value(left.0, env.relaxation.point))
                .then_with(|| right.1.cmp(&left.1))
                .then_with(|| left.0.cmp(&right.0))
        });
    };
    let mut rem_cand: Vec<(structure::BinaryLiteral, i128)> = cand
        .iter()
        .copied()
        .filter(|(lit, _)| !cover_lits.contains(lit))
        .collect();
    sort_desc(&mut rem_cand);
    let mut f0_sorted = f0.to_vec();
    sort_desc(&mut f0_sorted);

    let mut lifted: Vec<(structure::BinaryLiteral, i128)> =
        minimal.iter().map(|&(lit, _)| (lit, 1_i128)).collect();
    let cap_cur = capacity;

    let max_dp_cover = cfg.max_dp_cover.as_usize();
    let max_dp_rhs = cfg.max_dp_rhs.as_usize();
    let max_f1 = cfg.max_f1.as_usize();
    let dp_len = if f1.is_empty() {
        minimal.len()
    } else {
        max_dp_rhs
    };

    if minimal.len() <= max_dp_cover
        && f1.len() <= max_f1
        && (f1.is_empty() || minimal.len() < dp_len)
    {
        // Follow the classic `N \ C \ F0 \ F1 -> F1 -> F0` lifting order so `dp` avoids
        // `F0` inflation before `F1` down-lifting.
        let mut state = DpLiftState {
            dp: vec![Some(0); dp_len.min(1)],
            dp_len,
            rhs,
            cap_cur,
            lifted,
        };
        for &(_, w) in &minimal {
            if env.is_cancelled() || *work >= env.control.budget {
                return None;
            }
            *work = work.saturating_add(dp_insert_grow(&mut state.dp, state.dp_len, 1, w));
        }
        if matches!(
            up_lift_slice(env, &mut state, &rem_cand, work),
            UpLiftStatus::CancelledOrOverflow
        ) {
            return None;
        }
        for &(lit, w) in f1 {
            if env.is_cancelled() || *work >= env.control.budget {
                return None;
            }
            *work = work.saturating_add(dp_scan_ops(state.dp.len()));
            state.cap_cur = state.cap_cur.checked_add(w)?;
            if state.dp.len() == state.dp_len
                && state
                    .dp
                    .last()
                    .copied()
                    .flatten()
                    .is_some_and(|dw| dw <= state.cap_cur)
            {
                return None;
            }
            let m_max = (0..state.dp.len()).rfind(|&k| {
                state
                    .dp
                    .get(k)
                    .copied()
                    .flatten()
                    .is_some_and(|dw| dw <= state.cap_cur)
            })?;
            let beta = i128::try_from(m_max).ok()?.saturating_sub(state.rhs).max(0);
            state.rhs = state.rhs.checked_add(beta)?;
            if beta > 0 {
                state.lifted.push((lit, beta));
                if let Ok(step) = usize::try_from(beta) {
                    if *work >= env.control.budget {
                        return None;
                    }
                    *work =
                        work.saturating_add(dp_insert_grow(&mut state.dp, state.dp_len, step, w));
                }
            }
        }
        if matches!(
            up_lift_slice(env, &mut state, &f0_sorted, work),
            UpLiftStatus::CancelledOrOverflow
        ) {
            return None;
        }
        rhs = state.rhs;
        lifted = state.lifted;
    } else {
        if !f1.is_empty() {
            return None;
        }
        let mut largest: Vec<i128> = minimal.iter().map(|&(_, weight)| weight).collect();
        largest.sort_unstable_by(|left, right| right.cmp(left));
        let prefix: Vec<i128> = largest
            .iter()
            .scan(0_i128, |sum, weight| {
                *sum = sum.saturating_add(*weight);
                Some(*sum)
            })
            .collect();
        for (lit, w) in rem_cand.into_iter().chain(f0_sorted) {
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
    }

    // Literal restoration with its premise pushes, the sort-merge canonicalisation of the lifted
    // terms, the premise copies into the proof, and one finalisation sweep.
    *work = work
        .saturating_add(exact::merge_ops(lifted.len()))
        .saturating_add(u64::try_from(lifted.len()).unwrap_or(u64::MAX))
        .saturating_add(
            u64::try_from(
                knapsack
                    .row_premises
                    .len()
                    .saturating_add(knapsack.bound_premises.len()),
            )
            .unwrap_or(u64::MAX),
        );
    build_knapsack_cut(
        env,
        &knapsack.row_premises,
        &knapsack.bound_premises,
        knapsack.validity,
        lifted,
        rhs,
    )
}

pub(super) fn build_knapsack_cut(
    env: &separate::SeparationEnv<'_>,
    row_premises: &[(cp::RowPremise, i128)],
    bound_premises: &[(cp::ColumnPremise, i128)],
    base_validity: validity::Validity,
    lifted: Vec<(structure::BinaryLiteral, i128)>,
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
        joined_validity,
        cp::CombinedProof::new(
            row_premises.to_vec(),
            extra_premises,
            1,
            cp::RoundMode::IntegerRounded,
        ),
    );

    separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Knapsack, env, &[], proof)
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
    let rhs_usize = usize::try_from(rhs).ok()?;
    let k_max =
        (0..=rhs_usize).rfind(|&k| dp.get(k).copied().flatten().is_some_and(|dw| dw <= rem))?;
    let k_i128 = i128::try_from(k_max).ok()?;

    rhs.checked_sub(k_i128)
}

// One op per 8 table slots swept, the rate of the other plain sweeps in the separators.
fn dp_scan_ops(len: usize) -> u64 {
    u64::try_from(len.div_ceil(8).max(1)).unwrap_or(u64::MAX)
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
    mut cover: Vec<(structure::BinaryLiteral, i128)>,
    capacity: i128,
) -> Option<Vec<(structure::BinaryLiteral, i128)>> {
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
