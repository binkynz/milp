//! Dedicated Markowitz min-fill multi-term equality aggregator.
//!
//! Prioritizes zero-fill and negative-fill substitutions (implied-free pivots,
//! doubleton box projections, and degree-1 bound substitutions) before bounded
//! positive-fill Markowitz pivots, maintaining dynamic neighbor re-scoring in a
//! deterministic [`BTreeSet`] min-heap under cumulative net-fill, coefficient
//! dynamism, objective divisibility, and [`clock::DetClock`] budgets.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - Harry M. Markowitz (1957). The elimination form of the inverse and its
//!   application to linear programming. Management Science 3(3):255-269.

use std::collections::BTreeSet;

use milp_core::{clock, domain, problem, space};

use super::{math, record, reduce, working};
use crate::policy;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum AggregateTier {
    Implied = 0,
    Doubleton = 1,
    Singleton = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct AggregateHeapKey {
    tier: AggregateTier,
    positive_fill: bool,
    net_fill: i128,
    scaled: bool,
    denom: i64,
    deg: usize,
    row_len: usize,
    row_idx: usize,
    col_slot: u32,
}

#[derive(Clone)]
struct AggregateEntry {
    key: AggregateHeapKey,
    formula: working::Formula,
}

struct RowSummary {
    row_span: Option<math::Span>,
    max_abs1: u128,
    max_abs1_count: usize,
    max_abs2: u128,
    non_int_count: usize,
    first_non_int_slot: Option<u32>,
    prefix_gcd: Vec<u128>,
    suffix_gcd: Vec<u128>,
}

struct AggregateScoreCtx<'a> {
    max_cum_fill: i128,
    max_dynamism: policy::PositiveU64,
    degrees: &'a mut reduce::LiveDegreeMemo,
    row_span_cache: &'a mut Vec<Option<Option<math::Span>>>,
}

/// Runs deterministic Markowitz min-fill multi-term equality aggregation over `ws`.
///
/// Honors `Acceptance::Refusing`, `Guard::Protected`, indicator/cardinality safety,
/// `fill_per_mille` cumulative net-fill limit, `max_dynamism` pivot stability cap,
/// exact objective divisibility, and continuous [`clock::DetClock`] metering.
pub fn substitute_equalities_min_fill(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    fill_per_mille: policy::PerMille,
    max_dynamism: policy::PositiveU64,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(false);
    }

    let initial_nnz = i128::try_from(ws.total_live_nnz()).unwrap_or(i128::MAX);
    let max_cum_fill = initial_nnz.saturating_mul(i128::from(fill_per_mille.get())) / 1_000;

    let mut progress = false;
    let mut cum_net_fill = 0_i128;
    let mut degrees = reduce::LiveDegreeMemo::new(ws.boxes.len());
    let num_rows = ws.rows.len();
    let mut best_for_row: Vec<Option<AggregateEntry>> = vec![None; num_rows];
    let mut row_span_cache: Vec<Option<Option<math::Span>>> = vec![None; num_rows];
    let mut heap: BTreeSet<AggregateHeapKey> = BTreeSet::new();
    let mut score_ctx = AggregateScoreCtx {
        max_cum_fill,
        max_dynamism,
        degrees: &mut degrees,
        row_span_cache: &mut row_span_cache,
    };

    let mut next_scan_row = 0_usize;
    while next_scan_row < num_rows {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let scan_cap = clock
            .frame_budget_remaining_sub_ticks()
            .map(|rem| (rem * 3 / 4).max(clock::DetClock::SUB_TICKS_PER_WORK_UNIT));
        let mut wave_state = ScanWaveState {
            next_scan_row: &mut next_scan_row,
            num_rows,
            progress: &mut progress,
            cum_net_fill: &mut cum_net_fill,
            best_for_row: &mut best_for_row,
            heap: &mut heap,
        };
        if let Some(cap) = scan_cap {
            let mut scan_frame = clock.push_frame_sub_ticks(cap);
            scan_equality_wave(
                ws,
                &mut wave_state,
                &mut score_ctx,
                cancel,
                scan_frame.clock_mut(),
            )?;
            let _ = scan_frame.finish();
        } else {
            scan_equality_wave(ws, &mut wave_state, &mut score_ctx, cancel, clock)?;
        }

        while let Some(key) = heap.pop_first() {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(progress);
            }
            clock.record(clock::CounterFamily::Scan, 1);
            let Some(cached_entry) = best_for_row.get_mut(key.row_idx).and_then(Option::take)
            else {
                continue;
            };
            if cached_entry.key != key {
                if let Some(slot) = best_for_row.get_mut(key.row_idx) {
                    *slot = Some(cached_entry);
                }
                continue;
            }
            if key.net_fill > 0 && cum_net_fill.saturating_add(key.net_fill) > max_cum_fill {
                continue;
            }

            let Some(row) = ws.rows.get(key.row_idx).cloned() else {
                continue;
            };
            if !row.live
                || row.guard == working::Guard::Protected
                || row.shadow_of_indicator.is_some()
                || row.terms.len() < 2
            {
                continue;
            }
            let (Some(lo), Some(hi)) = (row.lower, row.upper) else {
                continue;
            };
            if lo != hi {
                continue;
            }

            // Re-score this row lazily if its candidate may have gone stale since last touch.
            let Some(entry) = score_equality_row(ws, key.row_idx, &mut score_ctx, cancel, clock)
            else {
                continue;
            };
            if entry.key != key {
                heap.insert(entry.key);
                if let Some(slot) = best_for_row.get_mut(key.row_idx) {
                    *slot = Some(entry);
                }
                continue;
            }

            let nnz_before = i128::try_from(ws.total_live_nnz()).unwrap_or(0);
            let mut rewritten_rows = Vec::new();
            let mut doubleton_bound_q: Option<u32> = None;
            let applied = match entry.key.tier {
                AggregateTier::Implied => {
                    if entry.key.net_fill > 0
                        && cum_net_fill.saturating_add(entry.key.net_fill) > max_cum_fill
                    {
                        continue;
                    }
                    reduce::apply_formula_substitution_tracking(
                        ws,
                        key.row_idx,
                        row.orig_id,
                        entry.formula.clone(),
                        reduce::SubstitutionRecordKind::Equality,
                        &mut rewritten_rows,
                        clock,
                    )?
                }
                AggregateTier::Doubleton => {
                    let outcome = apply_doubleton_substitution(
                        ws,
                        key.row_idx,
                        row.orig_id,
                        &entry.formula,
                        &mut rewritten_rows,
                        clock,
                    )?;
                    if outcome.bound_updated {
                        doubleton_bound_q = Some(outcome.q_slot);
                    }
                    outcome.applied
                }
                AggregateTier::Singleton => {
                    let pivot = entry.formula.column;
                    let res = reduce::apply_singleton_bound_substitution(
                        ws,
                        key.row_idx,
                        row.orig_id,
                        &row.terms,
                        lo,
                        entry.formula.clone(),
                        clock,
                    )?;
                    if res {
                        rewritten_rows.push(key.row_idx);
                        if let Some(inc) = ws.row_inc.get(pivot as usize) {
                            rewritten_rows.extend(inc.iter().copied());
                        }
                    }
                    res
                }
            };

            if !applied {
                if let Some(q_slot) = doubleton_bound_q {
                    progress = true;
                    if score_ctx.row_span_cache.len() < ws.rows.len() {
                        score_ctx.row_span_cache.resize(ws.rows.len(), None);
                    }
                    if let Some(inc) = ws.row_inc.get(q_slot as usize).cloned() {
                        for r_idx in inc {
                            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired()
                            {
                                return Ok(progress);
                            }
                            if let Some(span_slot) = score_ctx.row_span_cache.get_mut(r_idx) {
                                *span_slot = None;
                            }
                            if r_idx >= best_for_row.len() {
                                best_for_row.resize(ws.rows.len(), None);
                            }
                            if let Some(old_entry) =
                                best_for_row.get_mut(r_idx).and_then(Option::take)
                            {
                                let _ = heap.remove(&old_entry.key);
                            }
                            if let Some(new_entry) =
                                score_equality_row(ws, r_idx, &mut score_ctx, cancel, clock)
                            {
                                heap.insert(new_entry.key);
                                if let Some(slot) = best_for_row.get_mut(r_idx) {
                                    *slot = Some(new_entry);
                                }
                            }
                        }
                    }
                }
                continue;
            }

            progress = true;
            let nnz_after = i128::try_from(ws.total_live_nnz()).unwrap_or(0);
            cum_net_fill = cum_net_fill.saturating_add(nnz_after.saturating_sub(nnz_before));

            // Update cached degrees and re-score only affected equality rows.
            let mut touched_rows: BTreeSet<usize> = BTreeSet::new();
            touched_rows.insert(key.row_idx);
            score_ctx
                .degrees
                .invalidate_col(entry.formula.column as usize);
            if matches!(entry.key.tier, AggregateTier::Singleton) {
                if !ws.rows.get(key.row_idx).is_some_and(|r| r.live) {
                    for &(c_slot, _) in &entry.formula.terms {
                        if score_ctx
                            .degrees
                            .decrement_if_cached(c_slot as usize)
                            .is_some_and(|d| d <= 2)
                            && let Some(inc) = ws.row_inc.get(c_slot as usize)
                        {
                            touched_rows.extend(inc.iter().copied());
                        }
                    }
                }
            } else {
                for r_idx in rewritten_rows {
                    touched_rows.insert(r_idx);
                }
                if matches!(entry.key.tier, AggregateTier::Doubleton)
                    && let Some(&(q_slot, _)) = entry.formula.terms.first()
                    && let Some(inc) = ws.row_inc.get(q_slot as usize)
                {
                    touched_rows.extend(inc.iter().copied());
                }
                for &(c_slot, _) in &entry.formula.terms {
                    score_ctx.degrees.invalidate_col(c_slot as usize);
                    if score_ctx
                        .degrees
                        .degree_metered(ws, c_slot as usize, c_slot, clock)
                        <= 2
                        && let Some(inc) = ws.row_inc.get(c_slot as usize)
                    {
                        touched_rows.extend(inc.iter().copied());
                    }
                }
            }
            if score_ctx.row_span_cache.len() < ws.rows.len() {
                score_ctx.row_span_cache.resize(ws.rows.len(), None);
            }
            for &r_idx in &touched_rows {
                if let Some(span_slot) = score_ctx.row_span_cache.get_mut(r_idx) {
                    *span_slot = None;
                }
            }
            for r_idx in touched_rows {
                if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                    return Ok(progress);
                }
                if r_idx >= best_for_row.len() {
                    best_for_row.resize(ws.rows.len(), None);
                }
                if let Some(old_entry) = best_for_row.get_mut(r_idx).and_then(Option::take) {
                    let _ = heap.remove(&old_entry.key);
                }
                if let Some(new_entry) =
                    score_equality_row(ws, r_idx, &mut score_ctx, cancel, clock)
                {
                    heap.insert(new_entry.key);
                    if let Some(slot) = best_for_row.get_mut(r_idx) {
                        *slot = Some(new_entry);
                    }
                }
            }
        }
    }

    if !clock::CancelToken::any_cancelled(cancel) && !clock.is_frame_expired() {
        progress |= reduce::fold_continuous_inequalities(ws, acceptance, cancel, clock)?;
    }

    Ok(progress)
}

struct ScanWaveState<'a> {
    next_scan_row: &'a mut usize,
    num_rows: usize,
    progress: &'a mut bool,
    cum_net_fill: &'a mut i128,
    best_for_row: &'a mut Vec<Option<AggregateEntry>>,
    heap: &'a mut BTreeSet<AggregateHeapKey>,
}

fn scan_equality_wave(
    ws: &mut working::Working,
    state: &mut ScanWaveState<'_>,
    score_ctx: &mut AggregateScoreCtx<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<(), record::Contradiction> {
    while *state.next_scan_row < state.num_rows {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        let r_idx = *state.next_scan_row;
        *state.next_scan_row = (*state.next_scan_row).saturating_add(1);
        let Some(entry) = score_equality_row(ws, r_idx, score_ctx, cancel, clock) else {
            continue;
        };
        // Process zero/negative-fill implied pivots incrementally so large matrices never
        // wait on a full pre-scan before shrinking rows and degrees.
        if entry.key.tier == AggregateTier::Implied && !entry.key.positive_fill {
            let orig_id = ws.rows.get(r_idx).and_then(|r| r.orig_id);
            let nnz_before = i128::try_from(ws.total_live_nnz()).unwrap_or(0);
            let mut rewritten_rows = Vec::new();
            if reduce::apply_formula_substitution_tracking(
                ws,
                r_idx,
                orig_id,
                entry.formula.clone(),
                reduce::SubstitutionRecordKind::Equality,
                &mut rewritten_rows,
                clock,
            )? {
                *state.progress = true;
                let nnz_after = i128::try_from(ws.total_live_nnz()).unwrap_or(0);
                *state.cum_net_fill =
                    (*state.cum_net_fill).saturating_add(nnz_after.saturating_sub(nnz_before));
                score_ctx
                    .degrees
                    .invalidate_col(entry.formula.column as usize);
                for &(c_slot, _) in &entry.formula.terms {
                    score_ctx.degrees.invalidate_col(c_slot as usize);
                }
                if score_ctx.row_span_cache.len() < ws.rows.len() {
                    score_ctx.row_span_cache.resize(ws.rows.len(), None);
                }
                for rr in rewritten_rows {
                    if let Some(span_slot) = score_ctx.row_span_cache.get_mut(rr) {
                        *span_slot = None;
                    }
                }
                continue;
            }
        }
        state.heap.insert(entry.key);
        if let Some(slot) = state.best_for_row.get_mut(r_idx) {
            *slot = Some(entry);
        }
    }
    Ok(())
}

fn summarize_row(ws: &working::Working, terms: &[(u32, i64)]) -> RowSummary {
    let len = terms.len();
    let row_span = math::Span::over(terms, &ws.boxes, &ws.opens);

    let mut max_abs1 = 0_u128;
    let mut max_abs1_count = 0_usize;
    let mut max_abs2 = 0_u128;
    let mut non_int_count = 0_usize;
    let mut first_non_int_slot: Option<u32> = None;

    let mut prefix_gcd = vec![0_u128; len];
    let mut acc_pre = 0_u128;
    for (pos, &(slot, c)) in terms.iter().enumerate() {
        if let Some(out) = prefix_gcd.get_mut(pos) {
            *out = acc_pre;
        }
        if c != 0 {
            let abs_c = u128::from(c.unsigned_abs());
            acc_pre = math::RowMath::gcd_u128(acc_pre, abs_c);
            if abs_c > max_abs1 {
                max_abs2 = max_abs1;
                max_abs1 = abs_c;
                max_abs1_count = 1;
            } else if abs_c == max_abs1 {
                max_abs1_count = max_abs1_count.saturating_add(1);
            } else if abs_c > max_abs2 {
                max_abs2 = abs_c;
            }
            if ws
                .kinds
                .get(slot as usize)
                .copied()
                .is_some_and(|k| !matches!(k, problem::column::Integrality::Integer))
            {
                non_int_count = non_int_count.saturating_add(1);
                if first_non_int_slot.is_none() {
                    first_non_int_slot = Some(slot);
                }
            }
        }
    }

    let mut suffix_gcd = vec![0_u128; len];
    let mut acc_suf = 0_u128;
    for (pos, &(_, c)) in terms.iter().enumerate().rev() {
        if let Some(out) = suffix_gcd.get_mut(pos) {
            *out = acc_suf;
        }
        if c != 0 {
            acc_suf = math::RowMath::gcd_u128(acc_suf, u128::from(c.unsigned_abs()));
        }
    }

    RowSummary {
        row_span,
        max_abs1,
        max_abs1_count,
        max_abs2,
        non_int_count,
        first_non_int_slot,
        prefix_gcd,
        suffix_gcd,
    }
}

fn passes_dynamism_fast(summary: &RowSummary, a_k: i64, max_dynamism: policy::PositiveU64) -> bool {
    let piv_abs = u128::from(a_k.unsigned_abs());
    if piv_abs == 0 {
        return false;
    }
    let max_other = if piv_abs == summary.max_abs1 && summary.max_abs1_count == 1 {
        summary.max_abs2
    } else {
        summary.max_abs1
    };
    max_other <= piv_abs.saturating_mul(u128::from(max_dynamism.get()))
}

fn score_equality_row(
    ws: &working::Working,
    r_idx: usize,
    ctx: &mut AggregateScoreCtx<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<AggregateEntry> {
    let row = ws.rows.get(r_idx)?;
    if !row.live
        || row.guard == working::Guard::Protected
        || row.shadow_of_indicator.is_some()
        || row.terms.len() < 2
    {
        return None;
    }
    let (Some(lo), Some(hi)) = (row.lower, row.upper) else {
        return None;
    };
    if lo != hi {
        return None;
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return None;
    }

    let summary = summarize_row(ws, &row.terms);
    if ctx.row_span_cache.len() <= r_idx {
        ctx.row_span_cache.resize(ws.rows.len(), None);
    }
    if let Some(span_slot) = ctx.row_span_cache.get_mut(r_idx) {
        *span_slot = Some(summary.row_span);
    }

    let is_doubleton = row.terms.len() == 2;
    let is_pure_partitioning = row.terms.len() >= 3
        && lo == 1
        && row.terms.iter().all(|&(s, c)| c == 1 && ws.is_binary(s));
    let mut best: Option<(AggregateHeapKey, i64, bool)> = None;
    let mut term_batch = 0_usize;

    for (pos, &(slot, a_k)) in row.terms.iter().enumerate() {
        term_batch = term_batch.saturating_add(1);
        if term_batch >= 8 {
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(term_batch.div_ceil(8)).unwrap_or(1),
            );
            term_batch = 0;
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                break;
            }
        }
        if a_k == 0 {
            continue;
        }
        let Ok(idx) = usize::try_from(slot) else {
            continue;
        };
        if ws.eliminated.get(idx).copied().unwrap_or(true)
            || ws.col_guards.get(idx).copied() == Some(working::Guard::Protected)
            || ws.level_cols.get(idx).copied().unwrap_or(false)
            || reduce::has_live_indicator_or_card(ws, idx)
        {
            continue;
        }
        let (Some(&bounds), Some(&open), Some(kind)) =
            (ws.boxes.get(idx), ws.opens.get(idx), ws.kinds.get(idx))
        else {
            continue;
        };
        let is_int = matches!(kind, problem::column::Integrality::Integer);
        let rest_all_int = summary.non_int_count == 0
            || (summary.non_int_count == 1 && summary.first_non_int_slot == Some(slot));
        if is_int && !rest_all_int {
            continue;
        }
        if !passes_dynamism_fast(&summary, a_k, ctx.max_dynamism) {
            continue;
        }

        let (Some(&pre_g), Some(&suf_g)) =
            (summary.prefix_gcd.get(pos), summary.suffix_gcd.get(pos))
        else {
            continue;
        };
        let denom_abs = u128::from(a_k.unsigned_abs());
        let rhs_num = if a_k > 0 { lo } else { lo.checked_neg()? };
        let g = math::RowMath::gcd_u128(
            math::RowMath::gcd_u128(denom_abs, rhs_num.unsigned_abs()),
            math::RowMath::gcd_u128(pre_g, suf_g),
        );
        if g == 0 {
            continue;
        }
        let Ok(denom) = i64::try_from(denom_abs / g) else {
            continue;
        };
        if denom < 1 || (denom > 1 && (is_int || denom > reduce::MAX_PIVOT_DENOM)) {
            continue;
        }
        if !objective_divisible(ws, slot, denom) {
            continue;
        }

        let deg = ctx.degrees.degree_metered(ws, idx, slot, clock);
        if deg == 0 {
            continue;
        }
        let added = i128::try_from(
            row.terms
                .len()
                .saturating_sub(1)
                .saturating_mul(deg.saturating_sub(1)),
        )
        .unwrap_or(i128::MAX);
        let removed = i128::try_from(row.terms.len().saturating_add(deg.saturating_sub(1)))
            .unwrap_or(i128::MAX);
        let net_fill = added.saturating_sub(removed);

        let tentative_implied = AggregateHeapKey {
            positive_fill: net_fill > 0,
            tier: AggregateTier::Implied,
            net_fill,
            scaled: denom > 1,
            denom,
            deg,
            row_len: row.terms.len(),
            row_idx: r_idx,
            col_slot: slot,
        };
        if best
            .as_ref()
            .is_some_and(|&(best_key, _, _)| tentative_implied >= best_key)
        {
            continue;
        }

        let max_pivot_fill = if denom > 1 {
            reduce::MAX_SCALED_SUBSTITUTE_FILL
        } else {
            reduce::MAX_SUBSTITUTE_FILL
        };
        let implied_fill_ok =
            net_fill <= 0 || (net_fill <= max_pivot_fill && net_fill <= ctx.max_cum_fill);

        let candidate_tier = if is_pure_partitioning && deg >= 2 {
            None
        } else if implied_fill_ok && {
            let (lo_piv, hi_piv) = summary
                .row_span
                .and_then(|sp| sp.without_term(a_k, bounds, open))
                .map_or((false, false), |rest_sp| {
                    reduce::pivot_implied_free_sides_from_rest_span(
                        bounds,
                        open,
                        a_k,
                        lo,
                        rest_sp,
                        if is_int && rest_all_int {
                            reduce::PivotRowIntegrality::AllInteger
                        } else {
                            reduce::PivotRowIntegrality::HasContinuous
                        },
                    )
                });
            (lo_piv && hi_piv)
                || reduce::has_incident_witnesses_metered(
                    ws,
                    r_idx,
                    slot,
                    (lo_piv, hi_piv),
                    ctx.row_span_cache,
                    cancel,
                    clock,
                )
        } {
            Some((AggregateTier::Implied, net_fill))
        } else {
            fallback_doubleton_or_singleton(
                ws,
                row,
                FallbackPivot {
                    slot,
                    a_k,
                    rhs: lo,
                    is_int,
                    is_doubleton,
                    deg,
                    net_fill,
                },
            )
        };

        let Some((tier, eff_fill)) = candidate_tier else {
            continue;
        };

        let key = AggregateHeapKey {
            positive_fill: eff_fill > 0,
            tier,
            net_fill: eff_fill,
            scaled: denom > 1,
            denom,
            deg,
            row_len: row.terms.len(),
            row_idx: r_idx,
            col_slot: slot,
        };
        if best.as_ref().is_none_or(|&(best_key, _, _)| key < best_key) {
            best = Some((key, a_k, is_int));
        }
    }
    if term_batch > 0 {
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(term_batch.div_ceil(8)).unwrap_or(1),
        );
    }

    let (key, a_k, is_int) = best?;
    let formula = reduce::build_formula(ws, key.col_slot, a_k, lo, &row.terms, is_int)?;
    Some(AggregateEntry { key, formula })
}

struct FallbackPivot {
    slot: u32,
    a_k: i64,
    rhs: i128,
    is_int: bool,
    is_doubleton: bool,
    deg: usize,
    net_fill: i128,
}

fn fallback_doubleton_or_singleton(
    ws: &working::Working,
    row: &working::WorkingRow,
    piv: FallbackPivot,
) -> Option<(AggregateTier, i128)> {
    if piv.is_doubleton {
        let doubleton_ok =
            reduce::build_formula(ws, piv.slot, piv.a_k, piv.rhs, &row.terms, piv.is_int)
                .is_some_and(|formula| doubleton_box_projection(ws, &formula).is_some());
        doubleton_ok.then_some((AggregateTier::Doubleton, piv.net_fill))
    } else if piv.deg == 1 && reduce::is_zero_cost(ws, piv.slot) {
        Some((AggregateTier::Singleton, -1))
    } else {
        None
    }
}

fn objective_divisible(ws: &working::Working, slot: u32, denom: i64) -> bool {
    if denom <= 1 {
        return true;
    }
    let denom_i = i128::from(denom);
    ws.objectives.iter().all(|obj| {
        let c = obj.terms.get(&slot).copied().unwrap_or(0);
        c == 0 || c % denom_i == 0
    })
}

/// Projects box bounds `[l_p, u_p]` of doubleton pivot `x_p = (rhs + coeff_q * x_q) / denom`
/// cleanly onto exact bounds for surviving variable `x_q`.
fn doubleton_box_projection(
    ws: &working::Working,
    formula: &working::Formula,
) -> Option<(u32, Option<i64>, Option<i64>)> {
    if formula.terms.len() != 1 {
        return None;
    }
    let &(q_slot, coeff_q) = formula.terms.first()?;
    if coeff_q == 0 || q_slot == formula.column {
        return None;
    }
    let p_idx = usize::try_from(formula.column).ok()?;
    let q_idx = usize::try_from(q_slot).ok()?;
    let (&b_p, &o_p) = (ws.boxes.get(p_idx)?, ws.opens.get(p_idx)?);
    let q_kind = ws.kinds.get(q_idx).copied()?;
    let q_is_int = matches!(q_kind, problem::column::Integrality::Integer);

    let denom_i = i128::from(formula.denom);
    let coeff_q_i = i128::from(coeff_q);
    let rhs_i = formula.rhs;

    let mut q_lo: Option<i64> = None;
    let mut q_hi: Option<i64> = None;

    // From `denom * l_p <= rhs + coeff_q * x_q`:
    if !o_p.lower_open {
        let num = denom_i
            .checked_mul(i128::from(b_p.lower()))?
            .checked_sub(rhs_i)?;
        if !q_is_int && num % coeff_q_i != 0 {
            return None;
        }
        let side = if coeff_q > 0 {
            domain::Side::Lower
        } else {
            domain::Side::Upper
        };
        let projected = i64::try_from(math::RowMath::round_implied_div(
            num, coeff_q_i, q_kind, side,
        )?)
        .ok()?;
        match side {
            domain::Side::Lower => q_lo = Some(q_lo.map_or(projected, |cur| cur.max(projected))),
            domain::Side::Upper => q_hi = Some(q_hi.map_or(projected, |cur| cur.min(projected))),
        }
    }

    // From `denom * u_p >= rhs + coeff_q * x_q`:
    if !o_p.upper_open {
        let num = denom_i
            .checked_mul(i128::from(b_p.upper()))?
            .checked_sub(rhs_i)?;
        if !q_is_int && num % coeff_q_i != 0 {
            return None;
        }
        let side = if coeff_q > 0 {
            domain::Side::Upper
        } else {
            domain::Side::Lower
        };
        let projected = i64::try_from(math::RowMath::round_implied_div(
            num, coeff_q_i, q_kind, side,
        )?)
        .ok()?;
        match side {
            domain::Side::Lower => q_lo = Some(q_lo.map_or(projected, |cur| cur.max(projected))),
            domain::Side::Upper => q_hi = Some(q_hi.map_or(projected, |cur| cur.min(projected))),
        }
    }

    Some((q_slot, q_lo, q_hi))
}

struct DoubletonOutcome {
    applied: bool,
    bound_updated: bool,
    q_slot: u32,
}

fn apply_doubleton_substitution(
    ws: &mut working::Working,
    pivot_row_idx: usize,
    pivot_row_id: Option<problem::constraint::Id>,
    formula: &working::Formula,
    rewritten_rows: &mut Vec<usize>,
    clock: &mut clock::DetClock,
) -> Result<DoubletonOutcome, record::Contradiction> {
    let Some((q_slot, q_lo, q_hi)) = doubleton_box_projection(ws, formula) else {
        return Ok(DoubletonOutcome {
            applied: false,
            bound_updated: false,
            q_slot: 0,
        });
    };

    let mut bound_updated = false;
    if let Some(lo_val) = q_lo {
        match ws.tighten_bound(
            q_slot,
            domain::Side::Lower,
            lo_val,
            record::Fixing::Activity,
            pivot_row_id,
        ) {
            working::BoundUpdate::Infeasible => {
                return Err(ws
                    .contradiction
                    .clone()
                    .unwrap_or(record::Contradiction::Column {
                        column: problem::column::Id::new(q_slot),
                        row: pivot_row_id,
                    }));
            }
            working::BoundUpdate::Updated => bound_updated = true,
            working::BoundUpdate::Unchanged => {}
        }
    }
    if let Some(hi_val) = q_hi {
        match ws.tighten_bound(
            q_slot,
            domain::Side::Upper,
            hi_val,
            record::Fixing::Activity,
            pivot_row_id,
        ) {
            working::BoundUpdate::Infeasible => {
                return Err(ws
                    .contradiction
                    .clone()
                    .unwrap_or(record::Contradiction::Column {
                        column: problem::column::Id::new(q_slot),
                        row: pivot_row_id,
                    }));
            }
            working::BoundUpdate::Updated => bound_updated = true,
            working::BoundUpdate::Unchanged => {}
        }
    }

    let applied = reduce::apply_formula_substitution_tracking(
        ws,
        pivot_row_idx,
        pivot_row_id,
        formula.clone(),
        reduce::SubstitutionRecordKind::Equality,
        rewritten_rows,
        clock,
    )?;

    Ok(DoubletonOutcome {
        applied,
        bound_updated,
        q_slot,
    })
}
