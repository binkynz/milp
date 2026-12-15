//! Linear matrix & column reductions: coefficient tightening, parallel rows/cols,
//! implied-free & scaled equality substitution, dominated columns, and dual fixing.
//!
//! Strictly honors `Acceptance::{Every, Refusing}`, `Guard::Protected`, native
//! indicator/cardinality incidence safety, exact `i128` arithmetic, and `DetClock`
//! metering without hard pair-count or dimension blacklists.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed
//!   integer programming problems. ORSA Journal on Computing 6(4):445-454.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::{clock, domain, problem, space};

use super::{aggregate, math, record, working};
use crate::policy;

pub(super) const MAX_SUBSTITUTE_FILL: i128 = 12;
pub(super) const MAX_SCALED_SUBSTITUTE_FILL: i128 = 8;
pub(super) const MAX_PIVOT_DENOM: i64 = 64;
const MAX_FOLD_DEGREE: usize = 2;

/// Runs Savelsbergh unit-span coefficient tightening on open linear constraints
/// to fixpoint per row under `DetClock` and cancellation.
pub fn tighten_coefficients(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;

    for r_idx in 0..ws.rows.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(row_snap) = ws.rows.get(r_idx).cloned() else {
            continue;
        };
        if !row_snap.live
            || row_snap.guard == working::Guard::Protected
            || row_snap.shadow_of_indicator.is_some()
            || row_snap.terms.len() < 2
        {
            continue;
        }
        if matches!((row_snap.lower, row_snap.upper), (Some(_), Some(_))) {
            continue;
        }
        let Some(mut span) = math::Span::over(&row_snap.terms, &ws.boxes, &ws.opens) else {
            continue;
        };

        let mut terms = row_snap.terms;
        let mut lo = row_snap.lower;
        let mut hi = row_snap.upper;
        let mut changed = false;

        loop {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                break;
            }
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(terms.len()).unwrap_or(u64::MAX),
            );
            let mut sweep_changed = false;

            for pos in 0..terms.len() {
                let Some(&(slot, coeff)) = terms.get(pos) else {
                    continue;
                };
                if !math::RowMath::is_unit_span_integer(
                    slot as usize,
                    &ws.boxes,
                    &ws.opens,
                    &ws.kinds,
                ) {
                    continue;
                }
                let Some(&bounds) = ws.boxes.get(slot as usize) else {
                    continue;
                };
                if let Some(step) =
                    math::RowMath::try_step_unit_span_tighten((lo, hi), span, bounds.lower(), coeff)
                {
                    if let Some(e) = terms.get_mut(pos) {
                        e.1 = step.new_coeff;
                    }
                    lo = step.next_lower;
                    hi = step.next_upper;
                    let open = ws.opens.get(slot as usize).copied().unwrap_or_default();
                    if !span.adjust_term_coeff(coeff, step.new_coeff, bounds, open)
                        && let Some(next_span) = math::Span::over(&terms, &ws.boxes, &ws.opens)
                    {
                        span = next_span;
                    }
                    debug_assert_eq!(math::Span::over(&terms, &ws.boxes, &ws.opens), Some(span));
                    sweep_changed = true;
                    changed = true;
                    ws.counts.coeffs_tightened = ws.counts.coeffs_tightened.saturating_add(1);
                    if let Some(id) = row_snap.orig_id {
                        ws.records.push(record::Record::CoefficientTightened {
                            row: id,
                            column: problem::column::Id::new(slot),
                            coeff: step.new_coeff,
                        });
                    }
                }
            }

            if !sweep_changed {
                break;
            }
        }

        if changed {
            if let Some(row_mut) = ws.rows.get_mut(r_idx) {
                row_mut.terms = terms;
                row_mut.lower = lo;
                row_mut.upper = hi;
            }
            ws.mark_row_dirty(r_idx);
            progress = true;
        }
    }

    Ok(progress)
}

type RowTermSignature = Vec<(u32, i64)>;

#[derive(Clone, Copy)]
struct ParallelRowEntry {
    row_idx: usize,
    flip_sign: bool,
    scale_abs: i128,
}

/// Detects parallel rows having proportional normalized terms, merges their side intervals
/// `max(lo)`..`min(hi)` cleanly, and retires redundant absorbed rows.
pub fn merge_parallel_rows(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut buckets: BTreeMap<RowTermSignature, Vec<ParallelRowEntry>> = BTreeMap::new();

    for (r_idx, row) in ws.rows.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if !row.live || row.guard == working::Guard::Protected || row.terms.is_empty() {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len()).unwrap_or(u64::MAX),
        );
        if let Some((sig, entry)) = normalized_row_signature(&row.terms, r_idx) {
            buckets.entry(sig).or_default().push(entry);
        }
    }

    let mut progress = false;
    for group in buckets.into_values() {
        if group.len() < 2 {
            continue;
        }
        let Some(&keeper) = group.first() else {
            continue;
        };
        let keeper_idx = keeper.row_idx;
        let keep_flip = keeper.flip_sign;
        let keep_scale = keeper.scale_abs;
        let keeper_id = ws.rows.get(keeper_idx).and_then(|r| r.orig_id);

        for &other in group.iter().skip(1) {
            let other_idx = other.row_idx;
            let other_flip = other.flip_sign;
            let other_scale = other.scale_abs;
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(progress);
            }
            // Rewrite `other` sides in keeper's sign/scale coordinates safely using LCM or cross multiplication:
            let (Some(k_row), Some(o_row)) = (
                ws.rows.get(keeper_idx).cloned(),
                ws.rows.get(other_idx).cloned(),
            ) else {
                continue;
            };
            if !k_row.live || !o_row.live {
                continue;
            }
            if other_scale != keep_scale {
                // Only merge when `other_scale` divides or scales cleanly into integer sides (no rounding loss!).
                let same_sign = keep_flip == other_flip;
                let (o_lo, o_hi) = if same_sign {
                    (o_row.lower, o_row.upper)
                } else {
                    (o_row.upper.map(|u| -u), o_row.lower.map(|l| -l))
                };
                if o_lo.is_some_and(|v| (v.saturating_mul(keep_scale)) % other_scale != 0)
                    || o_hi.is_some_and(|v| (v.saturating_mul(keep_scale)) % other_scale != 0)
                {
                    continue;
                }
                let scaled_lo =
                    o_lo.and_then(|v| (v.checked_mul(keep_scale))?.checked_div(other_scale));
                let scaled_hi =
                    o_hi.and_then(|v| (v.checked_mul(keep_scale))?.checked_div(other_scale));
                progress |= absorb_parallel_row(
                    ws,
                    keeper_idx,
                    keeper_id,
                    other_idx,
                    o_row.orig_id,
                    scaled_lo,
                    scaled_hi,
                )?;
            } else {
                let (o_lo, o_hi) = if keep_flip == other_flip {
                    (o_row.lower, o_row.upper)
                } else {
                    (o_row.upper.map(|u| -u), o_row.lower.map(|l| -l))
                };
                progress |= absorb_parallel_row(
                    ws,
                    keeper_idx,
                    keeper_id,
                    other_idx,
                    o_row.orig_id,
                    o_lo,
                    o_hi,
                )?;
            }
        }
    }

    Ok(progress)
}

fn absorb_parallel_row(
    ws: &mut working::Working,
    keeper_idx: usize,
    keeper_id: Option<problem::constraint::Id>,
    other_idx: usize,
    other_id: Option<problem::constraint::Id>,
    o_lo: Option<i128>,
    o_hi: Option<i128>,
) -> Result<bool, record::Contradiction> {
    let Some(k_row) = ws.rows.get_mut(keeper_idx) else {
        return Ok(false);
    };
    let next_lo = match (k_row.lower, o_lo) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    let next_hi = match (k_row.upper, o_hi) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    if let (Some(l), Some(u)) = (next_lo, next_hi)
        && l > u
    {
        let c = record::Contradiction::Row {
            row: keeper_id
                .or(other_id)
                .unwrap_or_else(|| problem::constraint::Id::new(0)),
            least: l,
            most: u,
        };
        ws.record_contradiction(c.clone());
        return Err(c);
    }
    if next_lo.is_some_and(|v| !math::side_fits(v)) || next_hi.is_some_and(|v| !math::side_fits(v))
    {
        return Ok(false);
    }
    k_row.lower = next_lo;
    k_row.upper = next_hi;

    if ws.retire_row(other_idx) {
        ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
    }
    if let (Some(into), Some(absorbed)) = (keeper_id, other_id) {
        ws.records
            .push(record::Record::RowMerged { into, absorbed });
    }
    ws.mark_row_dirty(keeper_idx);

    Ok(true)
}

pub(super) fn replay_merge_parallel_rows(
    ws: &mut working::Working,
    keeper_idx: usize,
    other_idx: usize,
) -> Result<bool, record::Contradiction> {
    let (Some(k_row), Some(o_row)) = (
        ws.rows.get(keeper_idx).cloned(),
        ws.rows.get(other_idx).cloned(),
    ) else {
        return Ok(false);
    };
    if !k_row.live || !o_row.live {
        return Ok(false);
    }
    let (Some((k_sig, k_ent)), Some((o_sig, o_ent))) = (
        normalized_row_signature(&k_row.terms, keeper_idx),
        normalized_row_signature(&o_row.terms, other_idx),
    ) else {
        return Ok(false);
    };
    if k_sig != o_sig {
        return Ok(false);
    }
    let same_sign = k_ent.flip_sign == o_ent.flip_sign;
    let (o_lo, o_hi) = if same_sign {
        (o_row.lower, o_row.upper)
    } else {
        (o_row.upper.map(|u| -u), o_row.lower.map(|l| -l))
    };
    let (scaled_lo, scaled_hi) = if o_ent.scale_abs != k_ent.scale_abs {
        if o_lo.is_some_and(|v| (v.saturating_mul(k_ent.scale_abs)) % o_ent.scale_abs != 0)
            || o_hi.is_some_and(|v| (v.saturating_mul(k_ent.scale_abs)) % o_ent.scale_abs != 0)
        {
            return Ok(false);
        }
        (
            o_lo.and_then(|v| (v.checked_mul(k_ent.scale_abs))?.checked_div(o_ent.scale_abs)),
            o_hi.and_then(|v| (v.checked_mul(k_ent.scale_abs))?.checked_div(o_ent.scale_abs)),
        )
    } else {
        (o_lo, o_hi)
    };
    absorb_parallel_row(ws, keeper_idx, None, other_idx, None, scaled_lo, scaled_hi)
}

/// Eliminates implied-free equality pivots (`denom == 1` integer/continuous or
/// bounded scaled continuous pivots `denom <= 64`), zero-cost equality singletons via
/// bound folding, and degree-`<= 2` continuous inequality slacks while protecting
/// indicator/cardinality variables.
pub fn substitute_equalities(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let policy = policy::PresolvePolicy::default();
    aggregate::substitute_equalities_with_policy(
        ws,
        acceptance,
        policy.aggregate_fill_per_mille,
        policy.aggregate_max_dynamism,
        cancel,
        clock,
    )
}

#[derive(Clone, Copy)]
pub(super) enum SubstitutionRecordKind {
    Equality,
    SlackFold,
    BoundSingleton,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FoldDirection {
    Increase,
    Decrease,
}

#[derive(Clone, Copy)]
struct RowIncident {
    row_idx: usize,
    coeff: i64,
}

#[derive(Clone, Copy)]
struct FoldCandidate {
    col_slot: u32,
    bounds: domain::Bounds,
    open: math::Open,
    all_nonneg: bool,
    all_nonpos: bool,
}

fn substitution_preserves_sparsity(row_len: usize, deg: usize, max_net_fill: i128) -> bool {
    let added = i128::try_from(
        row_len
            .saturating_sub(1)
            .saturating_mul(deg.saturating_sub(1)),
    )
    .unwrap_or(i128::MAX);
    let removed =
        i128::try_from(row_len.saturating_add(deg.saturating_sub(1))).unwrap_or(i128::MAX);

    added.saturating_sub(removed) <= max_net_fill
}

/// Live column degrees memoized across the candidate scans of one equality sweep.
///
/// Pivot selection reads the workspace immutably, so a column's live degree can only change
/// when a substitution rewrites rows. Affected columns are invalidated or decremented
/// incrementally via [`Self::invalidate_col`] and [`Self::decrement_if_cached`].
pub(super) struct LiveDegreeMemo {
    epoch: u32,
    stamps: Vec<u32>,
    degrees: Vec<usize>,
}

impl LiveDegreeMemo {
    pub(super) fn new(num_cols: usize) -> Self {
        Self {
            epoch: 1,
            stamps: vec![0; num_cols],
            degrees: vec![0; num_cols],
        }
    }

    pub(super) fn invalidate(&mut self) {
        if let Some(next) = self.epoch.checked_add(1) {
            self.epoch = next;
        } else {
            self.stamps.fill(0);
            self.epoch = 1;
        }
    }

    pub(super) fn invalidate_col(&mut self, idx: usize) {
        if let Some(stamp) = self.stamps.get_mut(idx) {
            *stamp = 0;
        }
    }

    pub(super) fn decrement_if_cached(&mut self, idx: usize) -> Option<usize> {
        if self.stamps.get(idx) == Some(&self.epoch)
            && let Some(deg) = self.degrees.get_mut(idx)
        {
            *deg = deg.saturating_sub(1);
            return Some(*deg);
        }
        None
    }

    pub(super) fn degree(&mut self, ws: &working::Working, idx: usize, slot: u32) -> usize {
        if self.stamps.get(idx) == Some(&self.epoch)
            && let Some(&deg) = self.degrees.get(idx)
        {
            return deg;
        }
        let deg = live_degree(ws, idx, slot);
        if let (Some(stamp), Some(cached)) = (self.stamps.get_mut(idx), self.degrees.get_mut(idx)) {
            *stamp = self.epoch;
            *cached = deg;
        }
        deg
    }

    pub(super) fn degree_metered(
        &mut self,
        ws: &working::Working,
        idx: usize,
        slot: u32,
        clock: &mut clock::DetClock,
    ) -> usize {
        if self.stamps.get(idx) == Some(&self.epoch)
            && let Some(&deg) = self.degrees.get(idx)
        {
            return deg;
        }
        let inc_len = ws.row_inc.get(idx).map_or(0, Vec::len);
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(inc_len.div_ceil(8).max(1)).unwrap_or(1),
        );
        self.degree(ws, idx, slot)
    }
}

/// Counts the live rows on the incidence list of column `idx` holding a nonzero coefficient.
fn live_degree(ws: &working::Working, idx: usize, slot: u32) -> usize {
    ws.row_inc.get(idx).map_or(0, |v| {
        v.iter()
            .filter(|&&r| {
                ws.rows
                    .get(r)
                    .is_some_and(|rw| rw.live && row_coeff(&rw.terms, slot) != 0)
            })
            .count()
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PivotRowIntegrality {
    AllInteger,
    HasContinuous,
}

pub(super) fn pivot_implied_free_sides_from_rest_span(
    bounds: domain::Bounds,
    open: math::Open,
    a_k: i64,
    rhs_eq: i128,
    rest_span: math::Span,
    row_integrality: PivotRowIntegrality,
) -> (bool, bool) {
    if open.lower_open && open.upper_open {
        return (true, true);
    }
    let a = i128::from(a_k);
    if a == 0 {
        return (false, false);
    }
    let (num_min, num_max, open_min, open_max) = if a > 0 {
        (
            rhs_eq.checked_sub(rest_span.most),
            rhs_eq.checked_sub(rest_span.least),
            rest_span.open_most > 0,
            rest_span.open_least > 0,
        )
    } else {
        (
            rhs_eq.checked_sub(rest_span.least),
            rhs_eq.checked_sub(rest_span.most),
            rest_span.open_least > 0,
            rest_span.open_most > 0,
        )
    };
    let (Some(num_min), Some(num_max)) = (num_min, num_max) else {
        return (false, false);
    };

    let lo_ok = if open.lower_open {
        true
    } else if open_min {
        false
    } else if matches!(row_integrality, PivotRowIntegrality::AllInteger) {
        math::RowMath::ceil_div(num_min, a)
            .is_some_and(|imp_lo| imp_lo >= i128::from(bounds.lower()))
    } else {
        // For continuous pivots (or mixed integer/continuous rows), `num / a >= b.lower()` must
        // hold without integer rounding (`ceil_div` would falsely accept e.g. `-0.5 >= 0`).
        a.checked_mul(i128::from(bounds.lower()))
            .is_some_and(|prod_lo| {
                if a > 0 {
                    num_min >= prod_lo
                } else {
                    num_min <= prod_lo
                }
            })
    };

    let hi_ok = if open.upper_open {
        true
    } else if open_max {
        false
    } else if matches!(row_integrality, PivotRowIntegrality::AllInteger) {
        math::RowMath::floor_div(num_max, a)
            .is_some_and(|imp_hi| imp_hi <= i128::from(bounds.upper()))
    } else {
        a.checked_mul(i128::from(bounds.upper()))
            .is_some_and(|prod_hi| {
                if a > 0 {
                    num_max <= prod_hi
                } else {
                    num_max >= prod_hi
                }
            })
    };

    (lo_ok, hi_ok)
}

pub(super) fn has_incident_witnesses_metered(
    ws: &working::Working,
    pivot_row_idx: usize,
    col_slot: u32,
    init_sides: (bool, bool),
    row_span_cache: &mut Vec<Option<Option<math::Span>>>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let (mut lo_ok, mut hi_ok) = init_sides;
    if lo_ok && hi_ok {
        return true;
    }
    let col_idx = col_slot as usize;
    let (Some(&bounds), Some(&open)) = (ws.boxes.get(col_idx), ws.opens.get(col_idx)) else {
        return false;
    };
    let Some(inc) = ws.row_inc.get(col_idx) else {
        return false;
    };

    let mut skipped_batch = 0_usize;
    for &w_idx in inc {
        if w_idx == pivot_row_idx {
            continue;
        }
        let Some(row) = ws.rows.get(w_idx) else {
            continue;
        };
        if !row.live || row.guard != working::Guard::Open || row.shadow_of_indicator.is_some() {
            skipped_batch = skipped_batch.saturating_add(1);
            if skipped_batch >= 16 {
                clock.record(
                    clock::CounterFamily::Detection,
                    u64::try_from(skipped_batch.div_ceil(8)).unwrap_or(1),
                );
                skipped_batch = 0;
                if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                    return false;
                }
            }
            continue;
        }
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            if skipped_batch > 0 {
                clock.record(
                    clock::CounterFamily::Detection,
                    u64::try_from(skipped_batch.div_ceil(8)).unwrap_or(1),
                );
            }
            return false;
        }

        let coeff = row_coeff(&row.terms, col_slot);
        if coeff == 0 {
            skipped_batch = skipped_batch.saturating_add(1);
            continue;
        }
        clock.record(clock::CounterFamily::Detection, 1);

        let rest_opt = cached_row_span(ws, w_idx, row_span_cache, clock)
            .and_then(|span| span.without_term(coeff, bounds, open));
        if let Some(rest_span) = rest_opt {
            if !lo_ok
                && row_implies_column_side_from_rest(
                    row,
                    coeff,
                    domain::Side::Lower,
                    bounds.lower(),
                    rest_span,
                )
            {
                lo_ok = true;
            }
            if !hi_ok
                && row_implies_column_side_from_rest(
                    row,
                    coeff,
                    domain::Side::Upper,
                    bounds.upper(),
                    rest_span,
                )
            {
                hi_ok = true;
            }
        } else {
            // Span overflow fallback keeps the slower O(row_len) scan explicitly charged.
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            if !lo_ok
                && row_implies_column_side(
                    row,
                    col_slot,
                    domain::Side::Lower,
                    bounds.lower(),
                    &ws.boxes,
                    &ws.opens,
                )
            {
                lo_ok = true;
            }
            if !hi_ok
                && row_implies_column_side(
                    row,
                    col_slot,
                    domain::Side::Upper,
                    bounds.upper(),
                    &ws.boxes,
                    &ws.opens,
                )
            {
                hi_ok = true;
            }
        }

        if lo_ok && hi_ok {
            if skipped_batch > 0 {
                clock.record(
                    clock::CounterFamily::Detection,
                    u64::try_from(skipped_batch.div_ceil(8)).unwrap_or(1),
                );
            }
            return true;
        }
    }

    if skipped_batch > 0 {
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(skipped_batch.div_ceil(8)).unwrap_or(1),
        );
    }
    false
}

pub(super) fn is_zero_cost(ws: &working::Working, slot: u32) -> bool {
    ws.objectives
        .iter()
        .all(|obj| obj.terms.get(&slot).copied().unwrap_or(0) == 0)
}

pub(super) fn pivot_implied_free(
    ws: &working::Working,
    slot: u32,
    a_k: i64,
    rhs_eq: i128,
    terms: &[(u32, i64)],
    pivot_is_int: bool,
) -> bool {
    let idx = slot as usize;
    let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
        return false;
    };
    if o.lower_open && o.upper_open {
        return true;
    }

    // Compute exact implied [lo, hi] for x_slot from `a_k * x_slot = rhs_eq - sum_{j != slot} a_j x_j`:
    let rest: Vec<(u32, i64)> = terms.iter().copied().filter(|&(s, _)| s != slot).collect();
    let Some(rest_span) = math::Span::over(&rest, &ws.boxes, &ws.opens) else {
        return false;
    };
    let rest_all_int = rest.iter().all(|&(s, c)| {
        c == 0
            || ws
                .kinds
                .get(s as usize)
                .copied()
                .is_some_and(|k| matches!(k, problem::column::Integrality::Integer))
    });
    let (lo_ok, hi_ok) = pivot_implied_free_sides_from_rest_span(
        b,
        o,
        a_k,
        rhs_eq,
        rest_span,
        if pivot_is_int && rest_all_int {
            PivotRowIntegrality::AllInteger
        } else {
            PivotRowIntegrality::HasContinuous
        },
    );
    lo_ok && hi_ok
}

pub(super) fn build_formula(
    ws: &working::Working,
    pivot: u32,
    a_k: i64,
    rhs_eq: i128,
    terms: &[(u32, i64)],
    pivot_is_int: bool,
) -> Option<working::Formula> {
    if pivot_is_int
        && terms.iter().any(|&(s, c)| {
            s != pivot
                && c != 0
                && ws
                    .kinds
                    .get(s as usize)
                    .copied()
                    .is_some_and(|k| !matches!(k, problem::column::Integrality::Integer))
        })
    {
        return None;
    }
    let a = i128::from(a_k);
    let (denom_abs, rhs_num, negate_others) = if a > 0 {
        (a.unsigned_abs(), rhs_eq, true)
    } else {
        (a.unsigned_abs(), rhs_eq.checked_neg()?, false)
    };
    let mut g = math::RowMath::gcd_u128(denom_abs, rhs_num.unsigned_abs());
    for &(s, c) in terms {
        if s != pivot && c != 0 {
            g = math::RowMath::gcd_u128(g, u128::from(c.unsigned_abs()));
        }
    }
    if g == 0 {
        return None;
    }
    let g_i = i128::try_from(g).ok()?;
    let denom = i64::try_from(denom_abs / g).ok()?;
    if denom < 1 {
        return None;
    }
    if denom > 1 && (pivot_is_int || denom > MAX_PIVOT_DENOM) {
        return None;
    }
    let rhs = rhs_num / g_i;
    if !math::side_fits(rhs) {
        return None;
    }

    let mut f_terms = Vec::with_capacity(terms.len().saturating_sub(1));
    for &(s, c) in terms {
        if s == pivot || c == 0 {
            continue;
        }
        let signed = if negate_others {
            i128::from(c).checked_neg()?
        } else {
            i128::from(c)
        };
        let num = signed / g_i;
        let coeff64 = i64::try_from(num).ok()?;
        if !domain::Coefficient::admits(i128::from(coeff64)) {
            return None;
        }
        f_terms.push((s, coeff64));
    }

    Some(working::Formula {
        column: pivot,
        denom,
        rhs,
        terms: f_terms,
    })
}

pub(super) fn apply_singleton_bound_substitution(
    ws: &mut working::Working,
    pivot_row_idx: usize,
    pivot_row_id: Option<problem::constraint::Id>,
    terms: &[(u32, i64)],
    rhs_eq: i128,
    formula: working::Formula,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let slot = formula.column;
    let Ok(idx) = usize::try_from(slot) else {
        return Ok(false);
    };
    let (Some(&bounds), Some(&open)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
        return Ok(false);
    };
    let Some(a_k) = terms
        .iter()
        .find(|&&(s, _)| s == slot)
        .map(|&(_, a)| i128::from(a))
        .filter(|&a| a != 0)
    else {
        return Ok(false);
    };

    let lo_term = (!open.lower_open)
        .then(|| a_k.checked_mul(i128::from(bounds.lower())))
        .flatten();
    let hi_term = (!open.upper_open)
        .then(|| a_k.checked_mul(i128::from(bounds.upper())))
        .flatten();
    if (!open.lower_open && lo_term.is_none()) || (!open.upper_open && hi_term.is_none()) {
        return Ok(false);
    }

    let (new_lo, new_hi) = if a_k > 0 {
        (
            hi_term.and_then(|t| rhs_eq.checked_sub(t)),
            lo_term.and_then(|t| rhs_eq.checked_sub(t)),
        )
    } else {
        (
            lo_term.and_then(|t| rhs_eq.checked_sub(t)),
            hi_term.and_then(|t| rhs_eq.checked_sub(t)),
        )
    };
    if (!open.upper_open && a_k > 0 && new_lo.is_none())
        || (!open.lower_open && a_k > 0 && new_hi.is_none())
        || (!open.lower_open && a_k < 0 && new_lo.is_none())
        || (!open.upper_open && a_k < 0 && new_hi.is_none())
    {
        return Ok(false);
    }
    if new_lo.is_some_and(|v| !math::side_fits(v)) || new_hi.is_some_and(|v| !math::side_fits(v)) {
        return Ok(false);
    }
    if new_lo.is_none() && new_hi.is_none() {
        return apply_formula_substitution(
            ws,
            pivot_row_idx,
            pivot_row_id,
            formula,
            SubstitutionRecordKind::BoundSingleton,
            clock,
        );
    }

    let remaining: Vec<(u32, i64)> = terms
        .iter()
        .copied()
        .filter(|&(s, c)| s != slot && c != 0)
        .collect();
    if remaining.is_empty() {
        return Ok(false);
    }
    if let Some(row_mut) = ws.rows.get_mut(pivot_row_idx) {
        row_mut.lower = new_lo;
        row_mut.upper = new_hi;
    }
    ws.replace_row_terms(pivot_row_idx, remaining);

    if let Some(elim) = ws.eliminated.get_mut(idx) {
        *elim = true;
        ws.counts.cols_removed = ws.counts.cols_removed.saturating_add(1);
    }
    if let Some(id) = pivot_row_id {
        ws.records.push(record::Record::BoundSubstituted {
            column: problem::column::Id::new(slot),
            row: id,
        });
    }
    ws.transforms
        .push(working::Transform::Substitute(formula.clone()));
    ws.substitutions.push(formula);

    Ok(true)
}

pub(super) fn apply_formula_substitution(
    ws: &mut working::Working,
    pivot_row_idx: usize,
    pivot_row_id: Option<problem::constraint::Id>,
    formula: working::Formula,
    record_kind: SubstitutionRecordKind,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut ignored = Vec::new();
    apply_formula_substitution_tracking(
        ws,
        pivot_row_idx,
        pivot_row_id,
        formula,
        record_kind,
        &mut ignored,
        clock,
    )
}

pub(super) fn apply_formula_substitution_tracking(
    ws: &mut working::Working,
    pivot_row_idx: usize,
    pivot_row_id: Option<problem::constraint::Id>,
    formula: working::Formula,
    record_kind: SubstitutionRecordKind,
    rewritten_rows: &mut Vec<usize>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let pivot = formula.column;
    let denom_i = i128::from(formula.denom);

    // Pre-validate rewriting every live incident row before mutating `ws`!
    let inc_rows = ws.row_inc.get(pivot as usize).cloned().unwrap_or_default();
    let mut pending_rewrites = Vec::new();
    for &r_idx in &inc_rows {
        if r_idx == pivot_row_idx {
            continue;
        }
        let Some(row) = ws.rows.get(r_idx) else {
            continue;
        };
        if !row.live {
            continue;
        }
        if clock.is_frame_expired() {
            return Ok(false);
        }
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(
                row.terms
                    .len()
                    .saturating_add(formula.terms.len())
                    .div_ceil(8)
                    .max(1),
            )
            .unwrap_or(1),
        );
        if row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some() {
            return Ok(false);
        }
        let Some(&(_, a_piv)) = row.terms.iter().find(|&&(s, _)| s == pivot) else {
            continue;
        };
        let a_piv_i = i128::from(a_piv);
        // Multiply row by `denom` only if `a_piv` isn't divisible by `denom`:
        let (scale_row, scale_form) = if a_piv_i % denom_i == 0 {
            (1_i128, a_piv_i / denom_i)
        } else {
            let g = i128::try_from(math::RowMath::gcd_u128(
                denom_i.unsigned_abs(),
                a_piv_i.unsigned_abs(),
            ))
            .unwrap_or(1);
            (denom_i / g, a_piv_i / g)
        };
        let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
        for &(s, c) in &row.terms {
            if s == pivot {
                continue;
            }
            let Some(v) = i128::from(c).checked_mul(scale_row) else {
                return Ok(false);
            };
            acc.insert(s, v);
        }
        for &(fs, fc) in &formula.terms {
            let Some(add) = i128::from(fc).checked_mul(scale_form) else {
                return Ok(false);
            };
            let entry = acc.entry(fs).or_insert(0);
            let Some(sum) = (*entry).checked_add(add) else {
                return Ok(false);
            };
            *entry = sum;
        }
        let mut new_terms = Vec::with_capacity(acc.len());
        for (s, val) in acc {
            if val == 0 {
                continue;
            }
            let Ok(c64) = i64::try_from(val) else {
                return Ok(false);
            };
            if !domain::Coefficient::admits(i128::from(c64)) {
                return Ok(false);
            }
            new_terms.push((s, c64));
        }
        let Some(shift) = formula.rhs.checked_mul(scale_form) else {
            return Ok(false);
        };
        let new_lo = match row.lower {
            Some(l) => {
                let Some(scaled) = l.checked_mul(scale_row) else {
                    return Ok(false);
                };
                let Some(nl) = scaled.checked_sub(shift) else {
                    return Ok(false);
                };
                if !math::side_fits(nl) {
                    return Ok(false);
                }
                Some(nl)
            }
            None => None,
        };
        let new_hi = match row.upper {
            Some(u) => {
                let Some(scaled) = u.checked_mul(scale_row) else {
                    return Ok(false);
                };
                let Some(nu) = scaled.checked_sub(shift) else {
                    return Ok(false);
                };
                if !math::side_fits(nu) {
                    return Ok(false);
                }
                Some(nu)
            }
            None => None,
        };
        pending_rewrites.push((r_idx, new_terms, new_lo, new_hi));
    }

    // Also validate objectives cleanly and pre-check every updated objective coefficient for i128 overflow
    // before mutating rows or objectives.
    let mut pending_obj_updates: Vec<(usize, i128, i128)> = Vec::new();
    for (o_idx, obj) in ws.objectives.iter().enumerate() {
        if let Some(&c_piv) = obj.terms.get(&pivot)
            && c_piv != 0
        {
            if c_piv % denom_i != 0 {
                return Ok(false);
            }
            let factor = c_piv / denom_i;
            let Some(const_delta) = formula.rhs.checked_mul(factor) else {
                return Ok(false);
            };
            if obj.constant.checked_add(const_delta).is_none() {
                return Ok(false);
            }
            for &(fs, fc) in &formula.terms {
                let Some(add) = i128::from(fc).checked_mul(factor) else {
                    return Ok(false);
                };
                let cur = obj.terms.get(&fs).copied().unwrap_or(0);
                if cur.checked_add(add).is_none() {
                    return Ok(false);
                }
            }
            pending_obj_updates.push((o_idx, factor, const_delta));
        }
    }

    // Commit row rewrites.
    for (r_idx, new_terms, new_lo, new_hi) in pending_rewrites {
        rewritten_rows.push(r_idx);
        if let Some(row_mut) = ws.rows.get_mut(r_idx) {
            row_mut.lower = new_lo;
            row_mut.upper = new_hi;
        }
        ws.replace_row_terms(r_idx, new_terms);
    }
    // Commit objective rewrites using exact checked arithmetic validated above.
    for (o_idx, factor, const_delta) in pending_obj_updates {
        if let Some(obj) = ws.objectives.get_mut(o_idx) {
            let _ = obj.terms.remove(&pivot);
            if let Some(next_const) = obj.constant.checked_add(const_delta) {
                obj.constant = next_const;
            }
            for &(fs, fc) in &formula.terms {
                if let Some(add) = i128::from(fc).checked_mul(factor) {
                    let e = obj.terms.entry(fs).or_insert(0);
                    if let Some(next_e) = e.checked_add(add) {
                        *e = next_e;
                    }
                    if *e == 0 {
                        obj.terms.remove(&fs);
                    }
                }
            }
        }
    }

    // Retire defining equality row & mark column eliminated cleanly.
    rewritten_rows.push(pivot_row_idx);
    if ws.retire_row(pivot_row_idx) {
        ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
    }
    if let Some(elim) = ws.eliminated.get_mut(pivot as usize) {
        *elim = true;
        ws.counts.cols_removed = ws.counts.cols_removed.saturating_add(1);
    }
    if let Some(id) = pivot_row_id {
        let column = problem::column::Id::new(pivot);
        match record_kind {
            SubstitutionRecordKind::Equality => {
                if formula.denom > 1 {
                    ws.records.push(record::Record::ScaledSubstituted {
                        column,
                        row: id,
                        denom: formula.denom,
                    });
                } else {
                    ws.records
                        .push(record::Record::Substituted { column, row: id });
                }
            }
            SubstitutionRecordKind::SlackFold => {
                ws.records
                    .push(record::Record::SlackFolded { column, row: id });
            }
            SubstitutionRecordKind::BoundSingleton => {
                ws.records
                    .push(record::Record::BoundSubstituted { column, row: id });
            }
        }
    }
    ws.transforms
        .push(working::Transform::Substitute(formula.clone()));
    ws.substitutions.push(formula);

    Ok(true)
}

pub(super) fn fold_continuous_inequalities(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if !matches!(acceptance, space::Acceptance::Every) {
        return Ok(false);
    }
    let mut progress = false;

    for col_idx in 0..ws.boxes.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Ok(col_slot) = u32::try_from(col_idx) else {
            break;
        };
        let (Some(&bounds), Some(&open), Some(&kind)) = (
            ws.boxes.get(col_idx),
            ws.opens.get(col_idx),
            ws.kinds.get(col_idx),
        ) else {
            continue;
        };
        if !matches!(kind, problem::column::Integrality::Continuous)
            || ws.eliminated.get(col_idx).copied().unwrap_or(true)
            || ws.col_guards.get(col_idx).copied() == Some(working::Guard::Protected)
            || ws.level_cols.get(col_idx).copied().unwrap_or(false)
            || has_live_indicator_or_card(ws, col_idx)
            || (open.both_bounded() && bounds.is_fixed())
        {
            continue;
        }
        let (_, all_nonneg, all_nonpos) = ws.column_cost_sign(col_slot);
        if !all_nonneg && !all_nonpos {
            continue;
        }

        let Some(incidents) = collect_open_fold_incidents(ws, col_idx, col_slot, clock) else {
            continue;
        };
        let cand = FoldCandidate {
            col_slot,
            bounds,
            open,
            all_nonneg,
            all_nonpos,
        };
        let pairs: [(RowIncident, Option<RowIncident>); 2] = match incidents.as_slice() {
            [first] => [(*first, None), (*first, None)],
            [first, second] => [(*first, Some(*second)), (*second, Some(*first))],
            _ => continue,
        };
        let try_count = if incidents.len() == 1 { 1 } else { 2 };
        for &(def_inc, other_inc) in pairs.iter().take(try_count) {
            if try_fold_continuous_slack(ws, cand, def_inc, other_inc, clock)? {
                progress = true;
                break;
            }
        }
    }

    Ok(progress)
}

fn collect_open_fold_incidents(
    ws: &working::Working,
    col_idx: usize,
    col_slot: u32,
    clock: &mut clock::DetClock,
) -> Option<Vec<RowIncident>> {
    let inc = ws.row_inc.get(col_idx)?;
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(inc.len().max(1)).unwrap_or(u64::MAX),
    );
    let mut live = Vec::with_capacity(MAX_FOLD_DEGREE);
    for &r_idx in inc {
        let row = ws.rows.get(r_idx)?;
        if !row.live {
            continue;
        }
        let coeff = row_coeff(&row.terms, col_slot);
        if coeff == 0 {
            continue;
        }
        if row.guard != working::Guard::Open
            || row.shadow_of_indicator.is_some()
            || live.iter().any(|prev: &RowIncident| prev.row_idx == r_idx)
            || live.len() >= MAX_FOLD_DEGREE
        {
            return None;
        }
        live.push(RowIncident {
            row_idx: r_idx,
            coeff,
        });
    }
    if live.is_empty() { None } else { Some(live) }
}

fn try_fold_continuous_slack(
    ws: &mut working::Working,
    cand: FoldCandidate,
    def_inc: RowIncident,
    other_inc: Option<RowIncident>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let Some(def_row) = ws.rows.get(def_inc.row_idx).cloned() else {
        return Ok(false);
    };
    if def_row.terms.len() < 2 {
        return Ok(false);
    }
    let Some((rhs, dir)) = fold_direction(def_inc.coeff, def_row.lower, def_row.upper) else {
        return Ok(false);
    };
    let cost_ok = match dir {
        FoldDirection::Increase => cand.all_nonpos,
        FoldDirection::Decrease => cand.all_nonneg,
    };
    if !cost_ok {
        return Ok(false);
    }

    let other_row = match other_inc {
        Some(other) => {
            let Some(row) = ws.rows.get(other.row_idx) else {
                return Ok(false);
            };
            if row_blocks_fold(row, other.coeff, dir) {
                return Ok(false);
            }
            Some(row)
        }
        None => None,
    };

    let Some(formula) = build_formula(ws, cand.col_slot, def_inc.coeff, rhs, &def_row.terms, false)
    else {
        return Ok(false);
    };
    if other_inc.is_some() {
        let max_fill = if formula.denom == 1 {
            MAX_SUBSTITUTE_FILL
        } else {
            MAX_SCALED_SUBSTITUTE_FILL
        };
        if !substitution_preserves_sparsity(def_row.terms.len(), MAX_FOLD_DEGREE, max_fill) {
            return Ok(false);
        }
    }
    if !is_implied_free_with_witness(ws, &formula, cand.bounds, cand.open, other_row) {
        return Ok(false);
    }

    apply_formula_substitution(
        ws,
        def_inc.row_idx,
        def_row.orig_id,
        formula,
        SubstitutionRecordKind::SlackFold,
        clock,
    )
}

fn fold_direction(
    def_coeff: i64,
    lower: Option<i128>,
    upper: Option<i128>,
) -> Option<(i128, FoldDirection)> {
    if def_coeff == 0 {
        return None;
    }
    match (lower, upper) {
        (None, Some(hi)) => Some((
            hi,
            if def_coeff > 0 {
                FoldDirection::Increase
            } else {
                FoldDirection::Decrease
            },
        )),
        (Some(lo), None) => Some((
            lo,
            if def_coeff > 0 {
                FoldDirection::Decrease
            } else {
                FoldDirection::Increase
            },
        )),
        _ => None,
    }
}

fn row_blocks_fold(other: &working::WorkingRow, other_coeff: i64, dir: FoldDirection) -> bool {
    match dir {
        FoldDirection::Increase => {
            (other_coeff > 0 && other.upper.is_some()) || (other_coeff < 0 && other.lower.is_some())
        }
        FoldDirection::Decrease => {
            (other_coeff > 0 && other.lower.is_some()) || (other_coeff < 0 && other.upper.is_some())
        }
    }
}

pub(super) fn is_implied_free_with_witness(
    ws: &working::Working,
    formula: &working::Formula,
    bounds: domain::Bounds,
    open: math::Open,
    witness: Option<&working::WorkingRow>,
) -> bool {
    let mut lo_ok = open.lower_open;
    let mut hi_ok = open.upper_open;
    if lo_ok && hi_ok {
        return true;
    }
    let denom = i128::from(formula.denom);
    if let Some(span) = math::Span::over(&formula.terms, &ws.boxes, &ws.opens)
        && span.open() == (0, 0)
        && let (Some(num_min), Some(num_max)) = (
            formula.rhs.checked_add(span.least),
            formula.rhs.checked_add(span.most),
        )
    {
        if !lo_ok
            && i128::from(bounds.lower())
                .checked_mul(denom)
                .is_some_and(|scaled_lo| num_min >= scaled_lo)
        {
            lo_ok = true;
        }
        if !hi_ok
            && i128::from(bounds.upper())
                .checked_mul(denom)
                .is_some_and(|scaled_hi| num_max <= scaled_hi)
        {
            hi_ok = true;
        }
    }
    if lo_ok && hi_ok {
        return true;
    }
    let Some(row) = witness else {
        return false;
    };
    if !lo_ok
        && row_implies_column_side(
            row,
            formula.column,
            domain::Side::Lower,
            bounds.lower(),
            &ws.boxes,
            &ws.opens,
        )
    {
        lo_ok = true;
    }
    if !hi_ok
        && row_implies_column_side(
            row,
            formula.column,
            domain::Side::Upper,
            bounds.upper(),
            &ws.boxes,
            &ws.opens,
        )
    {
        hi_ok = true;
    }

    lo_ok && hi_ok
}

fn row_implies_column_side(
    row: &working::WorkingRow,
    col_slot: u32,
    side: domain::Side,
    bound: i64,
    boxes: &[domain::Bounds],
    opens: &[math::Open],
) -> bool {
    if !row.live || row.guard != working::Guard::Open || row.shadow_of_indicator.is_some() {
        return false;
    }
    let mut target_coeff: Option<i64> = None;
    let mut rest_min = 0_i128;
    let mut rest_max = 0_i128;
    let mut open_min = 0_usize;
    let mut open_max = 0_usize;

    for &(slot, coeff) in &row.terms {
        if slot == col_slot {
            if target_coeff.is_some() || coeff == 0 {
                return false;
            }
            target_coeff = Some(coeff);
            continue;
        }
        if coeff == 0 {
            continue;
        }
        let Ok(idx) = usize::try_from(slot) else {
            return false;
        };
        let (Some(&b), Some(&o)) = (boxes.get(idx), opens.get(idx)) else {
            return false;
        };
        let a = i128::from(coeff);
        if coeff > 0 {
            if o.lower_open {
                open_min = open_min.saturating_add(1);
            } else {
                let Some(next) = a
                    .checked_mul(i128::from(b.lower()))
                    .and_then(|v| rest_min.checked_add(v))
                else {
                    return false;
                };
                rest_min = next;
            }
            if o.upper_open {
                open_max = open_max.saturating_add(1);
            } else {
                let Some(next) = a
                    .checked_mul(i128::from(b.upper()))
                    .and_then(|v| rest_max.checked_add(v))
                else {
                    return false;
                };
                rest_max = next;
            }
        } else {
            if o.upper_open {
                open_min = open_min.saturating_add(1);
            } else {
                let Some(next) = a
                    .checked_mul(i128::from(b.upper()))
                    .and_then(|v| rest_min.checked_add(v))
                else {
                    return false;
                };
                rest_min = next;
            }
            if o.lower_open {
                open_max = open_max.saturating_add(1);
            } else {
                let Some(next) = a
                    .checked_mul(i128::from(b.lower()))
                    .and_then(|v| rest_max.checked_add(v))
                else {
                    return false;
                };
                rest_max = next;
            }
        }
    }

    let Some(a_k) = target_coeff else {
        return false;
    };
    let rest_span = math::Span {
        least: rest_min,
        most: rest_max,
        open_least: open_min,
        open_most: open_max,
    };
    row_implies_column_side_from_rest(row, a_k, side, bound, rest_span)
}

fn row_implies_column_side_from_rest(
    row: &working::WorkingRow,
    coeff: i64,
    side: domain::Side,
    bound: i64,
    rest_span: math::Span,
) -> bool {
    if !row.live || row.guard != working::Guard::Open || row.shadow_of_indicator.is_some() {
        return false;
    }
    if coeff == 0 {
        return false;
    }
    let a_k = i128::from(coeff);
    let bound_i = i128::from(bound);
    match side {
        domain::Side::Lower => {
            if a_k > 0 {
                rest_span.open_most == 0
                    && row.lower.is_some_and(|l| {
                        l.checked_sub(rest_span.most)
                            .zip(a_k.checked_mul(bound_i))
                            .is_some_and(|(lhs, rhs)| lhs >= rhs)
                    })
            } else {
                rest_span.open_least == 0
                    && row.upper.is_some_and(|u| {
                        rest_span
                            .least
                            .checked_sub(u)
                            .zip(
                                a_k.checked_neg()
                                    .and_then(|abs_a| abs_a.checked_mul(bound_i)),
                            )
                            .is_some_and(|(lhs, rhs)| lhs >= rhs)
                    })
            }
        }
        domain::Side::Upper => {
            if a_k > 0 {
                rest_span.open_least == 0
                    && row.upper.is_some_and(|u| {
                        u.checked_sub(rest_span.least)
                            .zip(a_k.checked_mul(bound_i))
                            .is_some_and(|(lhs, rhs)| lhs <= rhs)
                    })
            } else {
                rest_span.open_most == 0
                    && row.lower.is_some_and(|l| {
                        rest_span
                            .most
                            .checked_sub(l)
                            .zip(
                                a_k.checked_neg()
                                    .and_then(|abs_a| abs_a.checked_mul(bound_i)),
                            )
                            .is_some_and(|(lhs, rhs)| lhs <= rhs)
                    })
            }
        }
    }
}

/// Merges identical/parallel unfixed integer or continuous columns (same integrality)
/// with compatible zero-based domains `[0, u]` and identical objective profiles across all levels.
pub fn merge_parallel_cols(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }

    let n = ws.boxes.len();
    type ColSignature = (bool, Vec<i128>, Vec<(usize, i64)>);
    let mut sig_groups: BTreeMap<ColSignature, Vec<u32>> = BTreeMap::new();
    let live_by_col = live_row_coefficients_by_column_metered(ws, n, cancel, clock);
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(false);
    }

    for idx in 0..n {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        let Ok(slot) = u32::try_from(idx) else {
            break;
        };
        if ws.eliminated.get(idx).copied().unwrap_or(true)
            || ws.col_guards.get(idx).copied() == Some(working::Guard::Protected)
            || ws.level_cols.get(idx).copied().unwrap_or(false)
            || has_live_indicator_or_card(ws, idx)
        {
            continue;
        }
        let (Some(&b), Some(&o), Some(&kind)) =
            (ws.boxes.get(idx), ws.opens.get(idx), ws.kinds.get(idx))
        else {
            continue;
        };
        if !o.both_bounded() || b.lower() >= b.upper() {
            continue;
        }
        let is_int = matches!(kind, problem::column::Integrality::Integer);

        let mut row_profile = Vec::new();
        if let Some(inc) = ws.row_inc.get(idx) {
            let col_entries = live_by_col.get(idx).map_or(&[][..], Vec::as_slice);
            for &r_idx in inc {
                if let Some(row) = ws.rows.get(r_idx)
                    && let Ok(pos) = col_entries.binary_search_by_key(&r_idx, |&(r, _)| r)
                    && let Some(&(_, coeff)) = col_entries.get(pos)
                {
                    if row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some() {
                        row_profile.clear();
                        break;
                    }
                    row_profile.push((r_idx, coeff));
                }
            }
        }
        if row_profile.is_empty() {
            continue;
        }
        row_profile.sort_unstable();
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row_profile.len()).unwrap_or(u64::MAX),
        );
        let obj_profile: Vec<i128> = ws
            .objectives
            .iter()
            .map(|o| o.terms.get(&slot).copied().unwrap_or(0))
            .collect();
        sig_groups
            .entry((is_int, obj_profile, row_profile))
            .or_default()
            .push(slot);
    }

    let mut progress = false;
    for cols in sig_groups.into_values() {
        if cols.len() < 2 {
            continue;
        }
        let Some(&rep) = cols.first() else {
            continue;
        };
        let Some(&rep_box) = ws.boxes.get(rep as usize) else {
            continue;
        };
        let mut combined_lo = i128::from(rep_box.lower());
        let mut combined_hi = i128::from(rep_box.upper());
        let mut absorbed_list = Vec::new();
        for &other in cols.iter().skip(1) {
            let Some(&other_box) = ws.boxes.get(other as usize) else {
                continue;
            };
            let other_lo = other_box.lower();
            let other_hi = other_box.upper();
            let (Some(next_lo), Some(next_hi)) = (
                combined_lo.checked_add(i128::from(other_lo)),
                combined_hi.checked_add(i128::from(other_hi)),
            ) else {
                break;
            };
            if !domain::Bounds::admits(next_lo) || !domain::Bounds::admits(next_hi) {
                break;
            }
            let Ok(step_rep_lo) = i64::try_from(combined_lo) else {
                break;
            };
            combined_lo = next_lo;
            combined_hi = next_hi;
            absorbed_list.push((other, other_lo, other_hi, step_rep_lo));
        }
        if absorbed_list.is_empty() {
            continue;
        }
        let (Ok(rep_lo64), Ok(rep_hi64)) = (i64::try_from(combined_lo), i64::try_from(combined_hi))
        else {
            continue;
        };
        let Ok(new_rep_box) = domain::Bounds::new(rep_lo64, rep_hi64) else {
            continue;
        };
        if let Some(b) = ws.boxes.get_mut(rep as usize) {
            *b = new_rep_box;
        }
        ws.binary_dirty = true;

        for (absorbed, absorbed_lower, absorbed_upper, rep_lower) in absorbed_list {
            // Remove absorbed column from all live linear rows & objectives cleanly (`rep` represents sum!).
            ws.remove_column_from_rows(absorbed);
            for obj in &mut ws.objectives {
                obj.terms.remove(&absorbed);
            }
            if let Some(elim) = ws.eliminated.get_mut(absorbed as usize) {
                *elim = true;
                ws.counts.cols_removed = ws.counts.cols_removed.saturating_add(1);
            }
            let merge = working::ParallelMerge {
                absorbed,
                rep,
                absorbed_lower,
                absorbed_upper,
                rep_lower,
            };
            ws.merges.push(merge);
            ws.transforms.push(working::Transform::Merge(merge));
            ws.records.push(record::Record::ColumnsMerged {
                into: problem::column::Id::new(rep),
                absorbed: problem::column::Id::new(absorbed),
            });
            progress = true;
        }
        ws.mark_col_rows_dirty(rep);
    }

    Ok(progress)
}

/// Transposes the live linear rows into per-column `(row, coefficient)` lists in one
/// `O(nnz)` sweep metered cleanly onto [`clock::DetClock`].
fn live_row_coefficients_by_column_metered(
    ws: &working::Working,
    num_cols: usize,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Vec<Vec<(usize, i64)>> {
    let mut by_col: Vec<Vec<(usize, i64)>> = vec![Vec::new(); num_cols];
    for (r_idx, row) in ws.rows.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if !row.live {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        for &(slot, coeff) in &row.terms {
            if let Ok(col) = usize::try_from(slot)
                && let Some(list) = by_col.get_mut(col)
                && list.last().map(|&(r, _)| r) != Some(r_idx)
            {
                list.push((r_idx, coeff));
            }
        }
    }
    by_col
}

/// Eliminates dominated columns (honoring [`space::Acceptance`], protected columns/rows,
/// indicator/cardinality incidence, open- and bounded-dominator proofs, and multi-objective cost dominance)
/// by fixing dominated variables at their non-worsening extreme feasible bound under continuous ROI pacing.
pub fn fix_dominated_cols(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    fix_dominated_cols_with_policy(
        ws,
        acceptance,
        policy::Switch::On,
        DominanceScope::OpenAndBounded,
        cancel,
        clock,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DominanceScope {
    OpenOnly,
    OpenAndBounded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DomStep {
    NoFix,
    Fixed,
    Stop,
}

struct DomPacing<'a> {
    eligible: &'a mut [Option<bool>],
    row_span_cache: &'a mut Vec<Option<Option<math::Span>>>,
    row_stamp: &'a mut Vec<u32>,
    cur_stamp: &'a mut u32,
    dom_base_wu: u64,
    dom_yield_credit: u64,
    last_yield_wu: u64,
    start_sub: u64,
    probing_roi: policy::Switch,
    scope: DominanceScope,
}

impl DomPacing<'_> {
    fn is_eligible(
        &mut self,
        ws: &working::Working,
        idx: usize,
        clock: &mut clock::DetClock,
    ) -> bool {
        if let Some(Some(flag)) = self.eligible.get(idx).copied() {
            return flag;
        }
        let inc_work = ws.ind_lit_inc.get(idx).map_or(0, Vec::len)
            + ws.ind_pay_inc.get(idx).map_or(0, Vec::len)
            + ws.card_inc.get(idx).map_or(0, Vec::len);
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(inc_work.saturating_add(1).div_ceil(8)).unwrap_or(1),
        );
        let flag = is_col_eligible_for_dominance(ws, idx);
        if let Some(slot) = self.eligible.get_mut(idx) {
            *slot = Some(flag);
        }
        flag
    }
}

pub(crate) fn fix_dominated_cols_with_policy(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    probing_roi: policy::Switch,
    scope: DominanceScope,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    let num_cols = ws.boxes.len();
    if matches!(scope, DominanceScope::OpenOnly) {
        let any_open_dom = (0..num_cols).any(|idx| {
            is_col_eligible_for_dominance(ws, idx)
                && ws
                    .opens
                    .get(idx)
                    .is_some_and(|o| o.upper_open || o.lower_open)
        });
        if !any_open_dom {
            return Ok(false);
        }
    }
    let dom_base_wu =
        1_024_u64.saturating_add(math::effective_presolve_nnz(ws.total_live_nnz()) / 32);
    let start_sub = clock.spent_sub_ticks();
    let mut progress = false;

    let mut eligible = vec![None; num_cols];
    let mut row_stamp = vec![0_u32; ws.rows.len()];
    let mut cur_stamp = 0_u32;
    let mut row_span_cache: Vec<Option<Option<math::Span>>> = vec![None; ws.rows.len()];
    let mut pacing = DomPacing {
        eligible: &mut eligible,
        row_span_cache: &mut row_span_cache,
        row_stamp: &mut row_stamp,
        cur_stamp: &mut cur_stamp,
        dom_base_wu,
        dom_yield_credit: 0,
        last_yield_wu: 0,
        start_sub,
        probing_roi,
        scope,
    };

    for c_i in 0..num_cols {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let spent_wu = clock::DetClock::sub_ticks_to_work_units(
            clock.spent_sub_ticks().saturating_sub(pacing.start_sub),
        );
        if !math::roi_budget_allows(
            spent_wu,
            pacing.dom_base_wu,
            pacing.dom_yield_credit,
            pacing.last_yield_wu,
            pacing.probing_roi,
        ) {
            return Ok(progress);
        }
        let Ok(col_i) = u32::try_from(c_i) else {
            break;
        };
        if !pacing.is_eligible(ws, c_i, clock) {
            continue;
        }
        let (Some(&b_i), Some(&o_i), Some(&k_i)) =
            (ws.boxes.get(c_i), ws.opens.get(c_i), ws.kinds.get(c_i))
        else {
            continue;
        };
        if o_i.lower_open && o_i.upper_open {
            continue;
        }

        let Some(locking) = find_shortest_locking_rows_metered(ws, c_i, col_i, cancel, clock)
        else {
            return Ok(progress);
        };

        for (shift, target_opt, lock_opt) in [
            (
                DominanceShift::DecreaseFirst,
                (!o_i.lower_open).then_some(b_i.lower()),
                locking.down,
            ),
            (
                DominanceShift::IncreaseFirst,
                (!o_i.upper_open).then_some(b_i.upper()),
                locking.up,
            ),
        ] {
            let (Some(target), Some(lock)) = (target_opt, lock_opt) else {
                continue;
            };
            match try_dominate_direction(
                ws,
                (col_i, target, k_i),
                shift,
                lock,
                &mut pacing,
                cancel,
                clock,
            )? {
                DomStep::Fixed => {
                    progress = true;
                    break;
                }
                DomStep::Stop => return Ok(progress),
                DomStep::NoFix => {}
            }
        }
    }

    Ok(progress)
}

fn flush_dom_cand_work(cand_work: &mut usize, clock: &mut clock::DetClock) {
    if *cand_work > 0 {
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(cand_work.div_ceil(8)).unwrap_or(1),
        );
        *cand_work = 0;
    }
}

fn try_dominate_direction(
    ws: &mut working::Working,
    col_info: (u32, i64, problem::column::Integrality),
    shift: DominanceShift,
    lock: (usize, i64),
    pacing: &mut DomPacing<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<DomStep, record::Contradiction> {
    let (col_i, target, k_i) = col_info;
    let c_i = col_i as usize;
    let (lock_r, a_i) = lock;
    let Some(row_ref) = ws.rows.get(lock_r) else {
        return Ok(DomStep::NoFix);
    };
    let lock_terms = row_ref.terms.clone();
    let r_lo = row_ref.lower;
    let r_hi = row_ref.upper;
    let r_prot =
        row_ref.guard == working::Guard::Protected || row_ref.shadow_of_indicator.is_some();
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(lock_terms.len().div_ceil(8).max(1)).unwrap_or(1),
    );

    let obj_cost = ws.objectives.len().max(1);
    let mut cand_work = 0_usize;
    for &(col_j, a_j) in &lock_terms {
        cand_work = cand_work.saturating_add(1);
        if cand_work >= 8 {
            flush_dom_cand_work(&mut cand_work, clock);
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(DomStep::Stop);
            }
            let spent_wu = clock::DetClock::sub_ticks_to_work_units(
                clock.spent_sub_ticks().saturating_sub(pacing.start_sub),
            );
            if !math::roi_budget_allows(
                spent_wu,
                pacing.dom_base_wu,
                pacing.dom_yield_credit,
                pacing.last_yield_wu,
                pacing.probing_roi,
            ) {
                return Ok(DomStep::Stop);
            }
        }
        if col_j == col_i || a_j == 0 {
            continue;
        }
        let c_j = col_j as usize;
        if !pacing.is_eligible(ws, c_j, clock) {
            continue;
        }
        let Some(&k_j) = ws.kinds.get(c_j) else {
            continue;
        };
        if matches!(k_i, problem::column::Integrality::Continuous)
            && matches!(k_j, problem::column::Integrality::Integer)
        {
            continue;
        }
        if !row_delta_compatible(r_lo, r_hi, r_prot, a_i, a_j, shift) {
            continue;
        }
        cand_work = cand_work.saturating_add(obj_cost);
        let obj_ok = match shift {
            DominanceShift::DecreaseFirst => dominates_all_objectives(ws, col_j, col_i),
            DominanceShift::IncreaseFirst => dominates_all_objectives(ws, col_i, col_j),
        };
        if !obj_ok {
            continue;
        }
        flush_dom_cand_work(&mut cand_work, clock);
        match dominator_headroom_ok(
            ws,
            shift,
            (col_i, col_j),
            pacing.scope,
            pacing.row_span_cache,
            cancel,
            clock,
        ) {
            None => return Ok(DomStep::Stop),
            Some(false) => continue,
            Some(true) => {}
        }
        let mut stamp_pair = (&mut *pacing.row_stamp, &mut *pacing.cur_stamp);
        match shift_dominates(ws, col_i, col_j, shift, &mut stamp_pair, cancel, clock) {
            None => return Ok(DomStep::Stop),
            Some(false) => continue,
            Some(true) => {}
        }

        match ws.fix_column(col_i, target, record::Fixing::Dual, None) {
            working::BoundUpdate::Infeasible => {
                return Err(ws
                    .contradiction
                    .clone()
                    .unwrap_or(record::Contradiction::Column {
                        column: problem::column::Id::new(col_i),
                        row: None,
                    }));
            }
            working::BoundUpdate::Updated => {
                invalidate_incident_row_spans(ws, c_i, pacing.row_span_cache);
                if let Some(flag) = pacing.eligible.get_mut(c_i) {
                    *flag = Some(false);
                }
                ws.dominated.push((col_i, target));
                ws.records.push(record::Record::ColumnDominated {
                    column: problem::column::Id::new(col_i),
                    value: target,
                });
                pacing.dom_yield_credit = pacing.dom_yield_credit.saturating_add(512);
                pacing.last_yield_wu = clock::DetClock::sub_ticks_to_work_units(
                    clock.spent_sub_ticks().saturating_sub(pacing.start_sub),
                );
                return Ok(DomStep::Fixed);
            }
            working::BoundUpdate::Unchanged => return Ok(DomStep::NoFix),
        }
    }
    flush_dom_cand_work(&mut cand_work, clock);

    Ok(DomStep::NoFix)
}

fn invalidate_incident_row_spans(
    ws: &working::Working,
    col_idx: usize,
    cache: &mut [Option<Option<math::Span>>],
) {
    if let Some(inc) = ws.row_inc.get(col_idx) {
        for &r_idx in inc {
            if let Some(slot) = cache.get_mut(r_idx) {
                *slot = None;
            }
        }
    }
}

fn cached_row_span(
    ws: &working::Working,
    r_idx: usize,
    cache: &mut Vec<Option<Option<math::Span>>>,
    clock: &mut clock::DetClock,
) -> Option<math::Span> {
    if r_idx >= cache.len() {
        cache.resize(ws.rows.len(), None);
    }
    if let Some(Some(span_opt)) = cache.get(r_idx).copied() {
        return span_opt;
    }
    let row = ws.rows.get(r_idx)?;
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    let computed = math::Span::over(&row.terms, &ws.boxes, &ws.opens);
    if let Some(slot) = cache.get_mut(r_idx) {
        *slot = Some(computed);
    }
    computed
}

fn remainder_min_activity(
    ws: &working::Working,
    terms: &[(u32, i64)],
    span: math::Span,
    col_i: u32,
    adj_i: i64,
    col_j: u32,
    adj_j: i64,
) -> Option<i128> {
    let a_i = row_coeff(terms, col_i);
    let a_j = row_coeff(terms, col_j);
    let mut rem = span.least;
    let mut open_cnt = span.open_least;

    for &(s, old_a, new_a) in &[(col_i, a_i, adj_i), (col_j, a_j, adj_j)] {
        let idx = usize::try_from(s).ok()?;
        let (&b, &o) = (ws.boxes.get(idx)?, ws.opens.get(idx)?);
        let (old_open, old_val) = if old_a > 0 {
            (
                o.lower_open,
                i128::from(old_a).checked_mul(i128::from(b.lower())),
            )
        } else if old_a < 0 {
            (
                o.upper_open,
                i128::from(old_a).checked_mul(i128::from(b.upper())),
            )
        } else {
            (false, Some(0))
        };
        if old_open {
            open_cnt = open_cnt.checked_sub(1)?;
        } else {
            rem = rem.checked_sub(old_val?)?;
        }
        let (new_open, new_val) = if new_a > 0 {
            (
                o.lower_open,
                i128::from(new_a).checked_mul(i128::from(b.lower())),
            )
        } else if new_a < 0 {
            (
                o.upper_open,
                i128::from(new_a).checked_mul(i128::from(b.upper())),
            )
        } else {
            (false, Some(0))
        };
        if new_open {
            return None;
        }
        rem = rem.checked_add(new_val?)?;
    }

    (open_cnt == 0).then_some(rem)
}

fn remainder_max_activity(
    ws: &working::Working,
    terms: &[(u32, i64)],
    span: math::Span,
    col_i: u32,
    adj_i: i64,
    col_j: u32,
    adj_j: i64,
) -> Option<i128> {
    let a_i = row_coeff(terms, col_i);
    let a_j = row_coeff(terms, col_j);
    let mut rem = span.most;
    let mut open_cnt = span.open_most;

    for &(s, old_a, new_a) in &[(col_i, a_i, adj_i), (col_j, a_j, adj_j)] {
        let idx = usize::try_from(s).ok()?;
        let (&b, &o) = (ws.boxes.get(idx)?, ws.opens.get(idx)?);
        let (old_open, old_val) = if old_a > 0 {
            (
                o.upper_open,
                i128::from(old_a).checked_mul(i128::from(b.upper())),
            )
        } else if old_a < 0 {
            (
                o.lower_open,
                i128::from(old_a).checked_mul(i128::from(b.lower())),
            )
        } else {
            (false, Some(0))
        };
        if old_open {
            open_cnt = open_cnt.checked_sub(1)?;
        } else {
            rem = rem.checked_sub(old_val?)?;
        }
        let (new_open, new_val) = if new_a > 0 {
            (
                o.upper_open,
                i128::from(new_a).checked_mul(i128::from(b.upper())),
            )
        } else if new_a < 0 {
            (
                o.lower_open,
                i128::from(new_a).checked_mul(i128::from(b.lower())),
            )
        } else {
            (false, Some(0))
        };
        if new_open {
            return None;
        }
        rem = rem.checked_add(new_val?)?;
    }

    (open_cnt == 0).then_some(rem)
}

/// Proves bounded-dominator slack headroom across shared linear constraints under metered
/// `DetClock` accounting (`DecreaseFirst`: `x_i + x_j <= u_j + l_i`; `IncreaseFirst`: `x_i + x_j >= l_j + u_i`).
/// Returns `None` if cancelled or the frame clock expired mid-scan.
fn dominator_headroom_ok(
    ws: &working::Working,
    shift: DominanceShift,
    (col_i, col_j): (u32, u32),
    scope: DominanceScope,
    row_span_cache: &mut Vec<Option<Option<math::Span>>>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<bool> {
    let (c_i, c_j) = (col_i as usize, col_j as usize);
    let (Some(&b_i), Some(&k_i)) = (ws.boxes.get(c_i), ws.kinds.get(c_i)) else {
        return Some(false);
    };
    let (Some(&b_j), Some(&o_j), Some(&k_j)) =
        (ws.boxes.get(c_j), ws.opens.get(c_j), ws.kinds.get(c_j))
    else {
        return Some(false);
    };
    let (dom_open, target_sum) = match shift {
        DominanceShift::DecreaseFirst => {
            if o_j.upper_open {
                return Some(true);
            }
            if matches!(scope, DominanceScope::OpenOnly) {
                return Some(false);
            }
            (
                false,
                i128::from(b_j.upper()).checked_add(i128::from(b_i.lower())),
            )
        }
        DominanceShift::IncreaseFirst => {
            if o_j.lower_open {
                return Some(true);
            }
            if matches!(scope, DominanceScope::OpenOnly) {
                return Some(false);
            }
            (
                false,
                i128::from(b_j.lower()).checked_add(i128::from(b_i.upper())),
            )
        }
    };
    let _ = dom_open;
    let Some(target_sum) = target_sum else {
        return Some(false);
    };
    let pair_integrality = if matches!(k_i, problem::column::Integrality::Integer)
        && matches!(k_j, problem::column::Integrality::Integer)
    {
        DominancePairIntegrality::BothInteger
    } else {
        DominancePairIntegrality::Mixed
    };

    let (Some(inc_i), Some(inc_j)) = (ws.row_inc.get(c_i), ws.row_inc.get(c_j)) else {
        return Some(false);
    };
    let mut p_i = 0_usize;
    let mut p_j = 0_usize;
    let mut merge_work = 0_usize;
    while p_i < inc_i.len() && p_j < inc_j.len() {
        merge_work = merge_work.saturating_add(1);
        if merge_work >= 16 {
            flush_dom_cand_work(&mut merge_work, clock);
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return None;
            }
        }
        let (Some(&r_i), Some(&r_j)) = (inc_i.get(p_i), inc_j.get(p_j)) else {
            break;
        };
        match r_i.cmp(&r_j) {
            Ordering::Less => {
                p_i = p_i.saturating_add(1);
            }
            Ordering::Greater => {
                p_j = p_j.saturating_add(1);
            }
            Ordering::Equal => {
                p_i = p_i.saturating_add(1);
                p_j = p_j.saturating_add(1);
                let Some(row) = ws.rows.get(r_i) else {
                    continue;
                };
                if !row.live {
                    continue;
                }
                merge_work = merge_work.saturating_add(4);
                let a_i = row_coeff(&row.terms, col_i);
                let a_j = row_coeff(&row.terms, col_j);
                if a_i == 0 || a_j == 0 {
                    continue;
                }
                let ok = headroom_row_proves(
                    ws,
                    &HeadroomRowCtx {
                        shift,
                        r_idx: r_i,
                        col_i,
                        a_i,
                        col_j,
                        a_j,
                        pair_integrality,
                        target_sum,
                    },
                    row_span_cache,
                    clock,
                );
                if ok {
                    flush_dom_cand_work(&mut merge_work, clock);
                    return Some(true);
                }
            }
        }
    }
    flush_dom_cand_work(&mut merge_work, clock);

    Some(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DominancePairIntegrality {
    BothInteger,
    Mixed,
}

struct HeadroomRowCtx {
    shift: DominanceShift,
    r_idx: usize,
    col_i: u32,
    a_i: i64,
    col_j: u32,
    a_j: i64,
    pair_integrality: DominancePairIntegrality,
    target_sum: i128,
}

fn headroom_row_proves(
    ws: &working::Working,
    ctx: &HeadroomRowCtx,
    row_span_cache: &mut Vec<Option<Option<math::Span>>>,
    clock: &mut clock::DetClock,
) -> bool {
    let HeadroomRowCtx {
        shift,
        r_idx,
        col_i,
        a_i,
        col_j,
        a_j,
        pair_integrality,
        target_sum,
    } = *ctx;
    let Some(row) = ws.rows.get(r_idx) else {
        return false;
    };
    let check_bound = |rhs: i128, m_i: i128, side: domain::Side| -> bool {
        match (pair_integrality, side) {
            (DominancePairIntegrality::BothInteger, domain::Side::Upper) => {
                math::RowMath::floor_div(rhs, m_i).is_some_and(|bound| bound <= target_sum)
            }
            (DominancePairIntegrality::BothInteger, domain::Side::Lower) => {
                math::RowMath::ceil_div(rhs, m_i).is_some_and(|bound| bound >= target_sum)
            }
            (DominancePairIntegrality::Mixed, domain::Side::Upper) => {
                target_sum.checked_mul(m_i).is_some_and(|lim| rhs <= lim)
            }
            (DominancePairIntegrality::Mixed, domain::Side::Lower) => {
                target_sum.checked_mul(m_i).is_some_and(|lim| rhs >= lim)
            }
        }
    };

    match shift {
        DominanceShift::DecreaseFirst => {
            if a_i > 0
                && a_j > 0
                && let Some(u) = row.upper
                && let Some(span) = cached_row_span(ws, r_idx, row_span_cache, clock)
            {
                let m = a_i.min(a_j);
                if let Some(rem_min) =
                    remainder_min_activity(ws, &row.terms, span, col_i, a_i - m, col_j, a_j - m)
                    && let Some(rhs) = u.checked_sub(rem_min)
                    && check_bound(rhs, i128::from(m), domain::Side::Upper)
                {
                    return true;
                }
            }
            if a_i < 0
                && a_j < 0
                && let Some(l) = row.lower
                && let Some(span) = cached_row_span(ws, r_idx, row_span_cache, clock)
                && let Some(neg_i) = a_i.checked_neg()
                && let Some(neg_j) = a_j.checked_neg()
            {
                let m = neg_i.min(neg_j);
                if let Some(rem_max) =
                    remainder_max_activity(ws, &row.terms, span, col_i, a_i + m, col_j, a_j + m)
                    && let Some(rhs) = rem_max.checked_sub(l)
                    && check_bound(rhs, i128::from(m), domain::Side::Upper)
                {
                    return true;
                }
            }
        }
        DominanceShift::IncreaseFirst => {
            if a_i > 0
                && a_j > 0
                && let Some(l) = row.lower
                && let Some(span) = cached_row_span(ws, r_idx, row_span_cache, clock)
            {
                let m = a_i.min(a_j);
                if let Some(rem_max) =
                    remainder_max_activity(ws, &row.terms, span, col_i, a_i - m, col_j, a_j - m)
                    && let Some(lhs) = l.checked_sub(rem_max)
                    && check_bound(lhs, i128::from(m), domain::Side::Lower)
                {
                    return true;
                }
            }
            if a_i < 0
                && a_j < 0
                && let Some(u) = row.upper
                && let Some(span) = cached_row_span(ws, r_idx, row_span_cache, clock)
                && let Some(neg_i) = a_i.checked_neg()
                && let Some(neg_j) = a_j.checked_neg()
            {
                let m = neg_i.min(neg_j);
                if let Some(rem_min) =
                    remainder_min_activity(ws, &row.terms, span, col_i, a_i + m, col_j, a_j + m)
                    && let Some(lhs) = rem_min.checked_sub(u)
                    && check_bound(lhs, i128::from(m), domain::Side::Lower)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Applies global dual lock fixing across objective terms + linear + indicator + cardinality locks.
pub fn dual_fix(
    ws: &mut working::Working,
    problem: &problem::Problem,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    dual_fix_with_policy(ws, problem, acceptance, policy::Switch::On, cancel, clock)
}

pub(crate) fn dual_fix_with_policy(
    ws: &mut working::Working,
    problem: &problem::Problem,
    acceptance: space::Acceptance,
    probing_roi: policy::Switch,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    let mut progress = fix_dominated_cols_with_policy(
        ws,
        acceptance,
        probing_roi,
        DominanceScope::OpenOnly,
        cancel,
        clock,
    )?;
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(progress);
    }
    ws.recompute_locks(problem, clock);

    for idx in 0..ws.boxes.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Ok(slot) = u32::try_from(idx) else {
            break;
        };
        if ws.eliminated.get(idx).copied().unwrap_or(true)
            || ws.col_guards.get(idx).copied() == Some(working::Guard::Protected)
            || ws.level_cols.get(idx).copied().unwrap_or(false)
        {
            continue;
        }
        let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
            continue;
        };
        if o.both_bounded() && b.is_fixed() {
            continue;
        }
        clock.record(clock::CounterFamily::Detection, 1);

        let locks = ws.lock_counts(slot);
        let (_, all_nonneg, all_nonpos) = ws.column_cost_sign(slot);
        let target = if locks.down == 0 && all_nonneg && !o.lower_open {
            Some(b.lower())
        } else if locks.up == 0 && all_nonpos && !o.upper_open {
            Some(b.upper())
        } else {
            None
        };
        if let Some(val) = target {
            match ws.fix_column(slot, val, record::Fixing::Dual, None) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(slot),
                            row: None,
                        },
                    ));
                }
                working::BoundUpdate::Updated => progress = true,
                working::BoundUpdate::Unchanged => {}
            }
        }
    }

    if !clock::CancelToken::any_cancelled(cancel) && !clock.is_frame_expired() {
        progress |= run_marginal_singletons(ws, problem, cancel, clock)?;
    }

    Ok(progress)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MarginalRowSide {
    Lower,
    Upper,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LexCostProfile {
    ZeroAll,
    Single { obj_idx: usize, coeff: i128 },
    ParetoNonNegative,
    ParetoNonPositive,
    Mixed,
}

impl LexCostProfile {
    const fn is_zero(self) -> bool {
        matches!(self, Self::ZeroAll)
    }

    const fn is_nonnegative(self) -> bool {
        match self {
            Self::ZeroAll | Self::ParetoNonNegative => true,
            Self::Single { coeff, .. } => coeff >= 0,
            Self::ParetoNonPositive | Self::Mixed => false,
        }
    }

    const fn single_coeff(self) -> Option<(usize, i128)> {
        match self {
            Self::Single { obj_idx, coeff } => Some((obj_idx, coeff)),
            Self::ZeroAll | Self::ParetoNonNegative | Self::ParetoNonPositive | Self::Mixed => None,
        }
    }

    fn merge_term(self, obj_idx: usize, coeff: i128) -> Self {
        if coeff == 0 {
            return self;
        }
        match self {
            Self::ZeroAll => Self::Single { obj_idx, coeff },
            Self::Single {
                obj_idx: prev_idx,
                coeff: prev_coeff,
            } => {
                if prev_idx == obj_idx {
                    Self::Single { obj_idx, coeff }
                } else if prev_coeff > 0 && coeff > 0 {
                    Self::ParetoNonNegative
                } else if prev_coeff < 0 && coeff < 0 {
                    Self::ParetoNonPositive
                } else {
                    Self::Mixed
                }
            }
            Self::ParetoNonNegative => {
                if coeff > 0 {
                    Self::ParetoNonNegative
                } else {
                    Self::Mixed
                }
            }
            Self::ParetoNonPositive => {
                if coeff < 0 {
                    Self::ParetoNonPositive
                } else {
                    Self::Mixed
                }
            }
            Self::Mixed => Self::Mixed,
        }
    }
}

#[derive(Clone, Copy)]
struct LevelSpec {
    obj_slot: usize,
    rule: problem::objective::HoldRule,
    position: problem::objective::Position,
}

#[derive(Clone, Copy)]
struct MarginalCandidate {
    col_slot: u32,
    target: i64,
    abs_cost: u128,
    abs_coeff: u64,
    cost_profile: LexCostProfile,
    min_act: i128,
    max_act: i128,
    delta_act: i128,
}

struct MarginalContext<'a> {
    live_degrees: &'a [u32],
    is_merged_head: &'a [bool],
    pinned_objs: &'a [bool],
    level_order: &'a [LevelSpec],
    has_tol_before_last: bool,
}

fn run_marginal_singletons(
    ws: &mut working::Working,
    problem: &problem::Problem,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let live_degrees = count_live_degrees(ws, clock);
    let mut is_merged_head = vec![false; ws.boxes.len()];
    for merge in &ws.merges {
        if let Some(flag) = is_merged_head.get_mut(merge.rep as usize) {
            *flag = true;
        }
    }
    let (pinned_objs, level_order, has_tol_before_last) =
        build_level_metadata(problem, ws.objectives.len());
    let ctx = MarginalContext {
        live_degrees: &live_degrees,
        is_merged_head: &is_merged_head,
        pinned_objs: &pinned_objs,
        level_order: &level_order,
        has_tol_before_last,
    };

    let row_count = ws.rows.len();
    let mut terms: Vec<(u32, i64)> = Vec::new();
    let mut progress = false;

    for row_idx in 0..row_count {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(row) = ws.rows.get(row_idx) else {
            continue;
        };
        if !row.live
            || row.guard != working::Guard::Open
            || row.shadow_of_indicator.is_some()
            || row.terms.len() < 2
            || (row.upper.is_none() && row.lower.is_none())
        {
            continue;
        }
        let mut has_singleton = false;
        let mut has_coupled = false;
        for &(col_slot, coeff) in &row.terms {
            if coeff != 0
                && let Ok(idx) = usize::try_from(col_slot)
                && let Some(&deg) = live_degrees.get(idx)
            {
                if deg == 1 {
                    has_singleton = true;
                } else if deg >= 2 {
                    has_coupled = true;
                }
            }
        }
        if !has_singleton || !has_coupled {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len().div_ceil(4).max(1)).unwrap_or(1),
        );

        terms.clear();
        terms.extend_from_slice(&row.terms);
        let upper = row.upper;
        let lower = row.lower;

        if let Some(rhs) = upper {
            progress |= fix_marginal_side(ws, &ctx, &terms, MarginalRowSide::Upper, rhs)?;
        }
        if let Some(rhs) = lower {
            progress |= fix_marginal_side(ws, &ctx, &terms, MarginalRowSide::Lower, rhs)?;
        }
    }

    Ok(progress)
}

fn count_live_degrees(ws: &working::Working, clock: &mut clock::DetClock) -> Vec<u32> {
    let mut degrees = vec![0_u32; ws.boxes.len()];
    let mut ops = ws.boxes.len();
    for row in &ws.rows {
        if !row.live {
            continue;
        }
        ops = ops.saturating_add(row.terms.len());
        for &(col_slot, coeff) in &row.terms {
            if coeff != 0
                && let Ok(col_idx) = usize::try_from(col_slot)
                && let Some(deg) = degrees.get_mut(col_idx)
            {
                *deg = deg.saturating_add(1);
            }
        }
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ops.div_ceil(4).max(1)).unwrap_or(1),
    );

    degrees
}

fn build_level_metadata(
    problem: &problem::Problem,
    num_objs: usize,
) -> (Vec<bool>, Vec<LevelSpec>, bool) {
    let mut pinned = vec![false; num_objs];
    let mut level_order = Vec::new();
    for (_, lvl) in problem.objectives().levels() {
        let obj_slot = lvl.objective().slot();
        level_order.push(LevelSpec {
            obj_slot,
            rule: lvl.rule(),
            position: lvl.position(),
        });
        if (lvl.row().is_some() || lvl.grid().is_some_and(|g| g > 1))
            && let Some(flag) = pinned.get_mut(obj_slot)
        {
            *flag = true;
        }
    }

    let has_tol_before_last = if num_objs <= 1 {
        false
    } else {
        let mut covered = vec![false; num_objs];
        for lvl in &level_order {
            if let Some(slot) = covered.get_mut(lvl.obj_slot) {
                *slot = true;
            }
        }
        !covered.into_iter().all(|c| c)
            || level_order.iter().any(|lvl| {
                lvl.position == problem::objective::Position::Earlier
                    && lvl.rule != problem::objective::HoldRule::Exact
            })
    };

    (pinned, level_order, has_tol_before_last)
}

fn column_cost_profile(ws: &working::Working, col_slot: u32) -> LexCostProfile {
    let mut profile = LexCostProfile::ZeroAll;
    for (obj_idx, obj) in ws.objectives.iter().enumerate() {
        let coeff = obj.terms.get(&col_slot).copied().unwrap_or(0);
        profile = profile.merge_term(obj_idx, coeff);
    }

    profile
}

fn touches_pinned_objective(ws: &working::Working, pinned_objs: &[bool], col_slot: u32) -> bool {
    ws.objectives.iter().enumerate().any(|(idx, obj)| {
        pinned_objs.get(idx).copied().unwrap_or(false)
            && obj.terms.get(&col_slot).copied().unwrap_or(0) != 0
    })
}

fn term_activity(
    coeff: i64,
    bounds: domain::Bounds,
    open: math::Open,
) -> Option<(Option<i128>, Option<i128>)> {
    let a = i128::from(coeff);
    if coeff > 0 {
        let min = if open.lower_open {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.lower()))?)
        };
        let max = if open.upper_open {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.upper()))?)
        };
        Some((min, max))
    } else {
        let min = if open.upper_open {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.upper()))?)
        };
        let max = if open.lower_open {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.lower()))?)
        };
        Some((min, max))
    }
}

fn worst_act(cand: &MarginalCandidate, side: MarginalRowSide) -> i128 {
    match side {
        MarginalRowSide::Upper => cand.max_act,
        MarginalRowSide::Lower => cand.min_act,
    }
}

fn relax_act(cand: &MarginalCandidate, side: MarginalRowSide) -> i128 {
    match side {
        MarginalRowSide::Upper => cand.min_act,
        MarginalRowSide::Lower => cand.max_act,
    }
}

fn mul_u128_u64(a: u128, b: u64) -> (u64, u128) {
    let mask = u128::from(u64::MAX);
    let a_lo = a & mask;
    let a_hi = a >> 64;
    let b_wide = u128::from(b);
    let p_lo = a_lo.saturating_mul(b_wide);
    let p_hi = a_hi.saturating_mul(b_wide).saturating_add(p_lo >> 64);
    let top = u64::try_from(p_hi >> 64).unwrap_or(u64::MAX);
    let low = (p_hi << 64) | (p_lo & mask);

    (top, low)
}

fn cmp_ratio_desc(
    lhs: &MarginalCandidate,
    rhs: &MarginalCandidate,
    objectives: &[working::WorkingObjective],
    level_order: &[LevelSpec],
) -> Ordering {
    match (lhs.cost_profile.is_zero(), rhs.cost_profile.is_zero()) {
        (true, true) => return Ordering::Equal,
        (true, false) => return Ordering::Greater,
        (false, true) => return Ordering::Less,
        (false, false) => {}
    }

    if objectives.len() <= 1
        || (lhs.cost_profile.single_coeff().is_some()
            && lhs.cost_profile.single_coeff().map(|(i, _)| i)
                == rhs.cost_profile.single_coeff().map(|(i, _)| i))
    {
        let lhs_cross = mul_u128_u64(lhs.abs_cost, rhs.abs_coeff);
        let rhs_cross = mul_u128_u64(rhs.abs_cost, lhs.abs_coeff);
        return rhs_cross.cmp(&lhs_cross);
    }

    for lvl in level_order {
        let Some(obj) = objectives.get(lvl.obj_slot) else {
            continue;
        };
        let l_c = obj
            .terms
            .get(&lhs.col_slot)
            .copied()
            .unwrap_or(0)
            .unsigned_abs();
        let r_c = obj
            .terms
            .get(&rhs.col_slot)
            .copied()
            .unwrap_or(0)
            .unsigned_abs();
        let ord = mul_u128_u64(r_c, lhs.abs_coeff).cmp(&mul_u128_u64(l_c, rhs.abs_coeff));
        if ord != Ordering::Equal {
            return ord;
        }
    }

    Ordering::Equal
}

fn cmp_candidate_order(
    lhs: &MarginalCandidate,
    rhs: &MarginalCandidate,
    objectives: &[working::WorkingObjective],
    level_order: &[LevelSpec],
) -> Ordering {
    cmp_ratio_desc(lhs, rhs, objectives, level_order).then_with(|| lhs.col_slot.cmp(&rhs.col_slot))
}

fn shares_single_objective(
    continuous: &[MarginalCandidate],
    integers: &[MarginalCandidate],
) -> bool {
    let mut common: Option<usize> = None;
    for cand in continuous.iter().chain(integers) {
        if cand.cost_profile.is_zero() {
            continue;
        }
        let Some((obj_idx, _)) = cand.cost_profile.single_coeff() else {
            return false;
        };
        match common {
            None => common = Some(obj_idx),
            Some(prev) if prev != obj_idx => return false,
            _ => {}
        }
    }

    true
}

fn fix_marginal_side(
    ws: &mut working::Working,
    ctx: &MarginalContext<'_>,
    terms: &[(u32, i64)],
    side: MarginalRowSide,
    rhs: i128,
) -> Result<bool, record::Contradiction> {
    let mut rest_worst = 0_i128;
    let mut continuous = Vec::new();
    let mut integers = Vec::new();

    for &(col_slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Ok(col_idx) = usize::try_from(col_slot) else {
            return Ok(false);
        };
        let (Some(&bounds), Some(&open), Some(&kind), Some(&deg)) = (
            ws.boxes.get(col_idx),
            ws.opens.get(col_idx),
            ws.kinds.get(col_idx),
            ctx.live_degrees.get(col_idx),
        ) else {
            return Ok(false);
        };
        let Some((min_opt, max_opt)) = term_activity(coeff, bounds, open) else {
            return Ok(false);
        };
        let term_worst = match side {
            MarginalRowSide::Upper => max_opt,
            MarginalRowSide::Lower => min_opt,
        };
        let add_to_rest = |acc: i128| -> Option<i128> { acc.checked_add(term_worst?) };

        let open_singleton = deg == 1
            && !ws.eliminated.get(col_idx).copied().unwrap_or(true)
            && !ctx.is_merged_head.get(col_idx).copied().unwrap_or(false)
            && ws.col_guards.get(col_idx).copied() == Some(working::Guard::Open)
            && !ws.level_cols.get(col_idx).copied().unwrap_or(false)
            && !has_live_indicator_or_card(ws, col_idx)
            && !touches_pinned_objective(ws, ctx.pinned_objs, col_slot)
            && open.both_bounded()
            && bounds.lower() < bounds.upper();
        if !open_singleton {
            let Some(next) = add_to_rest(rest_worst) else {
                return Ok(false);
            };
            rest_worst = next;
            continue;
        }

        let cost = column_cost_profile(ws, col_slot);
        if matches!(cost, LexCostProfile::Mixed) {
            let Some(next) = add_to_rest(rest_worst) else {
                return Ok(false);
            };
            rest_worst = next;
            continue;
        }

        let profitable = if cost.is_zero() {
            true
        } else {
            let cost_nonneg = cost.is_nonnegative();
            match side {
                MarginalRowSide::Upper => (coeff > 0 && !cost_nonneg) || (coeff < 0 && cost_nonneg),
                MarginalRowSide::Lower => (coeff > 0 && cost_nonneg) || (coeff < 0 && !cost_nonneg),
            }
        };
        if !profitable {
            let Some(next) = add_to_rest(rest_worst) else {
                return Ok(false);
            };
            rest_worst = next;
            continue;
        }

        let (Some(min_act), Some(max_act)) = (min_opt, max_opt) else {
            return Ok(false);
        };
        let Some(delta_act) = max_act.checked_sub(min_act) else {
            return Ok(false);
        };
        let target = match side {
            MarginalRowSide::Upper => {
                if coeff > 0 {
                    bounds.upper()
                } else {
                    bounds.lower()
                }
            }
            MarginalRowSide::Lower => {
                if coeff > 0 {
                    bounds.lower()
                } else {
                    bounds.upper()
                }
            }
        };
        let abs_cost = match cost.single_coeff() {
            Some((_, val)) => val.unsigned_abs(),
            None if cost.is_zero() => 0,
            None => 1,
        };
        let candidate = MarginalCandidate {
            col_slot,
            target,
            abs_cost,
            abs_coeff: coeff.unsigned_abs(),
            cost_profile: cost,
            min_act,
            max_act,
            delta_act,
        };
        match kind {
            problem::column::Integrality::Continuous => continuous.push(candidate),
            problem::column::Integrality::Integer => integers.push(candidate),
        }
    }

    if continuous.is_empty() && integers.is_empty() {
        return Ok(false);
    }
    let total_cands = continuous.len().saturating_add(integers.len());
    if ws.objectives.len() > 1
        && total_cands > 1
        && !shares_single_objective(&continuous, &integers)
        && ctx.has_tol_before_last
    {
        return Ok(false);
    }

    let objectives = &ws.objectives;
    let level_order = ctx.level_order;
    continuous.sort_by(|lhs, rhs| cmp_candidate_order(lhs, rhs, objectives, level_order));
    integers.sort_by(|lhs, rhs| cmp_candidate_order(lhs, rhs, objectives, level_order));

    // Sound greedy exchange needs continuous absorbers or integers sharing one uniform `|a|`.
    // When mixing continuous and integer singletons, only the steepest global integer can lead.
    let mut plan = Vec::with_capacity(total_cands);
    if let Some(first_cont) = continuous.first() {
        let mut int_iter = integers.iter();
        if let Some(top_int) = int_iter.next() {
            if cmp_ratio_desc(top_int, first_cont, objectives, level_order) != Ordering::Greater {
                plan.push(*top_int);
            } else {
                let Some(next) = rest_worst.checked_add(worst_act(top_int, side)) else {
                    return Ok(false);
                };
                rest_worst = next;
            }
            for rem in int_iter {
                let Some(next) = rest_worst.checked_add(worst_act(rem, side)) else {
                    return Ok(false);
                };
                rest_worst = next;
            }
        }
        plan.extend_from_slice(&continuous);
    } else if let Some(top_int) = integers.first() {
        let weight = top_int.abs_coeff;
        for item in integers {
            if item.abs_coeff == weight {
                plan.push(item);
            } else {
                let Some(next) = rest_worst.checked_add(worst_act(&item, side)) else {
                    return Ok(false);
                };
                rest_worst = next;
            }
        }
    }

    if plan.is_empty() {
        return Ok(false);
    }

    let mut plan_relax = 0_i128;
    for cand in &plan {
        let Some(next) = plan_relax.checked_add(relax_act(cand, side)) else {
            return Ok(false);
        };
        plan_relax = next;
    }

    let capacity = match side {
        MarginalRowSide::Upper => rhs
            .checked_sub(rest_worst)
            .and_then(|v| v.checked_sub(plan_relax)),
        MarginalRowSide::Lower => rest_worst
            .checked_add(plan_relax)
            .and_then(|v| v.checked_sub(rhs)),
    };
    let Some(mut remaining) = capacity else {
        return Ok(false);
    };
    if remaining < 0 {
        return Ok(false);
    }

    let mut progress = false;
    for cand in plan {
        if remaining < cand.delta_act {
            break;
        }
        match ws.fix_column(cand.col_slot, cand.target, record::Fixing::Dual, None) {
            working::BoundUpdate::Updated => {
                remaining = remaining.saturating_sub(cand.delta_act);
                progress = true;
            }
            working::BoundUpdate::Unchanged => {
                remaining = remaining.saturating_sub(cand.delta_act);
            }
            working::BoundUpdate::Infeasible => {
                return Err(ws
                    .contradiction
                    .clone()
                    .unwrap_or(record::Contradiction::Column {
                        column: problem::column::Id::new(cand.col_slot),
                        row: None,
                    }));
            }
        }
    }

    Ok(progress)
}

fn normalized_row_signature(
    terms: &[(u32, i64)],
    row_idx: usize,
) -> Option<(RowTermSignature, ParallelRowEntry)> {
    let first = terms.first()?;
    let flip = first.1 < 0;
    let mut g = 0_u64;
    for &(_, a) in terms {
        g = math::RowMath::gcd_u64(g, a.unsigned_abs());
    }
    if g == 0 {
        return None;
    }
    let g_i128 = i128::from(g);
    let mut sig = Vec::with_capacity(terms.len());
    for &(slot, a) in terms {
        let signed = if flip { -i128::from(a) } else { i128::from(a) };
        let reduced = i64::try_from(signed / g_i128).ok()?;
        sig.push((slot, reduced));
    }

    Some((
        sig,
        ParallelRowEntry {
            row_idx,
            flip_sign: flip,
            scale_abs: g_i128,
        },
    ))
}

pub(super) fn has_live_indicator_or_card(ws: &working::Working, idx: usize) -> bool {
    let in_lit = ws.ind_lit_inc.get(idx).is_some_and(|v| {
        v.iter()
            .any(|&i| ws.indicators.get(i).is_some_and(|ind| ind.live))
    });
    let in_pay = ws.ind_pay_inc.get(idx).is_some_and(|v| {
        v.iter()
            .any(|&i| ws.indicators.get(i).is_some_and(|ind| ind.live))
    });
    let in_card = ws.card_inc.get(idx).is_some_and(|v| {
        v.iter()
            .any(|&k| ws.cardinalities.get(k).is_some_and(|c| c.live))
    });

    in_lit || in_pay || in_card
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DominanceShift {
    DecreaseFirst,
    IncreaseFirst,
}

fn is_col_eligible_for_dominance(ws: &working::Working, idx: usize) -> bool {
    if ws.eliminated.get(idx).copied().unwrap_or(true)
        || ws.col_guards.get(idx).copied() != Some(working::Guard::Open)
        || ws.level_cols.get(idx).copied().unwrap_or(false)
        || has_live_indicator_or_card(ws, idx)
    {
        return false;
    }
    let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
        return false;
    };

    !(o.both_bounded() && b.is_fixed())
}

struct LockingRows {
    down: Option<(usize, i64)>,
    up: Option<(usize, i64)>,
}

fn find_shortest_locking_rows_metered(
    ws: &working::Working,
    c_i: usize,
    col_i: u32,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<LockingRows> {
    let mut best_down: Option<(usize, usize, i64)> = None;
    let mut best_up: Option<(usize, usize, i64)> = None;
    let mut best_any: Option<(usize, usize, i64)> = None;
    let Some(inc) = ws.row_inc.get(c_i) else {
        return Some(LockingRows {
            down: None,
            up: None,
        });
    };

    let mut scan_work = 0_usize;
    for &r_idx in inc {
        scan_work = scan_work.saturating_add(1);
        if scan_work >= 16 {
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(scan_work.div_ceil(4)).unwrap_or(1),
            );
            scan_work = 0;
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return None;
            }
        }
        let Some(row) = ws.rows.get(r_idx) else {
            continue;
        };
        if !row.live {
            continue;
        }
        scan_work = scan_work.saturating_add(2);
        let a_i = row_coeff(&row.terms, col_i);
        if a_i == 0 {
            continue;
        }
        let len = row.terms.len();
        if best_any.is_none_or(|(b_len, b_r, _)| (len, r_idx) < (b_len, b_r)) {
            best_any = Some((len, r_idx, a_i));
        }
        let is_eq_or_prot = (row.lower.is_some() && row.upper.is_some())
            || row.guard == working::Guard::Protected
            || row.shadow_of_indicator.is_some();
        let locks_down =
            is_eq_or_prot || (row.upper.is_some() && a_i < 0) || (row.lower.is_some() && a_i > 0);
        let locks_up =
            is_eq_or_prot || (row.upper.is_some() && a_i > 0) || (row.lower.is_some() && a_i < 0);

        if locks_down && best_down.is_none_or(|(b_len, b_r, _)| (len, r_idx) < (b_len, b_r)) {
            best_down = Some((len, r_idx, a_i));
        }
        if locks_up && best_up.is_none_or(|(b_len, b_r, _)| (len, r_idx) < (b_len, b_r)) {
            best_up = Some((len, r_idx, a_i));
        }
    }
    if scan_work > 0 {
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(scan_work.div_ceil(4)).unwrap_or(1),
        );
    }

    Some(LockingRows {
        down: best_down.or(best_any).map(|(_, r, a)| (r, a)),
        up: best_up.or(best_any).map(|(_, r, a)| (r, a)),
    })
}

fn dominates_all_objectives(ws: &working::Working, better_col: u32, worse_col: u32) -> bool {
    ws.objectives.iter().all(|obj| {
        let c_better = obj.terms.get(&better_col).copied().unwrap_or(0);
        let c_worse = obj.terms.get(&worse_col).copied().unwrap_or(0);
        c_better <= c_worse
    })
}

fn row_coeff(terms: &[(u32, i64)], col_slot: u32) -> i64 {
    terms
        .binary_search_by_key(&col_slot, |&(c, _)| c)
        .ok()
        .and_then(|pos| terms.get(pos).map(|&(_, a)| a))
        .unwrap_or(0_i64)
}

fn row_delta_compatible(
    lower: Option<i128>,
    upper: Option<i128>,
    is_protected: bool,
    a_i: i64,
    a_j: i64,
    shift: DominanceShift,
) -> bool {
    let delta = match shift {
        DominanceShift::DecreaseFirst => i128::from(a_j).saturating_sub(i128::from(a_i)),
        DominanceShift::IncreaseFirst => i128::from(a_i).saturating_sub(i128::from(a_j)),
    };
    if is_protected {
        return delta == 0;
    }
    match (lower, upper) {
        (Some(_), Some(_)) => delta == 0,
        (None, Some(_)) => delta <= 0,
        (Some(_), None) => delta >= 0,
        (None, None) => true,
    }
}

fn shift_dominates(
    ws: &working::Working,
    col_i: u32,
    col_j: u32,
    shift: DominanceShift,
    stamp_state: &mut (&mut Vec<u32>, &mut u32),
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<bool> {
    let (row_stamp, cur_stamp) = stamp_state;
    if row_stamp.len() < ws.rows.len() {
        row_stamp.resize(ws.rows.len(), 0);
    }
    if **cur_stamp >= u32::MAX - 2 {
        row_stamp.fill(0);
        **cur_stamp = 0;
    }
    **cur_stamp = cur_stamp.saturating_add(1);
    let stamp = **cur_stamp;

    let mut checked = 0_u64;
    let mut batch = 0_usize;
    for inc_col in [col_i as usize, col_j as usize] {
        let Some(inc) = ws.row_inc.get(inc_col) else {
            continue;
        };
        for &r_idx in inc {
            batch = batch.saturating_add(1);
            if batch >= 8 {
                clock.record(clock::CounterFamily::Detection, checked.max(1));
                checked = 0;
                batch = 0;
                if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                    return None;
                }
            }
            let Some(st) = row_stamp.get_mut(r_idx) else {
                continue;
            };
            if *st == stamp {
                continue;
            }
            *st = stamp;
            let Some(row) = ws.rows.get(r_idx) else {
                continue;
            };
            if !row.live {
                continue;
            }
            let a_i = row_coeff(&row.terms, col_i);
            let a_j = row_coeff(&row.terms, col_j);
            if a_i == 0 && a_j == 0 {
                continue;
            }
            checked = checked.saturating_add(1);
            let is_prot =
                row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some();
            if !row_delta_compatible(row.lower, row.upper, is_prot, a_i, a_j, shift) {
                clock.record(clock::CounterFamily::Detection, checked.max(1));
                return Some(false);
            }
        }
    }
    if checked > 0 || batch > 0 {
        clock.record(clock::CounterFamily::Detection, checked.max(1));
    }

    Some(true)
}

#[cfg(test)]
mod tests {
    use milp_core::{check, clock, domain, problem, space};
    use milp_exact::number;

    use crate::policy;
    use crate::presolve::{self, record, reduce, working};

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
    }

    #[test]
    fn dominated_cols_fix_decrease_and_increase_and_respect_acceptance() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        // Minimize 5 x0 + 2 x1 + x2
        //   s.t. x0 + x1 >= 3, x0 in [0, 10], x1 in [0, +oo), x2 in [0, 5]
        //   and  -x2 - x3 <= -1, x3 in (-oo, 0] with cost: 3 x2 + 6 x3 (increasing x2 -> 5, x3 -> x3 - d).
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 10).unwrap();
        let x1 = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Finite(0),
                    problem::column::Side::Free,
                    problem::column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let x2 = b.add_integer(0, 5).unwrap();
        let x3 = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Finite(0),
                    problem::column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtLeast(3), tag(0))
            .unwrap();
        b.add_linear_domain(vec![(x2, -1), (x3, -1)], domain::Range::AtMost(-1), tag(1))
            .unwrap();
        b.objective(vec![(x0, 5), (x1, 2), (x2, 3), (x3, 6)])
            .unwrap();
        let prob = b.build().unwrap();

        let mut clk_ref = test_clock();
        let mut ws_ref = working::Working::from_problem(&prob, None, &mut clk_ref).unwrap();
        assert!(
            !reduce::fix_dominated_cols(
                &mut ws_ref,
                space::Acceptance::Refusing,
                None,
                &mut clk_ref,
            )
            .unwrap()
        );

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        assert!(
            reduce::fix_dominated_cols(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap()
        );
        assert_eq!(ws.fixed_value(0), Some(0));
        assert_eq!(ws.fixed_value(2), Some(5));
        assert!(ws.records.iter().any(
            |r| matches!(r, record::Record::ColumnDominated { column, value: 0 } if *column == x0)
        ));
        assert!(ws.records.iter().any(
            |r| matches!(r, record::Record::ColumnDominated { column, value: 5 } if *column == x2)
        ));

        // Also run full presolve and verify postsolve feasibility & optimality!
        let mut pclk = test_clock();
        let out = presolve::Presolve::run(
            &prob,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut pclk,
        )
        .unwrap();
        let record::Outcome::Reduced(red) = out else {
            panic!("expected Reduced");
        };
        let red_pt = space::Point::new(vec![0; red.problem.columns().len()]);
        let orig_pt = red.postsolve.try_uncrush(&red_pt).unwrap();
        let rats: Vec<number::Rational> = orig_pt
            .values()
            .iter()
            .map(|&v| number::Rational::from(v))
            .collect();
        check::check_problem(&prob, &rats, check::CheckMode::Integral).unwrap();
    }

    #[test]
    fn continuous_column_not_dominated_by_integer_column() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let x_cont = b.add_continuous(0, 10).unwrap();
        let x_int = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Finite(0),
                    problem::column::Side::Free,
                    problem::column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        b.add_linear_domain(
            vec![(x_cont, 1), (x_int, 1)],
            domain::Range::AtLeast(1),
            tag(0),
        )
        .unwrap();
        b.objective(vec![(x_cont, 5), (x_int, 2)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        assert!(
            !reduce::fix_dominated_cols(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap()
        );
    }

    #[test]
    fn zero_cost_equality_singleton_and_continuous_slack_fold_preserve_postsolve() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        // 1. Zero-cost equality singleton bound substitution:
        //    s0 + x0 + x1 = 10, s0 in [0, 3] continuous, obj = 2*x0 + 3*x1 (zero cost on s0)
        //    x0 in [0, 10], x1 in [0, 10], x0 + 2*x1 >= 12 (non-redundant second row on x0, x1)
        //    s0 is degree 1 -> folded into 7 <= x0 + x1 <= 10.
        // 2. Degree-2 continuous slack folding:
        //    2*c + y0 <= 4 (push c UP, obj = -2*c), c + y1 >= 3 (y0 in [0, 2], y1 in [0, 3])
        //    c in [0, 3] continuous -> c folded into 2*y1 - y0 >= 2!
        let mut b = problem::builder::Builder::new();
        let s0 = b.add_continuous(0, 3).unwrap();
        let x0 = b.add_integer(0, 10).unwrap();
        let x1 = b.add_integer(0, 10).unwrap();
        let c = b.add_continuous(0, 3).unwrap();
        let y0 = b.add_integer(0, 2).unwrap();
        let y1 = b.add_integer(0, 3).unwrap();

        let r_eq = b
            .add_linear_domain(
                vec![(s0, 1), (x0, 1), (x1, 1)],
                domain::Range::Equal(10),
                tag(0),
            )
            .unwrap();
        b.add_linear_domain(vec![(x0, 1), (x1, 2)], domain::Range::AtLeast(12), tag(1))
            .unwrap();
        let r_def = b
            .add_linear_domain(vec![(c, 2), (y0, 1)], domain::Range::AtMost(4), tag(2))
            .unwrap();
        b.add_linear_domain(vec![(c, 1), (y1, 1)], domain::Range::AtLeast(3), tag(3))
            .unwrap();
        b.objective(vec![(x0, 2), (x1, 3), (c, -2), (y0, 1), (y1, 1)])
            .unwrap();
        let prob = b.build().unwrap();

        let mut clk_ref = test_clock();
        let mut ws_ref = working::Working::from_problem(&prob, None, &mut clk_ref).unwrap();
        assert!(
            !reduce::substitute_equalities(
                &mut ws_ref,
                space::Acceptance::Refusing,
                None,
                &mut clk_ref,
            )
            .unwrap()
        );

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        assert!(
            reduce::substitute_equalities(&mut ws, space::Acceptance::Every, None, &mut clk)
                .unwrap()
        );
        assert!(ws.eliminated.get(s0.slot()).copied().unwrap_or(false));
        assert!(ws.eliminated.get(c.slot()).copied().unwrap_or(false));
        assert!(
            ws.rows
                .get(r_eq.slot())
                .is_some_and(|r| r.live && r.terms.len() == 2)
        );
        assert!(ws.rows.get(r_def.slot()).is_some_and(|r| !r.live));
        assert!(ws.records.iter().any(|r| matches!(
            r,
            record::Record::BoundSubstituted { column, row } if *column == s0 && *row == r_eq
        )));
        assert!(ws.records.iter().any(|r| matches!(
            r,
            record::Record::SlackFolded { column, row } if *column == c && *row == r_def
        )));

        // Direct postsolve check of `substitute_equalities` + `emit_reduced` with fractional c = 3/2
        // (y0 = 1, y1 = 3, x0 = 4, x1 = 4 -> s0 = 2, c = 3/2).
        let emitted = crate::presolve::emit::emit_reduced(&ws, &prob, None, &mut clk).unwrap();
        let mut sub_vals = vec![number::Rational::from(0_i64); emitted.problem.columns().len()];
        for (orig_slot, fate) in emitted
            .postsolve
            .column_fates()
            .unwrap_or(&[])
            .iter()
            .enumerate()
        {
            if let crate::presolve::postsolve::Fate::Kept(rc) = fate
                && let Some(dst) = sub_vals.get_mut(rc.slot())
            {
                *dst = if orig_slot == x0.slot() || orig_slot == x1.slot() {
                    number::Rational::from(4_i64)
                } else if orig_slot == y0.slot() {
                    number::Rational::from(1_i64)
                } else if orig_slot == y1.slot() {
                    number::Rational::from(3_i64)
                } else {
                    number::Rational::from(0_i64)
                };
            }
        }
        let orig_from_sub = emitted.postsolve.uncrush_rational(&sub_vals).unwrap();
        assert_eq!(
            orig_from_sub.get(c.slot()),
            Some(&number::Rational::new(3, 2).unwrap())
        );
        assert_eq!(
            orig_from_sub.get(s0.slot()),
            Some(&number::Rational::from(2_i64))
        );
        check::check_problem(&prob, &orig_from_sub, check::CheckMode::Integral).unwrap();

        // Full presolve + exact rational uncrush check (dual fixing may fix y0 = 0, so c = 2).
        let mut pclk = test_clock();
        let out = presolve::Presolve::run(
            &prob,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut pclk,
        )
        .unwrap();
        let record::Outcome::Reduced(red) = out else {
            panic!("expected Reduced");
        };
        let mut vals = vec![number::Rational::from(0_i64); red.problem.columns().len()];
        for (orig_slot, fate) in red
            .postsolve
            .column_fates()
            .unwrap_or(&[])
            .iter()
            .enumerate()
        {
            if let crate::presolve::postsolve::Fate::Kept(rc) = fate
                && let Some(dst) = vals.get_mut(rc.slot())
            {
                *dst = if orig_slot == x0.slot() || orig_slot == x1.slot() {
                    number::Rational::from(4_i64)
                } else if orig_slot == y0.slot() {
                    number::Rational::from(0_i64)
                } else if orig_slot == y1.slot() {
                    number::Rational::from(3_i64)
                } else {
                    number::Rational::from(0_i64)
                };
            }
        }
        let orig_rats = red.postsolve.uncrush_rational(&vals).unwrap();
        check::check_problem(&prob, &orig_rats, check::CheckMode::Integral).unwrap();
    }

    #[test]
    fn vub_cascade_parametric_ladder_from_singleton_bound_and_outer_rounding() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        // Parametric ladder K = 1, 2, 4 of coupled blocks:
        // Each block k has:
        //   s_k (deg-1 cont, [0, 1], zero cost) + 2*x_k + z_k = 5, x_k in [0, 2], z_k in [0, 2]
        //   => clean tightens x_k in [1, 2] (outer-rounded from 2*x_k >= 2)
        //   => VUB row x_k - 3049*y_k <= 0 forces y_k = 1
        //   => neither x_k, z_k, nor s_k is implied-free, so s_k is BoundSubstituted into
        //      4 <= 2*x_k + z_k <= 5 while preserving fractional optimum x_k = 1.5, z_k = 1, s_k = 1!
        for k_count in [1_usize, 2, 4] {
            let mut b = problem::builder::Builder::new();
            let mut xs = Vec::with_capacity(k_count);
            let mut zs = Vec::with_capacity(k_count);
            let mut ys = Vec::with_capacity(k_count);
            let mut slacks = Vec::with_capacity(k_count);
            let mut obj_terms = Vec::new();
            for idx in 0..k_count {
                let s = b.add_continuous(0, 1).unwrap();
                let x = b.add_continuous(0, 2).unwrap();
                let z = b.add_integer(0, 2).unwrap();
                let y = b.add_binary().unwrap();
                b.add_linear_domain(
                    vec![(s, 1), (x, 2), (z, 1)],
                    domain::Range::Equal(5),
                    tag(u32::try_from(idx * 3).unwrap()),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(x, 1), (y, -3049)],
                    domain::Range::AtMost(0),
                    tag(u32::try_from(idx * 3 + 1).unwrap()),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(x, 1), (z, 1)],
                    domain::Range::AtLeast(2),
                    tag(u32::try_from(idx * 3 + 2).unwrap()),
                )
                .unwrap();
                obj_terms.push((x, 1));
                obj_terms.push((z, 3));
                obj_terms.push((y, 10));
                xs.push(x);
                zs.push(z);
                ys.push(y);
                slacks.push(s);
            }
            b.objective(obj_terms).unwrap();
            let prob = b.build().unwrap();

            let mut pclk = test_clock();
            let out = presolve::Presolve::run(
                &prob,
                policy::PresolvePolicy::default(),
                space::Acceptance::Every,
                None,
                None,
                &mut pclk,
            )
            .unwrap();
            let record::Outcome::Reduced(red) = out else {
                panic!("expected Reduced for K={k_count}");
            };
            let fates = red.postsolve.column_fates().unwrap();
            for &y in &ys {
                assert_eq!(
                    fates.get(y.slot()).copied(),
                    Some(crate::presolve::postsolve::Fate::Fixed {
                        value: 1,
                        fixing: record::Fixing::Activity,
                    }),
                    "binary VUB y must be fixed to 1 for K={k_count}"
                );
            }
            for &s in &slacks {
                assert!(
                    matches!(
                        fates.get(s.slot()),
                        Some(crate::presolve::postsolve::Fate::Substituted(_))
                    ),
                    "zero-cost equality singleton must be substituted for K={k_count}"
                );
            }
            let mut red_vals = vec![number::Rational::from(0_i64); red.problem.columns().len()];
            for &x in &xs {
                if let Some(crate::presolve::postsolve::Fate::Kept(rc)) = fates.get(x.slot())
                    && let Some(dst) = red_vals.get_mut(rc.slot())
                {
                    *dst = number::Rational::new(3, 2).unwrap();
                }
            }
            for &z in &zs {
                if let Some(crate::presolve::postsolve::Fate::Kept(rc)) = fates.get(z.slot())
                    && let Some(dst) = red_vals.get_mut(rc.slot())
                {
                    *dst = number::Rational::from(1_i64);
                }
            }
            let orig_vals = red.postsolve.uncrush_rational(&red_vals).unwrap();
            for (&x, &s) in xs.iter().zip(&slacks) {
                assert_eq!(
                    orig_vals.get(x.slot()),
                    Some(&number::Rational::new(3, 2).unwrap())
                );
                assert_eq!(
                    orig_vals.get(s.slot()),
                    Some(&number::Rational::from(1_i64))
                );
            }
            check::check_problem(&prob, &orig_vals, check::CheckMode::Integral).unwrap();
        }
    }

    #[test]
    fn marginal_dual_fix_handles_continuous_mixed_uniform_integer_lower_and_zero_cost() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        // 1. Continuous: 2*c1 + 2*c2 + xr <= 5, c1,c2 in [0, 2] cont, xr in [0, 1] coupled.
        // Steepest c1 (|c/a|=5) fixes to 2, leaving remaining capacity 0 so c2 stays open.
        let mut pb = problem::builder::Builder::new();
        let c1 = pb.add_continuous(0, 2).unwrap();
        let c2 = pb.add_continuous(0, 2).unwrap();
        let xr = pb.add_integer(0, 1).unwrap();
        let y = pb.add_integer(0, 1).unwrap();
        pb.add_linear_domain(
            vec![(c1, 2), (c2, 2), (xr, 1)],
            domain::Range::AtMost(5),
            tag(0),
        )
        .unwrap();
        pb.add_linear_domain(vec![(xr, 1), (y, 1)], domain::Range::AtMost(2), tag(1))
            .unwrap();
        pb.objective(vec![(c1, -10), (c2, -5)]).unwrap();
        let prob = pb.build().unwrap();

        let mut clk_ref = test_clock();
        let mut ws_ref = working::Working::from_problem(&prob, None, &mut clk_ref).unwrap();
        assert!(
            !reduce::dual_fix(
                &mut ws_ref,
                &prob,
                space::Acceptance::Refusing,
                None,
                &mut clk_ref,
            )
            .unwrap()
        );

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        assert!(
            reduce::dual_fix(&mut ws, &prob, space::Acceptance::Every, None, &mut clk).unwrap()
        );
        assert_eq!(ws.fixed_value(u32::try_from(c1.slot()).unwrap()), Some(2));
        assert_eq!(
            ws.boxes.get(c2.slot()),
            Some(&domain::Bounds::new(0, 2).unwrap())
        );

        // 2. Mixed-weight integer knapsack counterexample:
        // 2*x1 + 3*x2 + xrc <= 3 with x1,x2 in {0,1} integer, coupled xrc in {0,1},
        // c1=-10 (|c/a|=5) and c2=-12 (|c/a|=4). Fixing x1=1 would cut off optimal (0, 1, 0).
        let mut pb_cnt = problem::builder::Builder::new();
        let x1 = pb_cnt.add_binary().unwrap();
        let x2 = pb_cnt.add_binary().unwrap();
        let xrc = pb_cnt.add_binary().unwrap();
        let yc = pb_cnt.add_binary().unwrap();
        pb_cnt
            .add_linear_domain(
                vec![(x1, 2), (x2, 3), (xrc, 1)],
                domain::Range::AtMost(3),
                tag(0),
            )
            .unwrap();
        pb_cnt
            .add_linear_domain(vec![(xrc, 2), (yc, 1)], domain::Range::AtMost(2), tag(1))
            .unwrap();
        pb_cnt
            .add_linear_domain(vec![(xrc, 2), (yc, 3)], domain::Range::AtLeast(1), tag(2))
            .unwrap();
        pb_cnt.objective(vec![(x1, -10), (x2, -12)]).unwrap();
        let prob_cnt = pb_cnt.build().unwrap();

        let mut clk_cnt = test_clock();
        let mut ws_cnt = working::Working::from_problem(&prob_cnt, None, &mut clk_cnt).unwrap();
        assert!(
            !reduce::dual_fix(
                &mut ws_cnt,
                &prob_cnt,
                space::Acceptance::Every,
                None,
                &mut clk_cnt,
            )
            .unwrap()
        );
        assert_eq!(
            ws_cnt.boxes.get(x1.slot()),
            Some(&domain::Bounds::new(0, 1).unwrap())
        );
        assert_eq!(
            ws_cnt.boxes.get(x2.slot()),
            Some(&domain::Bounds::new(0, 1).unwrap())
        );

        // 3. Lower-side marginal singleton fixing: x_a + x_b + z >= 1 with obj = 10*x_a + 3*x_b + z.
        // Steepest x_a (|c/a|=10) fixes to 0 while leaving x_b open.
        let mut pb_lo = problem::builder::Builder::new();
        let xa = pb_lo.add_binary().unwrap();
        let xb = pb_lo.add_binary().unwrap();
        let zl = pb_lo.add_binary().unwrap();
        let wl = pb_lo.add_binary().unwrap();
        pb_lo
            .add_linear_domain(
                vec![(xa, 1), (xb, 1), (zl, 1)],
                domain::Range::AtLeast(1),
                tag(0),
            )
            .unwrap();
        pb_lo
            .add_linear_domain(vec![(zl, 1), (wl, 1)], domain::Range::AtLeast(1), tag(1))
            .unwrap();
        pb_lo.objective(vec![(xa, 10), (xb, 3), (zl, 1)]).unwrap();
        let prob_lo = pb_lo.build().unwrap();

        let mut clk_lo = test_clock();
        let mut ws_lo = working::Working::from_problem(&prob_lo, None, &mut clk_lo).unwrap();
        assert!(
            reduce::dual_fix(
                &mut ws_lo,
                &prob_lo,
                space::Acceptance::Every,
                None,
                &mut clk_lo,
            )
            .unwrap()
        );
        assert_eq!(ws_lo.fixed_value(0), Some(0));
        assert_eq!(
            ws_lo.boxes.get(xb.slot()),
            Some(&domain::Bounds::new(0, 1).unwrap())
        );

        // 4. Zero-cost ranged-row singleton: 1 <= x_zero + z <= 5, x_zero in [0, 2], z in [0, 3]
        // coupled via z + w <= 4 (obj = z). Global locks are non-zero on both sides, and
        // marginal dual fixing sets x_zero = 2 cleanly with exact postsolve + replay.
        let mut pb_z = problem::builder::Builder::new();
        let x_zero = pb_z.add_continuous(0, 2).unwrap();
        let zz = pb_z.add_integer(0, 3).unwrap();
        let wz = pb_z.add_integer(0, 4).unwrap();
        pb_z.add_linear_domain(
            vec![(x_zero, 1), (zz, 1)],
            domain::Range::between(1, 5).unwrap(),
            tag(0),
        )
        .unwrap();
        pb_z.add_linear_domain(vec![(zz, 1), (wz, 1)], domain::Range::AtMost(4), tag(1))
            .unwrap();
        pb_z.add_level(
            problem::objective::Sense::Minimize,
            vec![(zz, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let prob_z = pb_z.build().unwrap();

        let mut clk_z = test_clock();
        let mut ws_z = working::Working::from_problem(&prob_z, None, &mut clk_z).unwrap();
        assert!(
            reduce::dual_fix(
                &mut ws_z,
                &prob_z,
                space::Acceptance::Every,
                None,
                &mut clk_z,
            )
            .unwrap()
        );
        assert_eq!(ws_z.fixed_value(0), Some(2));

        let mut pclk = test_clock();
        let out = presolve::Presolve::run(
            &prob_z,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut pclk,
        )
        .unwrap();
        let record::Outcome::Reduced(red) = out else {
            panic!("expected Reduced for zero-cost ranged singleton");
        };
        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob_z, &red.records, None, &mut rclk).unwrap();
        let red_pt = space::Point::new(vec![0; red.problem.columns().len()]);
        let orig_pt = red.postsolve.try_uncrush(&red_pt).unwrap();
        assert_eq!(orig_pt.values().first().copied(), Some(2));
        let rats: Vec<number::Rational> = orig_pt
            .values()
            .iter()
            .map(|&v| number::Rational::from(v))
            .collect();
        check::check_problem(&prob_z, &rats, check::CheckMode::Integral).unwrap();
    }

    #[test]
    fn marginal_dual_fix_respects_multilevel_tolerances_pinned_tie_and_shadow_guards() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        // 1. Exact multi-level: Level 0 (-x1) strictly precedes Level 1 (-100*x2), so x1 + x2 + z <= 2
        // fixes x1 = 1 even though |c1| < |c2|.
        let mut b_exact = problem::builder::Builder::new();
        let x1 = b_exact.add_binary().unwrap();
        let x2 = b_exact.add_binary().unwrap();
        let z = b_exact.add_binary().unwrap();
        let w = b_exact.add_binary().unwrap();
        b_exact
            .add_linear_domain(
                vec![(x1, 1), (x2, 1), (z, 1)],
                domain::Range::AtMost(2),
                tag(0),
            )
            .unwrap();
        b_exact
            .add_linear_domain(vec![(z, 2), (w, 1)], domain::Range::AtMost(2), tag(1))
            .unwrap();
        b_exact
            .add_linear_domain(vec![(z, 2), (w, 3)], domain::Range::AtLeast(1), tag(2))
            .unwrap();
        let ex_o0 = b_exact.objective(vec![(x1, -1_i64)]).unwrap();
        let ex_o1 = b_exact.objective(vec![(x2, -100_i64)]).unwrap();
        b_exact
            .level(problem::objective::Level::new(
                ex_o0,
                0,
                None,
                problem::objective::HoldRule::Exact,
                None,
                problem::objective::Position::Earlier,
            ))
            .unwrap();
        b_exact
            .level(problem::objective::Level::new(
                ex_o1,
                0,
                None,
                problem::objective::HoldRule::Exact,
                None,
                problem::objective::Position::Last,
            ))
            .unwrap();
        let p_exact = b_exact.build().unwrap();

        let mut clk_ex = test_clock();
        let mut ws_ex = working::Working::from_problem(&p_exact, None, &mut clk_ex).unwrap();
        assert!(
            reduce::dual_fix(
                &mut ws_ex,
                &p_exact,
                space::Acceptance::Every,
                None,
                &mut clk_ex,
            )
            .unwrap()
        );
        assert_eq!(ws_ex.fixed_value(0), Some(1));
        assert_eq!(
            ws_ex.boxes.get(x2.slot()),
            Some(&domain::Bounds::new(0, 1).unwrap())
        );

        // 2. Non-exact earlier tolerance (HoldRule::Absolute(5)) must block multi-candidate
        // cross-objective marginal fixing because Level 1 could prefer x2 = 1 over x1 = 1.
        let mut b_tol = problem::builder::Builder::new();
        let tx1 = b_tol.add_binary().unwrap();
        let tx2 = b_tol.add_binary().unwrap();
        let tz = b_tol.add_binary().unwrap();
        let tw = b_tol.add_binary().unwrap();
        b_tol
            .add_linear_domain(
                vec![(tx1, 1), (tx2, 1), (tz, 1)],
                domain::Range::AtMost(2),
                tag(0),
            )
            .unwrap();
        b_tol
            .add_linear_domain(vec![(tz, 2), (tw, 1)], domain::Range::AtMost(2), tag(1))
            .unwrap();
        b_tol
            .add_linear_domain(vec![(tz, 2), (tw, 3)], domain::Range::AtLeast(1), tag(2))
            .unwrap();
        b_tol
            .add_level(
                problem::objective::Sense::Minimize,
                vec![(tx1, -1_i64)],
                0_i64,
                problem::objective::HoldRule::absolute_i128(5).unwrap(),
            )
            .unwrap();
        b_tol
            .add_level(
                problem::objective::Sense::Minimize,
                vec![(tx2, -100_i64)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .unwrap();
        let p_tol = b_tol.build().unwrap();

        let mut clk_tol = test_clock();
        let mut ws_tol = working::Working::from_problem(&p_tol, None, &mut clk_tol).unwrap();
        assert!(
            !reduce::dual_fix(
                &mut ws_tol,
                &p_tol,
                space::Acceptance::Every,
                None,
                &mut clk_tol,
            )
            .unwrap()
        );
        assert_eq!(ws_tol.fixed_value(0), None);
        assert_eq!(ws_tol.fixed_value(1), None);

        // 3. Mixed-sign multi-objective cost profile, tie-order column, and pinned-grid level
        // must all be protected from marginal dual fixing.
        let mut b_guard = problem::builder::Builder::new();
        let gx_mixed = b_guard.add_binary().unwrap();
        let gx_tie = b_guard.add_binary().unwrap();
        let gx_grid = b_guard.add_binary().unwrap();
        let gz = b_guard.add_binary().unwrap();
        let gw = b_guard.add_binary().unwrap();
        b_guard
            .add_linear_domain(
                vec![(gx_mixed, 1), (gx_tie, 1), (gx_grid, 1), (gz, 1)],
                domain::Range::AtMost(4),
                tag(0),
            )
            .unwrap();
        b_guard
            .add_linear_domain(vec![(gz, 2), (gw, 1)], domain::Range::AtMost(2), tag(1))
            .unwrap();
        b_guard
            .add_linear_domain(vec![(gz, 2), (gw, 3)], domain::Range::AtLeast(1), tag(2))
            .unwrap();
        let o0 = b_guard
            .objective(vec![(gx_mixed, -5), (gx_tie, -5), (gx_grid, -5)])
            .unwrap();
        let o1 = b_guard.objective(vec![(gx_mixed, 10)]).unwrap();
        b_guard
            .level(problem::objective::Level::new(
                o0,
                0,
                Some(5),
                problem::objective::HoldRule::Exact,
                None,
                problem::objective::Position::Earlier,
            ))
            .unwrap();
        b_guard
            .level(problem::objective::Level::new(
                o1,
                0,
                None,
                problem::objective::HoldRule::Exact,
                None,
                problem::objective::Position::Last,
            ))
            .unwrap();
        b_guard
            .tie(problem::metadata::TieEntry::new(
                problem::metadata::TieCoordinate::new(0),
                gx_tie,
                1,
            ))
            .unwrap();
        let p_guard = b_guard.build().unwrap();

        let mut clk_g = test_clock();
        let mut ws_g = working::Working::from_problem(&p_guard, None, &mut clk_g).unwrap();
        assert!(
            !reduce::dual_fix(
                &mut ws_g,
                &p_guard,
                space::Acceptance::Every,
                None,
                &mut clk_g,
            )
            .unwrap()
        );
        assert_eq!(ws_g.fixed_value(0), None);
        assert_eq!(ws_g.fixed_value(1), None);
        assert_eq!(ws_g.fixed_value(2), None);
    }

    #[test]
    fn marginal_dual_fix_parametric_ladder_preserves_postsolve_and_replay() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        for k_count in [1_usize, 2, 4] {
            let mut b = problem::builder::Builder::new();
            let mut c1s = Vec::with_capacity(k_count);
            let mut c2s = Vec::with_capacity(k_count);
            let mut zs = Vec::with_capacity(k_count);
            let mut obj_terms = Vec::new();

            for idx in 0..k_count {
                let c1 = b.add_continuous(0, 2).unwrap();
                let c2 = b.add_continuous(0, 2).unwrap();
                let z = b.add_integer(0, 1).unwrap();
                let w = b.add_integer(0, 1).unwrap();
                b.add_linear_domain(
                    vec![(c1, 2), (c2, 2), (z, 1)],
                    domain::Range::AtMost(5),
                    tag(u32::try_from(idx * 2).unwrap()),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(z, 1), (w, 1)],
                    domain::Range::AtLeast(1),
                    tag(u32::try_from(idx * 2 + 1).unwrap()),
                )
                .unwrap();
                obj_terms.push((c1, -10_i64));
                obj_terms.push((c2, -5_i64));
                obj_terms.push((z, 1_i64));
                obj_terms.push((w, 2_i64));
                c1s.push(c1);
                c2s.push(c2);
                zs.push(z);
            }
            b.add_level(
                problem::objective::Sense::Minimize,
                obj_terms,
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .unwrap();
            let prob = b.build().unwrap();

            let mut pclk = test_clock();
            let out = presolve::Presolve::run(
                &prob,
                policy::PresolvePolicy::default(),
                space::Acceptance::Every,
                None,
                None,
                &mut pclk,
            )
            .unwrap();
            let record::Outcome::Reduced(red) = out else {
                panic!("expected Reduced for K={k_count}");
            };
            let mut rclk = test_clock();
            presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();

            let fates = red.postsolve.column_fates().unwrap();
            for &c1 in &c1s {
                assert_eq!(
                    fates.get(c1.slot()).copied(),
                    Some(crate::presolve::postsolve::Fate::Fixed {
                        value: 2,
                        fixing: record::Fixing::Dual,
                    }),
                    "steepest marginal singleton c1 must fix to 2 for K={k_count}"
                );
            }

            let mut red_vals = vec![number::Rational::from(0_i64); red.problem.columns().len()];
            for &z in &zs {
                if let Some(crate::presolve::postsolve::Fate::Kept(rc)) = fates.get(z.slot())
                    && let Some(dst) = red_vals.get_mut(rc.slot())
                {
                    *dst = number::Rational::from(1_i64);
                }
            }
            let orig_vals = red.postsolve.uncrush_rational(&red_vals).unwrap();
            for &c1 in &c1s {
                assert_eq!(
                    orig_vals.get(c1.slot()),
                    Some(&number::Rational::from(2_i64))
                );
            }
            for &c2 in &c2s {
                assert_eq!(
                    orig_vals.get(c2.slot()),
                    Some(&number::Rational::from(0_i64))
                );
            }
            check::check_problem(&prob, &orig_vals, check::CheckMode::Integral).unwrap();
        }
    }

    #[test]
    fn continuous_parallel_cols_merge_across_multi_objectives_and_uncrush_exactly() {
        let mut b = problem::builder::Builder::new();
        let c0 = b.add_continuous(0, 3).unwrap();
        let c1 = b.add_continuous(0, 5).unwrap();
        let d0 = b.add_continuous(0, 4).unwrap();
        let d1 = b.add_continuous(0, 4).unwrap();
        let h0 = b.add_binary().unwrap();
        let bin = b.add_binary().unwrap();
        let tag = problem::constraint::Tag::new(0);

        b.add_linear(
            [
                (c0, 2_i64),
                (c1, 2_i64),
                (d0, 1_i64),
                (d1, 1_i64),
                (h0, 1_i64),
                (bin, 1_i64),
            ],
            problem::scalar::LinearRange::ge(6_i64),
            problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        // Level 0 (held): pins `h0`; leaves `c0, c1, d0, d1` outside its protected hold row.
        b.add_level(
            problem::objective::Sense::Minimize,
            [(h0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        // Level 1 (last, unheld): `c0/c1` share coeff `(1, 1)` while `d0 != d1` (`1` vs `2`).
        b.add_level(
            problem::objective::Sense::Minimize,
            [(c0, 1_i64), (c1, 1_i64), (d0, 1_i64), (d1, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let prob = b.build().unwrap();

        let mut pclk = test_clock();
        let pol = policy::PresolvePolicy {
            indicator: policy::IndicatorPresolveMode::Off,
            trivial_block_solve: policy::Switch::Off,
            ..policy::PresolvePolicy::default()
        };
        let out =
            presolve::Presolve::run(&prob, pol, space::Acceptance::Every, None, None, &mut pclk)
                .unwrap();
        let record::Outcome::Reduced(red) = out else {
            panic!("expected Reduced");
        };

        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();

        let fates = red.postsolve.column_fates().unwrap();
        let (c0_red, c1_merged) = match (fates.get(c0.slot()), fates.get(c1.slot())) {
            (
                Some(crate::presolve::postsolve::Fate::Kept(rc)),
                Some(crate::presolve::postsolve::Fate::Merged { into, .. }),
            ) => (*rc, *into == c0),
            _ => panic!("expected c1 merged into kept c0, got {fates:?}"),
        };
        assert!(c1_merged);
        assert!(
            matches!(
                fates.get(d0.slot()),
                Some(crate::presolve::postsolve::Fate::Kept(_))
            ) && matches!(
                fates.get(d1.slot()),
                Some(crate::presolve::postsolve::Fate::Kept(_))
            ),
            "d0 and d1 differ on level 1 and must remain separate"
        );

        let d0_red = match fates.get(d0.slot()) {
            Some(crate::presolve::postsolve::Fate::Kept(rc)) => *rc,
            _ => unreachable!(),
        };
        let d1_red = match fates.get(d1.slot()) {
            Some(crate::presolve::postsolve::Fate::Kept(rc)) => *rc,
            _ => unreachable!(),
        };

        // Reconstruct fractional continuous primal `c_merged = 11/2` (`c1 = 5`, `c0 = 1/2`).
        let mut red_vals = vec![number::Rational::from(0_i64); red.problem.columns().len()];
        if let Some(dst) = red_vals.get_mut(c0_red.slot()) {
            *dst = number::Rational::new(11, 2).unwrap();
        }
        if let Some(dst) = red_vals.get_mut(d0_red.slot()) {
            *dst = number::Rational::from(0_i64);
        }
        if let Some(dst) = red_vals.get_mut(d1_red.slot()) {
            *dst = number::Rational::from(0_i64);
        }

        let orig_vals = red.postsolve.uncrush_rational(&red_vals).unwrap();
        assert_eq!(
            orig_vals.get(c1.slot()),
            Some(&number::Rational::from(5_i64))
        );
        assert_eq!(
            orig_vals.get(c0.slot()),
            Some(&number::Rational::new(1, 2).unwrap())
        );
        check::check_problem(&prob, &orig_vals, check::CheckMode::Relaxed).unwrap();

        let recrushed = red.postsolve.crush_rational(&orig_vals).unwrap();
        assert_eq!(
            recrushed.get(c0_red.slot()),
            Some(&number::Rational::new(11, 2).unwrap())
        );

        let mut relaxed_vals = vec![0.0_f64; red.problem.columns().len()];
        if let Some(dst) = relaxed_vals.get_mut(c0_red.slot()) {
            *dst = 5.5;
        }
        let orig_relaxed = red
            .postsolve
            .uncrush_relaxed(&space::Relaxed::new(relaxed_vals))
            .unwrap();
        assert!((orig_relaxed.value(c1).unwrap_or(0.0) - 5.0).abs() < 1e-12);
        assert!((orig_relaxed.value(c0).unwrap_or(0.0) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn row_coeff_and_doubleton_substitution_have_no_16_term_cliff() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        // 1. row_coeff lookup continuity across len = 15, 16, 17, 64.
        for len in [15_usize, 16, 17, 64] {
            let terms: Vec<(u32, i64)> = (0..len)
                .map(|i| (u32::try_from(i * 2).unwrap(), i64::try_from(i + 1).unwrap()))
                .collect();
            assert_eq!(super::row_coeff(&terms, 0), 1);
            let last_slot = u32::try_from((len - 1) * 2).unwrap();
            assert_eq!(
                super::row_coeff(&terms, last_slot),
                i64::try_from(len).unwrap()
            );
            assert_eq!(super::row_coeff(&terms, last_slot + 1), 0);
        }

        // 2. Doubleton equality substitution continuity across incident degree 15, 16, 17, 24.
        for deg in [15_usize, 16, 17, 24] {
            let mut b = problem::builder::Builder::new();
            let free_var = b
                .add_column(
                    problem::column::Column::sided(
                        problem::column::Side::Free,
                        problem::column::Side::Free,
                        problem::column::Integrality::Continuous,
                    )
                    .unwrap(),
                )
                .unwrap();
            let partner = b.add_continuous(0, 100).unwrap();
            let aux = b.add_binary().unwrap();
            // Doubleton equality: free_var - partner == 0 (incident to 1 + (deg - 1) = deg rows).
            b.add_linear_domain(
                vec![(free_var, 1), (partner, -1)],
                domain::Range::Equal(0),
                tag(0),
            )
            .unwrap();
            for row_i in 1..deg {
                b.add_linear_domain(
                    vec![(free_var, 1), (aux, i64::try_from(row_i).unwrap())],
                    domain::Range::AtLeast(1),
                    tag(u32::try_from(row_i).unwrap()),
                )
                .unwrap();
            }
            b.objective(vec![(partner, 1), (aux, 2)]).unwrap();
            let prob = b.build().unwrap();
            let mut clk = test_clock();
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
            assert!(
                reduce::substitute_equalities(&mut ws, space::Acceptance::Every, None, &mut clk)
                    .unwrap(),
                "doubleton equality substitution must succeed at deg={deg}"
            );
            assert!(
                ws.eliminated.get(free_var.slot()).copied().unwrap_or(false),
                "free_var must be eliminated at deg={deg}"
            );
        }

        // 3. Continuous slack folding continuity across defining row length 12, 13, 14, 20.
        for def_len in [12_usize, 13, 14, 20] {
            let mut b = problem::builder::Builder::new();
            let slack = b.add_continuous(0, 1_000).unwrap();
            let mut xs = Vec::with_capacity(def_len - 1);
            for _ in 0..(def_len - 1) {
                xs.push(b.add_binary().unwrap());
            }
            let mut def_terms = Vec::with_capacity(def_len);
            def_terms.push((slack, 1));
            for &x in &xs {
                def_terms.push((x, -2));
            }
            b.add_linear_domain(def_terms, domain::Range::AtLeast(0), tag(0))
                .unwrap();
            let x0 = *xs.first().unwrap();
            b.add_linear_domain(vec![(slack, 1), (x0, 1)], domain::Range::AtMost(10), tag(1))
                .unwrap();
            b.objective(
                std::iter::once((slack, 1))
                    .chain(xs.iter().map(|&x| (x, 1)))
                    .collect(),
            )
            .unwrap();
            let prob = b.build().unwrap();
            let mut clk = test_clock();
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
            assert!(
                reduce::substitute_equalities(&mut ws, space::Acceptance::Every, None, &mut clk)
                    .unwrap(),
                "slack folding must succeed at def_len={def_len}"
            );
            assert!(
                ws.eliminated.get(slack.slot()).copied().unwrap_or(false),
                "slack must be folded at def_len={def_len}"
            );
        }
    }

    fn ladder_workspace(k: usize, seed: u64) -> working::Working {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut state = seed;
        let mut next = |bound: u64| -> u64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % bound
        };
        let num_cols = 6 * k;
        let num_rows = 5 * k;
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..num_cols)
            .map(|_| b.add_integer(0, 3).unwrap())
            .collect();
        for r in 0..num_rows {
            let mut terms = Vec::new();
            for &col in &cols {
                if next(3) == 0 {
                    let coeff = match next(4) {
                        0 => -2,
                        1 => -1,
                        2 => 1,
                        _ => 2,
                    };
                    terms.push((col, coeff));
                }
            }
            if terms.is_empty() {
                continue;
            }
            let range = if r % 2 == 0 {
                domain::Range::Equal(1)
            } else {
                domain::Range::AtMost(4)
            };
            // Random sign patterns can make a row's range unreachable over the
            // column boxes; such rows are simply left out of the ladder model.
            if b.add_linear_domain(terms, range, tag(u32::try_from(r).unwrap()))
                .is_err()
            {
                continue;
            }
        }
        let prob = b.build().unwrap();
        let mut clk = test_clock();
        working::Working::from_problem(&prob, None, &mut clk).unwrap()
    }

    #[test]
    fn transposed_live_coefficients_match_per_row_scan_across_ladder() {
        for k in 1..=3_usize {
            let mut ws = ladder_workspace(k, 0x5eed_u64.wrapping_add(u64::try_from(k).unwrap()));
            if let Some(row) = ws.rows.get_mut(1) {
                row.live = false;
            }
            let n = ws.boxes.len();
            let mut clk = test_clock();
            let by_col = reduce::live_row_coefficients_by_column_metered(&ws, n, None, &mut clk);
            assert_eq!(by_col.len(), n);
            for idx in 0..n {
                let slot = u32::try_from(idx).unwrap();
                let inc = ws.row_inc.get(idx).cloned().unwrap_or_default();
                let scanned: Vec<(usize, i64)> = inc
                    .iter()
                    .filter_map(|&r| {
                        let row = ws.rows.get(r)?;
                        if !row.live {
                            return None;
                        }
                        row.terms
                            .iter()
                            .find(|&&(s, _)| s == slot)
                            .map(|&(_, a)| (r, a))
                    })
                    .collect();
                let entries = by_col.get(idx).unwrap();
                let looked_up: Vec<(usize, i64)> = inc
                    .iter()
                    .filter_map(|&r| {
                        let pos = entries.binary_search_by_key(&r, |&(row, _)| row).ok()?;
                        entries.get(pos).copied()
                    })
                    .collect();
                assert_eq!(scanned, looked_up, "k={k} col={idx}");
                assert!(
                    entries
                        .windows(2)
                        .all(|w| w.first().unwrap().0 < w.get(1).unwrap().0)
                );
            }
        }
    }

    #[test]
    fn live_degree_memo_matches_direct_count_and_invalidates_on_rewrite() {
        for k in 1..=3_usize {
            let mut ws = ladder_workspace(k, 0xdec0_u64.wrapping_add(u64::try_from(k).unwrap()));
            let n = ws.boxes.len();
            let mut memo = reduce::LiveDegreeMemo::new(n);
            for _ in 0..2 {
                for idx in 0..n {
                    let slot = u32::try_from(idx).unwrap();
                    assert_eq!(
                        memo.degree(&ws, idx, slot),
                        reduce::live_degree(&ws, idx, slot)
                    );
                }
            }
            for row in ws.rows.iter_mut().step_by(2) {
                row.live = false;
            }
            for idx in 0..n {
                memo.invalidate_col(idx);
            }
            for idx in 0..n {
                let slot = u32::try_from(idx).unwrap();
                assert_eq!(
                    memo.degree(&ws, idx, slot),
                    reduce::live_degree(&ws, idx, slot)
                );
            }
        }
    }
}
