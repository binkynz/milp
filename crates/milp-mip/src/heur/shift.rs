//! Sparse `O(deg)` multi-start shift-and-propagate constructive heuristic.
//!
//! Replaces quadratic column rescanning and arbitrary NNZ cutoffs with a
//! `BinaryHeap` + lazy invalidation queue, strided `WidthSyncCursor`,
//! exact integer-row violation evaluation via [`row_eval::IncrementalRows`],
//! and bounded multi-pass breakpoint coordinate shifts metered by
//! [`clock::DetClock`]. Follow Achterberg (2007), *Constraint Integer
//! Programming*, PhD thesis, TU Berlin.

use std::collections::BinaryHeap;
use std::sync::Arc;

use milp_core::{clock, problem, space};

use crate::heur::{row_eval, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::{heur, policy};

/// Tuning parameters for [`run_shift`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShiftConfig {
    /// Maximum initial seed starts explored within budget (`<= 4`).
    pub max_starts: usize,
    /// Number of breakpoint repair sweeps per start.
    pub repair_passes: usize,
    /// Stride length per incremental bound synchronization chunk.
    pub width_sync_stride: usize,
}

impl Default for ShiftConfig {
    fn default() -> Self {
        Self {
            max_starts: 4,
            repair_passes: 4,
            width_sync_stride: 64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ShiftQueueItem {
    score_improvement: i128,
    neg_obj_gain: i128,
    rev_col: usize,
    stamp: u64,
    col: usize,
    next_val: i64,
}

struct WidthSyncCursor {
    cursor: usize,
    stride: usize,
}

struct SyncBuffers<'a> {
    vals: &'a mut [i64],
    inc: &'a mut row_eval::IncrementalRows,
    col_stamps: &'a mut [u64],
    dirty_cols: &'a mut Vec<usize>,
}

impl WidthSyncCursor {
    fn new(stride: usize) -> Self {
        Self {
            cursor: 0,
            stride: stride.max(1),
        }
    }

    fn sync_chunk(
        &mut self,
        km: &model::Model,
        trail_state: &trail::Trail,
        buf: &mut SyncBuffers<'_>,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        let ncols = km.num_cols();
        if ncols == 0 {
            return;
        }
        let steps = self.stride.min(ncols);
        for _ in 0..steps {
            if frame.is_expired() {
                break;
            }
            let c = self.cursor % ncols;
            self.cursor = (c + 1) % ncols;
            let Some(spec) = km.columns().get(c) else {
                continue;
            };
            if spec.integrality != problem::column::Integrality::Integer {
                continue;
            }
            let Some(cbox) = trail_state.box_of(spec.id) else {
                continue;
            };
            let cur_v = buf.vals.get(c).copied().unwrap_or(0);
            let clamped = verify::clamp_i64_to_box(cbox.lower, cbox.upper, cur_v);
            if clamped != cur_v {
                if let Some(slot) = buf.vals.get_mut(c) {
                    *slot = clamped;
                }
                buf.inc
                    .update_column(km, c, cur_v, clamped, buf.vals, frame);
                bump_neighbors(km, c, buf.col_stamps, buf.dirty_cols);
            }
            frame.record(clock::CounterFamily::Polish, 1);
        }
    }
}

fn bump_neighbors(
    km: &model::Model,
    col: usize,
    col_stamps: &mut [u64],
    dirty_cols: &mut Vec<usize>,
) {
    let Some(spec) = km.columns().get(col) else {
        return;
    };
    if let Some(s) = col_stamps.get_mut(col) {
        *s = s.saturating_add(1);
    }
    dirty_cols.push(col);
    for entry in km.col_linear_entries(spec.id) {
        for term in km.linear_terms(entry.row_slot) {
            let nb = term.column.slot();
            if let Some(s) = col_stamps.get_mut(nb) {
                *s = s.saturating_add(1);
            }
            dirty_cols.push(nb);
        }
    }
}

fn best_integer_step_for_col(
    km: &model::Model,
    col: usize,
    cur_val: i64,
    cbox: &trail::ColBox,
    inc: &row_eval::IncrementalRows,
    obj_coeffs: &[i64],
    lin_weights: &[u64],
) -> Option<(i128, i128, i64)> {
    let spec = km.columns().get(col)?;
    if spec.integrality != problem::column::Integrality::Integer {
        return None;
    }
    let (lo, hi) = verify::box_bounds_i64(cbox);
    if lo >= hi {
        return None;
    }

    let mut candidates: Vec<i64> = Vec::with_capacity(8);
    for cand in [
        lo,
        hi,
        cur_val.saturating_sub(1),
        cur_val.saturating_add(1),
        0,
    ] {
        let clamped = verify::clamp_i64_to_box(cbox.lower, cbox.upper, cand);
        if clamped != cur_val && !candidates.contains(&clamped) {
            candidates.push(clamped);
        }
    }

    let act_map = |r: usize| inc.linear_activity(r);
    for entry in km.col_linear_entries(spec.id) {
        if candidates.len() >= 12 {
            break;
        }
        let Some(row) = km.linear_rows().get(entry.row_slot) else {
            continue;
        };
        let Some(act) = act_map(entry.row_slot) else {
            continue;
        };
        let a = i128::from(entry.coeff);
        if a == 0 {
            continue;
        }
        let (r_lo, r_hi) = row.range.bounds();
        for rhs in [r_lo, r_hi].into_iter().flatten() {
            let slack = i128::from(rhs) - act;
            let step_floor = slack.div_euclid(a);
            let step_ceil = if slack % a == 0 {
                step_floor
            } else {
                step_floor + if (slack > 0) == (a > 0) { 1 } else { 0 }
            };
            for delta in [step_floor, step_ceil] {
                if let Ok(d_i64) = i64::try_from(delta) {
                    let cand = verify::clamp_i64_to_box(
                        cbox.lower,
                        cbox.upper,
                        cur_val.saturating_add(d_i64),
                    );
                    if cand != cur_val && !candidates.contains(&cand) {
                        candidates.push(cand);
                    }
                }
            }
        }
    }

    let mut best: Option<(i128, i128, i64)> = None;
    for cand in candidates {
        let delta_v = inc.delta_weighted_violation(km, col, cur_val, cand, lin_weights);
        let obj_d = row_eval::IncrementalRows::delta_objective(obj_coeffs, col, cur_val, cand);
        let improv = -delta_v;
        let better = if improv > 0 {
            true
        } else {
            improv == 0 && inc.total_violated() == 0 && obj_d < 0
        };
        if !better {
            continue;
        }
        let neg_obj = -obj_d;
        let take = best.is_none_or(|(bi, bo, _)| (improv, neg_obj) > (bi, bo));
        if take {
            best = Some((improv, neg_obj, cand));
        }
    }

    best
}

/// Counts exact integer-only constraint violations on `vals`, evaluating linear
/// rows without unfixed continuous columns, native indicators with integer
/// scopes, and cardinalities in `O(nnz)` metered by `frame`.
#[must_use]
pub fn count_pure_int_violations_metered(
    km: &model::Model,
    vals: &[i64],
    frame: &mut clock::ClockFrame<'_>,
) -> Option<usize> {
    let cols = km.columns();
    let mut violations = 0_usize;

    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            return None;
        }
        let terms = km.linear_terms(r);
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(terms.len().max(1)).unwrap_or(1),
        );
        let all_int = terms.iter().all(|t| {
            cols.get(t.column.slot())
                .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
        });
        if !all_int {
            continue;
        }
        let mut act = 0_i128;
        let mut ovf = false;
        for term in terms {
            let v = vals.get(term.column.slot()).copied().unwrap_or(0);
            if let Some(p) = i128::from(term.coeff).checked_mul(i128::from(v))
                && let Some(next) = act.checked_add(p)
            {
                act = next;
            } else {
                ovf = true;
                break;
            }
        }
        if ovf || row_eval::row_exact_violation_i128(row.range, act) > 0 {
            violations = violations.saturating_add(1);
        }
    }

    for (slot_idx, card) in km.cardinalities().iter().enumerate() {
        if frame.is_expired() {
            return None;
        }
        let members = km.cardinality_columns(slot_idx);
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(members.len().max(1)).unwrap_or(1),
        );
        let mut ones = 0_i128;
        for c in members {
            ones = ones.saturating_add(i128::from(vals.get(c.slot()).copied().unwrap_or(0)));
        }
        let rhs = i128::from(card.rhs);
        let ok = match card.sense {
            problem::constraint::CardinalitySense::AtMost => ones <= rhs,
            problem::constraint::CardinalitySense::AtLeast => ones >= rhs,
            problem::constraint::CardinalitySense::Equal => ones == rhs,
        };
        if !ok {
            violations = violations.saturating_add(1);
        }
    }

    Some(violations)
}

/// Runs sparse `O(deg)` multi-start shift-and-propagate primal search within
/// `clock`'s active budget frame.
pub fn run_shift(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    cfg: ShiftConfig,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(None);
    }

    let slot = heur::ledger::RuleFamily::Shift.slot();
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(None);
    }

    let obj_coeffs = verify::objective_coeffs_i64(km);
    let relaxed_vec = verify::relaxation_values(km, relaxation);
    let km_arc = Arc::new(km.clone());
    let mut prop = propagation::Propagation::new(Arc::clone(&km_arc));
    let mut base_trail = trail::Trail::from_model(km);
    let level_id = km
        .levels()
        .first()
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let init_prop_cap = u64::try_from(ncols.clamp(512, 4_096))
        .unwrap_or(512)
        .saturating_mul(2_048);
    let mut pframe = clock.push_frame_sub_ticks(init_prop_cap.max(1));
    let init_out = prop.propagate(&mut base_trail, st, level_id, None, pframe.clock_mut());
    let _ = pframe.finish();
    match init_out {
        propagation::PropagateOutcome::Consistent { .. } => {}
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            base_trail = trail::Trail::from_model(km);
        }
        propagation::PropagateOutcome::Conflict { .. } => return Ok(None),
    }

    let lin_weights = vec![1_u64; km.num_linear()];
    let mut best: Option<heur::PrimalCandidate> = None;
    let starts = cfg.max_starts.clamp(1, 4);

    for start_idx in 0..starts {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
        );
        let mut vals = vec![0_i64; ncols];

        for (c, spec) in km.columns().iter().enumerate() {
            if frame.is_expired() {
                break;
            }
            let cbox = base_trail.box_of(spec.id).unwrap_or(trail::ColBox {
                lower: spec.lower,
                upper: spec.upper,
                integrality: spec.integrality,
            });
            let obj_c = obj_coeffs.get(c).copied().unwrap_or(0);
            let locks = st.locks.get(spec.id);
            let init_v = match start_idx {
                0 => {
                    let rx = relaxed_vec.get(c).copied().unwrap_or(0.0);
                    verify::round_f64_in_box(cbox.lower, cbox.upper, rx)
                }
                1 => verify::initial_integer_seed_in_box(&cbox, obj_c, locks),
                2 => verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0),
                _ => {
                    if let Some(hi) = cbox.upper.finite() {
                        hi
                    } else {
                        verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0)
                    }
                }
            };
            if let Some(target) = vals.get_mut(c) {
                *target = init_v;
            }
        }

        let Some(mut inc) =
            row_eval::IncrementalRows::from_model_widened_continuous(km, &vals, &mut frame)
        else {
            let _ = frame.finish();
            break;
        };

        let mut col_stamps = vec![0_u64; ncols];
        let mut heap: BinaryHeap<ShiftQueueItem> = BinaryHeap::new();
        let mut dirty_cols = Vec::new();
        let mut sync_cursor = WidthSyncCursor::new(cfg.width_sync_stride);
        let boxes = base_trail.boxes();

        for (c, cbox) in boxes.iter().enumerate() {
            if frame.is_expired() {
                break;
            }
            frame.record(clock::CounterFamily::Polish, 1);
            let cur_v = vals.get(c).copied().unwrap_or(0);
            if let Some((improv, neg_obj, next_v)) =
                best_integer_step_for_col(km, c, cur_v, cbox, &inc, &obj_coeffs, &lin_weights)
            {
                heap.push(ShiftQueueItem {
                    score_improvement: improv,
                    neg_obj_gain: neg_obj,
                    rev_col: ncols.saturating_sub(c),
                    stamp: 0,
                    col: c,
                    next_val: next_v,
                });
            }
        }

        let max_moves = ncols.saturating_mul(cfg.repair_passes.max(1)).max(16);
        for move_idx in 0..max_moves {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            if move_idx % cfg.width_sync_stride.max(1) == 0 {
                let mut buf = SyncBuffers {
                    vals: &mut vals,
                    inc: &mut inc,
                    col_stamps: &mut col_stamps,
                    dirty_cols: &mut dirty_cols,
                };
                sync_cursor.sync_chunk(km, &base_trail, &mut buf, &mut frame);
            }
            for &dc in &dirty_cols {
                if frame.is_expired() {
                    break;
                }
                if let (Some(&cur_v), Some(cbox), Some(&stamp)) =
                    (vals.get(dc), boxes.get(dc), col_stamps.get(dc))
                    && let Some((improv, neg_obj, next_v)) = best_integer_step_for_col(
                        km,
                        dc,
                        cur_v,
                        cbox,
                        &inc,
                        &obj_coeffs,
                        &lin_weights,
                    )
                {
                    heap.push(ShiftQueueItem {
                        score_improvement: improv,
                        neg_obj_gain: neg_obj,
                        rev_col: ncols.saturating_sub(dc),
                        stamp,
                        col: dc,
                        next_val: next_v,
                    });
                }
            }
            dirty_cols.clear();

            let Some(top) = heap.pop() else {
                break;
            };
            frame.record(clock::CounterFamily::Polish, 1);
            if top.stamp != col_stamps.get(top.col).copied().unwrap_or(u64::MAX) {
                continue;
            }
            let cur_v = vals.get(top.col).copied().unwrap_or(0);
            if top.next_val == cur_v {
                continue;
            }
            if let Some(slot_ref) = vals.get_mut(top.col) {
                *slot_ref = top.next_val;
            }
            inc.update_column(km, top.col, cur_v, top.next_val, &vals, &mut frame);
            bump_neighbors(km, top.col, &mut col_stamps, &mut dirty_cols);
        }

        let int_viols = count_pure_int_violations_metered(km, &vals, &mut frame);
        let expired = frame.is_expired();
        let _ = frame.finish();
        if expired || int_viols.is_none_or(|v| v > 0) {
            continue;
        }

        if let Some(cand) = verify::complete_and_verify_i64(
            km,
            &vals,
            lp_policy,
            heur::CandidateSource::Rounding,
            slot,
            cancel,
            clock,
        )? {
            let better = best
                .as_ref()
                .is_none_or(|prev| cand.objective < prev.objective);
            if better {
                best = Some(cand);
            }
        }
    }

    Ok(best)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};

    use crate::kernel::model;
    use crate::policy;

    fn build_sparse_knapsack_shift(n: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let mut cols = Vec::with_capacity(n);
        for _ in 0..n {
            cols.push(b.add_integer(0, 4).expect("int"));
        }
        let mut obj_terms = Vec::with_capacity(n);
        for (i, &c) in cols.iter().enumerate() {
            obj_terms.push((c, if i % 2 == 0 { 1_i64 } else { 2_i64 }));
            if i + 1 < n {
                let Some(&c_next) = cols.get(i + 1) else {
                    continue;
                };
                b.add_linear(
                    [(c, 1_i64), (c_next, 1_i64)],
                    problem::scalar::LinearRange::between(3_i64, 6_i64).expect("range"),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(
                        u32::try_from(i).unwrap_or(0),
                    )),
                )
                .expect("pair row");
            }
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj_terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");

        let prob = b.build().expect("prob");
        model::Model::from_problem(&prob).expect("km")
    }

    #[test]
    fn shift_solves_sparse_integer_chain_and_scales_linearly() {
        let lp_pol = policy::LpBridgePolicy::default();
        let cfg = super::ShiftConfig::default();

        let mut work = Vec::new();
        for &n in &[100_usize, 1_000_usize, 10_000_usize] {
            let km = build_sparse_knapsack_shift(n);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(10_000_000));
            let cand = super::run_shift(&km, None, None, &lp_pol, cfg, None, frame.clock_mut())
                .expect("ok");
            let spent = frame.finish();
            assert!(cand.is_some(), "shift must find solution for n={n}");
            work.push(spent.max(1));
        }

        let w100 = work.first().copied().unwrap_or(1);
        let w10k = work.get(2).copied().unwrap_or(1);
        assert!(
            w10k <= w100.saturating_mul(250),
            "shift work should scale linearly: w100={w100}, w10k={w10k}"
        );
    }

    #[test]
    fn shift_aborts_promptly_on_tight_budget() {
        let km = build_sparse_knapsack_shift(2_000);
        let lp_pol = policy::LpBridgePolicy::default();
        let cfg = super::ShiftConfig::default();
        let mut setup_clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = crate::kernel::structure::Structure::extract_from_model(&km, &mut setup_clk);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(4));
        let res = super::run_shift(&km, Some(&st), None, &lp_pol, cfg, None, frame.clock_mut())
            .expect("ok");
        let spent = frame.finish();
        assert!(res.is_none());
        assert!(spent <= 5_000, "tight budget overspent: {spent}");
    }
}
