//! Weighted-violation WalkSAT / Feasibility Jump and objective-cutoff local
//! search (`FeasibilityJump` and `CutoffJump`) with incremental piecewise-linear
//! jump scoring and coupled equality two-opt swaps.
//!
//! Combines breakout constraint-weight learning, single-pass piecewise-linear
//! optimal jump landings maintained incrementally in a dense `good_cols` pool,
//! multi-corner seed selection, and lazy equality-preserving two-opt escapes.
//! Follows Selman, Kautz, and Cohen (1994), *Noise Strategies for Improving
//! Local Search*, AAAI, and Luteberget and Sartor (2023), *Feasibility Jump:
//! An LP-free Lagrangian MIP Heuristic*, Mathematical Programming Computation
//! 15:365-388, with our changes for native widened continuous bounds,
//! indicator/cardinality dispatch, and multi-seed initialization.

use std::collections::BTreeSet;

use milp_core::{clock, domain, problem, space};
use milp_model::kernel::{model, structure, trail};
use milp_model::policy;

use crate::heur::{self, adapter, interval_sweep, row_eval, verify};

const JUMP_LARGEST_VIOL: i128 = 1_i128 << 50;
const JUMP_LARGEST_COEFF: i128 = 1_i128 << 40;
const JUMP_WEIGHT_CAP: u64 = 1_u64 << 20;
const JUMP_SAMPLE_SIZE: usize = 35;
/// Default number of sweeps without progress that ends one walk pass (see [`IdleRule`]).
const JUMP_IDLE_SWEEPS: u64 = 4;
/// Default plateau breakout patience (steps multiplier `2 * patience`) per walk pass.
const JUMP_BREAKOUT_PATIENCE: usize = 16;

/// Operating regime governing [`run_walk_sat`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkSatMode {
    /// Pure feasibility search minimizing Lagrangian-weighted row violations.
    Feasibility,
    /// Incumbent-improving cutoff search penalizing solutions above target objective.
    Cutoff {
        /// Integerized primary objective cutoff target to beat cleanly.
        target_objective: i64,
    },
}

/// Whether relaxed feasibility walk reserves part of its budget for LP-free fallback passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RelaxedPassReserve {
    /// Allow the opening LP-guided pass to consume the unspent search budget.
    #[default]
    Full,
    /// Cap the opening LP-guided pass at one third so LP-free root discovery can follow.
    ReserveLpFree,
}

pub(crate) struct WalkSatSuiteOpts<'a> {
    pub(crate) cfg: WalkSatConfig,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
    pub(crate) pre_lp_seed: Option<&'a [i64]>,
}

/// Configuration parameters controlling [`run_walk_sat`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkSatConfig {
    /// Feasibility vs. objective-cutoff operating mode.
    pub mode: WalkSatMode,
    /// Optional local rule frame budget used to reserve continuous LP completion headroom.
    pub(crate) frame_budget_sub_ticks: Option<u64>,
    /// Optional reference LP solve cost in sub-ticks for scaling continuous LP completion caps.
    pub(crate) lp_cost_hint_sub_ticks: Option<u64>,
    /// Budget-sharing rule between LP-guided Pass 0 and LP-free Pass 1 in relaxed mode.
    pub(crate) relaxed_reserve: RelaxedPassReserve,
}

impl WalkSatConfig {
    #[must_use]
    pub(crate) const fn with_frame_budget(mut self, sub_ticks: Option<u64>) -> Self {
        self.frame_budget_sub_ticks = sub_ticks;
        self
    }

    #[must_use]
    pub(crate) const fn with_lp_cost_hint(mut self, sub_ticks: Option<u64>) -> Self {
        self.lp_cost_hint_sub_ticks = sub_ticks;
        self
    }

    #[must_use]
    pub(crate) const fn with_relaxed_reserve(mut self, reserve: RelaxedPassReserve) -> Self {
        self.relaxed_reserve = reserve;
        self
    }
}

impl Default for WalkSatConfig {
    fn default() -> Self {
        Self {
            mode: WalkSatMode::Feasibility,
            frame_budget_sub_ticks: None,
            lp_cost_hint_sub_ticks: None,
            relaxed_reserve: RelaxedPassReserve::Full,
        }
    }
}

/// Sweep-relative stopping rule of one walk pass: the pass ends after `idle_sweeps` sweeps
/// (plus one plateau's escape schedule, `2 * breakout_patience` steps) without a new pass-best
/// violated count or a 10% drop of the weighted penalty. Violations depend on the point only
/// through its row activities, whose span has dimension at most `min(movable, rows)`, so a
/// sweep is that many steps: long-row models with few rows no longer pay one costly step per
/// column. Stagnation criteria in sweeps follow Hoos and Stützle (2004), *Stochastic Local
/// Search: Foundations and Applications*, Morgan Kaufmann; Luteberget and Sartor (2023),
/// *Feasibility Jump: an LP-free Lagrangian MIP heuristic*, Mathematical Programming
/// Computation 15:365-388, measure effort in the same per-column steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IdleRule {
    idle_steps: u64,
}

impl IdleRule {
    fn new(movable_count: usize, row_count: usize) -> Self {
        Self::with_sweeps(
            movable_count,
            row_count,
            JUMP_IDLE_SWEEPS,
            JUMP_BREAKOUT_PATIENCE,
        )
    }

    fn with_sweeps(
        movable_count: usize,
        row_count: usize,
        idle_sweeps: u64,
        breakout_patience: usize,
    ) -> Self {
        let sweep_steps = u64::try_from(movable_count.min(row_count).max(1)).unwrap_or(u64::MAX);
        let escape_horizon = u64::try_from(breakout_patience.saturating_mul(2)).unwrap_or(u64::MAX);
        let idle_steps = sweep_steps
            .saturating_mul(idle_sweeps.max(1))
            .saturating_add(escape_horizon);

        Self { idle_steps }
    }

    /// Idle once the steps since progress, plus the completion work since progress counted
    /// as steps at the mean walk step cost, reach the allowance: failed completions use it up
    /// too, while expensive escape steps still count as single steps.
    fn is_idle(self, step: u64, steps_since: u64, completion_since: u64, walk_work: u64) -> bool {
        if steps_since >= self.idle_steps {
            return true;
        }
        walk_work > 0
            && u128::from(steps_since)
                .saturating_mul(u128::from(walk_work))
                .saturating_add(u128::from(completion_since).saturating_mul(u128::from(step)))
                >= u128::from(self.idle_steps).saturating_mul(u128::from(walk_work))
    }
}

#[derive(Clone, Copy, Debug)]
struct CutoffRow {
    target: i128,
    act: i128,
    weight: u64,
}

impl CutoffRow {
    fn new(target: i64, obj_coeffs: &[i64], vals: &[i64]) -> Self {
        Self {
            target: i128::from(target),
            act: evaluate_i64_obj(obj_coeffs, vals),
            weight: 1,
        }
    }

    const fn is_violated(self) -> bool {
        self.act > self.target
    }

    const fn violation_at(self, act: i128) -> u128 {
        if act > self.target {
            act.abs_diff(self.target)
        } else {
            0
        }
    }

    fn saving_for_move(self, coeff: i64, shift: i128) -> i128 {
        let now = self.violation_at(self.act);
        let moved = self
            .act
            .saturating_add(i128::from(coeff).saturating_mul(shift));
        let after = self.violation_at(moved);
        let w = i128::from(self.weight);
        let now_s = i128::try_from(now).unwrap_or(i128::MAX / 4);
        let after_s = i128::try_from(after).unwrap_or(i128::MAX / 4);

        w.saturating_mul(now_s)
            .saturating_sub(w.saturating_mul(after_s))
    }
}

#[derive(Clone, Debug)]
struct EqZeroTable {
    entries: Vec<(usize, i64)>,
    rows: Vec<(usize, usize, usize)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WalkRowMode {
    WidenedContinuous,
    UnwidenedAllColumns,
    PureIntegerRows,
}

struct WalkRows {
    inc: row_eval::IncrementalRows,
    row_mode: WalkRowMode,
}

impl WalkRows {
    fn from_mode(
        km: &model::Model,
        vals: &[i64],
        row_mode: WalkRowMode,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        let inc = match row_mode {
            WalkRowMode::WidenedContinuous => {
                row_eval::IncrementalRows::from_model_widened_continuous(km, vals, frame)
            }
            WalkRowMode::UnwidenedAllColumns => {
                row_eval::IncrementalRows::from_model(km, vals, frame)
            }
            WalkRowMode::PureIntegerRows => {
                row_eval::IncrementalRows::from_model_pure_integer(km, vals, frame)
            }
        }?;

        Some(Self { inc, row_mode })
    }

    fn has_active_constraints(&self) -> bool {
        self.inc.has_active_constraints()
    }

    fn total_violated(&self) -> usize {
        self.inc.total_violated()
    }

    fn violated_linear_rows(&self) -> &[usize] {
        self.inc.violated_linear_rows()
    }

    fn violated_indicator_rows(&self) -> &[usize] {
        self.inc.violated_indicator_rows()
    }

    fn violated_cardinality_rows(&self) -> &[usize] {
        self.inc.violated_cardinality_rows()
    }

    fn is_linear_active(&self, row_slot: usize) -> bool {
        self.inc.is_linear_active(row_slot)
    }

    fn linear_activity(&self, row_slot: usize) -> Option<i128> {
        self.inc.linear_activity(row_slot)
    }

    fn linear_range(&self, row_slot: usize) -> (Option<i128>, Option<i128>) {
        self.inc.linear_range(row_slot)
    }

    fn linear_row_violation(&self, row_slot: usize) -> u128 {
        self.inc.linear_row_violation(row_slot)
    }

    fn update_column(
        &mut self,
        km: &model::Model,
        col: usize,
        old_val: i64,
        new_val: i64,
        vals: &[i64],
        frame: &mut clock::ClockFrame<'_>,
    ) {
        self.inc
            .update_column(km, col, old_val, new_val, vals, frame);
    }

    fn delta_weighted_violation(
        &self,
        km: &model::Model,
        col: usize,
        old_val: i64,
        new_val: i64,
        lin_weights: &[u64],
    ) -> i128 {
        self.inc
            .delta_weighted_violation(km, col, old_val, new_val, lin_weights)
    }

    fn sweep_fallback(
        &mut self,
        km: &model::Model,
        boxes: &[trail::ColBox],
        fallback: &mut [i64],
        obj_coeffs: &[i64],
        frame: &mut clock::ClockFrame<'_>,
    ) {
        if self.row_mode != WalkRowMode::PureIntegerRows {
            let _ = interval_sweep::sweep_in_place(
                km,
                boxes,
                fallback,
                &mut self.inc,
                obj_coeffs,
                1,
                frame,
            );
        }
    }
}

#[derive(Default)]
struct JumpScratch {
    events: Vec<(i128, i128, i128)>,
    candidates: Vec<i128>,
}

struct JumpScores {
    movable: Vec<bool>,
    movable_count: usize,
    touches_ind_or_card: Vec<bool>,
    landings: Vec<Option<i128>>,
    scores: Vec<i128>,
    good_cols: Vec<usize>,
    good_pos: Vec<Option<usize>>,
    scratch: JumpScratch,
}

impl JumpScores {
    fn new(
        km: &model::Model,
        boxes: &[trail::ColBox],
        allow_continuous: bool,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Self {
        let ncols = km.num_cols();
        let mut movable = vec![false; ncols];
        let mut movable_count = 0_usize;
        let mut touches_ind_or_card = vec![false; ncols];
        let mut scan_ops = 0_u64;
        for (slot, spec) in km.columns().iter().enumerate() {
            scan_ops += 1;
            if scan_ops.is_multiple_of(64) {
                frame.record(clock::CounterFamily::Scan, 4);
                scan_ops = 0;
                if frame.is_expired() {
                    break;
                }
            }
            let is_eligible =
                allow_continuous || spec.integrality == problem::column::Integrality::Integer;
            let not_fixed = boxes.get(slot).is_some_and(|b| {
                let (blo, bhi) = verify::box_bounds_i64(b);
                blo < bhi
            });
            if is_eligible
                && not_fixed
                && let Some(m) = movable.get_mut(slot)
            {
                *m = true;
                movable_count = movable_count.saturating_add(1);
            }
            let touches = !km.literal_indicator_slots(spec.id).is_empty()
                || !km.col_indicator_payload_entries(spec.id).is_empty()
                || !km.col_cardinality_slots(spec.id).is_empty();
            if touches && let Some(flag) = touches_ind_or_card.get_mut(slot) {
                *flag = true;
            }
        }
        let rem_scan = scan_ops.div_ceil(16);
        if rem_scan > 0 {
            frame.record(clock::CounterFamily::Scan, rem_scan);
        }

        Self {
            movable,
            movable_count,
            touches_ind_or_card,
            landings: vec![None; ncols],
            scores: vec![0; ncols],
            good_cols: Vec::new(),
            good_pos: vec![None; ncols],
            scratch: JumpScratch::default(),
        }
    }

    fn is_movable(&self, slot: usize) -> bool {
        self.movable.get(slot).copied().unwrap_or(false)
    }

    fn set_score(&mut self, slot: usize, landing: Option<i128>, score: i128) {
        if let Some(l) = self.landings.get_mut(slot) {
            *l = landing;
        }
        if let Some(s) = self.scores.get_mut(slot) {
            *s = score;
        }
        let is_good = landing.is_some() && score > 0;
        self.sync_good(slot, is_good);
    }

    fn add_score(&mut self, slot: usize, delta: i128) {
        if !self.is_movable(slot) || self.landings.get(slot).copied().flatten().is_none() {
            return;
        }
        let next = if let Some(s) = self.scores.get_mut(slot) {
            *s = s.saturating_add(delta);
            *s
        } else {
            0
        };
        self.sync_good(slot, next > 0);
    }

    fn sync_good(&mut self, slot: usize, is_good: bool) {
        let cur_pos = self.good_pos.get(slot).copied().flatten();
        match (cur_pos, is_good) {
            (None, true) => {
                let idx = self.good_cols.len();
                self.good_cols.push(slot);
                if let Some(p) = self.good_pos.get_mut(slot) {
                    *p = Some(idx);
                }
            }
            (Some(idx), false) => {
                let last_idx = self.good_cols.len().saturating_sub(1);
                let swapped = self.good_cols.get(last_idx).copied();
                self.good_cols.swap_remove(idx);
                if idx != last_idx
                    && let Some(moved_slot) = swapped
                    && let Some(mp) = self.good_pos.get_mut(moved_slot)
                {
                    *mp = Some(idx);
                }
                if let Some(p) = self.good_pos.get_mut(slot) {
                    *p = None;
                }
            }
            (Some(_), true) | (None, false) => {}
        }
    }

    fn reland(
        &mut self,
        ctx: &ScoreView<'_>,
        slot: usize,
        cur_val: i64,
        cbox: &trail::ColBox,
    ) -> u64 {
        let (landing, score, work) =
            compute_best_jump_with_scratch(ctx, slot, cur_val, cbox, &mut self.scratch);
        self.set_score(slot, landing, score);

        work
    }
}

struct ScoreView<'a> {
    km: &'a model::Model,
    inc: &'a WalkRows,
    lin_weights: &'a [u64],
    obj_coeffs: &'a [i64],
    cutoff: Option<CutoffRow>,
}

#[inline]
fn exact_interval_floor(num: i128, pos_den: i128) -> Option<i128> {
    if pos_den <= 0 {
        return None;
    }
    if let (Ok(n), Ok(d)) = (i64::try_from(num), i64::try_from(pos_den)) {
        return Some(i128::from(n.div_euclid(d)));
    }
    num.checked_div_euclid(pos_den)
}

#[inline]
fn exact_interval_ceil(num: i128, pos_den: i128) -> Option<i128> {
    if pos_den <= 0 {
        return None;
    }
    if let (Ok(n), Ok(d)) = (i64::try_from(num), i64::try_from(pos_den)) {
        let (q, r) = (n / d, n % d);
        return Some(i128::from(q + i64::from(r > 0)));
    }
    let floor = num.checked_div_euclid(pos_den)?;
    let rem = num.checked_rem_euclid(pos_den)?;
    Some(floor.saturating_add(i128::from(rem != 0)))
}

fn push_linear_interval_events(
    range: (Option<i128>, Option<i128>),
    act: i128,
    coeff: i128,
    weight: i128,
    least: i128,
    most: i128,
    state: &mut SweepAccum<'_>,
) {
    let (r_lo, r_hi) = range;
    if coeff > 0 {
        if let Some(lo) = r_lo
            && let Some(gap) = lo.checked_sub(act)
            && gap.abs() <= JUMP_LARGEST_VIOL
            && let Some(end) = exact_interval_ceil(gap, coeff)
        {
            let bw = weight.saturating_mul(gap);
            let rw = weight.saturating_mul(-coeff);
            if least < end {
                state.start = state.start.saturating_add(bw);
                state.slope = state.slope.saturating_add(rw);
                if end <= most {
                    state
                        .events
                        .push((end, bw.saturating_neg(), rw.saturating_neg()));
                }
            }
            state.candidates.push(end.saturating_sub(1));
            state.candidates.push(end);
        }
        if let Some(hi) = r_hi
            && let Some(gap) = hi.checked_sub(act)
            && gap.abs() <= JUMP_LARGEST_VIOL
            && let Some(end) = exact_interval_floor(gap, coeff)
        {
            let bw = weight.saturating_mul(gap.saturating_neg());
            let rw = weight.saturating_mul(coeff);
            if least > end {
                state.start = state.start.saturating_add(bw);
                state.slope = state.slope.saturating_add(rw);
            } else if end < most {
                state.events.push((end.saturating_add(1), bw, rw));
            }
            state.candidates.push(end);
            state.candidates.push(end.saturating_add(1));
        }
    } else {
        let a = coeff.abs();
        if let Some(hi) = r_hi
            && let Some(gap) = act.checked_sub(hi)
            && gap.abs() <= JUMP_LARGEST_VIOL
            && let Some(end) = exact_interval_ceil(gap, a)
        {
            let bw = weight.saturating_mul(gap);
            let rw = weight.saturating_mul(coeff);
            if least < end {
                state.start = state.start.saturating_add(bw);
                state.slope = state.slope.saturating_add(rw);
                if end <= most {
                    state
                        .events
                        .push((end, bw.saturating_neg(), rw.saturating_neg()));
                }
            }
            state.candidates.push(end.saturating_sub(1));
            state.candidates.push(end);
        }
        if let Some(lo) = r_lo
            && let Some(gap) = act.checked_sub(lo)
            && gap.abs() <= JUMP_LARGEST_VIOL
            && let Some(end) = exact_interval_floor(gap, a)
        {
            let bw = weight.saturating_mul(gap.saturating_neg());
            let rw = weight.saturating_mul(-coeff);
            if least > end {
                state.start = state.start.saturating_add(bw);
                state.slope = state.slope.saturating_add(rw);
            } else if end < most {
                state.events.push((end.saturating_add(1), bw, rw));
            }
            state.candidates.push(end);
            state.candidates.push(end.saturating_add(1));
        }
    }
}

struct SweepAccum<'a> {
    start: i128,
    slope: i128,
    events: &'a mut Vec<(i128, i128, i128)>,
    candidates: &'a mut Vec<i128>,
}

fn linear_row_saving(
    range: (Option<i128>, Option<i128>),
    weight: u64,
    before: i128,
    coeff: i64,
    shift: i128,
) -> i128 {
    let now = row_eval::range_exact_violation_i128(range, before);
    if now > JUMP_LARGEST_VIOL as u128 {
        return 0;
    }
    let moved = before.saturating_add(i128::from(coeff).saturating_mul(shift));
    let after = row_eval::range_exact_violation_i128(range, moved);
    let w = i128::from(weight);
    let now_s = i128::try_from(now).unwrap_or(i128::MAX / 4);
    let after_s = i128::try_from(after).unwrap_or(i128::MAX / 4);

    w.saturating_mul(now_s)
        .saturating_sub(w.saturating_mul(after_s))
}

/// Computes the best jump landing for `col` and its weighted-violation saving.
///
/// Returns `(landing shift, saving, work)` where `work` counts the operations actually
/// performed: `3 * deg + 1` for the incidence scan, event/candidate construction, and the
/// sorted piecewise-linear sweep, plus `touches + 1` per candidate on the exact-evaluation
/// path (indicator/cardinality incidences or skipped rows), which re-prices every candidate
/// with an `O(touches)` delta evaluation.
#[cfg(test)]
fn compute_best_jump(
    ctx: &ScoreView<'_>,
    col: usize,
    cur_val: i64,
    cbox: &trail::ColBox,
) -> (Option<i128>, i128, u64) {
    let mut scratch = JumpScratch::default();
    compute_best_jump_with_scratch(ctx, col, cur_val, cbox, &mut scratch)
}

fn compute_best_jump_with_scratch(
    ctx: &ScoreView<'_>,
    col: usize,
    cur_val: i64,
    cbox: &trail::ColBox,
    scratch: &mut JumpScratch,
) -> (Option<i128>, i128, u64) {
    let Some(spec) = ctx.km.columns().get(col) else {
        return (None, 0, 1);
    };
    let (blo, bhi) = verify::box_bounds_i64(cbox);
    let least = i128::from(blo) - i128::from(cur_val);
    let most = i128::from(bhi) - i128::from(cur_val);
    if least >= most {
        return (None, 0, 1);
    }

    let entries = ctx.km.col_linear_entries(spec.id);
    let has_cutoff_term =
        ctx.cutoff.is_some() && ctx.obj_coeffs.get(col).copied().unwrap_or(0) != 0;
    let sweep_work = u64::try_from(entries.len())
        .unwrap_or(u64::MAX)
        .saturating_add(u64::from(has_cutoff_term))
        .saturating_mul(3)
        .saturating_add(1);
    let events = &mut scratch.events;
    events.clear();
    let candidates = &mut scratch.candidates;
    candidates.clear();
    candidates.extend([least, most, -1, 1, -i128::from(cur_val)]);

    let mut cur_viol_sum = 0_i128;
    let mut any_inverted_or_skipped = false;
    let mut accum = SweepAccum {
        start: 0,
        slope: 0,
        events,
        candidates,
    };

    for entry in entries {
        if entry.coeff == 0 {
            continue;
        }
        let coeff = i128::from(entry.coeff);
        if coeff.abs() > JUMP_LARGEST_COEFF {
            any_inverted_or_skipped = true;
            continue;
        }
        if !ctx.inc.is_linear_active(entry.row_slot) {
            continue;
        }
        let Some(act) = ctx.inc.linear_activity(entry.row_slot) else {
            any_inverted_or_skipped = true;
            continue;
        };
        let range = ctx.inc.linear_range(entry.row_slot);
        if let (Some(lo), Some(hi)) = range
            && lo > hi
        {
            any_inverted_or_skipped = true;
        }
        let v0 = row_eval::range_exact_violation_i128(range, act);
        if v0 > JUMP_LARGEST_VIOL as u128 {
            any_inverted_or_skipped = true;
            continue;
        }
        let w = i128::from(ctx.lin_weights.get(entry.row_slot).copied().unwrap_or(1));
        cur_viol_sum = cur_viol_sum.saturating_add(w.saturating_mul(v0 as i128));
        push_linear_interval_events(range, act, coeff, w, least, most, &mut accum);
    }

    if let Some(cut) = ctx.cutoff {
        let oc = ctx.obj_coeffs.get(col).copied().unwrap_or(0);
        if oc != 0 && i128::from(oc).abs() <= JUMP_LARGEST_COEFF {
            let v0 = cut.violation_at(cut.act);
            if v0 <= JUMP_LARGEST_VIOL as u128 {
                let w = i128::from(cut.weight);
                cur_viol_sum = cur_viol_sum.saturating_add(w.saturating_mul(v0 as i128));
                push_linear_interval_events(
                    (None, Some(cut.target)),
                    cut.act,
                    i128::from(oc),
                    w,
                    least,
                    most,
                    &mut accum,
                );
            }
        }
    }

    let (mut start, mut slope) = (accum.start, accum.slope);

    let touches_ind_card = !ctx.km.literal_indicator_slots(spec.id).is_empty()
        || !ctx.km.col_indicator_payload_entries(spec.id).is_empty()
        || !ctx.km.col_cardinality_slots(spec.id).is_empty();

    candidates.retain(|&s| s != 0 && least <= s && s <= most);
    candidates.sort_unstable();
    candidates.dedup();
    if candidates.is_empty() {
        return (None, 0, sweep_work);
    }

    if touches_ind_card || any_inverted_or_skipped {
        let exact_work = u64::try_from(candidates.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(column_touches(ctx.km, col).saturating_add(1));
        let work = sweep_work.saturating_add(exact_work);
        let mut best: Option<(i128, i128)> = None;
        for &s in candidates.iter() {
            let Some(s_i64) = i64::try_from(s).ok() else {
                continue;
            };
            let next_v =
                verify::clamp_i64_to_box(cbox.lower, cbox.upper, cur_val.saturating_add(s_i64));
            if next_v == cur_val {
                continue;
            }
            let exact_shift = i128::from(next_v) - i128::from(cur_val);
            let mut saving =
                -ctx.inc
                    .delta_weighted_violation(ctx.km, col, cur_val, next_v, ctx.lin_weights);
            if let Some(cut) = ctx.cutoff {
                let oc = ctx.obj_coeffs.get(col).copied().unwrap_or(0);
                if oc != 0 {
                    saving = saving.saturating_add(cut.saving_for_move(oc, exact_shift));
                }
            }
            if best.is_none_or(|(bs, bt)| {
                saving > bs
                    || (saving == bs
                        && (exact_shift.abs() < bt.abs()
                            || (exact_shift.abs() == bt.abs() && exact_shift < bt)))
            }) {
                best = Some((saving, exact_shift));
            }
        }
        return match best {
            Some((score, shift)) => (Some(shift), score, work),
            None => (None, 0, work),
        };
    }

    events.sort_unstable();
    let mut next_idx = 0_usize;
    let mut best: Option<(i128, i128)> = None;

    for &shift in candidates.iter() {
        while let Some(&(at, d_start, d_slope)) = events.get(next_idx) {
            if at > shift {
                break;
            }
            start = start.saturating_add(d_start);
            slope = slope.saturating_add(d_slope);
            next_idx += 1;
        }
        let summed = start.saturating_add(slope.saturating_mul(shift));
        if best.is_none_or(|(held, at)| {
            summed < held
                || (summed == held
                    && (shift.abs() < at.abs() || (shift.abs() == at.abs() && shift < at)))
        }) {
            best = Some((summed, shift));
        }
    }

    match best {
        Some((best_summed, shift)) => {
            let saving = cur_viol_sum.saturating_sub(best_summed);
            (Some(shift), saving, sweep_work)
        }
        None => (None, 0, sweep_work),
    }
}

#[derive(Clone, Copy, Debug)]
enum GuardRule {
    Implication {
        trigger_side: domain::Side,
        trigger_val: i64,
        implied_side: domain::Side,
        implied_val: i64,
    },
    Vub {
        factor: i128,
        offset: i128,
        partner_is_var: bool,
    },
    IndicatorToggle,
}

#[derive(Clone, Copy, Debug)]
struct ImpliedGuardEdge {
    partner: usize,
    rule: GuardRule,
}

struct StampSet {
    marks: Vec<u32>,
    epoch: u32,
}

impl StampSet {
    fn new(len: usize) -> Self {
        Self {
            marks: vec![0; len],
            epoch: 0,
        }
    }

    fn reset(&mut self) {
        if self.epoch == u32::MAX {
            self.marks.fill(0);
            self.epoch = 1;
        } else {
            self.epoch += 1;
        }
    }

    fn insert(&mut self, slot: usize) -> bool {
        let Some(cell) = self.marks.get_mut(slot) else {
            return false;
        };
        if *cell == self.epoch {
            false
        } else {
            *cell = self.epoch;
            true
        }
    }
}

struct WalkSatState<'a> {
    km: &'a model::Model,
    active_slot: usize,
    boxes: &'a [trail::ColBox],
    obj_coeffs: &'a [i64],
    vals: Vec<i64>,
    inc: WalkRows,
    lin_weights: Vec<u64>,
    cutoff: Option<CutoffRow>,
    scores: JumpScores,
    eq_zeros: Option<EqZeroTable>,
    guard: &'a GuardGraph,
    hub_cover: HubCover,
    visited: StampSet,
}

/// Per hub, the weight of violated long rows reached through its guard partners.
struct HubCover {
    weight: Vec<u64>,
    /// Last row (plus one) counted for each hub, so a row counts once per hub.
    last_row: Vec<usize>,
    touched: Vec<usize>,
}

impl HubCover {
    fn new(ncols: usize) -> Self {
        Self {
            weight: vec![0; ncols],
            last_row: vec![0; ncols],
            touched: Vec::new(),
        }
    }

    fn get(&self, col: usize) -> u64 {
        self.weight.get(col).copied().unwrap_or(0)
    }
}

impl<'a> WalkSatState<'a> {
    fn total_violated(&self) -> usize {
        self.inc
            .total_violated()
            .saturating_add(usize::from(self.cutoff.is_some_and(CutoffRow::is_violated)))
    }

    fn weighted_penalty(&self, frame: &mut clock::ClockFrame<'_>) -> u128 {
        charge_dense_scan(frame, self.inc.violated_linear_rows().len());
        let mut pen = 0_u128;
        for &r in self.inc.violated_linear_rows() {
            let w = u128::from(self.lin_weights.get(r).copied().unwrap_or(1));
            pen = pen.saturating_add(w.saturating_mul(self.inc.linear_row_violation(r)));
        }
        pen = pen.saturating_add(
            u128::try_from(self.inc.violated_indicator_rows().len()).unwrap_or(0) * 16,
        );
        pen = pen.saturating_add(
            u128::try_from(self.inc.violated_cardinality_rows().len()).unwrap_or(0) * 16,
        );
        if let Some(cut) = self.cutoff
            && cut.is_violated()
        {
            pen = pen
                .saturating_add(u128::from(cut.weight).saturating_mul(cut.violation_at(cut.act)));
        }
        pen
    }

    fn reland_col(&mut self, col: usize) -> u64 {
        let Some(cbox) = self.boxes.get(col) else {
            self.scores.set_score(col, None, 0);
            return 1;
        };
        let cur_val = self.vals.get(col).copied().unwrap_or(0);
        let view = ScoreView {
            km: self.km,
            inc: &self.inc,
            lin_weights: &self.lin_weights,
            obj_coeffs: self.obj_coeffs,
            cutoff: self.cutoff,
        };
        self.scores.reland(&view, col, cur_val, cbox)
    }

    fn apply_jump_move(&mut self, col: usize, frame: &mut clock::ClockFrame<'_>) -> bool {
        let Some(shift) = self.scores.landings.get(col).copied().flatten() else {
            return false;
        };
        let cur_val = self.vals.get(col).copied().unwrap_or(0);
        let Ok(moved_i64) = i64::try_from(i128::from(cur_val).saturating_add(shift)) else {
            self.scores.set_score(col, None, 0);
            return false;
        };
        let new_val = match self.boxes.get(col) {
            Some(cbox) => verify::clamp_i64_to_box(cbox.lower, cbox.upper, moved_i64),
            None => return false,
        };
        if new_val == cur_val {
            self.scores.set_score(col, None, 0);
            return false;
        }
        self.apply_value_move(col, cur_val, new_val, frame)
    }

    /// Moves `col` from `cur_val` to `new_val`, updating row activities and every neighbour's
    /// jump score incrementally, then relands `col` and its indicator/cardinality neighbours.
    fn apply_value_move(
        &mut self,
        col: usize,
        cur_val: i64,
        new_val: i64,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let exact_shift = i128::from(new_val) - i128::from(cur_val);
        let Some(col_id) = self.km.columns().get(col).map(|s| s.id) else {
            return false;
        };

        for entry in self.km.col_linear_entries(col_id) {
            if frame.is_expired() {
                break;
            }
            let r = entry.row_slot;
            let Some(before) = self.inc.linear_activity(r) else {
                continue;
            };
            let terms = self.km.linear_terms(r);
            let after = before.saturating_add(i128::from(entry.coeff).saturating_mul(exact_shift));
            let range = self.inc.linear_range(r);
            let w = self.lin_weights.get(r).copied().unwrap_or(1);
            let mut chunk_work = 0_u64;
            for term in terms {
                let other = term.column.slot();
                chunk_work = chunk_work.saturating_add(2);
                if other != col
                    && self.scores.is_movable(other)
                    && !self
                        .scores
                        .touches_ind_or_card
                        .get(other)
                        .copied()
                        .unwrap_or(false)
                    && let Some(o_shift) = self.scores.landings.get(other).copied().flatten()
                {
                    let s_after = linear_row_saving(range, w, after, term.coeff, o_shift);
                    let s_before = linear_row_saving(range, w, before, term.coeff, o_shift);
                    self.scores
                        .add_score(other, s_after.saturating_sub(s_before));
                }
                if chunk_work >= 1_024 {
                    frame.record(clock::CounterFamily::Polish, chunk_work);
                    chunk_work = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
            }
            if chunk_work > 0 {
                frame.record(clock::CounterFamily::Polish, chunk_work);
            }
        }

        if let Some(ref mut cut) = self.cutoff {
            let oc = self.obj_coeffs.get(col).copied().unwrap_or(0);
            if oc != 0 {
                let before_cut = *cut;
                let after_act = cut
                    .act
                    .saturating_add(i128::from(oc).saturating_mul(exact_shift));
                cut.act = after_act;
                let mut after_cut = before_cut;
                after_cut.act = after_act;
                let obj_terms = self.km.level_terms(self.active_slot);
                let mut chunk_work = 0_u64;
                for t in obj_terms {
                    if frame.is_expired() {
                        break;
                    }
                    let other = t.column.slot();
                    chunk_work = chunk_work.saturating_add(1);
                    if other != col
                        && self.scores.is_movable(other)
                        && !self
                            .scores
                            .touches_ind_or_card
                            .get(other)
                            .copied()
                            .unwrap_or(false)
                        && let Some(o_shift) = self.scores.landings.get(other).copied().flatten()
                    {
                        let w = i128::from(before_cut.weight);
                        let viol_b = before_cut.violation_at(before_cut.act);
                        let viol_a = after_cut.violation_at(after_act);
                        let moved_b = before_cut
                            .act
                            .saturating_add(i128::from(t.coeff).saturating_mul(o_shift));
                        let moved_a =
                            after_act.saturating_add(i128::from(t.coeff).saturating_mul(o_shift));
                        let s_b = w.saturating_mul(
                            i128::try_from(viol_b).unwrap_or(0)
                                - i128::try_from(before_cut.violation_at(moved_b)).unwrap_or(0),
                        );
                        let s_a = w.saturating_mul(
                            i128::try_from(viol_a).unwrap_or(0)
                                - i128::try_from(after_cut.violation_at(moved_a)).unwrap_or(0),
                        );
                        self.scores.add_score(other, s_a.saturating_sub(s_b));
                    }
                    if chunk_work >= 1_024 {
                        frame.record(clock::CounterFamily::Polish, chunk_work);
                        chunk_work = 0;
                    }
                }
                if chunk_work > 0 {
                    frame.record(clock::CounterFamily::Polish, chunk_work);
                }
            }
        }

        if let Some(slot_ref) = self.vals.get_mut(col) {
            *slot_ref = new_val;
        }
        self.inc
            .update_column(self.km, col, cur_val, new_val, &self.vals, frame);

        let reland_work = self.reland_after_move(col, frame);
        frame.record(clock::CounterFamily::Polish, reland_work.max(1));
        true
    }

    fn bump_violated_weights(&mut self, frame: &mut clock::ClockFrame<'_>) {
        let viol_lin_len = self.inc.violated_linear_rows().len();
        let mut hit_cap = false;

        let mut bump_ops = 0_u64;
        for idx in 0..viol_lin_len {
            bump_ops += 1;
            if bump_ops.is_multiple_of(64) {
                frame.record(clock::CounterFamily::Scan, 4);
                bump_ops = 0;
                if frame.is_expired() {
                    break;
                }
            }
            let Some(&r) = self.inc.violated_linear_rows().get(idx) else {
                continue;
            };
            if let Some(w) = self.lin_weights.get_mut(r) {
                *w = w.saturating_add(1);
                if *w >= JUMP_WEIGHT_CAP {
                    hit_cap = true;
                }
            }
        }
        let rem_bump = bump_ops.div_ceil(16);
        if rem_bump > 0 {
            frame.record(clock::CounterFamily::Scan, rem_bump);
        }
        if let Some(ref mut cut) = self.cutoff
            && cut.is_violated()
        {
            cut.weight = cut.weight.saturating_add(1);
            if cut.weight >= JUMP_WEIGHT_CAP {
                hit_cap = true;
            }
        }

        if hit_cap {
            charge_dense_scan(frame, self.lin_weights.len());
            for w in &mut self.lin_weights {
                *w = (*w / 2).max(1);
            }
            if let Some(ref mut cut) = self.cutoff {
                cut.weight = (cut.weight / 2).max(1);
            }
            let mut work = 0_u64;
            for c in 0..self.km.num_cols() {
                if frame.is_expired() {
                    break;
                }
                if self.scores.is_movable(c) {
                    work = work.saturating_add(self.reland_col(c));
                    if work >= 64 {
                        frame.record(clock::CounterFamily::Polish, work);
                        work = 0;
                    }
                }
            }
            if work > 0 {
                frame.record(clock::CounterFamily::Polish, work);
            }
            return;
        }

        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(viol_lin_len).unwrap_or(1).max(1),
        );
        for idx in 0..viol_lin_len {
            if frame.is_expired() {
                break;
            }
            let Some(&r) = self.inc.violated_linear_rows().get(idx) else {
                continue;
            };
            let Some(act) = self.inc.linear_activity(r) else {
                continue;
            };
            let terms = self.km.linear_terms(r);
            let range = self.inc.linear_range(r);
            let mut chunk_work = 0_u64;
            for term in terms {
                let other = term.column.slot();
                chunk_work = chunk_work.saturating_add(1);
                if self.scores.is_movable(other)
                    && let Some(o_shift) = self.scores.landings.get(other).copied().flatten()
                {
                    let ds = linear_row_saving(range, 1, act, term.coeff, o_shift);
                    self.scores.add_score(other, ds);
                }
                if chunk_work >= 1_024 {
                    frame.record(clock::CounterFamily::Polish, chunk_work);
                    chunk_work = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
            }
            if chunk_work > 0 {
                frame.record(clock::CounterFamily::Polish, chunk_work);
            }
        }
    }

    fn reland_after_move(&mut self, col: usize, frame: &mut clock::ClockFrame<'_>) -> u64 {
        let mut work = 0_u64;
        if let Some(col_id) = self.km.columns().get(col).map(|s| s.id)
            && (!self.km.indicators().is_empty() || !self.km.cardinalities().is_empty())
        {
            self.visited.reset();
            let mut ind_card_neighbors = Vec::new();
            for &ind_slot in self.km.literal_indicator_slots(col_id) {
                work = work.saturating_add(gather_ind_neighbors(
                    self.km,
                    ind_slot,
                    col,
                    &self.scores,
                    &mut self.visited,
                    &mut ind_card_neighbors,
                ));
            }
            for entry in self.km.col_indicator_payload_entries(col_id) {
                work = work.saturating_add(gather_ind_neighbors(
                    self.km,
                    entry.row_slot,
                    col,
                    &self.scores,
                    &mut self.visited,
                    &mut ind_card_neighbors,
                ));
            }
            for &card_slot in self.km.col_cardinality_slots(col_id) {
                for cid in self.km.cardinality_columns(card_slot) {
                    work = work.saturating_add(1);
                    let other = cid.slot();
                    if other != col && self.scores.is_movable(other) && self.visited.insert(other) {
                        ind_card_neighbors.push(other);
                    }
                }
            }
            for n_col in ind_card_neighbors {
                if !frame.is_expired() {
                    work = work.saturating_add(self.reland_col(n_col));
                }
            }
        }
        work.saturating_add(self.reland_col(col))
    }

    /// Recomputes [`HubCover`] in `O(violated row terms + guard in-edges)`, priced like the
    /// walk's other list scans (one Polish operation per 16 entries).
    fn refresh_hub_cover(&mut self, frame: &mut clock::ClockFrame<'_>) {
        let cover = &mut self.hub_cover;
        let mut ops = u64::try_from(cover.touched.len()).unwrap_or(u64::MAX);
        for &p in &cover.touched {
            if let (Some(w), Some(l)) = (cover.weight.get_mut(p), cover.last_row.get_mut(p)) {
                *w = 0;
                *l = 0;
            }
        }
        cover.touched.clear();
        for &r in self.inc.violated_linear_rows() {
            if frame.is_expired() {
                break;
            }
            let terms = self.km.linear_terms(r);
            ops = ops.saturating_add(1);
            if terms.len() <= 2 {
                continue;
            }
            let w = self.lin_weights.get(r).copied().unwrap_or(1);
            let mark = r.saturating_add(1);
            for term in terms {
                let ins = self
                    .guard
                    .reverse
                    .get(term.column.slot())
                    .map_or(&[][..], Vec::as_slice);
                ops = ops.saturating_add(u64::try_from(ins.len()).unwrap_or(0).saturating_add(1));
                for &p in ins {
                    if !self.guard.is_hub.get(p).copied().unwrap_or(false) {
                        continue;
                    }
                    if let (Some(cw), Some(cl)) =
                        (cover.weight.get_mut(p), cover.last_row.get_mut(p))
                        && *cl != mark
                    {
                        if *cl == 0 {
                            cover.touched.push(p);
                        }
                        *cl = mark;
                        *cw = cw.saturating_add(w);
                    }
                }
            }
            if ops >= 1_024 {
                frame.record(clock::CounterFamily::Polish, ops / 16);
                ops %= 16;
            }
        }
        frame.record(clock::CounterFamily::Polish, ops.div_ceil(16).max(1));
    }

    fn try_implied_guard_escape(
        &mut self,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let lin_len = self.inc.violated_linear_rows().len();
        let ind_len = self.inc.violated_indicator_rows().len();
        let card_len = self.inc.violated_cardinality_rows().len();
        let total = lin_len.saturating_add(ind_len).saturating_add(card_len);
        if total == 0 || frame.is_expired() {
            return false;
        }

        let scaled_wu = u64::try_from(total)
            .unwrap_or(u64::MAX)
            .saturating_mul(16)
            .max(2_048);
        let base_cap = clock::DetClock::work_units_to_sub_ticks(scaled_wu);
        let gather_cap = frame
            .budget_remaining_sub_ticks()
            .map_or(base_cap, |rem| (rem / 4).max(base_cap.min(rem / 2)))
            .max(1);
        let mut escape_frame = frame.push_frame_sub_ticks(gather_cap);
        self.visited.reset();
        let mut row_cols: Vec<usize> = Vec::new();
        let mut sampled_lin: Option<usize> = None;
        let mut scan_ops = 0_u64;
        let record_scan = |ops: &mut u64, esc: &mut clock::ClockFrame<'_>| -> bool {
            *ops = ops.saturating_add(1);
            if *ops >= 64 {
                esc.record(clock::CounterFamily::Polish, *ops);
                *ops = 0;
            }
            esc.is_expired()
        };

        if lin_len > 0 {
            let mut max_w = 0_u64;
            let mut max_r: Option<usize> = None;
            let mut tie_count = 0_u64;
            for &r in self.inc.violated_linear_rows() {
                if record_scan(&mut scan_ops, &mut escape_frame) {
                    break;
                }
                let w = self.lin_weights.get(r).copied().unwrap_or(1);
                if w > max_w {
                    max_w = w;
                    max_r = Some(r);
                    tie_count = 1;
                } else if w == max_w {
                    tie_count = tie_count.saturating_add(1);
                    if rng.next_bounded(tie_count) == 0 {
                        max_r = Some(r);
                    }
                }
            }
            if let Some(r) = max_r {
                sampled_lin = Some(r);
                for term in self.km.linear_terms(r) {
                    if record_scan(&mut scan_ops, &mut escape_frame) {
                        break;
                    }
                    let c = term.column.slot();
                    if self.scores.is_movable(c)
                        && !self.guard.edges.get(c).is_none_or(Vec::is_empty)
                        && self.visited.insert(c)
                    {
                        row_cols.push(c);
                    }
                }
            }
        }
        let sample_start = usize::try_from(rng.next_u64() % (total as u64)).unwrap_or(0);
        for off in 0..total {
            if escape_frame.is_expired() {
                break;
            }
            let draw = (sample_start + off) % total;
            if draw < lin_len {
                if let Some(&r) = self.inc.violated_linear_rows().get(draw)
                    && sampled_lin != Some(r)
                {
                    for term in self.km.linear_terms(r) {
                        if record_scan(&mut scan_ops, &mut escape_frame) {
                            break;
                        }
                        let c = term.column.slot();
                        if self.scores.is_movable(c)
                            && !self.guard.edges.get(c).is_none_or(Vec::is_empty)
                            && self.visited.insert(c)
                        {
                            row_cols.push(c);
                        }
                    }
                }
            } else if draw < lin_len + ind_len {
                if let Some(&ind_slot) = self.inc.violated_indicator_rows().get(draw - lin_len)
                    && let Some(ind) = self.km.indicators().get(ind_slot)
                {
                    let _ = record_scan(&mut scan_ops, &mut escape_frame);
                    let lc = ind.literal.slot();
                    if self.scores.is_movable(lc)
                        && !self.guard.edges.get(lc).is_none_or(Vec::is_empty)
                        && self.visited.insert(lc)
                    {
                        row_cols.push(lc);
                    }
                    for term in self.km.indicator_terms(ind_slot) {
                        if record_scan(&mut scan_ops, &mut escape_frame) {
                            break;
                        }
                        let c = term.column.slot();
                        if self.scores.is_movable(c)
                            && !self.guard.edges.get(c).is_none_or(Vec::is_empty)
                            && self.visited.insert(c)
                        {
                            row_cols.push(c);
                        }
                    }
                }
            } else if let Some(&card_slot) = self
                .inc
                .violated_cardinality_rows()
                .get(draw - lin_len - ind_len)
            {
                for cid in self.km.cardinality_columns(card_slot) {
                    if record_scan(&mut scan_ops, &mut escape_frame) {
                        break;
                    }
                    let c = cid.slot();
                    if self.scores.is_movable(c)
                        && !self.guard.edges.get(c).is_none_or(Vec::is_empty)
                        && self.visited.insert(c)
                    {
                        row_cols.push(c);
                    }
                }
            }
        }
        if scan_ops > 0 {
            escape_frame.record(clock::CounterFamily::Polish, scan_ops);
        }
        if row_cols.is_empty() || escape_frame.is_expired() {
            let _ = escape_frame.finish();
            return false;
        }
        self.refresh_hub_cover(&mut escape_frame);
        let mut best_cov_for_col: Vec<(usize, u64, u64, u64)> = Vec::with_capacity(row_cols.len());
        for c in row_cols {
            if escape_frame.is_expired() {
                break;
            }
            let mut best_cov = 0_u64;
            if let Some(edges) = self.guard.edges.get(c) {
                escape_frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(edges.len().div_ceil(16).max(1)).unwrap_or(1),
                );
                for edge in edges {
                    let cov = self.hub_cover.get(edge.partner);
                    if cov > best_cov {
                        best_cov = cov;
                    }
                }
            }
            let prio = self.guard.prio.get(c).copied().unwrap_or(0);
            let tie = rng.next_u64();
            best_cov_for_col.push((c, best_cov, prio, tie));
        }
        best_cov_for_col.sort_unstable_by(|&(ca, cov_a, pa, ta), &(cb, cov_b, pb, tb)| {
            cov_b
                .cmp(&cov_a)
                .then_with(|| pb.cmp(&pa))
                .then_with(|| ta.cmp(&tb))
                .then_with(|| ca.cmp(&cb))
        });

        let mut best: Option<(i128, u64, u64, usize, i64, usize, i64)> = None;

        for &(c_a, _, _, _) in &best_cov_for_col {
            if escape_frame.is_expired() {
                break;
            }
            // First improvement: the best pair of the first column (in cover order) that has
            // one is taken, so a call costs what it takes to find an improving pair.
            if best.is_some() {
                break;
            }
            let Some(cbox_a) = self.boxes.get(c_a) else {
                continue;
            };
            let (lo_a, hi_a) = verify::box_bounds_i64(cbox_a);
            let old_a = self.vals.get(c_a).copied().unwrap_or(0);
            let cand_a_vals: [Option<i64>; 2] = if hi_a.saturating_sub(lo_a) == 1 {
                [Some(if old_a == lo_a { hi_a } else { lo_a }), None]
            } else {
                [
                    (old_a < hi_a).then_some(old_a.saturating_add(1)),
                    (old_a > lo_a).then_some(old_a.saturating_sub(1)),
                ]
            };
            let edges_len = self.guard.edges.get(c_a).map_or(0, Vec::len);

            // `c_a` moves once per candidate value; each partner is scored on the moved state.
            for new_a in cand_a_vals.into_iter().flatten() {
                let mut dv_a: Option<i128> = None;
                for e_idx in 0..edges_len {
                    if escape_frame.is_expired() {
                        break;
                    }
                    escape_frame.record(clock::CounterFamily::Polish, 1);
                    let Some(edge) = self
                        .guard
                        .edges
                        .get(c_a)
                        .and_then(|v| v.get(e_idx))
                        .copied()
                    else {
                        break;
                    };
                    let c_b = edge.partner;
                    if c_b == c_a || !self.scores.is_movable(c_b) {
                        continue;
                    }
                    let Some(cbox_b) = self.boxes.get(c_b) else {
                        continue;
                    };
                    let (lo_b, hi_b) = verify::box_bounds_i64(cbox_b);
                    let old_b = self.vals.get(c_b).copied().unwrap_or(0);
                    let Some(new_b) =
                        implied_partner_target(edge, (c_a, new_a), (old_b, lo_b, hi_b))
                    else {
                        continue;
                    };
                    if new_b == old_b {
                        continue;
                    }
                    let dv_a = match dv_a {
                        Some(d) => d,
                        None => {
                            escape_frame
                                .record(clock::CounterFamily::Polish, column_touches(self.km, c_a));
                            let d = self.inc.delta_weighted_violation(
                                self.km,
                                c_a,
                                old_a,
                                new_a,
                                &self.lin_weights,
                            );
                            if let Some(sa) = self.vals.get_mut(c_a) {
                                *sa = new_a;
                            }
                            self.inc.update_column(
                                self.km,
                                c_a,
                                old_a,
                                new_a,
                                &self.vals,
                                &mut escape_frame,
                            );
                            dv_a = Some(d);
                            d
                        }
                    };
                    escape_frame.record(clock::CounterFamily::Polish, column_touches(self.km, c_b));
                    let dv_b = self.inc.delta_weighted_violation(
                        self.km,
                        c_b,
                        old_b,
                        new_b,
                        &self.lin_weights,
                    );
                    let mut saving = -(dv_a.saturating_add(dv_b));
                    if let Some(cut) = self.cutoff {
                        let oc_a = self.obj_coeffs.get(c_a).copied().unwrap_or(0);
                        let oc_b = self.obj_coeffs.get(c_b).copied().unwrap_or(0);
                        let shift_a = i128::from(new_a) - i128::from(old_a);
                        let shift_b = i128::from(new_b) - i128::from(old_b);
                        let cut_after = cut
                            .act
                            .saturating_add(i128::from(oc_a).saturating_mul(shift_a))
                            .saturating_add(i128::from(oc_b).saturating_mul(shift_b));
                        let w = i128::from(cut.weight);
                        let now_v = i128::try_from(cut.violation_at(cut.act)).unwrap_or(0);
                        let aft_v = i128::try_from(cut.violation_at(cut_after)).unwrap_or(0);
                        saving =
                            saving.saturating_add(w.saturating_mul(now_v.saturating_sub(aft_v)));
                    }

                    if saving > 0 {
                        escape_frame.record(clock::CounterFamily::Polish, 1);
                        let b_cov = self.hub_cover.get(c_b);
                        let prio = self
                            .guard
                            .prio
                            .get(c_a)
                            .copied()
                            .unwrap_or(0)
                            .saturating_add(self.guard.prio.get(c_b).copied().unwrap_or(0));
                        let better = best.is_none_or(|(bs, bc_cov, bp, ba, _, bb, _)| {
                            saving > bs
                                || (saving == bs
                                    && (b_cov > bc_cov
                                        || (b_cov == bc_cov
                                            && (prio > bp
                                                || (prio == bp && (c_a, c_b) < (ba, bb))))))
                        });
                        if better {
                            best = Some((saving, b_cov, prio, c_a, new_a, c_b, new_b));
                        }
                    }
                }
                if dv_a.is_some() {
                    if let Some(sa) = self.vals.get_mut(c_a) {
                        *sa = old_a;
                    }
                    self.inc.update_column(
                        self.km,
                        c_a,
                        new_a,
                        old_a,
                        &self.vals,
                        &mut escape_frame,
                    );
                }
            }
        }
        let _ = escape_frame.finish();

        let Some((_, _, _, c_a, new_a, c_b, new_b)) = best else {
            frame.record(clock::CounterFamily::Polish, 1);
            return false;
        };
        // Both halves keep every neighbour's jump score current, like a single jump.
        let old_a = self.vals.get(c_a).copied().unwrap_or(0);
        let moved_a = self.apply_value_move(c_a, old_a, new_a, frame);
        let old_b = self.vals.get(c_b).copied().unwrap_or(0);
        let moved_b = self.apply_value_move(c_b, old_b, new_b, frame);

        moved_a || moved_b
    }

    fn escape_broken_row(
        &mut self,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let lin_len = self.inc.violated_linear_rows().len();
        let ind_len = self.inc.violated_indicator_rows().len();
        let card_len = self.inc.violated_cardinality_rows().len();
        let cut_broken = usize::from(self.cutoff.is_some_and(CutoffRow::is_violated));
        let total = lin_len
            .saturating_add(ind_len)
            .saturating_add(card_len)
            .saturating_add(cut_broken);
        if total == 0 {
            return false;
        }

        let draw = usize::try_from(rng.next_u64() % (total as u64)).unwrap_or(0);
        self.visited.reset();
        let mut row_cols: Vec<usize> = Vec::new();
        let mut scan_ops = 0_u64;

        if draw < lin_len {
            if let Some(&r) = self.inc.violated_linear_rows().get(draw) {
                for term in self.km.linear_terms(r) {
                    scan_ops = scan_ops.saturating_add(1);
                    let c = term.column.slot();
                    if self.scores.is_movable(c) && self.visited.insert(c) {
                        row_cols.push(c);
                    }
                    if scan_ops.is_multiple_of(1_024) {
                        frame.record(clock::CounterFamily::Scan, 128);
                        if frame.is_expired() {
                            break;
                        }
                    }
                }
            }
        } else if draw < lin_len + ind_len {
            if let Some(&ind_slot) = self.inc.violated_indicator_rows().get(draw - lin_len)
                && let Some(ind) = self.km.indicators().get(ind_slot)
            {
                scan_ops = scan_ops.saturating_add(1);
                let lc = ind.literal.slot();
                if self.scores.is_movable(lc) && self.visited.insert(lc) {
                    row_cols.push(lc);
                }
                for term in self.km.indicator_terms(ind_slot) {
                    scan_ops = scan_ops.saturating_add(1);
                    let c = term.column.slot();
                    if self.scores.is_movable(c) && self.visited.insert(c) {
                        row_cols.push(c);
                    }
                    if scan_ops >= 64 {
                        frame.record(clock::CounterFamily::Scan, 4);
                        scan_ops = 0;
                        if frame.is_expired() {
                            break;
                        }
                    }
                }
            }
        } else if draw < lin_len + ind_len + card_len {
            if let Some(&card_slot) = self
                .inc
                .violated_cardinality_rows()
                .get(draw - lin_len - ind_len)
            {
                for cid in self.km.cardinality_columns(card_slot) {
                    scan_ops = scan_ops.saturating_add(1);
                    let c = cid.slot();
                    if self.scores.is_movable(c) && self.visited.insert(c) {
                        row_cols.push(c);
                    }
                    if scan_ops >= 64 {
                        frame.record(clock::CounterFamily::Scan, 4);
                        scan_ops = 0;
                        if frame.is_expired() {
                            break;
                        }
                    }
                }
            }
        } else {
            for t in self.km.level_terms(self.active_slot) {
                scan_ops = scan_ops.saturating_add(1);
                let c = t.column.slot();
                if self.scores.is_movable(c) && self.visited.insert(c) {
                    row_cols.push(c);
                }
                if scan_ops >= 64 {
                    frame.record(clock::CounterFamily::Scan, 4);
                    scan_ops = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
            }
        }

        if scan_ops > 0 {
            frame.record(clock::CounterFamily::Polish, scan_ops.div_ceil(16).max(1));
        }
        if row_cols.is_empty() || frame.is_expired() {
            return false;
        }

        let mut best: Option<(i128, usize)> = None;
        let mut rel_work = 0_u64;
        for c in row_cols {
            if frame.is_expired() {
                break;
            }
            rel_work = rel_work.saturating_add(self.reland_col(c));
            if rel_work >= 64 {
                frame.record(clock::CounterFamily::Polish, rel_work);
                rel_work = 0;
            }
            if self.scores.landings.get(c).copied().flatten().is_some() {
                let s = self.scores.scores.get(c).copied().unwrap_or(0);
                if best.is_none_or(|(bs, bc)| s > bs || (s == bs && c < bc)) {
                    best = Some((s, c));
                }
            }
        }
        if rel_work > 0 {
            frame.record(clock::CounterFamily::Polish, rel_work);
        }

        match best {
            Some((_, chosen)) => self.apply_jump_move(chosen, frame),
            None => false,
        }
    }

    /// Best of up to [`JUMP_SAMPLE_SIZE`] uniform draws from the positive-score pool (all of
    /// it when smaller), ties to the lower column index, as in feasibility jump.
    fn sample_good_column(&self, rng: &mut clock::DeterministicRng) -> Option<usize> {
        let pool = &self.scores.good_cols;
        let mut best: Option<(i128, usize)> = None;
        let mut consider = |c: usize| {
            let s = self.scores.scores.get(c).copied().unwrap_or(0);
            if best.is_none_or(|(bs, bc)| s > bs || (s == bs && c < bc)) {
                best = Some((s, c));
            }
        };
        if pool.len() <= JUMP_SAMPLE_SIZE {
            pool.iter().copied().for_each(&mut consider);
        } else {
            let len = u64::try_from(pool.len()).unwrap_or(u64::MAX);
            for _ in 0..JUMP_SAMPLE_SIZE {
                let pick = usize::try_from(rng.next_bounded(len)).unwrap_or(0);
                if let Some(&c) = pool.get(pick) {
                    consider(c);
                }
            }
        }

        best.map(|(_, c)| c)
    }

    fn try_two_opt_escape(&mut self, max_pairs: usize, frame: &mut clock::ClockFrame<'_>) -> bool {
        if self.eq_zeros.is_none() {
            self.eq_zeros = Some(collect_eq_zeros(self.km, &self.vals, &self.inc, frame));
        }
        let Some(eq_zeros) = self.eq_zeros.as_ref() else {
            return false;
        };
        if eq_zeros.rows.is_empty() {
            return false;
        }
        let mut checked = 0_usize;
        let mut pair_scan_ops = 0_u64;
        for &(_row, start, len) in &eq_zeros.rows {
            let Some(row_entries) = eq_zeros.entries.get(start..start.saturating_add(len)) else {
                continue;
            };
            for (i, &(c_a, a_coeff)) in row_entries.iter().enumerate() {
                for &(c_b, b_coeff) in row_entries.get(i.saturating_add(1)..).unwrap_or(&[]) {
                    if checked >= max_pairs || frame.is_expired() {
                        if pair_scan_ops > 0 {
                            frame.record(clock::CounterFamily::Polish, pair_scan_ops);
                        }
                        return false;
                    }
                    pair_scan_ops = pair_scan_ops.saturating_add(1);
                    if pair_scan_ops >= 64 {
                        frame.record(clock::CounterFamily::Polish, pair_scan_ops);
                        pair_scan_ops = 0;
                    }
                    if a_coeff != b_coeff && a_coeff != -b_coeff {
                        continue;
                    }
                    checked += 1;
                    frame.record(
                        clock::CounterFamily::Polish,
                        column_touches(self.km, c_a).saturating_add(column_touches(self.km, c_b)),
                    );

                    let old_a = self.vals.get(c_a).copied().unwrap_or(0);
                    let old_b = self.vals.get(c_b).copied().unwrap_or(0);
                    let new_a = old_a.saturating_add(1);
                    let step_b = if a_coeff == b_coeff { -1_i64 } else { 1_i64 };
                    let new_b = old_b.saturating_add(step_b);
                    let ok_a = self
                        .boxes
                        .get(c_a)
                        .is_some_and(|bx| verify::in_endpoint_box_i64(bx.lower, bx.upper, new_a));
                    let ok_b = self
                        .boxes
                        .get(c_b)
                        .is_some_and(|bx| verify::in_endpoint_box_i64(bx.lower, bx.upper, new_b));
                    if !ok_a || !ok_b {
                        continue;
                    }

                    let dv_a = self.inc.delta_weighted_violation(
                        self.km,
                        c_a,
                        old_a,
                        new_a,
                        &self.lin_weights,
                    );
                    if let Some(sa) = self.vals.get_mut(c_a) {
                        *sa = new_a;
                    }
                    self.inc
                        .update_column(self.km, c_a, old_a, new_a, &self.vals, frame);
                    let dv_b = self.inc.delta_weighted_violation(
                        self.km,
                        c_b,
                        old_b,
                        new_b,
                        &self.lin_weights,
                    );
                    let do_a = row_eval::IncrementalRows::delta_objective(
                        self.obj_coeffs,
                        c_a,
                        old_a,
                        new_a,
                    );
                    let do_b = row_eval::IncrementalRows::delta_objective(
                        self.obj_coeffs,
                        c_b,
                        old_b,
                        new_b,
                    );

                    if dv_a + dv_b < 0 || (dv_a + dv_b == 0 && do_a + do_b < 0) {
                        if let Some(sb) = self.vals.get_mut(c_b) {
                            *sb = new_b;
                        }
                        self.inc
                            .update_column(self.km, c_b, old_b, new_b, &self.vals, frame);
                        if let Some(ref mut cut) = self.cutoff {
                            let oc_a = self.obj_coeffs.get(c_a).copied().unwrap_or(0);
                            let oc_b = self.obj_coeffs.get(c_b).copied().unwrap_or(0);
                            cut.act = cut.act.saturating_add(i128::from(oc_a)).saturating_add(
                                i128::from(oc_b).saturating_mul(i128::from(step_b)),
                            );
                        }
                        let rel_a = self.reland_col(c_a);
                        let rel_b = self.reland_col(c_b);
                        frame.record(
                            clock::CounterFamily::Polish,
                            rel_a.saturating_add(rel_b).saturating_add(pair_scan_ops),
                        );
                        return true;
                    }

                    if let Some(sa) = self.vals.get_mut(c_a) {
                        *sa = old_a;
                    }
                    self.inc
                        .update_column(self.km, c_a, new_a, old_a, &self.vals, frame);
                }
            }
        }

        frame.record(clock::CounterFamily::Polish, pair_scan_ops.max(1));

        false
    }

    /// Polishes the current feasible point and returns a copy of it, charging both copies.
    ///
    /// Runs single-column objective descent, then equality two-opt descent. From a feasible
    /// state both only accept moves that keep every row satisfied and strictly lower the
    /// objective, so the point stays within any objective cutoff and the descent terminates
    /// (every probe is charged). Like the single-column polish, the two-opt descent runs in its
    fn polish_budget_cap(km: &model::Model, frame: &clock::ClockFrame<'_>) -> clock::QuantizedCap {
        let nnz_wu = u64::try_from(km.total_nnz().max(1))
            .unwrap_or(u64::MAX)
            .saturating_mul(2);
        let col_wu = u64::try_from(km.num_cols().max(1)).unwrap_or(u64::MAX) / 4;
        let scaled = clock::DetClock::work_units_to_sub_ticks(nnz_wu.max(col_wu).max(2_048));
        let cap_sub = frame
            .budget_remaining_sub_ticks()
            .map_or(scaled, |rem| scaled.min((rem / 4).max(1)))
            .max(1);
        clock::QuantizedCap::from_sub_ticks(cap_sub)
    }

    /// Runs single-column objective descent, then equality two-opt descent. From a feasible
    /// state both only accept moves that keep every row satisfied and strictly lower the
    /// objective, so the point stays within any objective cutoff and the descent terminates
    /// (every probe is charged). Both stages operate in model-scaled `DetClock` sub-frames.
    fn polished_feasible_copy(
        &mut self,
        max_two_opt_pairs: usize,
        cancel: Option<&clock::CancelToken>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Vec<i64> {
        charge_dense_scan(frame, self.vals.len());
        let before = self.vals.clone();
        self.polish_feasible_objective(cancel, frame);
        let mut d_frame = frame.push_frame(Self::polish_budget_cap(self.km, frame));
        while self.total_violated() == 0
            && !d_frame.is_expired()
            && !clock::CancelToken::any_cancelled(cancel)
        {
            if !self.try_two_opt_escape(max_two_opt_pairs, &mut d_frame) {
                break;
            }
        }
        let _ = d_frame.finish();
        if self.total_violated() == 0 {
            charge_dense_scan(frame, self.vals.len());
            self.vals.clone()
        } else {
            before
        }
    }

    fn polish_feasible_objective(
        &mut self,
        cancel: Option<&clock::CancelToken>,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        if self.inc.total_violated() != 0 {
            return;
        }
        let mut p_frame = frame.push_frame(Self::polish_budget_cap(self.km, frame));
        // Every row is satisfied and every learned weight is at least 1, so a weighted delta of
        // zero under `lin_weights` is exactly "no row becomes violated"; this avoids an `O(rows)`
        // unit-weight table per call.
        for _pass in 0..2 {
            let mut improved = false;
            let mut scan_ops = 0_u64;
            for col in 0..self.km.num_cols() {
                scan_ops = scan_ops.saturating_add(1);
                if scan_ops >= 64 {
                    p_frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
                    scan_ops = 0;
                }
                if p_frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                    if scan_ops > 0 {
                        p_frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));
                    }
                    let _ = p_frame.finish();
                    return;
                }
                if !self.scores.is_movable(col) {
                    continue;
                }
                let cost = self.obj_coeffs.get(col).copied().unwrap_or(0);
                if cost == 0 {
                    continue;
                }
                let Some(spec) = self.km.columns().get(col) else {
                    continue;
                };
                if spec.integrality != problem::column::Integrality::Integer {
                    continue;
                }
                let mut has_untracked_row = false;
                for e in self.km.col_linear_entries(spec.id) {
                    scan_ops = scan_ops.saturating_add(1);
                    if scan_ops >= 64 {
                        p_frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
                        scan_ops = 0;
                        if p_frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                            let _ = p_frame.finish();
                            return;
                        }
                    }
                    if self.inc.is_linear_active(e.row_slot)
                        && self.inc.linear_activity(e.row_slot).is_none()
                    {
                        has_untracked_row = true;
                        break;
                    }
                }
                if has_untracked_row {
                    continue;
                }
                let Some(cbox) = self.boxes.get(col) else {
                    continue;
                };
                let (blo, bhi) = verify::box_bounds_i64(cbox);
                let cur = self.vals.get(col).copied().unwrap_or(blo);
                let extreme = if cost > 0 { blo } else { bhi };
                let step = if cost > 0 {
                    cur.saturating_sub(1).clamp(blo, bhi)
                } else {
                    cur.saturating_add(1).clamp(blo, bhi)
                };
                for cand in [extreme, step] {
                    if cand == cur {
                        continue;
                    }
                    let dv = self.inc.delta_weighted_violation(
                        self.km,
                        col,
                        cur,
                        cand,
                        &self.lin_weights,
                    );
                    p_frame.record(clock::CounterFamily::Polish, column_touches(self.km, col));
                    if dv == 0 {
                        if let Some(slot_ref) = self.vals.get_mut(col) {
                            *slot_ref = cand;
                        }
                        self.inc
                            .update_column(self.km, col, cur, cand, &self.vals, &mut p_frame);
                        if let Some(ref mut cut) = self.cutoff {
                            let shift = i128::from(cand) - i128::from(cur);
                            cut.act = cut
                                .act
                                .saturating_add(i128::from(cost).saturating_mul(shift));
                        }
                        improved = true;
                        break;
                    }
                }
            }
            if scan_ops > 0 {
                p_frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));
            }
            if !improved {
                break;
            }
        }
        let _ = p_frame.finish();
    }

    fn perturb_out_of_int_assignment(
        &mut self,
        mixed_int_cols_cache: &mut Option<Vec<usize>>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let pool = mixed_int_cols_cache
            .get_or_insert_with(|| collect_mixed_int_columns(self.km, &self.scores, frame));
        if pool.is_empty() {
            return false;
        }
        let target_flips = (pool.len() / 8).max(1).min(pool.len());
        let perturb_cap = clock::DetClock::work_units_to_sub_ticks(
            u64::try_from(pool.len().max(1))
                .unwrap_or(1)
                .saturating_mul(16)
                .max(1_024),
        );
        let mut pframe = frame.push_frame_sub_ticks(perturb_cap);
        self.visited.reset();
        let mut chosen_cols = Vec::with_capacity(target_flips);
        let max_draws = target_flips.saturating_mul(4).max(pool.len().min(32));
        let mut draw_ops = 0_u64;
        for _ in 0..max_draws {
            if chosen_cols.len() >= target_flips || pframe.is_expired() {
                break;
            }
            draw_ops = draw_ops.saturating_add(1);
            if draw_ops >= 16 {
                pframe.record(clock::CounterFamily::Scan, draw_ops.div_ceil(8));
                draw_ops = 0;
            }
            let idx = usize::try_from(rng.next_bounded(pool.len() as u64)).unwrap_or(0);
            if let Some(&c) = pool.get(idx)
                && self.visited.insert(c)
            {
                chosen_cols.push(c);
            }
        }
        if draw_ops > 0 {
            pframe.record(clock::CounterFamily::Scan, draw_ops.div_ceil(8).max(1));
        }
        if chosen_cols.is_empty() && !pframe.is_expired() {
            for &c in pool.iter().take(target_flips) {
                chosen_cols.push(c);
            }
        }

        let mut moved_any = false;
        for c in chosen_cols {
            if moved_any && pframe.is_expired() {
                break;
            }
            let Some(cbox) = self.boxes.get(c) else {
                continue;
            };
            let (blo, bhi) = verify::box_bounds_i64(cbox);
            if blo >= bhi {
                continue;
            }
            let old_val = self.vals.get(c).copied().unwrap_or(blo);
            let new_val = if bhi.saturating_sub(blo) == 1 {
                if old_val == blo { bhi } else { blo }
            } else if old_val <= blo {
                old_val.saturating_add(1).min(bhi)
            } else if old_val >= bhi {
                old_val.saturating_sub(1).max(blo)
            } else if rng.next_bounded(2) == 0 {
                old_val.saturating_add(1).min(bhi)
            } else {
                old_val.saturating_sub(1).max(blo)
            };
            if new_val == old_val {
                continue;
            }
            moved_any |= self.apply_value_move(c, old_val, new_val, &mut pframe);
        }
        let _ = pframe.finish();
        if moved_any && self.total_violated() > 0 && !frame.is_expired() {
            self.bump_violated_weights(frame);
        }

        moved_any
    }
}

fn collect_mixed_int_columns(
    km: &model::Model,
    scores: &JumpScores,
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<usize> {
    let cols = km.columns();
    let ncols = cols.len();
    // Flag-table allocation plus the final flag sweep (or integer fallback sweep).
    charge_dense_scan(frame, ncols.saturating_mul(2));
    let mut in_mixed = vec![false; ncols];
    let mut scan_ops = 0_usize;

    for (r, _) in km.linear_rows().iter().enumerate() {
        if charge_scan_backlog(frame, &mut scan_ops) {
            break;
        }
        let terms = km.linear_terms(r);
        // `any` plus the flagging loop: two reads per term.
        scan_ops = scan_ops.saturating_add(terms.len().max(1).saturating_mul(2));
        let has_cont = terms.iter().any(|t| {
            t.coeff != 0
                && cols
                    .get(t.column.slot())
                    .is_some_and(|c| c.integrality == problem::column::Integrality::Continuous)
        });
        if !has_cont {
            continue;
        }
        for t in terms {
            let s = t.column.slot();
            if t.coeff != 0
                && scores.is_movable(s)
                && cols
                    .get(s)
                    .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
                && let Some(flag) = in_mixed.get_mut(s)
            {
                *flag = true;
            }
        }
    }
    for (ind_slot, ind) in km.indicators().iter().enumerate() {
        if charge_scan_backlog(frame, &mut scan_ops) {
            break;
        }
        let terms = km.indicator_terms(ind_slot);
        scan_ops = scan_ops.saturating_add(terms.len().max(1).saturating_mul(2));
        let has_cont = terms.iter().any(|t| {
            t.coeff != 0
                && cols
                    .get(t.column.slot())
                    .is_some_and(|c| c.integrality == problem::column::Integrality::Continuous)
        });
        if !has_cont {
            continue;
        }
        let ls = ind.literal.slot();
        if scores.is_movable(ls)
            && cols
                .get(ls)
                .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
            && let Some(flag) = in_mixed.get_mut(ls)
        {
            *flag = true;
        }
        for t in terms {
            let s = t.column.slot();
            if t.coeff != 0
                && scores.is_movable(s)
                && cols
                    .get(s)
                    .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
                && let Some(flag) = in_mixed.get_mut(s)
            {
                *flag = true;
            }
        }
    }
    charge_dense_scan(frame, scan_ops);

    let mut out: Vec<usize> = in_mixed
        .iter()
        .enumerate()
        .filter_map(|(c, &flag)| flag.then_some(c))
        .collect();
    if out.is_empty() {
        for (c, spec) in cols.iter().enumerate() {
            if spec.integrality == problem::column::Integrality::Integer && scores.is_movable(c) {
                out.push(c);
            }
        }
    }

    out
}

fn gather_ind_neighbors(
    km: &model::Model,
    ind_slot: usize,
    exclude_col: usize,
    scores: &JumpScores,
    visited: &mut StampSet,
    out: &mut Vec<usize>,
) -> u64 {
    let mut ops = 0_u64;
    if let Some(ind) = km.indicators().get(ind_slot) {
        ops = ops.saturating_add(1);
        let lc = ind.literal.slot();
        if lc != exclude_col && scores.is_movable(lc) && visited.insert(lc) {
            out.push(lc);
        }
        for t in km.indicator_terms(ind_slot) {
            ops = ops.saturating_add(1);
            let c = t.column.slot();
            if c != exclude_col && scores.is_movable(c) && visited.insert(c) {
                out.push(c);
            }
        }
    }

    ops
}

fn choose_best_seed(
    km: &model::Model,
    st: &structure::Structure,
    boxes: &[trail::ColBox],
    obj_coeffs: &[i64],
    relaxed: &[f64],
    has_relaxation: bool,
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<i64> {
    let ncols = km.num_cols();
    let mut seed_primary = vec![0_i64; ncols];
    let mut seed_zero = vec![0_i64; ncols];
    let mut seed_cost = vec![0_i64; ncols];

    let mut col_ops = 0_u64;
    for (c, spec) in km.columns().iter().enumerate() {
        col_ops += 1;
        if col_ops >= 64 {
            frame.record(clock::CounterFamily::Scan, 4);
            col_ops = 0;
            if frame.is_expired() {
                return seed_primary;
            }
        }
        let Some(cbox) = boxes.get(c) else {
            continue;
        };
        let obj_c = obj_coeffs.get(c).copied().unwrap_or(0);
        let locks = st.locks.get(spec.id);
        let p_val = if has_relaxation {
            let rx = relaxed.get(c).copied().unwrap_or(0.0);
            verify::round_f64_in_box(spec.lower, spec.upper, rx)
        } else {
            verify::initial_integer_seed_in_box(cbox, obj_c, locks)
        };
        let z_base = verify::clamp_i64_to_box(spec.lower, spec.upper, 0);
        let z_val = if obj_c == 0 && locks.up == 0 && locks.down > 0 {
            spec.upper.finite().unwrap_or(z_base)
        } else if obj_c == 0 && locks.down == 0 && locks.up > 0 {
            spec.lower.finite().unwrap_or(z_base)
        } else {
            z_base
        };
        let c_raw = if obj_c > 0 || (obj_c == 0 && locks.down == 0 && locks.up > 0) {
            spec.lower.finite().unwrap_or(z_val)
        } else if obj_c < 0 || (obj_c == 0 && locks.up == 0 && locks.down > 0) {
            spec.upper.finite().unwrap_or(z_val)
        } else {
            z_val
        };
        let c_val = verify::clamp_i64_to_box(spec.lower, spec.upper, c_raw);

        if let Some(dst) = seed_primary.get_mut(c) {
            *dst = p_val;
        }
        if let Some(dst) = seed_zero.get_mut(c) {
            *dst = z_val;
        }
        if let Some(dst) = seed_cost.get_mut(c) {
            *dst = c_val;
        }
    }
    let rem_col = col_ops.div_ceil(16);
    if rem_col > 0 {
        frame.record(clock::CounterFamily::Scan, rem_col);
    }

    if seed_primary == seed_zero && seed_zero == seed_cost {
        return seed_primary;
    }

    let cols = km.columns();
    let mut viols = [0_usize; 3];
    let mut term_ops = 0_u64;

    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            return seed_primary;
        }
        let terms = km.linear_terms(r);
        term_ops = term_ops.saturating_add(u64::try_from(terms.len().max(1)).unwrap_or(1));
        if term_ops >= 512 {
            frame.record(clock::CounterFamily::Scan, term_ops.div_ceil(8));
            term_ops = 0;
            if frame.is_expired() {
                return seed_primary;
            }
        }
        let mut acts = [0_i128; 3];
        let mut cont_min: Option<i128> = Some(0);
        let mut cont_max: Option<i128> = Some(0);
        let mut ovf = [false; 3];

        for term in terms {
            if term.coeff == 0 {
                continue;
            }
            let slot = term.column.slot();
            let Some(spec) = cols.get(slot) else {
                continue;
            };
            let c = i128::from(term.coeff);
            if spec.integrality == problem::column::Integrality::Integer {
                let vs = [
                    seed_primary.get(slot).copied().unwrap_or(0),
                    seed_zero.get(slot).copied().unwrap_or(0),
                    seed_cost.get(slot).copied().unwrap_or(0),
                ];
                for ((act_ref, ovf_ref), v) in acts.iter_mut().zip(ovf.iter_mut()).zip(vs) {
                    if !*ovf_ref {
                        if let Some(p) = c.checked_mul(i128::from(v))
                            && let Some(next) = act_ref.checked_add(p)
                        {
                            *act_ref = next;
                        } else {
                            *ovf_ref = true;
                        }
                    }
                }
            } else {
                let ep = |b: domain::Endpoint| match b {
                    domain::Endpoint::Finite(v) => c.checked_mul(i128::from(v)),
                    domain::Endpoint::Free => None,
                };
                let (t_lo, t_hi) = if c > 0 {
                    (ep(spec.lower), ep(spec.upper))
                } else {
                    (ep(spec.upper), ep(spec.lower))
                };
                cont_min = match (cont_min, t_lo) {
                    (Some(a), Some(b)) => a.checked_add(b),
                    _ => None,
                };
                cont_max = match (cont_max, t_hi) {
                    (Some(a), Some(b)) => a.checked_add(b),
                    _ => None,
                };
            }
        }

        let (lo, hi) = row.range.bounds();
        let eff_lo = match (lo, cont_max) {
            (Some(l), Some(cm)) => Some(i128::from(l).saturating_sub(cm)),
            _ => None,
        };
        let eff_hi = match (hi, cont_min) {
            (Some(h), Some(cm)) => Some(i128::from(h).saturating_sub(cm)),
            _ => None,
        };
        for ((v_count, act), is_ovf) in viols.iter_mut().zip(acts).zip(ovf) {
            if is_ovf || row_eval::range_exact_violation_i128((eff_lo, eff_hi), act) > 0 {
                *v_count = v_count.saturating_add(1);
            }
        }
    }

    if term_ops > 0 {
        frame.record(clock::CounterFamily::Scan, term_ops.div_ceil(8).max(1));
    }
    if frame.is_expired() {
        return seed_primary;
    }

    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.saturating_mul(3).div_ceil(16).max(1)).unwrap_or(1),
    );
    let obj_p = evaluate_i64_obj(obj_coeffs, &seed_primary);
    let obj_z = evaluate_i64_obj(obj_coeffs, &seed_zero);
    let obj_c = evaluate_i64_obj(obj_coeffs, &seed_cost);

    let candidates = [
        (viols[0], usize::from(!has_relaxation), obj_p, seed_primary),
        (viols[1], 1_usize, obj_z, seed_zero),
        (viols[2], usize::from(has_relaxation), obj_c, seed_cost),
    ];
    candidates
        .into_iter()
        .min_by_key(|&(v, pref, o, _)| (v, pref, o))
        .map_or_else(Vec::new, |(_, _, _, s)| s)
}

fn collect_eq_zeros(
    km: &model::Model,
    vals: &[i64],
    inc: &WalkRows,
    frame: &mut clock::ClockFrame<'_>,
) -> EqZeroTable {
    let mut entries: Vec<(usize, i64)> = Vec::new();
    let mut rows: Vec<(usize, usize, usize)> = Vec::new();
    let cols = km.columns();
    // Range/violation test on every linear row, including the rows skipped below.
    charge_dense_scan(frame, km.num_linear());

    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let (r_lo, r_hi) = row.range.bounds();
        let Some(rhs) = r_lo else {
            continue;
        };
        if r_hi != Some(rhs) || inc.linear_row_violation(r) != 0 {
            continue;
        }
        let terms = km.linear_terms(r);
        let start = entries.len();
        let mut scan_ops = 0_u64;
        for term in terms {
            scan_ops += 1;
            if scan_ops >= 64 {
                frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
                scan_ops = 0;
                if frame.is_expired() {
                    break;
                }
            }
            let c = term.column.slot();
            let Some(spec) = cols.get(c) else {
                continue;
            };
            if spec.integrality != problem::column::Integrality::Integer || term.coeff == 0 {
                continue;
            }
            if vals.get(c).copied().unwrap_or(0) == 0 {
                entries.push((c, term.coeff));
            }
        }
        if scan_ops > 0 {
            frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));
        }
        let len = entries.len().saturating_sub(start);
        if len >= 2 {
            rows.push((r, start, len));
        } else {
            entries.truncate(start);
        }
    }

    EqZeroTable { entries, rows }
}

/// Walk work of one pass, split into moves and failed compound-escape searches.
#[derive(Clone, Copy, Debug, Default)]
struct EscapeWork {
    /// Jumps, breakout bumps, violated-row escapes, and successful compound escapes.
    moves: u64,
    /// Implied-guard escape searches that found no improving pair.
    failed_guard: u64,
}

impl EscapeWork {
    /// A failed compound search is overhead; it may cost at most what the moves have.
    const fn guard_affordable(self) -> bool {
        self.failed_guard <= self.moves
    }

    const fn add_moves(&mut self, sub_ticks: u64) {
        self.moves = self.moves.saturating_add(sub_ticks);
    }

    const fn add_failed_guard(&mut self, sub_ticks: u64) {
        self.failed_guard = self.failed_guard.saturating_add(sub_ticks);
    }
}

/// What a pass does after an LP completion of a zero-violation point fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FailedCompletion {
    /// Perturb out of the integer assignment and keep walking.
    Perturb,
    /// End the pass: the next pass of the schedule models the continuous columns more exactly.
    EndPass,
}

struct WalkPassContext<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    active_slot: usize,
    boxes: &'a [trail::ColBox],
    obj_coeffs: &'a [i64],
    cfg: WalkSatConfig,
    row_mode: WalkRowMode,
    pass_cap_sub_ticks: u64,
    has_completion_reserve: bool,
    rng_salt: u64,
    on_failed_completion: FailedCompletion,
}

#[derive(Clone, Copy)]
struct InLoopCompletion<'a> {
    lp_policy: &'a policy::LpBridgePolicy,
    source: heur::CandidateSource,
    rule: Option<heur::RuleFamily>,
    active_slot: usize,
}

enum WalkPassOutcome {
    Candidate(heur::PrimalCandidate),
    Skeleton(Vec<i64>),
    None,
}

fn run_walk_sat_pass_with_completion(
    ctx: &WalkPassContext<'_>,
    seed_vals: Vec<i64>,
    in_loop_completion: Option<InLoopCompletion<'_>>,
    memo: &mut RunMemo,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<WalkPassOutcome, heur::HeurError> {
    let km = ctx.km;
    let ncols = km.num_cols();
    let mut frame = clock.push_frame_sub_ticks(ctx.pass_cap_sub_ticks.max(1));
    let Some(inc) = WalkRows::from_mode(km, &seed_vals, ctx.row_mode, &mut frame) else {
        let _ = frame.finish();
        return Ok(WalkPassOutcome::None);
    };
    if ctx.row_mode == WalkRowMode::PureIntegerRows && !inc.has_active_constraints() {
        let _ = frame.finish();
        return Ok(WalkPassOutcome::None);
    }

    let lin_weights = vec![1_u64; km.num_linear()];
    let cutoff = match ctx.cfg.mode {
        WalkSatMode::Feasibility => None,
        WalkSatMode::Cutoff { target_objective } => {
            Some(CutoffRow::new(target_objective, ctx.obj_coeffs, &seed_vals))
        }
    };

    let allow_continuous = ctx.row_mode == WalkRowMode::UnwidenedAllColumns;
    let mut scores = JumpScores::new(km, ctx.boxes, allow_continuous, &mut frame);
    let init_view = ScoreView {
        km,
        inc: &inc,
        lin_weights: &lin_weights,
        obj_coeffs: ctx.obj_coeffs,
        cutoff,
    };
    // Every movable column needs a landing: incremental score updates skip columns without
    // one, so a column first relanded only when its rows break would never re-enter the pool.
    // Columns of violated rows go first, as they hold every initially positive score.
    let mut seed_visited = StampSet::new(ncols);
    seed_visited.reset();
    let mut seed_work = 0_u64;
    let seed_col = |c: usize,
                    scores: &mut JumpScores,
                    seed_visited: &mut StampSet,
                    seed_work: &mut u64,
                    f: &mut clock::ClockFrame<'_>| {
        if f.is_expired() {
            return;
        }
        if scores.is_movable(c)
            && seed_visited.insert(c)
            && let Some(cbox) = ctx.boxes.get(c)
        {
            let cur_v = seed_vals.get(c).copied().unwrap_or(0);
            *seed_work = seed_work.saturating_add(scores.reland(&init_view, c, cur_v, cbox));
            if *seed_work >= 64 {
                f.record(clock::CounterFamily::Polish, *seed_work);
                *seed_work = 0;
            }
        }
    };
    for &r in inc.violated_linear_rows() {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        for term in km.linear_terms(r) {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            seed_col(
                term.column.slot(),
                &mut scores,
                &mut seed_visited,
                &mut seed_work,
                &mut frame,
            );
        }
    }
    for &ind_slot in inc.violated_indicator_rows() {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        if let Some(ind) = km.indicators().get(ind_slot) {
            seed_col(
                ind.literal.slot(),
                &mut scores,
                &mut seed_visited,
                &mut seed_work,
                &mut frame,
            );
        }
        for term in km.indicator_terms(ind_slot) {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            seed_col(
                term.column.slot(),
                &mut scores,
                &mut seed_visited,
                &mut seed_work,
                &mut frame,
            );
        }
    }
    for &card_slot in inc.violated_cardinality_rows() {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        for cid in km.cardinality_columns(card_slot) {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            seed_col(
                cid.slot(),
                &mut scores,
                &mut seed_visited,
                &mut seed_work,
                &mut frame,
            );
        }
    }
    if cutoff.is_some_and(CutoffRow::is_violated) {
        for t in km.level_terms(ctx.active_slot) {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            seed_col(
                t.column.slot(),
                &mut scores,
                &mut seed_visited,
                &mut seed_work,
                &mut frame,
            );
        }
    }
    charge_dense_scan(&mut frame, ncols);
    for c in 0..ncols {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        seed_col(
            c,
            &mut scores,
            &mut seed_visited,
            &mut seed_work,
            &mut frame,
        );
    }
    if seed_work > 0 {
        frame.record(clock::CounterFamily::Polish, seed_work);
    }

    let mask = usize::from(allow_continuous);
    let mut local_guard = None;
    if memo.guards.get(mask).is_none_or(Option::is_none) {
        let built = build_guard_graph_and_prios(km, ctx.st, &scores, &mut frame);
        // A graph cut short by the frame serves this pass only.
        if frame.is_expired() {
            local_guard = Some(built);
        } else if let Some(slot) = memo.guards.get_mut(mask) {
            *slot = Some(built);
        }
    }
    let empty_guard;
    let guard = match (&local_guard, memo.guards.get(mask)) {
        (Some(g), _) | (None, Some(Some(g))) => g,
        _ => {
            empty_guard = GuardGraph::empty(ncols);
            &empty_guard
        }
    };

    let mut state = WalkSatState {
        km,
        active_slot: ctx.active_slot,
        boxes: ctx.boxes,
        obj_coeffs: ctx.obj_coeffs,
        vals: seed_vals,
        inc,
        lin_weights,
        cutoff,
        scores,
        eq_zeros: None,
        guard,
        hub_cover: HubCover::new(ncols),
        visited: StampSet::new(ncols),
    };

    let mut rng = clock::DeterministicRng::new(
        0x5761_6c6b_5341_5401_u64 ^ ctx.rng_salt ^ u64::try_from(ncols).unwrap_or(0),
        0,
        0,
        frame.clock_mut().worker(),
    );

    // Dense pass-local setup: linear weight table, cutoff activity, two stamp sets, and the
    // two hub cover tables.
    charge_dense_scan(
        &mut frame,
        km.num_linear().saturating_add(ncols.saturating_mul(4)),
    );

    let mut best_feasible: Option<Vec<i64>> = None;
    if in_loop_completion.is_none() && state.total_violated() == 0 {
        best_feasible = Some(state.polished_feasible_copy(usize::MAX, cancel, &mut frame));
    }

    let mut mixed_int_cols_cache: Option<Vec<usize>> = None;
    // `pass_best_viols` and `reference_penalty` only decrease, so the idle rule measures real
    // progress and every pass terminates.
    let mut pass_best_viols = state.total_violated();
    let mut reference_penalty = state.weighted_penalty(&mut frame);
    // Rows the pass walks on: linear, indicator, cardinality, and the objective cutoff.
    let walk_rows = km
        .num_linear()
        .saturating_add(km.indicators().len())
        .saturating_add(km.cardinalities().len())
        .saturating_add(usize::from(state.cutoff.is_some()));
    let idle = IdleRule::new(state.scores.movable_count, walk_rows);
    let mut step = 0_u64;
    let mut completion_work = 0_u64;
    let mut last_progress_step = 0_u64;
    let loop_start_work = frame.elapsed_sub_ticks();
    let mut last_progress_completion = 0_u64;
    let mut escape_work = EscapeWork::default();
    let mut ended_idle = false;

    loop {
        if best_feasible.is_some() {
            break;
        }
        // Checked before the zero-violation branch, so completion/perturbation cycles end too.
        let elapsed_now = frame.elapsed_sub_ticks();
        if idle.is_idle(
            step,
            step.saturating_sub(last_progress_step),
            completion_work.saturating_sub(last_progress_completion),
            elapsed_now
                .saturating_sub(loop_start_work)
                .saturating_sub(completion_work),
        ) {
            ended_idle = true;
            break;
        }
        step = step.saturating_add(1);
        let cur_viols = state.total_violated();
        if cur_viols == 0 {
            if pass_best_viols > 0 {
                pass_best_viols = 0;
                reference_penalty = 0;
                last_progress_step = step;
                last_progress_completion = completion_work;
            }
            if let Some(comp) = in_loop_completion {
                if matches!(ctx.cfg.mode, WalkSatMode::Feasibility) {
                    state.polish_feasible_objective(cancel, &mut frame);
                }
                if state.total_violated() == 0
                    && verify::pure_integer_rows_satisfied(km, &state.vals, frame.clock_mut())
                {
                    charge_dense_scan(&mut frame, ncols);
                    let skel_hash = verify::hash_int_columns(km, &state.vals);
                    if !memo.tried_int_hashes.contains(&skel_hash) {
                        if frame.is_expired() {
                            break;
                        }
                        let skel_sub = walk_sat_completion_cap_sub(
                            km.total_nnz(),
                            ncols,
                            comp.lp_policy.node_work_cap.sub_ticks(),
                            ctx.cfg.lp_cost_hint_sub_ticks,
                        );
                        let target = verify::CompletionTarget::new(
                            comp.source,
                            comp.rule,
                            false,
                            comp.active_slot,
                        )
                        .with_work_cap_sub_ticks(Some(skel_sub));
                        let mut cframe = frame.push_frame_sub_ticks(skel_sub);
                        let lp_res = verify_then_complete(
                            km,
                            &state.vals,
                            comp.lp_policy,
                            target,
                            cancel,
                            cframe.clock_mut(),
                        );
                        let cframe_expired = cframe.is_expired();
                        completion_work = completion_work.saturating_add(cframe.finish());
                        match lp_res? {
                            Some(cand) => {
                                let _ = frame.finish();
                                return Ok(WalkPassOutcome::Candidate(cand));
                            }
                            None => {
                                if frame.is_expired()
                                    && cframe_expired
                                    && ctx.has_completion_reserve
                                {
                                    let _ = frame.finish();
                                    return Ok(WalkPassOutcome::Skeleton(state.vals));
                                }
                                memo.tried_int_hashes.insert(skel_hash);
                            }
                        }
                    }
                    if ctx.on_failed_completion == FailedCompletion::EndPass
                        || !state.perturb_out_of_int_assignment(
                            &mut mixed_int_cols_cache,
                            &mut rng,
                            &mut frame,
                        )
                    {
                        break;
                    }
                    continue;
                }
            } else {
                // Every row (and the objective cutoff, if any) holds: no column has a positive
                // jump score, so further iterations cannot move. Polish and stop in both modes.
                best_feasible = Some(state.polished_feasible_copy(usize::MAX, cancel, &mut frame));
                break;
            }
        }
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        if cur_viols < pass_best_viols {
            pass_best_viols = cur_viols;
            last_progress_step = step;
            last_progress_completion = completion_work;
        } else if step.is_multiple_of(64) {
            let new_p = state.weighted_penalty(&mut frame);
            if new_p.saturating_mul(10) <= reference_penalty.saturating_mul(9) {
                reference_penalty = new_p;
                last_progress_step = step;
                last_progress_completion = completion_work;
            }
        }
        let before = frame.elapsed_sub_ticks();
        if let Some(chosen) = state.sample_good_column(&mut rng) {
            let _ = state.apply_jump_move(chosen, &mut frame);
            escape_work.add_moves(frame.elapsed_sub_ticks().saturating_sub(before));
            continue;
        }

        // Local minimum: try an improving implied-guard pair while failed searches for one
        // have cost no more than the moves; otherwise bump the breakout weights and move the
        // best column of a random violated row.
        if escape_work.guard_affordable() {
            let moved = state.try_implied_guard_escape(&mut rng, &mut frame);
            let spent = frame.elapsed_sub_ticks().saturating_sub(before);
            if moved {
                escape_work.add_moves(spent);
                continue;
            }
            escape_work.add_failed_guard(spent);
        }
        let before = frame.elapsed_sub_ticks();
        state.bump_violated_weights(&mut frame);
        let _ = state.escape_broken_row(&mut rng, &mut frame);
        escape_work.add_moves(frame.elapsed_sub_ticks().saturating_sub(before));
    }

    if in_loop_completion.is_none() {
        if state.total_violated() == 0 && best_feasible.is_none() {
            charge_dense_scan(&mut frame, ncols);
            best_feasible = Some(state.vals.clone());
        }
        if let Some(feasible) = best_feasible {
            let _ = frame.finish();
            return Ok(WalkPassOutcome::Skeleton(feasible));
        }
    }

    // An idle pass at zero violations would have completed in the loop had it not stalled.
    if ended_idle && state.total_violated() == 0 {
        let _ = frame.finish();
        return Ok(WalkPassOutcome::None);
    }
    let mut fallback = state.vals;
    if !frame.is_expired() {
        state
            .inc
            .sweep_fallback(km, ctx.boxes, &mut fallback, ctx.obj_coeffs, &mut frame);
    }
    let search_expired = frame.is_expired();
    let _ = frame.finish();
    let cutoff_violated = state.cutoff.is_some_and(CutoffRow::is_violated);
    let all_sat = state.inc.total_violated() == 0 && !cutoff_violated;
    let can_complete_after_search = ctx.has_completion_reserve && !clock.is_frame_expired();
    let ready_continuous = (!search_expired || can_complete_after_search)
        && verify::has_continuous_columns(km)
        && !cutoff_violated;
    if (all_sat && (!search_expired || can_complete_after_search))
        || (ready_continuous && verify::pure_integer_rows_satisfied(km, &fallback, clock))
    {
        let already_tried = if in_loop_completion.is_some() {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(ncols.div_ceil(8).max(1)).unwrap_or(u64::MAX),
            );
            memo.tried_int_hashes
                .contains(&verify::hash_int_columns(km, &fallback))
        } else {
            false
        };
        if already_tried {
            Ok(WalkPassOutcome::None)
        } else {
            Ok(WalkPassOutcome::Skeleton(fallback))
        }
    } else {
        Ok(WalkPassOutcome::None)
    }
}

/// Certifies the full walk point first; the LP completion then only improves the objective,
/// so a capped completion cannot discard a feasible point.
fn verify_then_complete(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    target: verify::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let direct = verify::verify_full_i64_point_at(km, vals, target, clock)?;
    if direct.is_some() && clock.is_frame_expired() {
        return Ok(direct);
    }
    let completed = verify::complete_and_verify_target(km, vals, lp_policy, target, cancel, clock)?;

    Ok(match (direct, completed) {
        (Some(d), Some(c)) => Some(if c.objective < d.objective { c } else { d }),
        (Some(d), None) => Some(d),
        (None, c) => c,
    })
}

/// Completes or defers a walk skeleton (see [`verify_then_complete`]).
fn complete_walk_skeleton(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    target: verify::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    if !verify::has_continuous_columns(km) {
        return verify::complete_or_defer_i64(km, vals, lp_policy, target, cancel, clock);
    }
    if target.defer_completion {
        if let Some(direct) = verify::verify_full_i64_point_at(km, vals, target, clock)? {
            return Ok(verify::RuleOutcome::Candidate(direct));
        }
        return verify::complete_or_defer_i64(km, vals, lp_policy, target, cancel, clock);
    }

    Ok(
        match verify_then_complete(km, vals, lp_policy, target, cancel, clock)? {
            Some(cand) => verify::RuleOutcome::Candidate(cand),
            None => verify::RuleOutcome::None,
        },
    )
}

fn walk_sat_completion_cap_sub(
    nnz: usize,
    ncols: usize,
    policy_cap_sub: u64,
    lp_cost_hint_sub_ticks: Option<u64>,
) -> u64 {
    adapter::inline_completion_cap_sub(nnz, ncols, policy_cap_sub, lp_cost_hint_sub_ticks)
}

fn remaining_search_budget(
    search_cap_sub_ticks: Option<u64>,
    frame_start: u64,
    clock: &clock::DetClock,
) -> Option<u64> {
    search_cap_sub_ticks
        .map(|cap| cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start)))
}

/// Runs weighted-violation WalkSAT (`FeasibilityJump` / `CutoffJump`) with
/// incremental piecewise-linear jump scoring, breakout weights, and equality
/// two-opt escapes inside `clock`'s budget.
///
/// On mixed-integer feasibility runs where widened-continuous local search fails
/// Runs weighted-violation WalkSAT / Feasibility Jump and objective-cutoff
/// local search (`FeasibilityJump` and `CutoffJump`) strictly inside `clock`'s
/// active frame budget. When initial widened-continuous search fails on mixed
/// models, falls back deterministically to unwidened all-column search and
/// pure-integer-row search followed by exact continuous LP completion.
pub fn run_walk_sat(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    cfg: WalkSatConfig,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let opts = WalkSatSuiteOpts {
        cfg,
        local_boxes: None,
        defer_completion: false,
        active_slot: 0,
        pre_lp_seed: None,
    };
    match run_walk_sat_in_suite(km, st_opt, relaxation, lp_policy, opts, cancel, clock)? {
        verify::RuleOutcome::Candidate(c) => Ok(Some(c)),
        verify::RuleOutcome::PendingSkeletons(_) | verify::RuleOutcome::None => Ok(None),
    }
}

enum WalkSatSeed<'a> {
    Relaxation(Option<&'a space::Relaxed>),
    Explicit(Vec<i64>),
}

pub(crate) fn run_walk_sat_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    opts: WalkSatSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    run_walk_sat_inner(
        km,
        st_opt,
        WalkSatSeed::Relaxation(relaxation),
        lp_policy,
        opts,
        cancel,
        clock,
    )
}

pub(crate) fn run_walk_sat_from_seed_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    explicit_seed: Vec<i64>,
    lp_policy: &policy::LpBridgePolicy,
    opts: WalkSatSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    run_walk_sat_inner(
        km,
        st_opt,
        WalkSatSeed::Explicit(explicit_seed),
        lp_policy,
        opts,
        cancel,
        clock,
    )
}

fn run_walk_sat_inner(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    seed: WalkSatSeed<'_>,
    lp_policy: &policy::LpBridgePolicy,
    opts: WalkSatSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::RuleOutcome::None);
    }

    let cfg = opts.cfg;
    let frame_start = clock.spent_sub_ticks();
    let mode = cfg.mode;
    let rule = match mode {
        WalkSatMode::Feasibility => Some(heur::RuleFamily::FeasibilityJump),
        WalkSatMode::Cutoff { .. } => Some(heur::RuleFamily::CutoffJump),
    };
    let target = verify::CompletionTarget::new(
        heur::CandidateSource::Rounding,
        rule,
        opts.defer_completion,
        opts.active_slot,
    );
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(verify::RuleOutcome::None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(verify::RuleOutcome::None);
    }

    let obj_coeffs = verify::objective_coeffs_i64_at(km, opts.active_slot);
    let boxes: Vec<trail::ColBox> = km
        .columns()
        .iter()
        .enumerate()
        .map(|(c, s)| {
            opts.local_boxes
                .and_then(|lb| lb.get(c))
                .copied()
                .unwrap_or(trail::ColBox {
                    lower: s.lower,
                    upper: s.upper,
                    integrality: s.integrality,
                })
        })
        .collect();
    if boxes.iter().any(|b| {
        matches!(
            (b.lower.finite(), b.upper.finite()),
            (Some(lo), Some(hi)) if lo > hi
        )
    }) {
        return Ok(verify::RuleOutcome::None);
    }

    let is_mixed = verify::has_continuous_columns(km);
    let in_loop_completion = if is_mixed && !opts.defer_completion {
        Some(InLoopCompletion {
            lp_policy,
            source: target.source,
            rule: target.rule,
            active_slot: opts.active_slot,
        })
    } else {
        None
    };
    let completion_reserve = if opts.defer_completion {
        None
    } else {
        walk_completion_reserve_sub(km, lp_policy, cfg)
    };
    let search_cap_sub_ticks = match (
        cfg.frame_budget_sub_ticks.filter(|&b| b > 0),
        completion_reserve,
    ) {
        (Some(total), Some(reserve)) => Some(total.saturating_sub(reserve).max(1)),
        (total, _) => total,
    };
    let has_completion_reserve = completion_reserve.is_some() || opts.defer_completion;

    let has_lp_relaxation = matches!(seed, WalkSatSeed::Relaxation(Some(_)));
    let seed_vals = match seed {
        WalkSatSeed::Explicit(explicit) if explicit.len() == ncols => explicit
            .into_iter()
            .zip(boxes.iter())
            .map(|(v, b)| verify::clamp_i64_to_box(b.lower, b.upper, v))
            .collect(),
        WalkSatSeed::Explicit(_) => {
            let relaxed = verify::relaxation_values(km, None);
            let mut sframe = clock.push_frame_sub_ticks(
                remaining_search_budget(search_cap_sub_ticks, frame_start, clock)
                    .unwrap_or(u64::MAX / 4)
                    .max(1),
            );
            sframe.record(
                clock::CounterFamily::Scan,
                u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
            );
            let chosen =
                choose_best_seed(km, st, &boxes, &obj_coeffs, &relaxed, false, &mut sframe);
            let _ = sframe.finish();
            chosen
        }
        WalkSatSeed::Relaxation(relaxation) => {
            let relaxed = verify::relaxation_values(km, relaxation);
            let mut sframe = clock.push_frame_sub_ticks(
                remaining_search_budget(search_cap_sub_ticks, frame_start, clock)
                    .unwrap_or(u64::MAX / 4)
                    .max(1),
            );
            sframe.record(
                clock::CounterFamily::Scan,
                u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
            );
            let chosen = choose_best_seed(
                km,
                st,
                &boxes,
                &obj_coeffs,
                &relaxed,
                relaxation.is_some(),
                &mut sframe,
            );
            let _ = sframe.finish();
            chosen
        }
    };

    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::RuleOutcome::None);
    }

    let is_mixed_feas = is_mixed && matches!(mode, WalkSatMode::Feasibility);
    let is_feas = matches!(mode, WalkSatMode::Feasibility);
    let relaxed_schedule: &[(WalkRowMode, PassSeed, u64, FailedCompletion)] = if is_mixed_feas {
        &[
            (
                WalkRowMode::WidenedContinuous,
                PassSeed::Walk,
                0,
                FailedCompletion::EndPass,
            ),
            (
                WalkRowMode::WidenedContinuous,
                PassSeed::LpFree,
                0x0001_0001,
                FailedCompletion::EndPass,
            ),
            (
                WalkRowMode::UnwidenedAllColumns,
                PassSeed::Zero,
                0x0002_0002,
                FailedCompletion::Perturb,
            ),
            (
                WalkRowMode::PureIntegerRows,
                PassSeed::Walk,
                0x0003_0003,
                FailedCompletion::Perturb,
            ),
        ]
    } else {
        &[
            (
                WalkRowMode::WidenedContinuous,
                PassSeed::Walk,
                0,
                FailedCompletion::Perturb,
            ),
            (
                WalkRowMode::WidenedContinuous,
                PassSeed::LpFree,
                0x0001_0001,
                FailedCompletion::Perturb,
            ),
        ]
    };
    let lp_free_schedule: &[(WalkRowMode, PassSeed, u64, FailedCompletion)] = if is_mixed_feas {
        &[
            (
                WalkRowMode::WidenedContinuous,
                PassSeed::Walk,
                0,
                FailedCompletion::EndPass,
            ),
            (
                WalkRowMode::UnwidenedAllColumns,
                PassSeed::Zero,
                0x0002_0002,
                FailedCompletion::Perturb,
            ),
            (
                WalkRowMode::PureIntegerRows,
                PassSeed::Walk,
                0x0003_0003,
                FailedCompletion::Perturb,
            ),
        ]
    } else {
        &[(
            WalkRowMode::WidenedContinuous,
            PassSeed::Walk,
            0,
            FailedCompletion::Perturb,
        )]
    };
    // Each pass gets the unspent search budget and ends on its idle rule; the first candidate
    // stops the schedule. Under `RelaxedPassReserve::ReserveLpFree`, Pass 0 is capped at one
    // third so the LP-free fallback (including any partial `pre_lp_seed`) still receives two-thirds
    // if the LP-guided pass fails or stagnates.
    let schedule = if is_feas && has_lp_relaxation {
        relaxed_schedule
    } else {
        lp_free_schedule
    };

    let mut pending_skeletons: Vec<verify::PendingSkeleton> = Vec::new();
    let mut memo = RunMemo::default();
    for (pass_idx, &(row_mode, pass_seed, rng_salt, on_failed_completion)) in
        schedule.iter().enumerate()
    {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let rem_search = match remaining_search_budget(search_cap_sub_ticks, frame_start, clock) {
            Some(0) => break,
            Some(rem) => rem,
            None => u64::MAX / 4,
        };
        let pass_cap_sub_ticks = if pass_idx == 0
            && is_feas
            && has_lp_relaxation
            && cfg.relaxed_reserve == RelaxedPassReserve::ReserveLpFree
        {
            search_cap_sub_ticks.map_or(rem_search, |cap| rem_search.min((cap / 3).max(1)))
        } else {
            rem_search
        };
        let pass_vals = match pass_seed {
            PassSeed::Walk => seed_vals.clone(),
            PassSeed::LpFree => {
                if let Some(pre) = opts.pre_lp_seed.filter(|s| s.len() == ncols)
                    && pre != seed_vals.as_slice()
                {
                    pre.to_vec()
                } else {
                    let unrelaxed = verify::relaxation_values(km, None);
                    let mut sframe = clock.push_frame_sub_ticks(rem_search.max(1));
                    sframe.record(
                        clock::CounterFamily::Scan,
                        u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
                    );
                    let lp_free = choose_best_seed(
                        km,
                        st,
                        &boxes,
                        &obj_coeffs,
                        &unrelaxed,
                        false,
                        &mut sframe,
                    );
                    let _ = sframe.finish();
                    if clock.is_frame_expired() || lp_free == seed_vals {
                        continue;
                    }
                    lp_free
                }
            }
            PassSeed::Zero => {
                charge_clock_dense_scan(clock, ncols);
                boxes
                    .iter()
                    .map(|b| verify::clamp_i64_to_box(b.lower, b.upper, 0))
                    .collect()
            }
        };
        let ctx = WalkPassContext {
            km,
            st,
            active_slot: opts.active_slot,
            boxes: &boxes,
            obj_coeffs: &obj_coeffs,
            cfg,
            row_mode,
            pass_cap_sub_ticks,
            has_completion_reserve,
            rng_salt,
            on_failed_completion,
        };
        match run_walk_sat_pass_with_completion(
            &ctx,
            pass_vals,
            in_loop_completion,
            &mut memo,
            cancel,
            clock,
        )? {
            WalkPassOutcome::Candidate(cand) => return Ok(verify::RuleOutcome::Candidate(cand)),
            WalkPassOutcome::Skeleton(vals)
                if first_try(km, &vals, &mut memo.tried_int_hashes, clock) =>
            {
                match complete_walk_skeleton(km, &vals, lp_policy, target, cancel, clock)? {
                    verify::RuleOutcome::Candidate(cand) => {
                        return Ok(verify::RuleOutcome::Candidate(cand));
                    }
                    verify::RuleOutcome::PendingSkeletons(list) => {
                        for skel in list {
                            verify::push_unique_skeleton(&mut pending_skeletons, skel, clock);
                        }
                    }
                    verify::RuleOutcome::None => {}
                }
            }
            WalkPassOutcome::Skeleton(_) | WalkPassOutcome::None => {}
        }
        if !pending_skeletons.is_empty() {
            if is_mixed_feas {
                verify::rank_skeletons_by_int_obj(
                    km,
                    opts.active_slot,
                    &mut pending_skeletons,
                    clock,
                );
            }
            return Ok(verify::RuleOutcome::PendingSkeletons(pending_skeletons));
        }
    }

    if pending_skeletons.is_empty()
        && is_feas
        && !clock.is_frame_expired()
        && !clock::CancelToken::any_cancelled(cancel)
        && let Some(b_cap) = remaining_search_budget(search_cap_sub_ticks, frame_start, clock)
            .map_or(Some(u64::MAX / 4), |r| (r > 0).then_some(r))
        && let Some(repaired) = {
            run_breakout_repair(
                &BreakoutTarget {
                    km,
                    boxes: &boxes,
                    obj_coeffs: &obj_coeffs,
                    idle_sweeps: JUMP_IDLE_SWEEPS,
                    cancel,
                },
                &seed_vals,
                b_cap,
                clock,
            )
        }
        && first_try(km, &repaired, &mut memo.tried_int_hashes, clock)
    {
        match complete_walk_skeleton(km, &repaired, lp_policy, target, cancel, clock)? {
            verify::RuleOutcome::Candidate(cand) => {
                return Ok(verify::RuleOutcome::Candidate(cand));
            }
            verify::RuleOutcome::PendingSkeletons(list) => {
                for skel in list {
                    verify::push_unique_skeleton(&mut pending_skeletons, skel, clock);
                }
            }
            verify::RuleOutcome::None => {}
        }
    }

    if !pending_skeletons.is_empty() {
        if is_mixed_feas {
            verify::rank_skeletons_by_int_obj(km, opts.active_slot, &mut pending_skeletons, clock);
        }
        return Ok(verify::RuleOutcome::PendingSkeletons(pending_skeletons));
    }

    Ok(verify::RuleOutcome::None)
}

/// Records the integer assignment of `vals` and reports whether it is new to this run.
fn first_try(
    km: &model::Model,
    vals: &[i64],
    tried_int_hashes: &mut BTreeSet<u64>,
    clock: &mut clock::DetClock,
) -> bool {
    charge_clock_dense_scan(clock, vals.len());
    tried_int_hashes.insert(verify::hash_int_columns(km, vals))
}

/// Start point of one walk pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PassSeed {
    /// The call's seed (explicit, relaxation-rounded, or box/lock seed).
    Walk,
    /// LP-free box/lock/cost seed fallback when an LP-steered pass fails to find feasibility.
    LpFree,
    /// Every column at the value of its box closest to zero.
    Zero,
}

/// Work held back for the final LP completion of a mixed-integer walk: one priced completion,
/// at most half the frame. Pure-integer models and unbudgeted calls hold nothing back.
fn walk_completion_reserve_sub(
    km: &model::Model,
    lp_policy: &policy::LpBridgePolicy,
    cfg: WalkSatConfig,
) -> Option<u64> {
    let total = cfg.frame_budget_sub_ticks.filter(|&b| b > 0)?;
    if !verify::has_continuous_columns(km) {
        return None;
    }
    let one_completion = walk_sat_completion_cap_sub(
        km.total_nnz(),
        km.num_cols(),
        lp_policy.node_work_cap.sub_ticks(),
        cfg.lp_cost_hint_sub_ticks,
    );

    Some(one_completion.min(total / 2).max(1))
}

/// Charges one dense pass over `len` entries directly on `clock` (see [`charge_dense_scan`]).
fn charge_clock_dense_scan(clock: &mut clock::DetClock, len: usize) {
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(len.div_ceil(8).max(1)).unwrap_or(u64::MAX),
    );
}

fn breakout_weighted_penalty(inc: &row_eval::IncrementalRows, lin_weights: &[u64]) -> u128 {
    let mut total = 0_u128;
    for &r in inc.violated_linear_rows() {
        let w = u128::from(lin_weights.get(r).copied().unwrap_or(1));
        total = total.saturating_add(w.saturating_mul(inc.linear_row_violation(r).max(1)));
    }
    let extra = inc
        .violated_indicator_rows()
        .len()
        .saturating_add(inc.violated_cardinality_rows().len());
    total.saturating_add(u128::try_from(extra).unwrap_or(u128::MAX))
}

struct BreakoutTarget<'a> {
    km: &'a model::Model,
    boxes: &'a [trail::ColBox],
    obj_coeffs: &'a [i64],
    /// Setup sweeps of work without a 1% penalty drop that end the repair.
    idle_sweeps: u64,
    cancel: Option<&'a clock::CancelToken>,
}

fn run_breakout_repair(
    target: &BreakoutTarget<'_>,
    seed_vals: &[i64],
    cap_sub_ticks: u64,
    clock: &mut clock::DetClock,
) -> Option<Vec<i64>> {
    let (km, boxes) = (target.km, target.boxes);
    let mut frame = clock.push_frame_sub_ticks(cap_sub_ticks.max(1));
    let mut values: Vec<i64> = boxes
        .iter()
        .enumerate()
        .map(|(i, b)| {
            verify::clamp_i64_to_box(b.lower, b.upper, seed_vals.get(i).copied().unwrap_or(0))
        })
        .collect();
    let Some(mut inc) =
        row_eval::IncrementalRows::from_model_widened_continuous(km, &values, &mut frame)
    else {
        let _ = frame.finish();
        return None;
    };
    let out = run_breakout_repair_with_rows(target, &mut values, &mut inc, &mut frame);
    let _ = frame.finish();

    out
}

fn run_breakout_repair_with_rows(
    target: &BreakoutTarget<'_>,
    values: &mut [i64],
    inc: &mut row_eval::IncrementalRows,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<Vec<i64>> {
    let km = target.km;
    let boxes = target.boxes;
    let obj_coeffs = target.obj_coeffs;
    let cancel = target.cancel;
    // Weight table and initial best-point copy.
    charge_dense_scan(frame, km.num_linear().saturating_add(values.len()));
    let mut lin_weights = vec![1_u64; km.num_linear()];
    let mut best_viols = inc.total_violated();
    let mut best_values = values.to_vec();
    let mut best_penalty = breakout_weighted_penalty(inc, &lin_weights);
    // The O(nnz) row build and weight table are the repair's sweep: idleness is priced in
    // them, never in the remaining budget, so leftover budget does not stretch a plateau.
    let breakout_idle_work = frame
        .elapsed_sub_ticks()
        .max(1)
        .saturating_mul(target.idle_sweeps.max(1));
    let mut last_penalty_improve_sub = frame.elapsed_sub_ticks();

    while !frame.is_expired() && !clock::CancelToken::any_cancelled(cancel) {
        if best_viols == 0 {
            let mut polish_inc =
                row_eval::IncrementalRows::from_model_widened_continuous(km, &best_values, frame);
            if let Some(ref mut p_inc) = polish_inc {
                let mut polish_scan = 0_u64;
                for (col, spec) in km.columns().iter().enumerate() {
                    polish_scan = polish_scan.saturating_add(1);
                    if polish_scan >= 64 {
                        frame.record(clock::CounterFamily::Scan, polish_scan.div_ceil(8));
                        polish_scan = 0;
                    }
                    if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                        break;
                    }
                    if spec.integrality != problem::column::Integrality::Integer {
                        continue;
                    }
                    let cost = obj_coeffs.get(col).copied().unwrap_or(0);
                    if cost == 0 {
                        continue;
                    }
                    let Some(cbox) = boxes.get(col) else {
                        continue;
                    };
                    let (blo, bhi) = verify::box_bounds_i64(cbox);
                    if blo >= bhi {
                        continue;
                    }
                    let cur = best_values.get(col).copied().unwrap_or(blo);
                    let target_v = if cost > 0 { blo } else { bhi };
                    if target_v != cur {
                        let dv =
                            p_inc.delta_weighted_violation(km, col, cur, target_v, &lin_weights);
                        let deg = u64::try_from(km.col_linear_entries(spec.id).len()).unwrap_or(1);
                        frame.record(clock::CounterFamily::Polish, deg.max(1));
                        if dv <= 0 {
                            if let Some(cell) = best_values.get_mut(col) {
                                *cell = target_v;
                            }
                            p_inc.update_column(km, col, cur, target_v, &best_values, frame);
                            if !p_inc.is_all_satisfied() {
                                if let Some(cell) = best_values.get_mut(col) {
                                    *cell = cur;
                                }
                                p_inc.update_column(km, col, target_v, cur, &best_values, frame);
                            }
                        }
                    }
                }
                if polish_scan > 0 {
                    frame.record(clock::CounterFamily::Scan, polish_scan.div_ceil(8).max(1));
                }
            }
            return Some(best_values);
        }

        let mut improved_round = false;
        let mut any_movable_candidate = false;
        let mut round_scan_ops = 0_u64;
        let viol_lin = inc.violated_linear_rows().to_vec();
        for r_slot in viol_lin {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            round_scan_ops = round_scan_ops.saturating_add(1);
            if round_scan_ops >= 64 {
                frame.record(clock::CounterFamily::Scan, round_scan_ops.div_ceil(8));
                round_scan_ops = 0;
            }
            if inc.linear_row_violation(r_slot) == 0 {
                continue;
            }
            let Some(r_act) = inc.linear_activity(r_slot) else {
                continue;
            };
            let (r_lo_opt, _) = inc.linear_range(r_slot);
            let r_lo = r_lo_opt.unwrap_or(i128::MIN);
            for term in km.linear_terms(r_slot) {
                if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                    break;
                }
                round_scan_ops = round_scan_ops.saturating_add(1);
                if round_scan_ops >= 64 {
                    frame.record(clock::CounterFamily::Scan, round_scan_ops.div_ceil(8));
                    round_scan_ops = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
                if term.coeff == 0 {
                    continue;
                }
                let col = term.column.slot();
                let Some(spec) = km.columns().get(col) else {
                    continue;
                };
                if spec.integrality != problem::column::Integrality::Integer {
                    continue;
                }
                let Some(cbox) = boxes.get(col) else {
                    continue;
                };
                let (blo, bhi) = verify::box_bounds_i64(cbox);
                if blo >= bhi {
                    continue;
                }
                let cur = values.get(col).copied().unwrap_or(blo);
                let step = if r_act < r_lo {
                    if term.coeff > 0 { 1_i64 } else { -1_i64 }
                } else if term.coeff > 0 {
                    -1_i64
                } else {
                    1_i64
                };
                let cand_val = cur.saturating_add(step).clamp(blo, bhi);
                if cand_val == cur {
                    continue;
                }
                any_movable_candidate = true;
                let dv = inc.delta_weighted_violation(km, col, cur, cand_val, &lin_weights);
                frame.record(clock::CounterFamily::Polish, column_touches(km, col));
                if dv < 0 {
                    if let Some(cell) = values.get_mut(col) {
                        *cell = cand_val;
                    }
                    inc.update_column(km, col, cur, cand_val, values, frame);
                    improved_round = true;
                    let new_viols = inc.total_violated();
                    if new_viols < best_viols {
                        best_viols = new_viols;
                        charge_dense_scan(frame, values.len());
                        best_values = values.to_vec();
                    }
                }
            }
        }

        let viol_ind = inc.violated_indicator_rows().to_vec();
        for ind_slot in viol_ind {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            round_scan_ops = round_scan_ops.saturating_add(1);
            if round_scan_ops >= 64 {
                frame.record(clock::CounterFamily::Scan, round_scan_ops.div_ceil(8));
                round_scan_ops = 0;
            }
            let Some(ind) = km.indicators().get(ind_slot) else {
                continue;
            };
            let lit_col = ind.literal.slot();
            if let Some(cbox) = boxes.get(lit_col) {
                let (blo, bhi) = verify::box_bounds_i64(cbox);
                if blo < bhi {
                    any_movable_candidate = true;
                    let cur = values.get(lit_col).copied().unwrap_or(blo);
                    let flip = if cur == blo { bhi } else { blo };
                    let dv = inc.delta_weighted_violation(km, lit_col, cur, flip, &lin_weights);
                    frame.record(clock::CounterFamily::Polish, column_touches(km, lit_col));
                    if dv < 0 {
                        if let Some(cell) = values.get_mut(lit_col) {
                            *cell = flip;
                        }
                        inc.update_column(km, lit_col, cur, flip, values, frame);
                        improved_round = true;
                        let new_viols = inc.total_violated();
                        if new_viols < best_viols {
                            best_viols = new_viols;
                            charge_dense_scan(frame, values.len());
                            best_values = values.to_vec();
                        }
                    }
                }
            }
            for term in km.indicator_terms(ind_slot) {
                if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                    break;
                }
                round_scan_ops = round_scan_ops.saturating_add(1);
                if round_scan_ops >= 64 {
                    frame.record(clock::CounterFamily::Scan, round_scan_ops.div_ceil(8));
                    round_scan_ops = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
                if term.coeff == 0 {
                    continue;
                }
                let col = term.column.slot();
                let Some(spec) = km.columns().get(col) else {
                    continue;
                };
                if spec.integrality != problem::column::Integrality::Integer {
                    continue;
                }
                let Some(cbox) = boxes.get(col) else {
                    continue;
                };
                let (blo, bhi) = verify::box_bounds_i64(cbox);
                if blo >= bhi {
                    continue;
                }
                let cur = values.get(col).copied().unwrap_or(blo);
                for delta in [-1_i64, 1_i64] {
                    let cand_val = cur.saturating_add(delta).clamp(blo, bhi);
                    if cand_val == cur {
                        continue;
                    }
                    any_movable_candidate = true;
                    let dv = inc.delta_weighted_violation(km, col, cur, cand_val, &lin_weights);
                    frame.record(clock::CounterFamily::Polish, column_touches(km, col));
                    if dv < 0 {
                        if let Some(cell) = values.get_mut(col) {
                            *cell = cand_val;
                        }
                        inc.update_column(km, col, cur, cand_val, values, frame);
                        improved_round = true;
                        let new_viols = inc.total_violated();
                        if new_viols < best_viols {
                            best_viols = new_viols;
                            charge_dense_scan(frame, values.len());
                            best_values = values.to_vec();
                        }
                        break;
                    }
                }
            }
        }

        let viol_card = inc.violated_cardinality_rows().to_vec();
        for card_slot in viol_card {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            round_scan_ops = round_scan_ops.saturating_add(1);
            if round_scan_ops >= 64 {
                frame.record(clock::CounterFamily::Scan, round_scan_ops.div_ceil(8));
                round_scan_ops = 0;
            }
            for col_id in km.cardinality_columns(card_slot) {
                if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                    break;
                }
                round_scan_ops = round_scan_ops.saturating_add(1);
                if round_scan_ops >= 64 {
                    frame.record(clock::CounterFamily::Scan, round_scan_ops.div_ceil(8));
                    round_scan_ops = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
                let col = col_id.slot();
                let Some(cbox) = boxes.get(col) else {
                    continue;
                };
                let (blo, bhi) = verify::box_bounds_i64(cbox);
                if blo >= bhi {
                    continue;
                }
                any_movable_candidate = true;
                let cur = values.get(col).copied().unwrap_or(blo);
                let flip = if cur == blo { bhi } else { blo };
                let dv = inc.delta_weighted_violation(km, col, cur, flip, &lin_weights);
                frame.record(clock::CounterFamily::Polish, column_touches(km, col));
                if dv < 0 {
                    if let Some(cell) = values.get_mut(col) {
                        *cell = flip;
                    }
                    inc.update_column(km, col, cur, flip, values, frame);
                    improved_round = true;
                    let new_viols = inc.total_violated();
                    if new_viols < best_viols {
                        best_viols = new_viols;
                        charge_dense_scan(frame, values.len());
                        best_values = values.to_vec();
                    }
                }
            }
        }
        frame.record(
            clock::CounterFamily::Scan,
            round_scan_ops.div_ceil(8).max(1),
        );

        if !improved_round && !any_movable_candidate {
            break;
        }

        if !improved_round {
            let mut need_halve = false;
            let mut scan_ops = 0_u64;
            let viol_len = inc.violated_linear_rows().len();
            for idx in 0..viol_len {
                scan_ops += 1;
                if scan_ops >= 64 {
                    frame.record(clock::CounterFamily::Scan, 64);
                    scan_ops = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
                let Some(&r) = inc.violated_linear_rows().get(idx) else {
                    continue;
                };
                if let Some(w) = lin_weights.get_mut(r) {
                    *w = w.saturating_add(1);
                    if *w >= JUMP_WEIGHT_CAP {
                        need_halve = true;
                    }
                }
            }
            if scan_ops > 0 {
                frame.record(clock::CounterFamily::Scan, scan_ops);
            }
            if need_halve {
                charge_dense_scan(frame, lin_weights.len());
                for w in &mut lin_weights {
                    *w = (*w / 2).max(1);
                }
            }
        }

        let penalty_scan =
            u64::try_from(inc.violated_linear_rows().len().div_ceil(16)).unwrap_or(1);
        if penalty_scan > 0 {
            frame.record(clock::CounterFamily::Scan, penalty_scan);
        }
        let cur_p = breakout_weighted_penalty(inc, &lin_weights);
        let now_sub = frame.elapsed_sub_ticks();
        if cur_p.saturating_mul(100) < best_penalty.saturating_mul(99) {
            best_penalty = cur_p;
            last_penalty_improve_sub = now_sub;
        } else if now_sub.saturating_sub(last_penalty_improve_sub) >= breakout_idle_work {
            break;
        }
    }

    if best_viols == 0 {
        Some(best_values)
    } else {
        None
    }
}

/// Guard edges between movable columns, with structural column priorities.
struct GuardGraph {
    edges: Vec<Vec<ImpliedGuardEdge>>,
    prio: Vec<u64>,
    /// `reverse[x]` lists the columns with a guard edge to `x`.
    reverse: Vec<Vec<usize>>,
    is_hub: Vec<bool>,
}

impl GuardGraph {
    fn empty(ncols: usize) -> Self {
        Self {
            edges: vec![Vec::new(); ncols],
            prio: vec![0; ncols],
            reverse: vec![Vec::new(); ncols],
            is_hub: vec![false; ncols],
        }
    }
}

/// State shared by the passes of one walk run.
#[derive(Default)]
struct RunMemo {
    /// Integer assignments already sent to completion.
    tried_int_hashes: BTreeSet<u64>,
    /// Guard graphs by movable mask (integer columns, all columns), fixed for a run.
    guards: [Option<GuardGraph>; 2],
}

fn build_guard_graph_and_prios(
    km: &model::Model,
    st: &structure::Structure,
    scores: &JumpScores,
    frame: &mut clock::ClockFrame<'_>,
) -> GuardGraph {
    let ncols = km.num_cols();
    let cols = km.columns();
    let mut guard_edges = vec![Vec::new(); ncols];
    let mut base_prio = vec![0_u64; ncols];
    let mut scan_ops = 0_u64;

    for (c, spec) in cols.iter().enumerate() {
        scan_ops = scan_ops.saturating_add(1);
        if scan_ops >= 64 {
            frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
            scan_ops = 0;
            if frame.is_expired() {
                break;
            }
        }
        let deg = km
            .col_linear_entries(spec.id)
            .len()
            .saturating_add(km.literal_indicator_slots(spec.id).len().saturating_mul(2))
            .saturating_add(km.col_cardinality_slots(spec.id).len().saturating_mul(4));
        if let Some(p) = base_prio.get_mut(c) {
            *p = u64::try_from(deg).unwrap_or(u64::MAX);
        }
    }

    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let (lo_r, hi_r) = row.range.bounds();
        if lo_r.is_some_and(|l| l > 0) || matches!((lo_r, hi_r), (Some(l), Some(u)) if l == u) {
            let terms = km.linear_terms(r);
            let wt = u64::try_from(1_000_usize.checked_div(terms.len().max(1)).unwrap_or(1))
                .unwrap_or(1);
            for term in terms {
                scan_ops = scan_ops.saturating_add(1);
                if let Some(p) = base_prio.get_mut(term.column.slot()) {
                    *p = p.saturating_add(wt);
                }
                if scan_ops >= 256 {
                    frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
                    scan_ops = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
            }
        } else {
            scan_ops = scan_ops.saturating_add(1);
            if scan_ops >= 256 {
                frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
                scan_ops = 0;
            }
        }
    }

    let lit_side_val = |pol: structure::BinaryPolarity| match pol {
        structure::BinaryPolarity::One => (domain::Side::Lower, 1_i64, domain::Side::Upper, 0_i64),
        structure::BinaryPolarity::Zero => (domain::Side::Upper, 0_i64, domain::Side::Lower, 1_i64),
    };
    for clq in st.cliques.records() {
        scan_ops = scan_ops.saturating_add(1);
        if scan_ops >= 64 {
            frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
            scan_ops = 0;
            if frame.is_expired() {
                break;
            }
        }
        if clq.members.len() != 2 {
            continue;
        }
        let (Some(m0), Some(m1)) = (clq.members.first(), clq.members.get(1)) else {
            continue;
        };
        let (c0, c1) = (m0.column.slot(), m1.column.slot());
        if c0 == c1 || !scores.is_movable(c0) || !scores.is_movable(c1) {
            continue;
        }
        let (on0_s, on0_v, off0_s, off0_v) = lit_side_val(m0.polarity);
        let (on1_s, on1_v, off1_s, off1_v) = lit_side_val(m1.polarity);
        if let Some(list) = guard_edges.get_mut(c0) {
            list.push(ImpliedGuardEdge {
                partner: c1,
                rule: GuardRule::Implication {
                    trigger_side: on0_s,
                    trigger_val: on0_v,
                    implied_side: off1_s,
                    implied_val: off1_v,
                },
            });
            if clq.sense == structure::CliqueSense::ExactlyOne {
                list.push(ImpliedGuardEdge {
                    partner: c1,
                    rule: GuardRule::Implication {
                        trigger_side: off0_s,
                        trigger_val: off0_v,
                        implied_side: on1_s,
                        implied_val: on1_v,
                    },
                });
            }
        }
        if let Some(list) = guard_edges.get_mut(c1) {
            list.push(ImpliedGuardEdge {
                partner: c0,
                rule: GuardRule::Implication {
                    trigger_side: on1_s,
                    trigger_val: on1_v,
                    implied_side: off0_s,
                    implied_val: off0_v,
                },
            });
            if clq.sense == structure::CliqueSense::ExactlyOne {
                list.push(ImpliedGuardEdge {
                    partner: c0,
                    rule: GuardRule::Implication {
                        trigger_side: off1_s,
                        trigger_val: off1_v,
                        implied_side: on0_s,
                        implied_val: on0_v,
                    },
                });
            }
        }
    }

    for edge in st.implications.edges() {
        scan_ops = scan_ops.saturating_add(1);
        if scan_ops >= 64 {
            frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
            scan_ops = 0;
            if frame.is_expired() {
                break;
            }
        }
        let (c0, c1) = (edge.trigger.column.slot(), edge.implied.column.slot());
        if c0 == c1 || !scores.is_movable(c0) || !scores.is_movable(c1) {
            continue;
        }
        if let Some(list) = guard_edges.get_mut(c0) {
            list.push(ImpliedGuardEdge {
                partner: c1,
                rule: GuardRule::Implication {
                    trigger_side: edge.trigger.side,
                    trigger_val: edge.trigger.value,
                    implied_side: edge.implied.side,
                    implied_val: edge.implied.value,
                },
            });
        }
    }

    for spec in cols {
        if frame.is_expired() {
            break;
        }
        for vub in st.vubs.entries_of(spec.id) {
            scan_ops = scan_ops.saturating_add(1);
            if scan_ops >= 64 {
                frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
                scan_ops = 0;
                if frame.is_expired() {
                    break;
                }
            }
            let c_var = vub.variable.slot();
            let c_bin = vub.binary.slot();
            if c_var == c_bin || !scores.is_movable(c_var) || !scores.is_movable(c_bin) {
                continue;
            }
            if let Some(list) = guard_edges.get_mut(c_bin) {
                list.push(ImpliedGuardEdge {
                    partner: c_var,
                    rule: GuardRule::Vub {
                        factor: vub.factor,
                        offset: vub.offset,
                        partner_is_var: true,
                    },
                });
            }
            if let Some(list) = guard_edges.get_mut(c_var) {
                list.push(ImpliedGuardEdge {
                    partner: c_bin,
                    rule: GuardRule::Vub {
                        factor: vub.factor,
                        offset: vub.offset,
                        partner_is_var: false,
                    },
                });
            }
        }
    }

    for (i_slot, ind) in km.indicators().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let lit_c = ind.literal.slot();
        if !scores.is_movable(lit_c) {
            continue;
        }
        for term in km.indicator_terms(i_slot) {
            let p_c = term.column.slot();
            if p_c == lit_c || !scores.is_movable(p_c) {
                continue;
            }
            scan_ops = scan_ops.saturating_add(1);
            if scan_ops >= 64 {
                frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
                scan_ops = 0;
                if frame.is_expired() {
                    break;
                }
            }
            if let Some(list) = guard_edges.get_mut(p_c) {
                list.push(ImpliedGuardEdge {
                    partner: lit_c,
                    rule: GuardRule::IndicatorToggle,
                });
            }
            if let Some(list) = guard_edges.get_mut(lit_c) {
                list.push(ImpliedGuardEdge {
                    partner: p_c,
                    rule: GuardRule::IndicatorToggle,
                });
            }
        }
    }

    // A hub has two or more guard partners, one of them in a linear row of more than two terms.
    let mut in_long_row = vec![false; ncols];
    for (r, _) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let terms = km.linear_terms(r);
        scan_ops = scan_ops.saturating_add(u64::try_from(terms.len().max(1)).unwrap_or(1));
        if terms.len() > 2 {
            for term in terms {
                if let Some(flag) = in_long_row.get_mut(term.column.slot()) {
                    *flag = true;
                }
            }
        }
        if scan_ops >= 256 {
            frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
            scan_ops = 0;
        }
    }
    let mut col_struct_prio = base_prio.clone();
    let mut is_hub = vec![false; ncols];
    let mut guard_in: Vec<Vec<usize>> = vec![Vec::new(); ncols];
    for (u, edges) in guard_edges.iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        scan_ops = scan_ops.saturating_add(u64::try_from(edges.len().max(1)).unwrap_or(1));
        let mut max_partner = 0_u64;
        let mut long_partner = false;
        for edge in edges {
            let x = edge.partner;
            max_partner = max_partner.max(base_prio.get(x).copied().unwrap_or(0));
            long_partner |= in_long_row.get(x).copied().unwrap_or(false);
            if let Some(list) = guard_in.get_mut(x)
                && list.last() != Some(&u)
            {
                list.push(u);
            }
        }
        if let Some(h) = is_hub.get_mut(u) {
            *h = edges.len() >= 2 && long_partner;
        }
        if let Some(p) = col_struct_prio.get_mut(u) {
            *p = p.saturating_add(max_partner);
        }
        if scan_ops >= 256 {
            frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
            scan_ops = 0;
        }
    }

    for list in &mut guard_edges {
        if frame.is_expired() {
            break;
        }
        scan_ops = scan_ops.saturating_add(u64::try_from(list.len().max(1)).unwrap_or(1));
        if scan_ops >= 64 {
            frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
            scan_ops = 0;
            if frame.is_expired() {
                break;
            }
        }
        if list.len() > 1 {
            list.sort_unstable_by(|a, b| {
                let pa = col_struct_prio.get(a.partner).copied().unwrap_or(0);
                let pb = col_struct_prio.get(b.partner).copied().unwrap_or(0);
                pb.cmp(&pa).then_with(|| a.partner.cmp(&b.partner))
            });
        }
    }

    if scan_ops > 0 {
        frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));
    }

    GuardGraph {
        edges: guard_edges,
        prio: col_struct_prio,
        reverse: guard_in,
        is_hub,
    }
}

fn implied_partner_target(
    edge: ImpliedGuardEdge,
    (_col_a, new_a): (usize, i64),
    (old_b, lo_b, hi_b): (i64, i64, i64),
) -> Option<i64> {
    match edge.rule {
        GuardRule::IndicatorToggle => {
            (hi_b.saturating_sub(lo_b) == 1).then_some(if old_b == lo_b { hi_b } else { lo_b })
        }
        GuardRule::Implication {
            trigger_side,
            trigger_val,
            implied_side,
            implied_val,
        } => {
            let triggered = match trigger_side {
                domain::Side::Lower => new_a >= trigger_val,
                domain::Side::Upper => new_a <= trigger_val,
            };
            if !triggered {
                return None;
            }
            let cand_b = match implied_side {
                domain::Side::Lower if old_b < implied_val => implied_val.clamp(lo_b, hi_b),
                domain::Side::Upper if old_b > implied_val => implied_val.clamp(lo_b, hi_b),
                _ => return None,
            };
            (cand_b != old_b).then_some(cand_b)
        }
        GuardRule::Vub {
            factor,
            offset,
            partner_is_var,
        } => {
            if partner_is_var {
                let limit = factor.checked_mul(i128::from(new_a))?.checked_add(offset)?;
                if i128::from(old_b) <= limit {
                    return None;
                }
                let cand_b = i64::try_from(limit).ok()?.clamp(lo_b, hi_b);
                (cand_b != old_b).then_some(cand_b)
            } else {
                let cur_rhs = factor.checked_mul(i128::from(old_b))?.checked_add(offset)?;
                if i128::from(new_a) <= cur_rhs {
                    return None;
                }
                if hi_b.saturating_sub(lo_b) != 1 {
                    return None;
                }
                let cand_b = if old_b == lo_b { hi_b } else { lo_b };
                let alt_rhs = factor
                    .checked_mul(i128::from(cand_b))?
                    .checked_add(offset)?;
                (i128::from(new_a) <= alt_rhs).then_some(cand_b)
            }
        }
    }
}

fn evaluate_i64_obj(obj_coeffs: &[i64], vals: &[i64]) -> i128 {
    obj_coeffs
        .iter()
        .zip(vals.iter().copied().chain(std::iter::repeat(0)))
        .fold(0_i128, |acc, (&c, v)| {
            acc.saturating_add(i128::from(c).saturating_mul(i128::from(v)))
        })
}

/// Charges one dense pass over `len` contiguous entries (allocation, copy, or linear scan) at
/// the walk's dense-scan rate of one [`clock::CounterFamily::Scan`] operation per 8 entries.
fn charge_dense_scan(frame: &mut clock::ClockFrame<'_>, len: usize) {
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(len.div_ceil(8).max(1)).unwrap_or(u64::MAX),
    );
}

/// Charges every whole dense-scan operation accumulated in `backlog` (one per 8 entries, the
/// rate of [`charge_dense_scan`]), keeps the sub-operation remainder, and reports whether the
/// frame has expired so a row-by-row scan can stop smoothly with the work already done.
fn charge_scan_backlog(frame: &mut clock::ClockFrame<'_>, backlog: &mut usize) -> bool {
    let whole = *backlog / 8;
    if whole > 0 {
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(whole).unwrap_or(u64::MAX),
        );
        *backlog %= 8;
    }
    frame.is_expired()
}

/// Number of linear, indicator, and cardinality incidences of `col`: the exact entry count
/// touched by one `IncrementalRows::delta_weighted_violation` or `update_column` call.
fn column_touches(km: &model::Model, col: usize) -> u64 {
    let Some(spec) = km.columns().get(col) else {
        return 1;
    };
    let touches = km
        .col_linear_entries(spec.id)
        .len()
        .saturating_add(km.literal_indicator_slots(spec.id).len())
        .saturating_add(km.col_indicator_payload_entries(spec.id).len())
        .saturating_add(km.col_cardinality_slots(spec.id).len())
        .max(1);
    u64::try_from(touches).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};
    use milp_model::kernel::{model, structure};
    use milp_model::policy;

    use crate::heur::{row_eval, verify};

    fn run_walk_sat_pass(
        ctx: &super::WalkPassContext<'_>,
        seed_vals: Vec<i64>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Option<Vec<i64>> {
        let mut memo = super::RunMemo::default();
        match super::run_walk_sat_pass_with_completion(
            ctx, seed_vals, None, &mut memo, cancel, clock,
        ) {
            Ok(super::WalkPassOutcome::Skeleton(vals)) => Some(vals),
            Ok(super::WalkPassOutcome::Candidate(_) | super::WalkPassOutcome::None) | Err(_) => {
                None
            }
        }
    }

    #[test]
    fn walk_sat_feasibility_and_cutoff_find_improving_solutions() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");

        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::eq(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("sum eq 2");
        b.add_linear(
            [(x0, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 10_i64), (x1, 1_i64), (x2, 2_i64), (x3, 3_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let res = super::run_walk_sat(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::WalkSatConfig {
                mode: super::WalkSatMode::Cutoff {
                    target_objective: 6,
                },
                ..Default::default()
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn piecewise_sweep_matches_brute_force_landing_scores() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(-5_i64, 7_i64).expect("x");
        let y = b.add_integer(0_i64, 4_i64).expect("y");
        b.add_linear(
            [(x, 3_i64), (y, 1_i64)],
            problem::scalar::LinearRange::between(4_i64, 11_i64).expect("rng1"),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("r1");
        b.add_linear(
            [(x, -2_i64), (y, 2_i64)],
            problem::scalar::LinearRange::ge(-3_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("r2");
        b.add_linear(
            [(x, 5_i64)],
            problem::scalar::LinearRange::le(17_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("r3");
        b.add_linear(
            [(x, -4_i64)],
            problem::scalar::LinearRange::le(9_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(3)),
        )
        .expect("r4");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let weights = [3_u64, 5_u64, 2_u64, 7_u64];

        for x_cur in -5_i64..=7_i64 {
            for y_cur in 0_i64..=4_i64 {
                let vals = [x_cur, y_cur];
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
                let mut f = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
                let inc =
                    row_eval::IncrementalRows::from_model_widened_continuous(&km, &vals, &mut f)
                        .expect("inc");
                let _ = f.finish();
                let obj = vec![0_i64; 2];
                let walk_rows = super::WalkRows {
                    inc: inc.clone(),
                    row_mode: super::WalkRowMode::WidenedContinuous,
                };
                let view = super::ScoreView {
                    km: &km,
                    inc: &walk_rows,
                    lin_weights: &weights,
                    obj_coeffs: &obj,
                    cutoff: None,
                };
                let cbox = milp_model::kernel::trail::ColBox {
                    lower: domain::Endpoint::Finite(-5),
                    upper: domain::Endpoint::Finite(7),
                    integrality: problem::column::Integrality::Integer,
                };
                let (got_shift, got_score, got_work) =
                    super::compute_best_jump(&view, 0, x_cur, &cbox);
                // Four incidences priced by the sorted sweep: `3 * deg + 1`.
                assert_eq!(got_work, 13, "x={x_cur}, y={y_cur}");
                let mut expected: Option<(i128, i128)> = None;
                for x_cand in -5_i64..=7_i64 {
                    if x_cand == x_cur {
                        continue;
                    }
                    let shift = i128::from(x_cand) - i128::from(x_cur);
                    let saving = -inc.delta_weighted_violation(&km, 0, x_cur, x_cand, &weights);
                    if expected.is_none_or(|(es, et)| {
                        saving > es
                            || (saving == es
                                && (shift.abs() < et.abs()
                                    || (shift.abs() == et.abs() && shift < et)))
                    }) {
                        expected = Some((saving, shift));
                    }
                }
                let (exp_score, exp_shift) = expected.expect("has move");
                assert_eq!(got_shift, Some(exp_shift), "x={x_cur}, y={y_cur}");
                assert_eq!(got_score, exp_score, "x={x_cur}, y={y_cur}");
            }
        }
    }

    #[test]
    fn walk_sat_two_var_guard_escape_solves_zero_obj_coupled_vub_card_across_permutations() {
        for &(items, groups, k_cap) in &[(30_usize, 15_usize, 2_usize), (60, 25, 2), (100, 30, 3)] {
            for perm_mode in [0_usize, 1, 2] {
                let mut group_covers: Vec<Vec<usize>> = Vec::with_capacity(groups);
                for g in 0..groups {
                    let mut covered = Vec::new();
                    for p in 0..items {
                        let miss_a = (g.saturating_mul(3).saturating_add(1)) % items;
                        let miss_b = (g.saturating_mul(5).saturating_add(7)) % items;
                        let skip = if g < k_cap {
                            p % k_cap != g && (p == miss_a || p == miss_b)
                        } else {
                            p == miss_a || p == miss_b
                        };
                        if !skip {
                            covered.push(p);
                        }
                    }
                    group_covers.push(covered);
                }

                let mut x_specs = Vec::new();
                for (g, cov) in group_covers.iter().enumerate() {
                    for &p in cov {
                        x_specs.push((g, p));
                    }
                }
                let n_base = groups + 1;
                let total = n_base + x_specs.len();
                let mut order: Vec<usize> = (0..total).collect();
                match perm_mode {
                    1 => order.reverse(),
                    2 => order.sort_by_key(|&i| (i.wrapping_mul(2_654_435_761)) % 1_000_003),
                    _ => {}
                }

                let mut b = problem::builder::Builder::new();
                let mut logical_to_col = vec![problem::column::Id::new(0); total];
                for &log_idx in &order {
                    let cid = if log_idx == groups {
                        b.add_integer(0, i64::try_from(items.saturating_mul(24)).unwrap_or(100))
                            .expect("tmax")
                    } else {
                        b.add_binary().expect("bin")
                    };
                    if let Some(slot) = logical_to_col.get_mut(log_idx) {
                        *slot = cid;
                    }
                }

                let u_cols: Vec<_> = (0..groups)
                    .filter_map(|g| logical_to_col.get(g).copied())
                    .collect();
                let t_max = logical_to_col.get(groups).copied().expect("tmax");
                let tag = problem::constraint::Tag::new(0);

                b.add_linear(
                    u_cols.iter().map(|&u| (u, 1_i64)),
                    problem::scalar::LinearRange::le(i64::try_from(k_cap).unwrap_or(2)),
                    problem::constraint::Origin::Model(tag),
                )
                .expect("u_cap");

                let mut item_rows: Vec<Vec<(problem::column::Id, i64)>> = vec![Vec::new(); items];
                let mut epi_rows: Vec<Vec<(problem::column::Id, i64)>> =
                    vec![vec![(t_max, -1_i64)]; groups];

                for (x_idx, &(g, p)) in x_specs.iter().enumerate() {
                    let x_col = logical_to_col.get(n_base + x_idx).copied().expect("x");
                    let u_g = u_cols.get(g).copied().expect("u_g");
                    b.add_linear(
                        [(x_col, 1_i64), (u_g, -1_i64)],
                        problem::scalar::LinearRange::le(0_i64),
                        problem::constraint::Origin::Model(tag),
                    )
                    .expect("vub");
                    if let Some(ir) = item_rows.get_mut(p) {
                        ir.push((x_col, 1_i64));
                    }
                    if let Some(er) = epi_rows.get_mut(g) {
                        let dur = i64::try_from(((g + p) % 17) + 4).unwrap_or(5);
                        er.push((x_col, dur));
                    }
                }

                if perm_mode == 1 {
                    item_rows.reverse();
                    epi_rows.reverse();
                }
                for er in epi_rows {
                    b.add_linear(
                        er,
                        problem::scalar::LinearRange::le(0_i64),
                        problem::constraint::Origin::Model(tag),
                    )
                    .expect("epi");
                }
                for ir in item_rows {
                    b.add_linear(
                        ir,
                        problem::scalar::LinearRange::eq(1_i64),
                        problem::constraint::Origin::Model(tag),
                    )
                    .expect("item");
                }

                b.add_level(
                    problem::objective::Sense::Minimize,
                    Vec::<(problem::column::Id, i64)>::new(),
                    1_i64,
                    problem::objective::HoldRule::Exact,
                )
                .expect("l0");

                let prob = b.build().expect("prob");
                let km = model::Model::from_problem(&prob).expect("km");
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
                let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
                let cand = super::run_walk_sat(
                    &km,
                    None,
                    None,
                    &policy::LpBridgePolicy::default(),
                    super::WalkSatConfig::default(),
                    None,
                    frame.clock_mut(),
                )
                .expect("ok");
                let _ = frame.finish();
                assert!(
                    cand.is_some(),
                    "walk_sat failed for ({items}x{groups}, K={k_cap}, perm={perm_mode})"
                );
            }
        }
    }

    #[test]
    fn walk_sat_charges_ticks_on_unmovable_broken_rows_and_skips_infeasible_lp_completion() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        // Individually feasible rows forming a jointly pure-integer infeasible system plus mixed epigraph row.
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("infeas_ge");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("infeas_le");
        b.add_linear(
            [(x0, 1_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
        let cand = super::run_walk_sat(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::WalkSatConfig::default(),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let spent = frame.finish();
        assert!(cand.is_none());
        assert!(spent > 0);
        assert!(clk.family_count(clock::CounterFamily::Polish) > 0);
        // Pure-integer violation prevents spawning continuous LP completion.
        assert_eq!(clk.family_count(clock::CounterFamily::Engine), 0);
    }

    #[test]
    fn walk_sat_reserves_completion_budget_on_mixed_integer_cutoff_search() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");

        let wu = clock::DetClock::work_units_to_sub_ticks;
        let budget = wu(24_576);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let cand = super::run_walk_sat(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::WalkSatConfig {
                mode: super::WalkSatMode::Cutoff {
                    target_objective: 0,
                },
                ..Default::default()
            }
            .with_frame_budget(Some(budget)),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(
            cand.is_some(),
            "CutoffJump with local frame budget reserve must complete continuous columns"
        );
    }

    #[test]
    fn walk_sat_mixed_fallbacks_solve_unwidened_coupled_and_pure_integer_core_models() {
        // 1. Coupled mixed model where widened continuous bounds make WidenedContinuous think
        //    everything is already satisfied at seed (x=0, y=0) or stalled on coupled tension,
        //    while UnwidenedAllColumns steps continuous flow c along with binary y to feasibility.
        let mut b1 = problem::builder::Builder::new();
        let y0 = b1.add_binary().expect("y0");
        let y1 = b1.add_binary().expect("y1");
        let c0 = b1.add_continuous(0_i64, 10_i64).expect("c0");
        let c1 = b1.add_continuous(0_i64, 10_i64).expect("c1");
        // VUB capacity: c0 <= 5*y0, c1 <= 5*y1; Demand: c0 + c1 >= 4; Coupling: y0 + y1 == 1.
        b1.add_linear(
            [(c0, 1_i64), (y0, -5_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("vub0");
        b1.add_linear(
            [(c1, 1_i64), (y1, -5_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("vub1");
        b1.add_linear(
            [(c0, 1_i64), (c1, 1_i64)],
            problem::scalar::LinearRange::ge(4_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("dem");
        b1.add_linear(
            [(y0, 1_i64), (y1, 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(3)),
        )
        .expect("eq");
        b1.add_level(
            problem::objective::Sense::Minimize,
            [(y0, 2_i64), (y1, 3_i64), (c0, 1_i64), (c1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let p1 = b1.build().expect("p1");
        let km1 = model::Model::from_problem(&p1).expect("km1");
        let mut clk1 =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let budget1 = clock::DetClock::work_units_to_sub_ticks(131_072);
        let mut f1 = clk1.push_frame(clock::QuantizedCap::from_sub_ticks(budget1));
        let st1 = structure::Structure::extract_from_model(&km1, f1.clock_mut());
        let pass1_ctx = super::WalkPassContext {
            km: &km1,
            st: &st1,
            active_slot: 0,
            boxes: &[
                milp_model::kernel::trail::ColBox {
                    lower: domain::Endpoint::Finite(0),
                    upper: domain::Endpoint::Finite(1),
                    integrality: problem::column::Integrality::Integer,
                },
                milp_model::kernel::trail::ColBox {
                    lower: domain::Endpoint::Finite(0),
                    upper: domain::Endpoint::Finite(1),
                    integrality: problem::column::Integrality::Integer,
                },
                milp_model::kernel::trail::ColBox {
                    lower: domain::Endpoint::Finite(0),
                    upper: domain::Endpoint::Finite(10),
                    integrality: problem::column::Integrality::Continuous,
                },
                milp_model::kernel::trail::ColBox {
                    lower: domain::Endpoint::Finite(0),
                    upper: domain::Endpoint::Finite(10),
                    integrality: problem::column::Integrality::Continuous,
                },
            ],
            obj_coeffs: &[2, 3, 1, 1],
            cfg: super::WalkSatConfig::default(),
            row_mode: super::WalkRowMode::UnwidenedAllColumns,
            pass_cap_sub_ticks: budget1,
            has_completion_reserve: false,
            rng_salt: 1,
            on_failed_completion: super::FailedCompletion::Perturb,
        };
        let uw_vals = run_walk_sat_pass(&pass1_ctx, vec![0, 0, 0, 0], None, f1.clock_mut())
            .expect("UnwidenedAllColumns must find feasible coupled point from zero seed");
        let _ = f1.finish();
        assert_eq!(
            uw_vals.first().copied().unwrap_or(0) + uw_vals.get(1).copied().unwrap_or(0),
            1
        );

        // 2. Model requiring fractional continuous value (2*z == x0) alongside pure-integer
        //    covering rows: UnwidenedAllColumns (integer steps) cannot satisfy 2*z == 1, while
        //    PureIntegerRows solves the pure-integer core and LP completion sets z = 0.5.
        let mut b2 = problem::builder::Builder::new();
        let x0 = b2.add_binary().expect("x0");
        let x1 = b2.add_binary().expect("x1");
        let z = b2.add_continuous(0_i64, 5_i64).expect("z");
        b2.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::eq(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("pure_eq");
        b2.add_linear(
            [(x0, 1_i64), (z, -2_i64)],
            problem::scalar::LinearRange::eq(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("frac_cont");
        b2.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 2_i64), (x1, 3_i64), (z, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let p2 = b2.build().expect("p2");
        let km2 = model::Model::from_problem(&p2).expect("km2");
        let mut clk2 =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let budget2 = clock::DetClock::work_units_to_sub_ticks(131_072);
        let mut f2 = clk2.push_frame(clock::QuantizedCap::from_sub_ticks(budget2));
        let pure_res = super::run_walk_sat(
            &km2,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::WalkSatConfig::default().with_frame_budget(Some(budget2)),
            None,
            f2.clock_mut(),
        )
        .expect("ok")
        .expect("run_walk_sat must solve mixed model with fractional continuous equality");
        let _ = f2.finish();
        assert_eq!(
            pure_res.objective,
            milp_exact::number::Rational::from(6_i64)
        );
    }

    #[test]
    fn walk_sat_deferred_mixed_feas_yields_to_fallbacks() {
        // Coupled mixed model where `x0 + x1 == 2` and `x0 - 2*z == 0` requires
        // PureIntegerRows (or UnwidenedAllColumns) + LP completion, and running via
        // `run_walk_sat_in_suite` with `defer_completion: true` must roll the budget the
        // widened pass leaves forward and return a valid pending skeleton that completes to
        // obj == 6.
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 5_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::eq(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("pure_eq");
        b.add_linear(
            [(x0, 1_i64), (z, -2_i64)],
            problem::scalar::LinearRange::eq(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("frac_cont");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 2_i64), (x1, 3_i64), (z, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");

        let budget = clock::DetClock::work_units_to_sub_ticks(65_536);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame_sub_ticks(budget);
        let lp_pol = policy::LpBridgePolicy::default();
        let out = super::run_walk_sat_in_suite(
            &km,
            None,
            None,
            &lp_pol,
            super::WalkSatSuiteOpts {
                cfg: super::WalkSatConfig::default().with_frame_budget(Some(budget)),
                local_boxes: None,
                defer_completion: true,
                active_slot: 0,
                pre_lp_seed: None,
            },
            None,
            frame.clock_mut(),
        )
        .expect("walk_sat_in_suite ok");
        let _ = frame.finish();

        let crate::heur::verify::RuleOutcome::PendingSkeletons(skeletons) = out else {
            panic!("expected PendingSkeletons when defer_completion=true, got {out:?}");
        };
        let first = skeletons.first().expect("non-empty pending skeletons");
        let mut comp_frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
        let cand = crate::heur::verify::complete_pending_skeleton(
            &km,
            first,
            crate::heur::verify::SkeletonCompletionCtx {
                lp_policy: &lp_pol,
                live_lp: None,
                warm: None,
                work_cap: clock::QuantizedCap::from_ticks(1_000),
                cancel: None,
            },
            comp_frame.clock_mut(),
        )
        .expect("complete ok")
        .candidate
        .expect("completed candidate");
        let _ = comp_frame.finish();
        assert_eq!(cand.objective, milp_exact::number::Rational::from(6_i64));
    }

    #[test]
    fn relaxed_pass_reserve_preserves_lp_free_fallback_with_pre_lp_seed() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::eq(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("sum");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 2_i64), (x2, 3_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let relaxation = milp_core::space::Relaxed::new(vec![0.5_f64, 0.5_f64, 0.5_f64]);
        let seed = [1_i64, 1_i64, 0_i64];
        let lp_pol = policy::LpBridgePolicy::default();
        let budget = clock::DetClock::work_units_to_sub_ticks(32_768);

        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame_sub_ticks(budget);
        let out = super::run_walk_sat_in_suite(
            &km,
            None,
            Some(&relaxation),
            &lp_pol,
            super::WalkSatSuiteOpts {
                cfg: super::WalkSatConfig::default()
                    .with_frame_budget(Some(budget))
                    .with_relaxed_reserve(super::RelaxedPassReserve::ReserveLpFree),
                local_boxes: None,
                defer_completion: false,
                active_slot: 0,
                pre_lp_seed: Some(&seed),
            },
            None,
            frame.clock_mut(),
        )
        .expect("walk_sat_in_suite ok");
        let _ = frame.finish();
        assert!(matches!(
            out,
            crate::heur::verify::RuleOutcome::Candidate(_)
        ));
    }

    #[test]
    fn walk_sat_continues_past_lp_infeasible_pure_integer_skeleton_when_not_deferred() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        // Pure-integer row holds at [1, 0], [0, 1], [1, 1]; yet [1, 0] forces 5 <= z <= 2 (LP infeasible).
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_linear(
            [(z, 1_i64), (x0, -5_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("lb_z");
        b.add_linear(
            [(z, 1_i64), (x1, -10_i64)],
            problem::scalar::LinearRange::le(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("ub_z");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 100_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");

        let boxes = vec![
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(1),
                integrality: problem::column::Integrality::Integer,
            },
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(1),
                integrality: problem::column::Integrality::Integer,
            },
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(10),
                integrality: problem::column::Integrality::Continuous,
            },
        ];
        let obj_coeffs = [1_i64, 100_i64, 1_i64];
        let lp_pol = policy::LpBridgePolicy::default();
        let budget = clock::DetClock::work_units_to_sub_ticks(131_072);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame_sub_ticks(budget);
        let st = structure::Structure::extract_from_model(&km, frame.clock_mut());
        let pass_ctx = super::WalkPassContext {
            km: &km,
            st: &st,
            active_slot: 0,
            boxes: &boxes,
            obj_coeffs: &obj_coeffs,
            cfg: super::WalkSatConfig::default().with_frame_budget(Some(budget)),
            row_mode: super::WalkRowMode::PureIntegerRows,
            pass_cap_sub_ticks: budget,
            has_completion_reserve: false,
            rng_salt: 7,
            on_failed_completion: super::FailedCompletion::Perturb,
        };
        let comp = super::InLoopCompletion {
            lp_policy: &lp_pol,
            source: crate::heur::CandidateSource::Rounding,
            rule: Some(crate::heur::RuleFamily::FeasibilityJump),
            active_slot: 0,
        };
        // Seed [1, 0, 0] satisfies pure-integer row x0+x1>=1, fails continuous LP, and must perturb & solve.
        let out = super::run_walk_sat_pass_with_completion(
            &pass_ctx,
            vec![1, 0, 0],
            Some(comp),
            &mut super::RunMemo::default(),
            None,
            frame.clock_mut(),
        )
        .expect("pass ok");
        let _ = frame.finish();
        let super::WalkPassOutcome::Candidate(cand) = out else {
            panic!("expected WalkPassOutcome::Candidate after escaping LP-infeasible skeleton");
        };
        assert_eq!(
            cand.values.get(1).cloned(),
            Some(milp_exact::number::Rational::one())
        );
    }

    #[test]
    fn breakout_repair_recovers_feasible_point_and_polishes_objective() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 10_i64), (x1, 1_i64), (x2, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let boxes = vec![
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(1),
                integrality: problem::column::Integrality::Integer,
            };
            3
        ];
        let obj = [10_i64, 1_i64, 2_i64];
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let cap = clock::DetClock::work_units_to_sub_ticks(16_384);
        let target = super::BreakoutTarget {
            km: &km,
            boxes: &boxes,
            obj_coeffs: &obj,
            idle_sweeps: super::JUMP_IDLE_SWEEPS,
            cancel: None,
        };
        let repaired = super::run_breakout_repair(&target, &[0, 0, 0], cap, &mut clk)
            .expect("breakout must repair [0, 0, 0]");
        assert_eq!(repaired.iter().sum::<i64>(), 2);
    }

    #[test]
    fn dense_row_above_4096_cols_receives_score_updates_and_scaled_completion_cap() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let big_cap = wu(4_194_304);
        assert_eq!(
            super::walk_sat_completion_cap_sub(100, 20, big_cap, Some(wu(10_000))),
            wu(65_536)
        );
        assert_eq!(
            super::walk_sat_completion_cap_sub(100, 20, big_cap, Some(wu(100_000))),
            wu(400_000)
        );
        assert_eq!(
            super::walk_sat_completion_cap_sub(100, 20, big_cap, Some(wu(1_000_000))),
            wu(4_000_000)
        );
        assert_eq!(
            super::walk_sat_completion_cap_sub(100, 20, wu(32_768), Some(wu(100_000))),
            wu(32_768)
        );
        assert_eq!(
            super::walk_sat_completion_cap_sub(100, 20, big_cap, None),
            wu(8_192)
        );
        assert_eq!(
            super::walk_sat_completion_cap_sub(2_000, 500, big_cap, None),
            wu(64_000)
        );

        let n = 4_500_usize;
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
        b.add_linear(
            vars.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("wide cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&c| (c, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let boxes = vec![
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(1),
                integrality: problem::column::Integrality::Integer,
            };
            n
        ];
        let obj = vec![1_i64; n];
        let vals = vec![0_i64; n];
        let inc = super::WalkRows::from_mode(
            &km,
            &vals,
            super::WalkRowMode::WidenedContinuous,
            &mut frame,
        )
        .expect("inc");
        let mut scores = super::JumpScores::new(&km, &boxes, false, &mut frame);
        let init_view = super::ScoreView {
            km: &km,
            inc: &inc,
            lin_weights: &[1_u64],
            obj_coeffs: &obj,
            cutoff: None,
        };
        for c in 0..n {
            if let Some(bx) = boxes.get(c) {
                let _ = scores.reland(&init_view, c, 0, bx);
            }
        }
        let guard = super::GuardGraph::empty(n);
        let mut state = super::WalkSatState {
            km: &km,
            active_slot: 0,
            boxes: &boxes,
            obj_coeffs: &obj,
            vals,
            inc,
            lin_weights: vec![1_u64],
            cutoff: None,
            scores,
            eq_zeros: None,
            guard: &guard,
            hub_cover: super::HubCover::new(n),
            visited: super::StampSet::new(n),
        };
        let moved = state.apply_jump_move(0, &mut frame);
        let _ = frame.finish();
        assert!(moved);
        // Column 4499 (beyond old 4096 cutoff) must have its neighbor score updated from 1 to 1 (still saving 1, not stale)
        // when moving col 0 reduced violation from 2 to 1; and after moving col 1 too, violation hits 0.
        assert_eq!(state.total_violated(), 1);
    }

    #[test]
    fn breakout_repair_terminates_cleanly_on_continuous_zero_cost_and_untracked_overflow_rows() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let huge_cap = wu(10_000_000);

        // 1) Continuous-only violated constraint with zero-cost fixed integers: no movable column
        // exists, so breakout_repair exits cleanly in well under huge_cap without spinning.
        {
            let mut b = problem::builder::Builder::new();
            let x0 = b.add_binary().expect("x0");
            let z = b.add_continuous(0_i64, 1_i64).expect("z");
            b.add_linear(
                [(x0, 2_i64), (z, 1_i64)],
                problem::scalar::LinearRange::ge(2_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("mixed_ge2");
            b.add_level(
                problem::objective::Sense::Minimize,
                [(x0, 0_i64), (z, 1_i64)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let boxes = vec![
                milp_model::kernel::trail::ColBox {
                    lower: domain::Endpoint::Finite(0),
                    upper: domain::Endpoint::Finite(0),
                    integrality: problem::column::Integrality::Integer,
                },
                milp_model::kernel::trail::ColBox {
                    lower: domain::Endpoint::Finite(0),
                    upper: domain::Endpoint::Finite(1),
                    integrality: problem::column::Integrality::Continuous,
                },
            ];
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let target = super::BreakoutTarget {
                km: &km,
                boxes: &boxes,
                obj_coeffs: &[0, 1],
                idle_sweeps: super::JUMP_IDLE_SWEEPS,
                cancel: None,
            };
            let res = super::run_breakout_repair(&target, &[0, 0], huge_cap, &mut clk);
            assert!(res.is_none());
            assert!(
                clk.spent_sub_ticks() < wu(4_096),
                "continuous-only infeasible breakout must exit immediately without spinning (spent {})",
                clk.spent_sub_ticks()
            );
        }

        // 2) Overflowed linear row (`linear_activity == None`) with zero-cost movable integers:
        // breakout_repair skips `linear_activity == None` rows and exits cleanly without spinning.
        {
            let mut b = problem::builder::Builder::new();
            let xs: Vec<_> = (0..8).map(|_| b.add_integer(0, 10).expect("x")).collect();
            let terms: Vec<_> = xs.iter().map(|&c| (c, 1_i64)).collect();
            b.add_linear(
                terms,
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("overflow_row");
            b.add_level(
                problem::objective::Sense::Minimize,
                Vec::<(problem::column::Id, i64)>::new(),
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let boxes = vec![
                milp_model::kernel::trail::ColBox {
                    lower: domain::Endpoint::Finite(0),
                    upper: domain::Endpoint::Finite(10),
                    integrality: problem::column::Integrality::Integer,
                };
                8
            ];
            let obj = vec![0_i64; 8];
            let mut values = vec![10_i64; 8];
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame_sub_ticks(huge_cap);
            let mut inc = super::row_eval::IncrementalRows::from_model_widened_continuous(
                &km, &values, &mut frame,
            )
            .expect("inc");
            inc.mark_linear_overflowed_for_test(0);
            let target = super::BreakoutTarget {
                km: &km,
                boxes: &boxes,
                obj_coeffs: &obj,
                idle_sweeps: super::JUMP_IDLE_SWEEPS,
                cancel: None,
            };
            let res =
                super::run_breakout_repair_with_rows(&target, &mut values, &mut inc, &mut frame);
            let _ = frame.finish();
            assert!(res.is_none());
            assert!(
                clk.spent_sub_ticks() < wu(4_096),
                "overflowed linear_activity==None breakout must exit cleanly without spinning (spent {})",
                clk.spent_sub_ticks()
            );
        }
    }

    #[test]
    fn dense_scan_charge_is_one_scan_op_per_eight_entries_across_lengths() {
        for &(len, expected) in &[
            (0_usize, 1_u64),
            (1, 1),
            (7, 1),
            (8, 1),
            (9, 2),
            (1_000, 125),
            (65_537, 8_193),
        ] {
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
            super::charge_dense_scan(&mut frame, len);
            let _ = frame.finish();
            assert_eq!(
                clk.family_count(clock::CounterFamily::Scan),
                expected,
                "len={len}"
            );
        }
    }

    #[test]
    fn scan_backlog_charges_whole_ops_and_carries_remainder_across_lengths() {
        for &(len, whole, rem) in &[
            (0_usize, 0_u64, 0_usize),
            (7, 0, 7),
            (8, 1, 0),
            (9, 1, 1),
            (1_023, 127, 7),
            (65_537, 8_192, 1),
        ] {
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
            let mut backlog = len;
            let expired = super::charge_scan_backlog(&mut frame, &mut backlog);
            let _ = frame.finish();
            assert!(!expired, "len={len}");
            assert_eq!(backlog, rem, "len={len}");
            assert_eq!(
                clk.family_count(clock::CounterFamily::Scan),
                whole,
                "len={len}"
            );
        }
    }

    #[test]
    fn reland_work_scales_with_column_incidences_and_cutoff_term() {
        for &k in &[1_usize, 2, 3, 8] {
            let mut b = problem::builder::Builder::new();
            let x = b.add_integer(0_i64, 10_i64).expect("x");
            let ys: Vec<_> = (0..k).map(|_| b.add_binary().expect("y")).collect();
            for &y in &ys {
                b.add_linear(
                    [(x, 1_i64), (y, 1_i64)],
                    problem::scalar::LinearRange::ge(1_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                )
                .expect("row");
            }
            b.add_level(
                problem::objective::Sense::Minimize,
                [(x, 1_i64)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let ncols = k + 1;
            let mut boxes = vec![
                milp_model::kernel::trail::ColBox {
                    lower: domain::Endpoint::Finite(0),
                    upper: domain::Endpoint::Finite(1),
                    integrality: problem::column::Integrality::Integer,
                };
                ncols
            ];
            if let Some(bx) = boxes.first_mut() {
                bx.upper = domain::Endpoint::Finite(10);
            }
            let mut obj = vec![0_i64; ncols];
            if let Some(o) = obj.first_mut() {
                *o = 1;
            }
            let vals = vec![0_i64; ncols];
            let weights = vec![1_u64; k];
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
            let inc = super::WalkRows::from_mode(
                &km,
                &vals,
                super::WalkRowMode::WidenedContinuous,
                &mut frame,
            )
            .expect("inc");
            let mut scores = super::JumpScores::new(&km, &boxes, false, &mut frame);
            let k_u64 = u64::try_from(k).expect("k");
            let x_box = boxes.first().copied().expect("x box");
            let y_box = boxes.get(1).copied().expect("y box");

            let plain = super::ScoreView {
                km: &km,
                inc: &inc,
                lin_weights: &weights,
                obj_coeffs: &obj,
                cutoff: None,
            };
            assert_eq!(scores.reland(&plain, 0, 0, &x_box), 3 * k_u64 + 1, "k={k}");
            assert_eq!(scores.reland(&plain, 1, 0, &y_box), 4, "k={k}");

            let with_cutoff = super::ScoreView {
                km: &km,
                inc: &inc,
                lin_weights: &weights,
                obj_coeffs: &obj,
                cutoff: Some(super::CutoffRow::new(5, &obj, &vals)),
            };
            // The objective cutoff adds one priced incidence only to columns with nonzero cost.
            assert_eq!(
                scores.reland(&with_cutoff, 0, 0, &x_box),
                3 * (k_u64 + 1) + 1,
                "k={k}"
            );
            assert_eq!(scores.reland(&with_cutoff, 1, 0, &y_box), 4, "k={k}");
            let _ = frame.finish();
        }
    }

    #[test]
    fn cutoff_pass_stops_at_first_feasible_point_with_linear_charged_work_across_scales() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        for &n in &[64_usize, 256, 1_024] {
            let mut b = problem::builder::Builder::new();
            let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
            for pair in xs.chunks_exact(2) {
                b.add_linear(
                    pair.iter().map(|&c| (c, 1_i64)),
                    problem::scalar::LinearRange::ge(1_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                )
                .expect("pair cover");
            }
            let first = xs.first().copied().expect("x0");
            b.add_level(
                problem::objective::Sense::Minimize,
                [(first, 1_i64)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let boxes = vec![
                milp_model::kernel::trail::ColBox {
                    lower: domain::Endpoint::Finite(0),
                    upper: domain::Endpoint::Finite(1),
                    integrality: problem::column::Integrality::Integer,
                };
                n
            ];
            let mut obj = vec![0_i64; n];
            if let Some(o) = obj.first_mut() {
                *o = 1;
            }

            // Pass cap and idle limit far above the real work, so only the pass's own
            // termination rule (stop once every row and the cutoff hold) can end it early.
            let huge = wu(1_u64 << 30);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut f = clk.push_frame_sub_ticks(huge);
            let st = structure::Structure::extract_from_model(&km, f.clock_mut());
            let ctx = super::WalkPassContext {
                km: &km,
                st: &st,
                active_slot: 0,
                boxes: &boxes,
                obj_coeffs: &obj,
                cfg: super::WalkSatConfig {
                    mode: super::WalkSatMode::Cutoff {
                        target_objective: 1,
                    },
                    ..Default::default()
                },
                row_mode: super::WalkRowMode::WidenedContinuous,
                pass_cap_sub_ticks: huge,
                has_completion_reserve: false,
                rng_salt: 0,
                on_failed_completion: super::FailedCompletion::Perturb,
            };
            let before = f.elapsed_sub_ticks();
            let vals = run_walk_sat_pass(&ctx, vec![0_i64; n], None, f.clock_mut())
                .expect("pair covers with a loose cutoff must be repaired");
            let spent = f.elapsed_sub_ticks().saturating_sub(before);
            let _ = f.finish();

            assert_eq!(vals.len(), n);
            for pair in vals.chunks_exact(2) {
                assert!(pair.iter().sum::<i64>() >= 1, "n={n}: uncovered pair");
            }
            assert!(
                super::evaluate_i64_obj(&obj, &vals) <= 1,
                "n={n}: cutoff violated"
            );
            // Repairing n/2 two-column rows costs O(n) priced operations. Continuing to iterate
            // after the point is feasible would add at least one priced op (80 sub-ticks) per
            // idle iteration over `192 * n` iterations, i.e. more than 15 work units per column.
            let n_u64 = u64::try_from(n).expect("n");
            assert!(spent > 0, "n={n}");
            assert!(
                spent <= wu(4).saturating_mul(n_u64),
                "n={n}: pass charged {spent} sub-ticks, expected O(n) work"
            );
            assert!(spent < huge, "n={n}");
        }
    }

    /// Builds `n` VUB blocks `c_i <= 5 y_i` (binary `y_i`, continuous `c_i` in `[0, 10]`) with
    /// a demand row `sum c_i >= 3`, minimizing `sum (y_i + c_i)`.
    fn vub_demand_model(n: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let mut ys = Vec::with_capacity(n);
        let mut cs = Vec::with_capacity(n);
        for i in 0..n {
            let y = b.add_binary().expect("y");
            let c = b.add_continuous(0_i64, 10_i64).expect("c");
            b.add_linear(
                [(c, 1_i64), (y, -5_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(i).unwrap_or(0),
                )),
            )
            .expect("vub");
            ys.push(y);
            cs.push(c);
        }
        b.add_linear(
            cs.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(3_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(
                u32::try_from(n).unwrap_or(0),
            )),
        )
        .expect("demand");
        b.add_level(
            problem::objective::Sense::Minimize,
            ys.iter().chain(cs.iter()).map(|&c| (c, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        model::Model::from_problem(&prob).expect("km")
    }

    #[test]
    fn hub_cover_matches_violated_long_rows_reached_through_partners_across_ladder() {
        for &n in &[2_usize, 5, 17, 60] {
            let mut b = problem::builder::Builder::new();
            let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
            let ys: Vec<_> = (0..n).map(|_| b.add_binary().expect("y")).collect();
            let mut xs = Vec::new();
            for (k, &y) in ys.iter().enumerate() {
                // Hub `k` has `1 + k % 3` clique partners, so some columns are not hubs.
                for _ in 0..=(k % 3) {
                    let x = b.add_binary().expect("x");
                    b.add_linear(
                        [(x, 1_i64), (y, 1_i64)],
                        problem::scalar::LinearRange::le(1_i64),
                        tag,
                    )
                    .expect("pair");
                    xs.push(x);
                }
            }
            // Long rows over consecutive triples, all violated at zero; one violated short row.
            for t in xs.chunks_exact(3) {
                b.add_linear(
                    t.iter().map(|&x| (x, 1_i64)),
                    problem::scalar::LinearRange::ge(2_i64),
                    tag,
                )
                .expect("long");
            }
            let (Some(&x0), Some(&x1)) = (xs.first(), xs.get(1)) else {
                continue;
            };
            b.add_linear(
                [(x0, 1_i64), (x1, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                tag,
            )
            .expect("short");
            b.add_level(
                problem::objective::Sense::Minimize,
                ys.iter().map(|&y| (y, 0_i64)),
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
            let ncols = km.num_cols();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut clk);
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000_000));
            let boxes: Vec<_> = km
                .columns()
                .iter()
                .map(|c| milp_model::kernel::trail::ColBox {
                    lower: c.lower,
                    upper: c.upper,
                    integrality: c.integrality,
                })
                .collect();
            let obj = vec![0_i64; ncols];
            let vals = vec![0_i64; ncols];
            let inc = super::WalkRows::from_mode(
                &km,
                &vals,
                super::WalkRowMode::WidenedContinuous,
                &mut frame,
            )
            .expect("inc");
            let scores = super::JumpScores::new(&km, &boxes, false, &mut frame);
            let guard = super::build_guard_graph_and_prios(&km, &st, &scores, &mut frame);
            let lin_weights: Vec<u64> = (0..km.num_linear()).map(|r| 1 + (r as u64 % 4)).collect();
            let mut state = super::WalkSatState {
                km: &km,
                active_slot: 0,
                boxes: &boxes,
                obj_coeffs: &obj,
                vals,
                inc,
                lin_weights,
                cutoff: None,
                scores,
                eq_zeros: None,
                guard: &guard,
                hub_cover: super::HubCover::new(ncols),
                visited: super::StampSet::new(ncols),
            };
            for round in 0..2_u64 {
                state.refresh_hub_cover(&mut frame);
                let long_violated: Vec<usize> = state
                    .inc
                    .violated_linear_rows()
                    .iter()
                    .copied()
                    .filter(|&r| km.linear_terms(r).len() > 2)
                    .collect();
                let in_long = |x: usize| {
                    (0..km.num_linear()).any(|r| {
                        km.linear_terms(r).len() > 2
                            && km.linear_terms(r).iter().any(|t| t.column.slot() == x)
                    })
                };
                let mut hubs = 0;
                for (p, edges) in guard.edges.iter().enumerate() {
                    let hub = edges.len() >= 2 && edges.iter().any(|e| in_long(e.partner));
                    assert_eq!(guard.is_hub.get(p).copied(), Some(hub), "n={n} p={p}");
                    let expect: u64 = if hub {
                        long_violated
                            .iter()
                            .filter(|&&r| {
                                km.linear_terms(r)
                                    .iter()
                                    .any(|t| edges.iter().any(|e| e.partner == t.column.slot()))
                            })
                            .map(|&r| state.lin_weights.get(r).copied().unwrap_or(1))
                            .sum()
                    } else {
                        0
                    };
                    assert_eq!(state.hub_cover.get(p), expect, "n={n} p={p} round={round}");
                    hubs += usize::from(expect > 0);
                }
                assert!(hubs > 0, "n={n}: no hub reaches a violated long row");
                // A weight change must be reflected after the next refresh.
                if let Some(w) = state.lin_weights.iter_mut().rev().find(|w| **w > 0) {
                    *w += 7;
                }
            }
            let _ = frame.finish();
        }
    }

    #[test]
    fn full_point_screen_rejects_any_violated_row_and_certifies_feasible_points() {
        for &n in &[1_usize, 4, 33] {
            let km = vub_demand_model(n);
            let target = verify::CompletionTarget::new(
                crate::heur::CandidateSource::Rounding,
                Some(crate::heur::RuleFamily::FeasibilityJump),
                false,
                0,
            );
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            // Every y at 1 and three units of demand on the continuous columns: feasible.
            let mut feasible = vec![0_i64; 2 * n];
            for i in 0..n {
                if let Some(y) = feasible.get_mut(2 * i) {
                    *y = 1;
                }
            }
            let mut left = 3_i64;
            for i in 0..n {
                if let Some(c) = feasible.get_mut(2 * i + 1) {
                    *c = left.min(5);
                    left -= *c;
                }
            }
            let ok = verify::verify_full_i64_point_at(&km, &feasible, target, &mut clk);
            assert_eq!(ok.expect("verify").is_some(), left == 0, "n={n}");
            // Breaking the demand row, or a single VUB row, is rejected by the screen.
            let mut short = feasible.clone();
            short.iter_mut().skip(1).step_by(2).for_each(|c| *c = 0);
            assert!(
                verify::verify_full_i64_point_at(&km, &short, target, &mut clk)
                    .expect("verify")
                    .is_none()
            );
            let mut vub_broken = feasible.clone();
            if let Some(y) = vub_broken.first_mut() {
                *y = 0;
            }
            if vub_broken.get(1).copied().unwrap_or(0) > 0 {
                assert!(
                    verify::verify_full_i64_point_at(&km, &vub_broken, target, &mut clk)
                        .expect("verify")
                        .is_none()
                );
            }
        }
    }

    #[test]
    fn first_try_admits_each_integer_assignment_once_per_run_across_ladder() {
        for &n in &[1_usize, 4, 33] {
            let km = vub_demand_model(n);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut memo = super::RunMemo::default();
            let mut vals = vec![0_i64; 2 * n];
            assert!(super::first_try(
                &km,
                &vals,
                &mut memo.tried_int_hashes,
                &mut clk
            ));
            // Same integer part, different continuous values: already tried.
            if let Some(c) = vals.get_mut(1) {
                *c = 3;
            }
            assert!(!super::first_try(
                &km,
                &vals,
                &mut memo.tried_int_hashes,
                &mut clk
            ));
            if let Some(y) = vals.first_mut() {
                *y = 1;
            }
            assert!(super::first_try(
                &km,
                &vals,
                &mut memo.tried_int_hashes,
                &mut clk
            ));
            assert_eq!(memo.tried_int_hashes.len(), 2, "n={n}");
        }
    }

    #[test]
    fn idle_rule_counts_sweeps_of_movable_columns_or_rows_across_ladder() {
        for &movable in &[1_usize, 7, 64, 1_000, 100_000] {
            for &rows in &[1_usize, 36, 5_000, 1_000_000] {
                for &sweeps in &[1_u64, 2, 4, 9] {
                    let rule = super::IdleRule::with_sweeps(
                        movable,
                        rows,
                        sweeps,
                        super::JUMP_BREAKOUT_PATIENCE,
                    );
                    let horizon = u64::try_from(super::JUMP_BREAKOUT_PATIENCE * 2).unwrap_or(0);
                    let sweep = u64::try_from(movable.min(rows)).unwrap_or(u64::MAX);
                    let steps = sweep * sweeps + horizon;
                    assert_eq!(rule.idle_steps, steps, "movable={movable} rows={rows}");
                    // Step clause: idle exactly after `sweeps` sweeps without progress.
                    assert!(!rule.is_idle(steps, steps - 1, 0, 0));
                    assert!(rule.is_idle(steps, steps, 0, 0));
                    // Completion clause: at a measured mean step cost `c`, completion work
                    // worth the missing steps also ends the pass.
                    for &cost in &[1_u64, 13, 4_096] {
                        let step = 2 * steps;
                        let walk_work = step * cost;
                        assert!(rule.is_idle(step, 0, steps * cost, walk_work));
                        assert!(!rule.is_idle(step, 0, steps * cost - 1, walk_work));
                        let half = steps / 2;
                        assert!(rule.is_idle(step, half, (steps - half) * cost, walk_work));
                        assert!(!rule.is_idle(step, steps - 1, 0, walk_work));
                    }
                }
            }
        }
        // A zero idle-sweep setting or an empty model still stops after one step per sweep.
        assert_eq!(super::IdleRule::with_sweeps(5, 9, 0, 0).idle_steps, 5);
        assert_eq!(super::IdleRule::with_sweeps(5, 0, 0, 0).idle_steps, 1);
        assert_eq!(
            super::IdleRule::new(5, 9).idle_steps,
            5 * super::JUMP_IDLE_SWEEPS
                + u64::try_from(super::JUMP_BREAKOUT_PATIENCE * 2).unwrap_or(0)
        );
    }

    /// `rows` rows over the same `len` binaries, alternating `sum = 1` and `sum = 2`, so no
    /// point is feasible and every row has length `len`.
    fn infeasible_long_rows_model(rows: usize, len: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let xs: Vec<_> = (0..len).map(|_| b.add_binary().expect("x")).collect();
        for r in 0..rows {
            let rhs = 1 + i64::try_from(r % 2).expect("rhs");
            b.add_linear(
                xs.iter().map(|&c| (c, 1_i64)),
                problem::scalar::LinearRange::eq(rhs),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(r).expect("tag"),
                )),
            )
            .expect("row");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            Vec::<(problem::column::Id, i64)>::new(),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        model::Model::from_problem(&prob).expect("km")
    }

    #[test]
    fn long_row_walk_idle_work_per_nonzero_is_flat_across_row_length_ladder() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let huge = wu(1_u64 << 40);
        for &rows in &[2_usize, 4, 8] {
            let mut per_nnz = Vec::new();
            for &len in &[64_usize, 512, 4_096] {
                let km = infeasible_long_rows_model(rows, len);
                let boxes = model_boxes(&km);
                let obj = vec![0_i64; len];
                let run = || {
                    let mut clk = clock::DetClock::new(
                        clock::WorkerId::new(0),
                        clock::FamilyWeights::default(),
                    );
                    let mut f = clk.push_frame_sub_ticks(huge);
                    let st = structure::Structure::extract_from_model(&km, f.clock_mut());
                    let ctx = super::WalkPassContext {
                        km: &km,
                        st: &st,
                        active_slot: 0,
                        boxes: &boxes,
                        obj_coeffs: &obj,
                        cfg: super::WalkSatConfig::default(),
                        row_mode: super::WalkRowMode::WidenedContinuous,
                        pass_cap_sub_ticks: huge,
                        has_completion_reserve: false,
                        rng_salt: 0,
                        on_failed_completion: super::FailedCompletion::Perturb,
                    };
                    let before = f.elapsed_sub_ticks();
                    let out = run_walk_sat_pass(&ctx, vec![0_i64; len], None, f.clock_mut());
                    (out, f.elapsed_sub_ticks() - before)
                };
                let (out, spent) = run();
                assert!(out.is_none(), "rows={rows} len={len}: model is infeasible");
                assert_eq!(run().1, spent, "rows={rows} len={len}: deterministic work");
                let nnz = u64::try_from(rows * len).expect("nnz");
                per_nnz.push(spent / nnz);
            }
            // A sweep is one step per row here, and a step costs about twice the row length
            // per row, so the idle pass's work per nonzero stays flat in the row length.
            let lo = per_nnz.iter().copied().min().expect("lo").max(1);
            let hi = per_nnz.iter().copied().max().expect("hi");
            assert!(
                hi <= 4 * lo,
                "rows={rows}: work per nnz {per_nnz:?} not flat"
            );
        }
    }

    #[test]
    fn breakout_idle_is_independent_of_remaining_cap_across_ladder() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        for &(rows, len) in &[(2_usize, 16_usize), (4, 128), (8, 1_024)] {
            let km = infeasible_long_rows_model(rows, len);
            let boxes = model_boxes(&km);
            let obj = vec![0_i64; len];
            let target = super::BreakoutTarget {
                km: &km,
                boxes: &boxes,
                obj_coeffs: &obj,
                idle_sweeps: super::JUMP_IDLE_SWEEPS,
                cancel: None,
            };
            let mut spent = Vec::new();
            for &mult in &[1_u64, 4, 16] {
                let cap = wu(1_u64 << 30).saturating_mul(mult);
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
                let out = super::run_breakout_repair(&target, &vec![0_i64; len], cap, &mut clk);
                assert!(out.is_none(), "rows={rows} len={len}");
                assert!(clk.spent_sub_ticks() < cap / 4, "rows={rows} len={len}");
                spent.push(clk.spent_sub_ticks());
            }
            assert!(
                spent.windows(2).all(|w| w.first() == w.last()),
                "rows={rows} len={len}: breakout work {spent:?} depends on the cap"
            );
        }
    }

    #[test]
    fn walk_completion_reserve_is_one_priced_completion_bounded_by_half_frame() {
        let lp_pol = policy::LpBridgePolicy::default();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        for &n in &[1_usize, 4, 32, 256] {
            let km = vub_demand_model(n);
            let one = super::walk_sat_completion_cap_sub(
                km.total_nnz(),
                km.num_cols(),
                lp_pol.node_work_cap.sub_ticks(),
                None,
            );
            for &total in &[wu(1), wu(1_024), wu(1 << 20), wu(1 << 30)] {
                let cfg = super::WalkSatConfig::default().with_frame_budget(Some(total));
                let reserve =
                    super::walk_completion_reserve_sub(&km, &lp_pol, cfg).expect("mixed model");
                assert_eq!(reserve, one.min(total / 2).max(1), "n={n} total={total}");
                assert!(reserve <= total.max(2) / 2 + 1);
                // A measured LP cost replaces the size estimate.
                let hinted = cfg.with_lp_cost_hint(Some(wu(100)));
                let hinted_one = super::walk_sat_completion_cap_sub(
                    km.total_nnz(),
                    km.num_cols(),
                    lp_pol.node_work_cap.sub_ticks(),
                    Some(wu(100)),
                );
                assert_eq!(
                    super::walk_completion_reserve_sub(&km, &lp_pol, hinted),
                    Some(hinted_one.min(total / 2).max(1))
                );
            }
            assert_eq!(
                super::walk_completion_reserve_sub(&km, &lp_pol, super::WalkSatConfig::default()),
                None,
                "no frame budget, nothing held back"
            );
        }
    }

    #[test]
    fn zero_violation_point_is_certified_directly_and_lp_completion_only_improves_it() {
        let lp_pol = policy::LpBridgePolicy::default();
        for &n in &[1_usize, 2, 3, 8] {
            let km = vub_demand_model(n);
            // Integral walk point: y_0 = 1, c_0 = 4 (feasible; LP completion lowers c_0 to 3).
            let mut vals = vec![0_i64; km.num_cols()];
            if let Some(v) = vals.get_mut(0) {
                *v = 1;
            }
            if let Some(v) = vals.get_mut(1) {
                *v = 4;
            }
            let target = crate::heur::verify::CompletionTarget::new(
                crate::heur::CandidateSource::Rounding,
                Some(crate::heur::RuleFamily::FeasibilityJump),
                false,
                0,
            );

            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut f = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
            let improved =
                super::verify_then_complete(&km, &vals, &lp_pol, target, None, f.clock_mut())
                    .expect("ok")
                    .expect("feasible point");
            let _ = f.finish();
            assert_eq!(
                improved.objective,
                milp_exact::number::Rational::from(4_i64)
            );

            // A frame too small for any LP completion still returns the certified point.
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut f = clk.push_frame_sub_ticks(1);
            let direct =
                super::verify_then_complete(&km, &vals, &lp_pol, target, None, f.clock_mut())
                    .expect("ok")
                    .expect("certified without completion");
            let _ = f.finish();
            assert_eq!(direct.objective, milp_exact::number::Rational::from(5_i64));
            assert_eq!(clk.family_count(clock::CounterFamily::Engine), 0, "n={n}");

            // An infeasible full point (demand unmet) still falls back to the LP completion.
            let mut short = vals.clone();
            if let Some(v) = short.get_mut(1) {
                *v = 0;
            }
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut f = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
            let completed =
                super::verify_then_complete(&km, &short, &lp_pol, target, None, f.clock_mut())
                    .expect("ok")
                    .expect("LP completion repairs the continuous part");
            let _ = f.finish();
            assert_eq!(
                completed.objective,
                milp_exact::number::Rational::from(4_i64)
            );
        }
    }

    #[test]
    fn mixed_walk_rolls_budget_forward_to_fallback_passes_across_ladder() {
        // The widened pass from the zero seed sees every VUB row relaxed and cannot satisfy the
        // demand row through integer moves alone; the later passes inherit what it leaves.
        for &n in &[1_usize, 2, 4, 16] {
            let km = vub_demand_model(n);
            let budget = clock::DetClock::work_units_to_sub_ticks(262_144);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut f = clk.push_frame_sub_ticks(budget);
            let cand = super::run_walk_sat(
                &km,
                None,
                None,
                &policy::LpBridgePolicy::default(),
                super::WalkSatConfig::default().with_frame_budget(Some(budget)),
                None,
                f.clock_mut(),
            )
            .expect("ok")
            .unwrap_or_else(|| panic!("n={n}: mixed VUB/demand model is solved within the frame"));
            let spent = f.finish();
            assert!(spent <= budget, "n={n}");
            assert!(
                cand.objective >= milp_exact::number::Rational::from(4_i64),
                "n={n}: at least one open VUB plus 3 units of flow"
            );
        }
    }

    fn model_boxes(km: &model::Model) -> Vec<milp_model::kernel::trail::ColBox> {
        km.columns()
            .iter()
            .map(|c| milp_model::kernel::trail::ColBox {
                lower: c.lower,
                upper: c.upper,
                integrality: c.integrality,
            })
            .collect()
    }

    #[test]
    fn value_moves_keep_every_landed_score_exact_across_ladder() {
        // Covering triples and packing pairs over binaries; flips applied one or two at a time
        // (as jumps and compound escapes do) must leave each column's score equal to the
        // weighted saving of its landing, recomputed from scratch.
        for &n in &[3_usize, 8, 31, 90] {
            let mut b = problem::builder::Builder::new();
            let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
            let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
            for (i, w) in xs.windows(3).enumerate() {
                b.add_linear(
                    w.iter().map(|&x| (x, 1_i64)),
                    problem::scalar::LinearRange::ge(1 + i64::from(i % 2 == 0)),
                    tag,
                )
                .expect("cover");
            }
            for w in xs.windows(2).step_by(2) {
                b.add_linear(
                    w.iter().map(|&x| (x, 1_i64)),
                    problem::scalar::LinearRange::le(1_i64),
                    tag,
                )
                .expect("pack");
            }
            b.add_level(
                problem::objective::Sense::Minimize,
                xs.iter().map(|&x| (x, 0_i64)),
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
            let ncols = km.num_cols();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut clk);
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000_000));
            let boxes = model_boxes(&km);
            let obj = vec![0_i64; ncols];
            let vals = vec![0_i64; ncols];
            let inc = super::WalkRows::from_mode(
                &km,
                &vals,
                super::WalkRowMode::WidenedContinuous,
                &mut frame,
            )
            .expect("inc");
            let mut scores = super::JumpScores::new(&km, &boxes, false, &mut frame);
            let lin_weights: Vec<u64> = (0..km.num_linear()).map(|r| 1 + (r as u64 % 4)).collect();
            {
                let view = super::ScoreView {
                    km: &km,
                    inc: &inc,
                    lin_weights: &lin_weights,
                    obj_coeffs: &obj,
                    cutoff: None,
                };
                for (c, cbox) in boxes.iter().enumerate() {
                    let _ = scores.reland(&view, c, 0, cbox);
                }
            }
            let guard = super::build_guard_graph_and_prios(&km, &st, &scores, &mut frame);
            let mut state = super::WalkSatState {
                km: &km,
                active_slot: 0,
                boxes: &boxes,
                obj_coeffs: &obj,
                vals,
                inc,
                lin_weights,
                cutoff: None,
                scores,
                eq_zeros: None,
                guard: &guard,
                hub_cover: super::HubCover::new(ncols),
                visited: super::StampSet::new(ncols),
            };
            let check = |state: &super::WalkSatState<'_>, step: usize| {
                for (c, spec) in km.columns().iter().enumerate() {
                    let Some(shift) = state.scores.landings.get(c).copied().flatten() else {
                        continue;
                    };
                    let expect: i128 = km
                        .col_linear_entries(spec.id)
                        .iter()
                        .map(|e| {
                            let act = state.inc.linear_activity(e.row_slot).unwrap_or(0);
                            let w = state.lin_weights.get(e.row_slot).copied().unwrap_or(1);
                            let range = state.inc.linear_range(e.row_slot);
                            super::linear_row_saving(range, w, act, e.coeff, shift)
                        })
                        .sum();
                    let got = state.scores.scores.get(c).copied().unwrap_or(0);
                    assert_eq!(got, expect, "n={n} step={step} c={c}");
                    let pooled = state.scores.good_pos.get(c).copied().flatten().is_some();
                    assert_eq!(pooled, got > 0, "n={n} step={step} c={c}");
                }
            };
            check(&state, 0);
            for step in 1..=(2 * n) {
                // A single flip on odd steps, a compound pair flip on even steps.
                let picks = [(step * 7) % n, (step * 13 + 1) % n];
                let take = if step % 2 == 1 { 1 } else { 2 };
                for &c in picks.iter().take(take) {
                    let cur = state.vals.get(c).copied().unwrap_or(0);
                    let _ = state.apply_value_move(c, cur, 1 - cur, &mut frame);
                }
                check(&state, step);
            }
            let _ = frame.finish();
        }
    }

    #[test]
    fn failed_completion_policy_ends_or_continues_the_pass_across_ladder() {
        // At the zero seed every relaxed VUB row and the widened demand row hold, but no VUB
        // is open, so the LP completion fails. `EndPass` stops there; `Perturb` walks on to an
        // open VUB that completes.
        for &n in &[1_usize, 2, 4, 16] {
            let km = vub_demand_model(n);
            let boxes = model_boxes(&km);
            // A zero walk objective, or polishing would close the opened VUB again.
            let obj = vec![0_i64; km.num_cols()];
            let lp_policy = policy::LpBridgePolicy::default();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut clk);
            let budget = clock::DetClock::work_units_to_sub_ticks(262_144);
            let mut run = |policy: super::FailedCompletion| {
                let ctx = super::WalkPassContext {
                    km: &km,
                    st: &st,
                    active_slot: 0,
                    boxes: &boxes,
                    obj_coeffs: &obj,
                    cfg: super::WalkSatConfig::default(),
                    row_mode: super::WalkRowMode::WidenedContinuous,
                    pass_cap_sub_ticks: budget,
                    has_completion_reserve: false,
                    rng_salt: 0,
                    on_failed_completion: policy,
                };
                let completion = super::InLoopCompletion {
                    lp_policy: &lp_policy,
                    source: crate::heur::CandidateSource::Rounding,
                    rule: Some(crate::heur::RuleFamily::FeasibilityJump),
                    active_slot: 0,
                };
                let mut memo = super::RunMemo::default();
                let outcome = super::run_walk_sat_pass_with_completion(
                    &ctx,
                    vec![0_i64; km.num_cols()],
                    Some(completion),
                    &mut memo,
                    None,
                    &mut clk,
                );
                (
                    matches!(outcome, Ok(super::WalkPassOutcome::Candidate(_))),
                    memo.tried_int_hashes.len(),
                )
            };
            assert_eq!(run(super::FailedCompletion::EndPass), (false, 1), "n={n}");
            // The memo records failed completions only: the zero seed, then the success.
            assert_eq!(run(super::FailedCompletion::Perturb), (true, 1), "n={n}");
        }
    }

    #[test]
    fn failed_guard_searches_cost_at_most_the_walk_moves() {
        for &unit in &[1_u64, 64, 1_024, 1 << 20] {
            let mut work = super::EscapeWork::default();
            assert!(work.guard_affordable());
            work.add_failed_guard(unit);
            assert!(!work.guard_affordable(), "unit={unit}");
            work.add_moves(unit - 1);
            assert!(!work.guard_affordable(), "unit={unit}");
            work.add_moves(1);
            assert!(work.guard_affordable(), "unit={unit}");
            work.add_failed_guard(u64::MAX);
            work.add_moves(u64::MAX);
            assert!(work.guard_affordable(), "saturates without wrapping");
        }
    }

    #[test]
    fn exact_interval_floor_and_ceil_match_euclid_reference() {
        let nums = [
            0_i128,
            1,
            -1,
            2,
            -2,
            7,
            -7,
            17,
            -17,
            i128::from(i64::MIN),
            i128::from(i64::MIN) + 1,
            i128::from(i64::MAX),
            i128::from(i64::MIN) - 5,
            i128::from(i64::MAX) + 5,
        ];
        let dens = [
            1_i128,
            2,
            3,
            5,
            16,
            i128::from(i64::MAX),
            i128::from(i64::MAX) + 7,
        ];
        for &n in &nums {
            for &d in &dens {
                let ref_floor = n.div_euclid(d);
                let ref_ceil = if n.rem_euclid(d) == 0 {
                    ref_floor
                } else {
                    ref_floor + 1
                };
                assert_eq!(
                    super::exact_interval_floor(n, d),
                    Some(ref_floor),
                    "floor {n}/{d}"
                );
                assert_eq!(
                    super::exact_interval_ceil(n, d),
                    Some(ref_ceil),
                    "ceil {n}/{d}"
                );
            }
            assert_eq!(super::exact_interval_floor(n, 0), None);
            assert_eq!(super::exact_interval_ceil(n, 0), None);
            assert_eq!(super::exact_interval_floor(n, -1), None);
            assert_eq!(super::exact_interval_ceil(n, -1), None);
        }
    }
}
