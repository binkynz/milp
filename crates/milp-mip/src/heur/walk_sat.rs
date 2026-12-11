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

use milp_core::{clock, domain, problem, space};

use crate::heur::{interval_sweep, row_eval, verify};
use crate::kernel::{model, structure, trail};
use crate::{heur, policy};

const JUMP_LARGEST_VIOL: i128 = 1_i128 << 50;
const JUMP_LARGEST_COEFF: i128 = 1_i128 << 40;
const JUMP_WEIGHT_CAP: u64 = 1_u64 << 20;
const JUMP_SAMPLE_SIZE: usize = 35;
const JUMP_IDLE_TICKS: u64 = 8_192;
const JUMP_POLISH_TICKS: u64 = 32;
const JUMP_DENSE_ROW_SKIP: usize = 4_096;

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

/// Configuration parameters controlling [`run_walk_sat`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkSatConfig {
    /// Feasibility vs. objective-cutoff operating mode.
    pub mode: WalkSatMode,
    /// Random noise flip probability in per-mille units (`0..=1_000`).
    pub noise_per_mille: u32,
    /// Maximum outer iterations scaled with problem dimension.
    pub step_multiplier: usize,
    /// Number of consecutive non-improving moves triggering breakout weights.
    pub breakout_patience: usize,
    /// Maximum coupled two-opt equality moves examined per stall step.
    pub max_eq_two_opt_pairs: usize,
}

impl Default for WalkSatConfig {
    fn default() -> Self {
        Self {
            mode: WalkSatMode::Feasibility,
            noise_per_mille: 0,
            step_multiplier: 6,
            breakout_patience: 16,
            max_eq_two_opt_pairs: 24,
        }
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

#[derive(Clone, Copy, Debug)]
struct EqZeroInfo {
    row: usize,
    zero_cols: [Option<(usize, i64)>; 4],
    count: usize,
}

struct JumpScores {
    movable: Vec<bool>,
    touches_ind_or_card: Vec<bool>,
    landings: Vec<Option<i128>>,
    scores: Vec<i128>,
    good_cols: Vec<usize>,
    good_pos: Vec<Option<usize>>,
}

impl JumpScores {
    fn new(km: &model::Model, boxes: &[trail::ColBox]) -> Self {
        let ncols = km.num_cols();
        let mut movable = vec![false; ncols];
        let mut touches_ind_or_card = vec![false; ncols];
        for (slot, spec) in km.columns().iter().enumerate() {
            let is_int = spec.integrality == problem::column::Integrality::Integer;
            let not_fixed = boxes.get(slot).is_some_and(|b| {
                let (blo, bhi) = verify::box_bounds_i64(b);
                blo < bhi
            });
            if is_int
                && not_fixed
                && let Some(m) = movable.get_mut(slot)
            {
                *m = true;
            }
            let touches = !km.literal_indicator_slots(spec.id).is_empty()
                || !km.col_indicator_payload_entries(spec.id).is_empty()
                || !km.col_cardinality_slots(spec.id).is_empty();
            if touches && let Some(flag) = touches_ind_or_card.get_mut(slot) {
                *flag = true;
            }
        }

        Self {
            movable,
            touches_ind_or_card,
            landings: vec![None; ncols],
            scores: vec![0; ncols],
            good_cols: Vec::new(),
            good_pos: vec![None; ncols],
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
        let Some(spec) = ctx.km.columns().get(slot) else {
            self.set_score(slot, None, 0);
            return 1;
        };
        let deg = u64::try_from(ctx.km.col_linear_entries(spec.id).len()).unwrap_or(1);
        let (landing, score) = compute_best_jump(ctx, slot, cur_val, cbox);
        self.set_score(slot, landing, score);

        deg.div_ceil(2).max(1)
    }
}

struct ScoreView<'a> {
    km: &'a model::Model,
    inc: &'a row_eval::IncrementalRows,
    lin_weights: &'a [u64],
    obj_coeffs: &'a [i64],
    cutoff: Option<CutoffRow>,
}

const fn exact_interval_floor(num: i128, pos_den: i128) -> i128 {
    match num.checked_div_euclid(pos_den) {
        Some(q) => q,
        None => 0,
    }
}

const fn exact_interval_ceil(num: i128, pos_den: i128) -> i128 {
    let floor = exact_interval_floor(num, pos_den);
    match num.checked_rem_euclid(pos_den) {
        Some(0) | None => floor,
        Some(_) => floor.saturating_add(1),
    }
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
        {
            let end = exact_interval_ceil(gap, coeff);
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
        {
            let end = exact_interval_floor(gap, coeff);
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
        {
            let end = exact_interval_ceil(gap, a);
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
        {
            let end = exact_interval_floor(gap, a);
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

fn compute_best_jump(
    ctx: &ScoreView<'_>,
    col: usize,
    cur_val: i64,
    cbox: &trail::ColBox,
) -> (Option<i128>, i128) {
    let Some(spec) = ctx.km.columns().get(col) else {
        return (None, 0);
    };
    let (blo, bhi) = verify::box_bounds_i64(cbox);
    let least = i128::from(blo) - i128::from(cur_val);
    let most = i128::from(bhi) - i128::from(cur_val);
    if least >= most {
        return (None, 0);
    }

    let entries = ctx.km.col_linear_entries(spec.id);
    let mut events = Vec::with_capacity(entries.len().saturating_mul(2).saturating_add(2));
    let mut candidates = Vec::with_capacity(entries.len().saturating_mul(4).saturating_add(6));
    candidates.extend([least, most, -1, 1, -i128::from(cur_val)]);

    let mut cur_viol_sum = 0_i128;
    let mut any_inverted_or_skipped = false;
    let mut accum = SweepAccum {
        start: 0,
        slope: 0,
        events: &mut events,
        candidates: &mut candidates,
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
        return (None, 0);
    }

    if touches_ind_card || any_inverted_or_skipped {
        let mut best: Option<(i128, i128)> = None;
        for &s in &candidates {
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
            Some((score, shift)) => (Some(shift), score),
            None => (None, 0),
        };
    }

    events.sort_unstable();
    let mut next_idx = 0_usize;
    let mut best: Option<(i128, i128)> = None;

    for &shift in &candidates {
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
            (Some(shift), saving)
        }
        None => (None, 0),
    }
}

#[derive(Clone, Copy, Debug)]
struct ImpliedGuardEdge {
    partner: usize,
    row_slot: Option<usize>,
}

struct WalkSatState<'a> {
    km: &'a model::Model,
    boxes: &'a [trail::ColBox],
    obj_coeffs: &'a [i64],
    vals: Vec<i64>,
    inc: row_eval::IncrementalRows,
    lin_weights: Vec<u64>,
    cutoff: Option<CutoffRow>,
    scores: JumpScores,
    eq_zeros: Option<Vec<EqZeroInfo>>,
    guard_edges: Vec<Vec<ImpliedGuardEdge>>,
    col_struct_prio: Vec<u64>,
    hub_guarded_rows: Vec<Vec<usize>>,
    hub_fail_penalties: Vec<u64>,
}

impl<'a> WalkSatState<'a> {
    fn total_violated(&self) -> usize {
        self.inc
            .total_violated()
            .saturating_add(usize::from(self.cutoff.is_some_and(CutoffRow::is_violated)))
    }

    fn weighted_penalty(&self) -> u128 {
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
        let exact_shift = i128::from(new_val) - i128::from(cur_val);
        let Some(col_id) = self.km.columns().get(col).map(|s| s.id) else {
            return false;
        };

        let mut work = 0_u64;
        for entry in self.km.col_linear_entries(col_id) {
            let r = entry.row_slot;
            let Some(before) = self.inc.linear_activity(r) else {
                continue;
            };
            let terms = self.km.linear_terms(r);
            if terms.len() > JUMP_DENSE_ROW_SKIP {
                work = work.saturating_add(16);
                continue;
            }
            let after = before.saturating_add(i128::from(entry.coeff).saturating_mul(exact_shift));
            let range = self.inc.linear_range(r);
            let w = self.lin_weights.get(r).copied().unwrap_or(1);
            for term in terms {
                let other = term.column.slot();
                if other == col
                    || !self.scores.is_movable(other)
                    || self
                        .scores
                        .touches_ind_or_card
                        .get(other)
                        .copied()
                        .unwrap_or(false)
                {
                    continue;
                }
                if let Some(o_shift) = self.scores.landings.get(other).copied().flatten() {
                    let s_after = linear_row_saving(range, w, after, term.coeff, o_shift);
                    let s_before = linear_row_saving(range, w, before, term.coeff, o_shift);
                    self.scores
                        .add_score(other, s_after.saturating_sub(s_before));
                }
            }
            work = work.saturating_add(u64::try_from(terms.len()).unwrap_or(1).saturating_mul(2));
        }

        if let Some(ref mut cut) = self.cutoff {
            let oc = self.obj_coeffs.get(col).copied().unwrap_or(0);
            if oc != 0 {
                let obj_terms = self.km.level_terms(0);
                if obj_terms.len() <= JUMP_DENSE_ROW_SKIP {
                    let after_cut = cut
                        .act
                        .saturating_add(i128::from(oc).saturating_mul(exact_shift));
                    for t in obj_terms {
                        let other = t.column.slot();
                        if other == col
                            || !self.scores.is_movable(other)
                            || self
                                .scores
                                .touches_ind_or_card
                                .get(other)
                                .copied()
                                .unwrap_or(false)
                        {
                            continue;
                        }
                        if let Some(o_shift) = self.scores.landings.get(other).copied().flatten() {
                            let w = i128::from(cut.weight);
                            let viol_b = cut.violation_at(cut.act);
                            let viol_a = cut.violation_at(after_cut);
                            let moved_b = cut
                                .act
                                .saturating_add(i128::from(t.coeff).saturating_mul(o_shift));
                            let moved_a = after_cut
                                .saturating_add(i128::from(t.coeff).saturating_mul(o_shift));
                            let s_b = w.saturating_mul(
                                i128::try_from(viol_b).unwrap_or(0)
                                    - i128::try_from(cut.violation_at(moved_b)).unwrap_or(0),
                            );
                            let s_a = w.saturating_mul(
                                i128::try_from(viol_a).unwrap_or(0)
                                    - i128::try_from(cut.violation_at(moved_a)).unwrap_or(0),
                            );
                            self.scores.add_score(other, s_a.saturating_sub(s_b));
                        }
                    }
                    work = work.saturating_add(u64::try_from(obj_terms.len()).unwrap_or(1));
                } else {
                    work = work.saturating_add(16);
                }
                cut.act = cut
                    .act
                    .saturating_add(i128::from(oc).saturating_mul(exact_shift));
            }
        }

        if let Some(slot_ref) = self.vals.get_mut(col) {
            *slot_ref = new_val;
        }
        self.inc
            .update_column(self.km, col, cur_val, new_val, &self.vals, frame);

        work = work.saturating_add(self.reland_after_move(col, frame));
        frame.record(clock::CounterFamily::Polish, work.max(1));
        true
    }

    fn bump_violated_weights(&mut self, frame: &mut clock::ClockFrame<'_>) {
        let viol_lin_len = self.inc.violated_linear_rows().len();
        let mut hit_cap = false;

        for idx in 0..viol_lin_len {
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
        if let Some(ref mut cut) = self.cutoff
            && cut.is_violated()
        {
            cut.weight = cut.weight.saturating_add(1);
            if cut.weight >= JUMP_WEIGHT_CAP {
                hit_cap = true;
            }
        }

        if hit_cap {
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
                }
            }
            frame.record(clock::CounterFamily::Polish, work.max(1));
            return;
        }

        let mut work = u64::try_from(viol_lin_len).unwrap_or(1);
        for idx in 0..viol_lin_len {
            let Some(&r) = self.inc.violated_linear_rows().get(idx) else {
                continue;
            };
            let Some(act) = self.inc.linear_activity(r) else {
                continue;
            };
            let terms = self.km.linear_terms(r);
            if terms.len() > JUMP_DENSE_ROW_SKIP {
                work = work.saturating_add(16);
                continue;
            }
            let range = self.inc.linear_range(r);
            for term in terms {
                let other = term.column.slot();
                if !self.scores.is_movable(other) {
                    continue;
                }
                if let Some(o_shift) = self.scores.landings.get(other).copied().flatten() {
                    let ds = linear_row_saving(range, 1, act, term.coeff, o_shift);
                    self.scores.add_score(other, ds);
                }
            }
            work = work.saturating_add(u64::try_from(terms.len()).unwrap_or(1));
        }
        frame.record(clock::CounterFamily::Polish, work.max(1));
    }

    fn reland_after_move(&mut self, col: usize, frame: &mut clock::ClockFrame<'_>) -> u64 {
        let mut work = 0_u64;
        if let Some(col_id) = self.km.columns().get(col).map(|s| s.id)
            && (!self.km.indicators().is_empty() || !self.km.cardinalities().is_empty())
        {
            let mut ind_card_neighbors = Vec::new();
            for &ind_slot in self.km.literal_indicator_slots(col_id) {
                gather_ind_neighbors(
                    self.km,
                    ind_slot,
                    col,
                    &self.scores,
                    &mut ind_card_neighbors,
                );
            }
            for entry in self.km.col_indicator_payload_entries(col_id) {
                gather_ind_neighbors(
                    self.km,
                    entry.row_slot,
                    col,
                    &self.scores,
                    &mut ind_card_neighbors,
                );
            }
            for &card_slot in self.km.col_cardinality_slots(col_id) {
                for cid in self.km.cardinality_columns(card_slot) {
                    let other = cid.slot();
                    if other != col
                        && self.scores.is_movable(other)
                        && !ind_card_neighbors.contains(&other)
                    {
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

    fn partner_viol_cover_weight(&self, partner: usize, frame: &mut clock::ClockFrame<'_>) -> u64 {
        let Some(rows) = self.hub_guarded_rows.get(partner) else {
            return 0;
        };
        if rows.is_empty() {
            return 0;
        }
        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(rows.len().div_ceil(16).max(1)).unwrap_or(1),
        );
        let mut weight = 0_u64;
        for &r in rows {
            if self.inc.linear_row_violation(r) > 0 {
                weight = weight.saturating_add(self.lin_weights.get(r).copied().unwrap_or(1));
            }
        }

        weight
    }

    fn reset_to_seed(
        &mut self,
        seed_vals: &[i64],
        boosted_rows: &[usize],
        cancel: Option<&clock::CancelToken>,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        let ncols = self.km.num_cols();
        let mut dirty = vec![false; ncols];
        let mut changed_cols = Vec::new();
        for (col, &target) in seed_vals.iter().enumerate() {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            let cur = self.vals.get(col).copied().unwrap_or(0);
            if cur == target {
                continue;
            }
            if let Some(slot) = self.vals.get_mut(col) {
                *slot = target;
            }
            self.inc
                .update_column(self.km, col, cur, target, &self.vals, frame);
            changed_cols.push(col);
            if let Some(d) = dirty.get_mut(col) {
                *d = true;
            }
        }
        for col in changed_cols {
            if let Some(spec) = self.km.columns().get(col) {
                for entry in self.km.col_linear_entries(spec.id) {
                    let r = entry.row_slot;
                    let terms = self.km.linear_terms(r);
                    if terms.len() > JUMP_DENSE_ROW_SKIP {
                        continue;
                    }
                    for t in terms {
                        if let Some(d) = dirty.get_mut(t.column.slot()) {
                            *d = true;
                        }
                    }
                }
                for &ind_slot in self.km.literal_indicator_slots(spec.id) {
                    for t in self.km.indicator_terms(ind_slot) {
                        if let Some(d) = dirty.get_mut(t.column.slot()) {
                            *d = true;
                        }
                    }
                }
                for entry in self.km.col_indicator_payload_entries(spec.id) {
                    let ind_slot = entry.row_slot;
                    if let Some(ind) = self.km.indicators().get(ind_slot)
                        && let Some(d) = dirty.get_mut(ind.literal.slot())
                    {
                        *d = true;
                    }
                    for t in self.km.indicator_terms(ind_slot) {
                        if let Some(d) = dirty.get_mut(t.column.slot()) {
                            *d = true;
                        }
                    }
                }
                for &card_slot in self.km.col_cardinality_slots(spec.id) {
                    for cid in self.km.cardinality_columns(card_slot) {
                        if let Some(d) = dirty.get_mut(cid.slot()) {
                            *d = true;
                        }
                    }
                }
            }
        }
        for &r in boosted_rows {
            let terms = self.km.linear_terms(r);
            if terms.len() > JUMP_DENSE_ROW_SKIP {
                continue;
            }
            for t in terms {
                if let Some(d) = dirty.get_mut(t.column.slot()) {
                    *d = true;
                }
            }
        }
        if let Some(ref mut cut) = self.cutoff {
            cut.act = evaluate_i64_obj(self.obj_coeffs, &self.vals);
        }
        let mut work = 0_u64;
        for (col, &is_dirty) in dirty.iter().enumerate() {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            if is_dirty && self.scores.is_movable(col) {
                work = work.saturating_add(self.reland_col(col));
            }
        }
        frame.record(clock::CounterFamily::Polish, work.max(1));
    }

    fn try_implied_guard_escape(
        &mut self,
        allow_zero_gain: bool,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let lin_len = self.inc.violated_linear_rows().len();
        let ind_len = self.inc.violated_indicator_rows().len();
        let card_len = self.inc.violated_cardinality_rows().len();
        let total = lin_len.saturating_add(ind_len).saturating_add(card_len);
        if total == 0 {
            return false;
        }

        let mut row_cols: Vec<usize> = Vec::new();
        let mut sampled_lin: Option<usize> = None;
        if lin_len > 0 {
            let mut max_w = 0_u64;
            let mut max_r: Option<usize> = None;
            let mut tie_count = 0_u64;
            for &r in self.inc.violated_linear_rows() {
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
                    let c = term.column.slot();
                    if self.scores.is_movable(c)
                        && !self.guard_edges.get(c).is_none_or(Vec::is_empty)
                        && !row_cols.contains(&c)
                    {
                        row_cols.push(c);
                        if row_cols.len() >= 64 {
                            break;
                        }
                    }
                }
            }
        }
        let sample_rows = total.min(2);
        for _ in 0..sample_rows {
            let draw = usize::try_from(rng.next_u64() % (total as u64)).unwrap_or(0);
            if draw < lin_len {
                if let Some(&r) = self.inc.violated_linear_rows().get(draw)
                    && sampled_lin != Some(r)
                {
                    for term in self.km.linear_terms(r) {
                        let c = term.column.slot();
                        if self.scores.is_movable(c)
                            && !self.guard_edges.get(c).is_none_or(Vec::is_empty)
                            && !row_cols.contains(&c)
                        {
                            row_cols.push(c);
                            if row_cols.len() >= 64 {
                                break;
                            }
                        }
                    }
                }
            } else if draw < lin_len + ind_len {
                if let Some(&ind_slot) = self.inc.violated_indicator_rows().get(draw - lin_len)
                    && let Some(ind) = self.km.indicators().get(ind_slot)
                {
                    let lc = ind.literal.slot();
                    if self.scores.is_movable(lc)
                        && !self.guard_edges.get(lc).is_none_or(Vec::is_empty)
                        && !row_cols.contains(&lc)
                    {
                        row_cols.push(lc);
                    }
                    for term in self.km.indicator_terms(ind_slot) {
                        let c = term.column.slot();
                        if self.scores.is_movable(c)
                            && !self.guard_edges.get(c).is_none_or(Vec::is_empty)
                            && !row_cols.contains(&c)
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
                    let c = cid.slot();
                    if self.scores.is_movable(c)
                        && !self.guard_edges.get(c).is_none_or(Vec::is_empty)
                        && !row_cols.contains(&c)
                    {
                        row_cols.push(c);
                    }
                }
            }
            if row_cols.len() >= 64 {
                break;
            }
        }

        if row_cols.is_empty() {
            return false;
        }
        let mut best_cov_for_col: Vec<(usize, u64, u64, u64)> = Vec::with_capacity(row_cols.len());
        let mut partner_cache: Vec<(usize, u64)> = Vec::new();
        for c in row_cols {
            let mut best_cov = 0_u64;
            if let Some(edges) = self.guard_edges.get(c) {
                for edge in edges {
                    let raw_cov = match partner_cache.iter().find(|&&(p, _)| p == edge.partner) {
                        Some(&(_, cached)) => cached,
                        None => {
                            let computed = self.partner_viol_cover_weight(edge.partner, frame);
                            partner_cache.push((edge.partner, computed));
                            computed
                        }
                    };
                    let fail_pen = self
                        .hub_fail_penalties
                        .get(edge.partner)
                        .copied()
                        .unwrap_or(0);
                    let eff_cov = raw_cov / fail_pen.saturating_add(1);
                    if eff_cov > best_cov {
                        best_cov = eff_cov;
                    }
                }
            }
            let prio = self.col_struct_prio.get(c).copied().unwrap_or(0);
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
        let mut checked = 0_usize;
        let mut checked_after_hit = 0_usize;

        for &(c_a, col_cov, _, _) in &best_cov_for_col {
            if checked >= 24 || checked_after_hit >= 3 || frame.is_expired() {
                break;
            }
            if let Some((bs, bc_cov, ..)) = best
                && bs > 0
                && col_cov < bc_cov
            {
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
            let edges_len = self.guard_edges.get(c_a).map_or(0, Vec::len);

            for e_idx in 0..edges_len {
                if checked >= 24 || checked_after_hit >= 3 || frame.is_expired() {
                    break;
                }
                let Some(edge) = self
                    .guard_edges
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

                for new_a_opt in cand_a_vals {
                    let Some(new_a) = new_a_opt else {
                        continue;
                    };
                    let Some(new_b) = implied_partner_target(
                        self.km,
                        edge,
                        (c_a, new_a),
                        (c_b, old_b, lo_b, hi_b),
                    ) else {
                        continue;
                    };
                    if new_b == old_b {
                        continue;
                    }
                    checked = checked.saturating_add(1);
                    frame.record(clock::CounterFamily::Polish, 2);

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
                    if let Some(sa) = self.vals.get_mut(c_a) {
                        *sa = old_a;
                    }
                    self.inc
                        .update_column(self.km, c_a, new_a, old_a, &self.vals, frame);

                    let accept = saving > 0 || (allow_zero_gain && saving == 0);
                    if accept {
                        let b_cov = partner_cache.iter().find(|&&(p, _)| p == c_b).map_or_else(
                            || self.partner_viol_cover_weight(c_b, frame),
                            |&(_, v)| v,
                        );
                        let prio = self
                            .col_struct_prio
                            .get(c_a)
                            .copied()
                            .unwrap_or(0)
                            .saturating_add(self.col_struct_prio.get(c_b).copied().unwrap_or(0));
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
                    if best.is_some_and(|(bs, ..)| bs > 0) {
                        checked_after_hit = checked_after_hit.saturating_add(1);
                    }
                }
            }
        }

        let Some((_, _, _, c_a, new_a, c_b, new_b)) = best else {
            return false;
        };
        let old_a = self.vals.get(c_a).copied().unwrap_or(0);
        let old_b = self.vals.get(c_b).copied().unwrap_or(0);
        if let Some(sa) = self.vals.get_mut(c_a) {
            *sa = new_a;
        }
        self.inc
            .update_column(self.km, c_a, old_a, new_a, &self.vals, frame);
        if let Some(sb) = self.vals.get_mut(c_b) {
            *sb = new_b;
        }
        self.inc
            .update_column(self.km, c_b, old_b, new_b, &self.vals, frame);
        if let Some(ref mut cut) = self.cutoff {
            let oc_a = self.obj_coeffs.get(c_a).copied().unwrap_or(0);
            let oc_b = self.obj_coeffs.get(c_b).copied().unwrap_or(0);
            cut.act = cut
                .act
                .saturating_add(
                    i128::from(oc_a).saturating_mul(i128::from(new_a) - i128::from(old_a)),
                )
                .saturating_add(
                    i128::from(oc_b).saturating_mul(i128::from(new_b) - i128::from(old_b)),
                );
        }
        let w_a = self.reland_after_move(c_a, frame);
        let w_b = self.reland_after_move(c_b, frame);
        frame.record(clock::CounterFamily::Polish, w_a.saturating_add(w_b).max(1));

        true
    }

    fn escape_broken_row(
        &mut self,
        noise_per_mille: u32,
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
        let mut row_cols: Vec<usize> = Vec::new();

        if draw < lin_len {
            if let Some(&r) = self.inc.violated_linear_rows().get(draw) {
                for term in self.km.linear_terms(r) {
                    let c = term.column.slot();
                    if self.scores.is_movable(c) && !row_cols.contains(&c) {
                        row_cols.push(c);
                        if row_cols.len() >= JUMP_DENSE_ROW_SKIP {
                            break;
                        }
                    }
                }
            }
        } else if draw < lin_len + ind_len {
            if let Some(&ind_slot) = self.inc.violated_indicator_rows().get(draw - lin_len)
                && let Some(ind) = self.km.indicators().get(ind_slot)
            {
                let lc = ind.literal.slot();
                if self.scores.is_movable(lc) {
                    row_cols.push(lc);
                }
                for term in self.km.indicator_terms(ind_slot) {
                    let c = term.column.slot();
                    if self.scores.is_movable(c) && !row_cols.contains(&c) {
                        row_cols.push(c);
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
                    let c = cid.slot();
                    if self.scores.is_movable(c) && !row_cols.contains(&c) {
                        row_cols.push(c);
                    }
                }
            }
        } else {
            for t in self.km.level_terms(0) {
                let c = t.column.slot();
                if self.scores.is_movable(c) && !row_cols.contains(&c) {
                    row_cols.push(c);
                    if row_cols.len() >= 32 {
                        break;
                    }
                }
            }
        }

        if row_cols.is_empty() {
            return false;
        }
        let use_noise = (rng.next_u64() % 1_000) < u64::from(noise_per_mille);
        if use_noise {
            let r_idx = usize::try_from(rng.next_bounded(row_cols.len() as u64)).unwrap_or(0);
            if let Some(&c) = row_cols.get(r_idx) {
                let rw = self.reland_col(c);
                frame.record(clock::CounterFamily::Polish, rw);
                if self.scores.landings.get(c).copied().flatten().is_some()
                    && self.apply_jump_move(c, frame)
                {
                    return true;
                }
            }
        }

        let mut best: Option<(i128, u64, usize)> = None;
        let mut best_ties = 0_u64;
        let mut rel_work = 0_u64;
        for c in row_cols {
            if frame.is_expired() {
                break;
            }
            rel_work = rel_work.saturating_add(self.reland_col(c));
            if self.scores.landings.get(c).copied().flatten().is_some() {
                let s = self.scores.scores.get(c).copied().unwrap_or(0);
                let prio = self.col_struct_prio.get(c).copied().unwrap_or(0);
                update_best_jump_candidate(&mut best, &mut best_ties, (s, prio, c), rng);
            }
        }
        frame.record(clock::CounterFamily::Polish, rel_work.max(1));

        match best {
            Some((_, _, chosen)) => self.apply_jump_move(chosen, frame),
            None => false,
        }
    }

    fn try_two_opt_escape(&mut self, max_pairs: usize, frame: &mut clock::ClockFrame<'_>) -> bool {
        if self.eq_zeros.is_none() {
            self.eq_zeros = Some(collect_eq_zeros(self.km, &self.vals, &self.inc, frame));
        }
        let Some(eq_zeros) = self.eq_zeros.as_deref() else {
            return false;
        };
        if eq_zeros.is_empty() {
            return false;
        }
        let mut checked = 0_usize;
        for info in eq_zeros {
            let _ = info.row;
            for i in 0..info.count {
                let Some((c_a, a_coeff)) = info.zero_cols.get(i).copied().flatten() else {
                    continue;
                };
                for j in (i + 1)..info.count {
                    if checked >= max_pairs || frame.is_expired() {
                        return false;
                    }
                    let Some((c_b, b_coeff)) = info.zero_cols.get(j).copied().flatten() else {
                        continue;
                    };
                    if a_coeff != b_coeff && a_coeff != -b_coeff {
                        continue;
                    }
                    checked += 1;
                    frame.record(clock::CounterFamily::Polish, 2);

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
                        let _ = self.reland_col(c_a);
                        let _ = self.reland_col(c_b);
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

        false
    }

    fn polish_feasible_objective(
        &mut self,
        cancel: Option<&clock::CancelToken>,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        if self.inc.total_violated() != 0 {
            return;
        }
        let mut p_frame = frame.push_frame(clock::QuantizedCap::from_ticks(JUMP_POLISH_TICKS));
        let unit_weights = vec![1_u64; self.km.num_linear()];
        for _pass in 0..2 {
            let mut improved = false;
            for col in 0..self.km.num_cols() {
                if p_frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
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
                if self
                    .km
                    .col_linear_entries(spec.id)
                    .iter()
                    .any(|e| self.inc.linear_activity(e.row_slot).is_none())
                {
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
                    let dv =
                        self.inc
                            .delta_weighted_violation(self.km, col, cur, cand, &unit_weights);
                    let deg = u64::try_from(self.km.col_linear_entries(spec.id).len()).unwrap_or(1);
                    p_frame.record(clock::CounterFamily::Polish, deg.max(1));
                    if dv == 0 {
                        if let Some(slot_ref) = self.vals.get_mut(col) {
                            *slot_ref = cand;
                        }
                        self.inc
                            .update_column(self.km, col, cur, cand, &self.vals, &mut p_frame);
                        improved = true;
                        break;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        let _ = p_frame.finish();
    }

    fn restart_with_hub_penalty(
        &mut self,
        seed_vals: &[i64],
        cancel: Option<&clock::CancelToken>,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        for (h, guarded) in self.hub_guarded_rows.iter().enumerate() {
            if !guarded.is_empty()
                && self.vals.get(h).copied() != seed_vals.get(h).copied()
                && let Some(pen) = self.hub_fail_penalties.get_mut(h)
            {
                *pen = pen.saturating_add(1);
            }
        }
        let boosted: Vec<usize> = self.inc.violated_linear_rows().to_vec();
        for &r in &boosted {
            if let Some(w) = self.lin_weights.get_mut(r) {
                *w = (*w).saturating_add(8).min(JUMP_WEIGHT_CAP);
            }
        }
        self.reset_to_seed(seed_vals, &boosted, cancel, frame);
    }
}

fn update_best_jump_candidate(
    best: &mut Option<(i128, u64, usize)>,
    ties: &mut u64,
    cand: (i128, u64, usize),
    rng: &mut clock::DeterministicRng,
) {
    let (s, prio, _) = cand;
    let replace = match *best {
        None => {
            *ties = 1;
            true
        }
        Some((bs, bp, _)) if s > bs || (s == bs && prio > bp) => {
            *ties = 1;
            true
        }
        Some((bs, bp, _)) if s == bs && prio == bp => {
            *ties = ties.saturating_add(1);
            rng.next_bounded(*ties) == 0
        }
        Some(_) => false,
    };
    if replace {
        *best = Some(cand);
    }
}

fn gather_ind_neighbors(
    km: &model::Model,
    ind_slot: usize,
    exclude_col: usize,
    scores: &JumpScores,
    out: &mut Vec<usize>,
) {
    if let Some(ind) = km.indicators().get(ind_slot) {
        let lc = ind.literal.slot();
        if lc != exclude_col && scores.is_movable(lc) && !out.contains(&lc) {
            out.push(lc);
        }
        for t in km.indicator_terms(ind_slot) {
            let c = t.column.slot();
            if c != exclude_col && scores.is_movable(c) && !out.contains(&c) {
                out.push(c);
            }
        }
    }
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
    let mut seed_primary = Vec::with_capacity(ncols);
    let mut seed_zero = Vec::with_capacity(ncols);
    let mut seed_cost = Vec::with_capacity(ncols);

    for (c, spec) in km.columns().iter().enumerate() {
        let Some(cbox) = boxes.get(c) else {
            seed_primary.push(0);
            seed_zero.push(0);
            seed_cost.push(0);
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

        seed_primary.push(p_val);
        seed_zero.push(z_val);
        seed_cost.push(c_val);
    }

    if seed_primary == seed_zero && seed_zero == seed_cost {
        return seed_primary;
    }

    let cols = km.columns();
    let mut viols = [0_usize; 3];
    let mut scanned_terms = 0_usize;

    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            return seed_primary;
        }
        let terms = km.linear_terms(r);
        scanned_terms = scanned_terms.saturating_add(terms.len());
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

    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(scanned_terms.div_ceil(8).max(1)).unwrap_or(1),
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
    inc: &row_eval::IncrementalRows,
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<EqZeroInfo> {
    let mut infos = Vec::new();
    let cols = km.columns();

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
        let mut info = EqZeroInfo {
            row: r,
            zero_cols: [None; 4],
            count: 0,
        };
        let terms = km.linear_terms(r);
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        for term in terms {
            let c = term.column.slot();
            let Some(spec) = cols.get(c) else {
                continue;
            };
            if spec.integrality != problem::column::Integrality::Integer || term.coeff == 0 {
                continue;
            }
            if vals.get(c).copied().unwrap_or(0) == 0 && info.count < 4 {
                if let Some(slot) = info.zero_cols.get_mut(info.count) {
                    *slot = Some((c, term.coeff));
                }
                info.count += 1;
            }
        }
        if info.count >= 2 {
            infos.push(info);
        }
    }

    infos
}

/// Runs weighted-violation WalkSAT (`FeasibilityJump` / `CutoffJump`) with
/// incremental piecewise-linear jump scoring, breakout weights, and equality
/// two-opt escapes inside `clock`'s budget.
pub fn run_walk_sat(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    cfg: WalkSatConfig,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(None);
    }

    let mode = cfg.mode;
    let slot = match mode {
        WalkSatMode::Feasibility => heur::ledger::RuleFamily::FeasibilityJump.slot(),
        WalkSatMode::Cutoff { .. } => heur::ledger::RuleFamily::CutoffJump.slot(),
    };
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
    let relaxed = verify::relaxation_values(km, relaxation);
    let boxes: Vec<trail::ColBox> = km
        .columns()
        .iter()
        .map(|s| trail::ColBox {
            lower: s.lower,
            upper: s.upper,
            integrality: s.integrality,
        })
        .collect();

    let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
    );
    let vals = choose_best_seed(
        km,
        st,
        &boxes,
        &obj_coeffs,
        &relaxed,
        relaxation.is_some(),
        &mut frame,
    );

    let Some(inc) = row_eval::IncrementalRows::from_model_widened_continuous(km, &vals, &mut frame)
    else {
        let _ = frame.finish();
        return Ok(None);
    };

    let lin_weights = vec![1_u64; km.num_linear()];
    let cutoff = match mode {
        WalkSatMode::Feasibility => None,
        WalkSatMode::Cutoff { target_objective } => {
            Some(CutoffRow::new(target_objective, &obj_coeffs, &vals))
        }
    };

    let mut scores = JumpScores::new(km, &boxes);
    let init_view = ScoreView {
        km,
        inc: &inc,
        lin_weights: &lin_weights,
        obj_coeffs: &obj_coeffs,
        cutoff,
    };
    let mut init_work = 0_u64;
    for c in 0..ncols {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        if scores.is_movable(c)
            && let Some(cbox) = boxes.get(c)
        {
            let cur_v = vals.get(c).copied().unwrap_or(0);
            init_work = init_work.saturating_add(scores.reland(&init_view, c, cur_v, cbox));
        }
    }
    frame.record(clock::CounterFamily::Polish, init_work.max(1));

    let init_seed_vals = vals.clone();
    let (guard_edges, col_struct_prio, hub_guarded_rows) =
        build_guard_graph_and_prios(km, &scores, &mut frame);

    let mut state = WalkSatState {
        km,
        boxes: &boxes,
        obj_coeffs: &obj_coeffs,
        vals,
        inc,
        lin_weights,
        cutoff,
        scores,
        eq_zeros: None,
        guard_edges,
        col_struct_prio,
        hub_guarded_rows,
        hub_fail_penalties: vec![0_u64; ncols],
    };

    let mut rng = clock::DeterministicRng::new(
        0x5761_6c6b_5341_5401_u64 ^ u64::try_from(ncols).unwrap_or(0),
        0,
        0,
        frame.clock_mut().worker(),
    );

    let mut best_feasible: Option<Vec<i64>> = None;
    let mut best_feasible_obj = evaluate_i64_obj(obj_coeffs.as_slice(), &state.vals);
    if state.total_violated() == 0 {
        best_feasible = Some(state.vals.clone());
        state.polish_feasible_objective(cancel, &mut frame);
        if state.total_violated() == 0 {
            best_feasible_obj = evaluate_i64_obj(obj_coeffs.as_slice(), &state.vals);
            best_feasible = Some(state.vals.clone());
        }
    }

    let max_idle_sub_ticks = policy::DetBudget::from_ticks(JUMP_IDLE_TICKS).sub_ticks();
    let nnz_idle_sub = u64::try_from(km.total_nnz().max(1))
        .unwrap_or(u64::MAX)
        .saturating_mul(8_192)
        .max(65_536);
    let idle_limit_sub_ticks = max_idle_sub_ticks.min(nnz_idle_sub);
    let mut best_viols = state.total_violated();
    let mut reference_penalty = state.weighted_penalty();
    let mut last_progress_sub_ticks = frame.elapsed_sub_ticks();
    let mut stall_steps = 0_usize;
    let mut no_improve_steps = 0_usize;
    let mut restarts_used = 0_usize;
    let has_hubs = state.hub_guarded_rows.iter().any(|r| !r.is_empty());
    let max_iters = ncols
        .saturating_mul(cfg.step_multiplier.max(1))
        .max(64)
        .saturating_mul(32);

    for iter in 0..max_iters {
        if best_feasible.is_some() && matches!(mode, WalkSatMode::Feasibility) {
            break;
        }
        let cur_viols = state.total_violated();
        if cur_viols == 0 {
            let cur_obj = evaluate_i64_obj(obj_coeffs.as_slice(), &state.vals);
            if best_feasible.is_none() || cur_obj < best_feasible_obj {
                best_feasible_obj = cur_obj;
                best_feasible = Some(state.vals.clone());
            }
            if matches!(mode, WalkSatMode::Feasibility) {
                state.polish_feasible_objective(cancel, &mut frame);
                if state.total_violated() == 0 {
                    let pol_obj = evaluate_i64_obj(obj_coeffs.as_slice(), &state.vals);
                    if pol_obj < best_feasible_obj {
                        best_feasible = Some(state.vals.clone());
                    }
                }
                break;
            }
        }
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        if cur_viols < best_viols {
            best_viols = cur_viols;
            no_improve_steps = 0;
            last_progress_sub_ticks = frame.elapsed_sub_ticks();
        } else {
            no_improve_steps = no_improve_steps.saturating_add(1);
            if iter.is_multiple_of(64) {
                let new_p = state.weighted_penalty();
                if new_p.saturating_mul(10) <= reference_penalty.saturating_mul(9) {
                    reference_penalty = new_p;
                    last_progress_sub_ticks = frame.elapsed_sub_ticks();
                }
            }
        }
        if frame
            .elapsed_sub_ticks()
            .saturating_sub(last_progress_sub_ticks)
            >= idle_limit_sub_ticks
        {
            break;
        }

        if best_feasible.is_none() && has_hubs && restarts_used < 24 && no_improve_steps >= 40 {
            restarts_used = restarts_used.saturating_add(1);
            state.restart_with_hub_penalty(&init_seed_vals, cancel, &mut frame);
            best_viols = state.total_violated();
            no_improve_steps = 0;
            stall_steps = 0;
            continue;
        }

        let good_len = state.scores.good_cols.len();
        if good_len > 0 {
            let mut best_pick: Option<(i128, u64, usize)> = None;
            let mut best_ties = 0_u64;
            if good_len <= JUMP_SAMPLE_SIZE {
                for &c in &state.scores.good_cols {
                    let s = state.scores.scores.get(c).copied().unwrap_or(0);
                    let prio = state.col_struct_prio.get(c).copied().unwrap_or(0);
                    update_best_jump_candidate(
                        &mut best_pick,
                        &mut best_ties,
                        (s, prio, c),
                        &mut rng,
                    );
                }
            } else {
                for _ in 0..JUMP_SAMPLE_SIZE {
                    let pick = usize::try_from(rng.next_bounded(good_len as u64)).unwrap_or(0);
                    if let Some(&c) = state.scores.good_cols.get(pick) {
                        let s = state.scores.scores.get(c).copied().unwrap_or(0);
                        let prio = state.col_struct_prio.get(c).copied().unwrap_or(0);
                        update_best_jump_candidate(
                            &mut best_pick,
                            &mut best_ties,
                            (s, prio, c),
                            &mut rng,
                        );
                    }
                }
            }

            if let Some((_, _, chosen)) = best_pick {
                let rel_w = state.reland_col(chosen);
                frame.record(clock::CounterFamily::Polish, rel_w);
                if state.scores.scores.get(chosen).copied().unwrap_or(0) > 0
                    && state.apply_jump_move(chosen, &mut frame)
                {
                    stall_steps = 0;
                }
                continue;
            }
        }

        if stall_steps.is_multiple_of(8)
            && state.try_implied_guard_escape(false, &mut rng, &mut frame)
        {
            stall_steps = 0;
            continue;
        }
        state.bump_violated_weights(&mut frame);
        let moved = state.escape_broken_row(cfg.noise_per_mille, &mut rng, &mut frame);
        if moved {
            stall_steps = 0;
        } else {
            stall_steps = stall_steps.saturating_add(1);
            if best_feasible.is_none()
                && restarts_used < 24
                && stall_steps >= 6
                && !state.guard_edges.is_empty()
                && state.hub_guarded_rows.iter().any(|r| !r.is_empty())
            {
                restarts_used = restarts_used.saturating_add(1);
                state.restart_with_hub_penalty(&init_seed_vals, cancel, &mut frame);
                best_viols = state.total_violated();
                no_improve_steps = 0;
                stall_steps = 0;
            } else if stall_steps >= cfg.breakout_patience
                && (state.try_implied_guard_escape(true, &mut rng, &mut frame)
                    || state.try_two_opt_escape(cfg.max_eq_two_opt_pairs, &mut frame))
            {
                stall_steps = 0;
            } else if best_feasible.is_none()
                && restarts_used < 8
                && stall_steps >= cfg.breakout_patience.saturating_mul(2)
            {
                restarts_used = restarts_used.saturating_add(1);
                state.reset_to_seed(&init_seed_vals, &[], cancel, &mut frame);
                stall_steps = 0;
            }
        }
    }

    if state.total_violated() == 0 && best_feasible.is_none() {
        best_feasible = Some(state.vals.clone());
    }

    let final_vals = if let Some(feasible) = best_feasible {
        let _ = frame.finish();
        feasible
    } else {
        let mut fallback = state.vals;
        if !frame.is_expired() {
            let _ = interval_sweep::sweep_in_place(
                km,
                &boxes,
                &mut fallback,
                &mut state.inc,
                &obj_coeffs,
                1,
                &mut frame,
            );
        }
        let expired = frame.is_expired();
        let _ = frame.finish();
        let all_sat =
            state.inc.total_violated() == 0 && !state.cutoff.is_some_and(CutoffRow::is_violated);
        let try_partial =
            !expired && verify::has_continuous_columns(km) && state.inc.total_violated() <= 32;
        if all_sat || try_partial {
            fallback
        } else {
            return Ok(None);
        }
    };

    verify::complete_and_verify_i64(
        km,
        &final_vals,
        lp_policy,
        heur::CandidateSource::Rounding,
        slot,
        cancel,
        clock,
    )
}

fn build_guard_graph_and_prios(
    km: &model::Model,
    scores: &JumpScores,
    frame: &mut clock::ClockFrame<'_>,
) -> (Vec<Vec<ImpliedGuardEdge>>, Vec<u64>, Vec<Vec<usize>>) {
    let ncols = km.num_cols();
    let cols = km.columns();
    let mut guard_edges = vec![Vec::new(); ncols];
    let mut base_prio = vec![0_u64; ncols];
    let mut scan_ops = ncols;

    for (c, spec) in cols.iter().enumerate() {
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
        let terms = km.linear_terms(r);
        let (lo_r, hi_r) = row.range.bounds();
        if lo_r.is_some_and(|l| l > 0) || matches!((lo_r, hi_r), (Some(l), Some(u)) if l == u) {
            let wt = u64::try_from(1_000_usize.checked_div(terms.len().max(1)).unwrap_or(1))
                .unwrap_or(1);
            for term in terms {
                if let Some(p) = base_prio.get_mut(term.column.slot()) {
                    *p = p.saturating_add(wt);
                }
            }
        }
        if terms.len() != 2 {
            continue;
        }
        scan_ops = scan_ops.saturating_add(2);
        let (Some(t0), Some(t1)) = (terms.first(), terms.get(1)) else {
            continue;
        };
        if t0.coeff == 0 || t1.coeff == 0 {
            continue;
        }
        let c0 = t0.column.slot();
        let c1 = t1.column.slot();
        if c0 == c1 || !scores.is_movable(c0) || !scores.is_movable(c1) {
            continue;
        }
        let bin0 = cols.get(c0).is_some_and(|s| s.binary);
        let bin1 = cols.get(c1).is_some_and(|s| s.binary);
        if !bin0 && !bin1 {
            continue;
        }
        if let Some(list) = guard_edges.get_mut(c0) {
            list.push(ImpliedGuardEdge {
                partner: c1,
                row_slot: Some(r),
            });
        }
        if let Some(list) = guard_edges.get_mut(c1) {
            list.push(ImpliedGuardEdge {
                partner: c0,
                row_slot: Some(r),
            });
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
            if let Some(list) = guard_edges.get_mut(p_c) {
                list.push(ImpliedGuardEdge {
                    partner: lit_c,
                    row_slot: None,
                });
            }
            if let Some(list) = guard_edges.get_mut(lit_c) {
                list.push(ImpliedGuardEdge {
                    partner: p_c,
                    row_slot: None,
                });
            }
        }
    }

    let mut col_struct_prio = base_prio.clone();
    let mut hub_guarded_rows = vec![Vec::new(); ncols];
    for (u, edges) in guard_edges.iter().enumerate() {
        if edges.len() >= 2 {
            let mut rows = Vec::new();
            for edge in edges {
                let x = edge.partner;
                if let Some(spec) = cols.get(x) {
                    for entry in km.col_linear_entries(spec.id) {
                        if km.linear_terms(entry.row_slot).len() > 2 {
                            rows.push(entry.row_slot);
                        }
                    }
                }
            }
            scan_ops = scan_ops.saturating_add(rows.len());
            rows.sort_unstable();
            rows.dedup();
            if let Some(slot) = hub_guarded_rows.get_mut(u) {
                *slot = rows;
            }
        }
        let mut max_partner = 0_u64;
        for edge in edges {
            let bp = base_prio.get(edge.partner).copied().unwrap_or(0);
            if bp > max_partner {
                max_partner = bp;
            }
        }
        if let Some(p) = col_struct_prio.get_mut(u) {
            *p = p.saturating_add(max_partner);
        }
    }

    for list in &mut guard_edges {
        list.sort_unstable_by(|a, b| {
            let pa = col_struct_prio.get(a.partner).copied().unwrap_or(0);
            let pb = col_struct_prio.get(b.partner).copied().unwrap_or(0);
            pb.cmp(&pa).then_with(|| a.partner.cmp(&b.partner))
        });
    }

    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(scan_ops.div_ceil(8).max(1)).unwrap_or(1),
    );

    (guard_edges, col_struct_prio, hub_guarded_rows)
}

fn implied_partner_target(
    km: &model::Model,
    edge: ImpliedGuardEdge,
    (col_a, new_a): (usize, i64),
    (col_b, old_b, lo_b, hi_b): (usize, i64, i64, i64),
) -> Option<i64> {
    let Some(r) = edge.row_slot else {
        return (hi_b.saturating_sub(lo_b) == 1).then_some(if old_b == lo_b { hi_b } else { lo_b });
    };
    let row = km.linear_rows().get(r)?;
    let terms = km.linear_terms(r);
    let mut coeff_a = 0_i128;
    let mut coeff_b = 0_i128;
    for t in terms {
        if t.column.slot() == col_a {
            coeff_a = i128::from(t.coeff);
        } else if t.column.slot() == col_b {
            coeff_b = i128::from(t.coeff);
        }
    }
    if coeff_b == 0 {
        return None;
    }
    let rem_a = coeff_a.checked_mul(i128::from(new_a))?;
    let (r_lo, r_hi) = row.range.bounds();
    let act = rem_a.checked_add(coeff_b.checked_mul(i128::from(old_b))?)?;
    if row_eval::range_exact_violation_i128((r_lo.map(i128::from), r_hi.map(i128::from)), act) == 0
    {
        return None;
    }
    let mut cand_b = old_b;
    if let Some(hi) = r_hi {
        let gap = i128::from(hi).saturating_sub(rem_a);
        let bound = if coeff_b > 0 {
            exact_interval_floor(gap, coeff_b)
        } else {
            exact_interval_ceil(gap, -coeff_b)
        };
        if let Ok(b64) = i64::try_from(bound) {
            cand_b = b64.clamp(lo_b, hi_b);
        }
    } else if let Some(lo) = r_lo {
        let gap = i128::from(lo).saturating_sub(rem_a);
        let bound = if coeff_b > 0 {
            exact_interval_ceil(gap, coeff_b)
        } else {
            exact_interval_floor(gap, -coeff_b)
        };
        if let Ok(b64) = i64::try_from(bound) {
            cand_b = b64.clamp(lo_b, hi_b);
        }
    }

    (cand_b != old_b).then_some(cand_b)
}

fn evaluate_i64_obj(obj_coeffs: &[i64], vals: &[i64]) -> i128 {
    obj_coeffs
        .iter()
        .enumerate()
        .map(|(i, &c)| i128::from(c).saturating_mul(i128::from(vals.get(i).copied().unwrap_or(0))))
        .sum()
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use crate::heur::row_eval;
    use crate::kernel::model;
    use crate::policy;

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
                let view = super::ScoreView {
                    km: &km,
                    inc: &inc,
                    lin_weights: &weights,
                    obj_coeffs: &obj,
                    cutoff: None,
                };
                let cbox = crate::kernel::trail::ColBox {
                    lower: domain::Endpoint::Finite(-5),
                    upper: domain::Endpoint::Finite(7),
                    integrality: problem::column::Integrality::Integer,
                };
                let (got_shift, got_score) = super::compute_best_jump(&view, 0, x_cur, &cbox);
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
}
