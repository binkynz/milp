//! Row tracking, jump-score pool, guard edge metadata, and stamp-set structures.

use milp_core::{clock, domain, problem};
use milp_model::kernel::{model, trail};

use super::*;
use crate::heur::{interval_sweep, row_eval, verify};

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
pub(super) struct IdleRule {
    pub(super) idle_steps: u64,
}

impl IdleRule {
    pub(super) fn new(movable_count: usize, row_count: usize) -> Self {
        Self::with_sweeps(
            movable_count,
            row_count,
            JUMP_IDLE_SWEEPS,
            JUMP_BREAKOUT_PATIENCE,
        )
    }

    pub(super) fn with_sweeps(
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
    pub(super) fn is_idle(
        self,
        step: u64,
        steps_since: u64,
        completion_since: u64,
        walk_work: u64,
    ) -> bool {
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
pub(super) struct CutoffRow {
    pub(super) target: i128,
    pub(super) act: i128,
    pub(super) weight: u64,
}

impl CutoffRow {
    pub(super) fn new(target: i64, obj_coeffs: &[i64], vals: &[i64]) -> Self {
        Self {
            target: i128::from(target),
            act: evaluate_i64_obj(obj_coeffs, vals),
            weight: 1,
        }
    }

    pub(super) const fn is_violated(self) -> bool {
        self.act > self.target
    }

    pub(super) const fn violation_at(self, act: i128) -> u128 {
        if act > self.target {
            act.abs_diff(self.target)
        } else {
            0
        }
    }

    pub(super) fn saving_for_move(self, coeff: i64, shift: i128) -> i128 {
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
pub(super) struct EqZeroTable {
    pub(super) entries: Vec<(usize, i64)>,
    pub(super) rows: Vec<(usize, usize, usize)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WalkRowMode {
    WidenedContinuous,
    UnwidenedAllColumns,
    PureIntegerRows,
}

pub(super) struct WalkRows {
    pub(super) inc: row_eval::IncrementalRows,
    pub(super) row_mode: WalkRowMode,
}

impl WalkRows {
    pub(super) fn from_mode(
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

    pub(super) fn has_active_constraints(&self) -> bool {
        self.inc.has_active_constraints()
    }

    pub(super) fn total_violated(&self) -> usize {
        self.inc.total_violated()
    }

    pub(super) fn violated_linear_rows(&self) -> &[usize] {
        self.inc.violated_linear_rows()
    }

    pub(super) fn violated_indicator_rows(&self) -> &[usize] {
        self.inc.violated_indicator_rows()
    }

    pub(super) fn violated_cardinality_rows(&self) -> &[usize] {
        self.inc.violated_cardinality_rows()
    }

    pub(super) fn is_linear_active(&self, row_slot: usize) -> bool {
        self.inc.is_linear_active(row_slot)
    }

    pub(super) fn linear_activity(&self, row_slot: usize) -> Option<i128> {
        self.inc.linear_activity(row_slot)
    }

    pub(super) fn linear_range(&self, row_slot: usize) -> (Option<i128>, Option<i128>) {
        self.inc.linear_range(row_slot)
    }

    pub(super) fn linear_row_violation(&self, row_slot: usize) -> u128 {
        self.inc.linear_row_violation(row_slot)
    }

    pub(super) fn update_column(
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

    pub(super) fn delta_weighted_violation(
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

    pub(super) fn sweep_fallback(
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
pub(super) struct JumpScratch {
    pub(super) events: Vec<(i128, i128, i128)>,
    pub(super) candidates: Vec<i128>,
}

pub(super) struct JumpScores {
    pub(super) movable: Vec<bool>,
    pub(super) movable_count: usize,
    pub(super) touches_ind_or_card: Vec<bool>,
    pub(super) landings: Vec<Option<i128>>,
    pub(super) scores: Vec<i128>,
    pub(super) good_cols: Vec<usize>,
    pub(super) good_pos: Vec<Option<usize>>,
    pub(super) scratch: JumpScratch,
}

impl JumpScores {
    pub(super) fn new(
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

    pub(super) fn is_movable(&self, slot: usize) -> bool {
        self.movable.get(slot).copied().unwrap_or(false)
    }

    pub(super) fn set_score(&mut self, slot: usize, landing: Option<i128>, score: i128) {
        if let Some(l) = self.landings.get_mut(slot) {
            *l = landing;
        }
        if let Some(s) = self.scores.get_mut(slot) {
            *s = score;
        }
        let is_good = landing.is_some() && score > 0;
        self.sync_good(slot, is_good);
    }

    pub(super) fn add_score(&mut self, slot: usize, delta: i128) {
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

    pub(super) fn sync_good(&mut self, slot: usize, is_good: bool) {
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

    pub(super) fn reland(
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

pub(super) struct ScoreView<'a> {
    pub(super) km: &'a model::Model,
    pub(super) inc: &'a WalkRows,
    pub(super) lin_weights: &'a [u64],
    pub(super) obj_coeffs: &'a [i64],
    pub(super) cutoff: Option<CutoffRow>,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum GuardRule {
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
pub(super) struct ImpliedGuardEdge {
    pub(super) partner: usize,
    pub(super) rule: GuardRule,
}

pub(super) struct StampSet {
    pub(super) marks: Vec<u32>,
    pub(super) epoch: u32,
}

impl StampSet {
    pub(super) fn new(len: usize) -> Self {
        Self {
            marks: vec![0; len],
            epoch: 0,
        }
    }

    pub(super) fn reset(&mut self) {
        if self.epoch == u32::MAX {
            self.marks.fill(0);
            self.epoch = 1;
        } else {
            self.epoch += 1;
        }
    }

    pub(super) fn insert(&mut self, slot: usize) -> bool {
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

/// Per hub, the weight of violated long rows reached through its guard partners.
pub(super) struct HubCover {
    pub(super) weight: Vec<u64>,
    /// Last row (plus one) counted for each hub, so a row counts once per hub.
    pub(super) last_row: Vec<usize>,
    pub(super) touched: Vec<usize>,
}

impl HubCover {
    pub(super) fn new(ncols: usize) -> Self {
        Self {
            weight: vec![0; ncols],
            last_row: vec![0; ncols],
            touched: Vec::new(),
        }
    }

    pub(super) fn get(&self, col: usize) -> u64 {
        self.weight.get(col).copied().unwrap_or(0)
    }
}
