//! Row tracking, jump-score pool, guard edge metadata, and stamp-set structures.

use milp_core::{clock, domain, problem};
use milp_model::kernel::{model, trail};

use super::scoring;
use crate::{row_eval, verify};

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
            super::JUMP_IDLE_SWEEPS,
            super::JUMP_BREAKOUT_PATIENCE,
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
            act: scoring::evaluate_i64_obj(obj_coeffs, vals),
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

    pub(super) fn sync_good(&mut self, slot: usize, is_good: bool) {
        Self::sync_good_fields(&mut self.good_cols, &mut self.good_pos, slot, is_good);
    }

    #[inline]
    fn sync_good_fields(
        good_cols: &mut Vec<usize>,
        good_pos: &mut [Option<usize>],
        slot: usize,
        is_good: bool,
    ) {
        let cur_pos = good_pos.get(slot).copied().flatten();
        match (cur_pos, is_good) {
            (None, true) => {
                let idx = good_cols.len();
                good_cols.push(slot);
                if let Some(p) = good_pos.get_mut(slot) {
                    *p = Some(idx);
                }
            }
            (Some(idx), false) => {
                let last_idx = good_cols.len().saturating_sub(1);
                let swapped = good_cols.get(last_idx).copied();
                good_cols.swap_remove(idx);
                if idx != last_idx
                    && let Some(moved_slot) = swapped
                    && let Some(mp) = good_pos.get_mut(moved_slot)
                {
                    *mp = Some(idx);
                }
                if let Some(p) = good_pos.get_mut(slot) {
                    *p = None;
                }
            }
            (Some(_), true) | (None, false) => {}
        }
    }

    #[inline]
    pub(super) fn add_score_fields(
        scores: &mut [i128],
        good_cols: &mut Vec<usize>,
        good_pos: &mut [Option<usize>],
        slot: usize,
        delta: i128,
    ) {
        let Some(s) = scores.get_mut(slot) else {
            return;
        };
        let prev = *s;
        let next = prev.saturating_add(delta);
        *s = next;
        if (prev > 0) != (next > 0) {
            Self::sync_good_fields(good_cols, good_pos, slot, next > 0);
        }
    }

    pub(super) fn reland(
        &mut self,
        ctx: &ScoreView<'_>,
        slot: usize,
        cur_val: i64,
        cbox: &trail::ColBox,
    ) -> u64 {
        let touches_ind_card = self.touches_ind_or_card.get(slot).copied().unwrap_or(false);
        let (landing, score, work) = scoring::compute_best_jump_with_flag(
            ctx,
            slot,
            cur_val,
            cbox,
            touches_ind_card,
            &mut self.scratch,
        );
        self.set_score(slot, landing, score);

        work
    }
}

pub(super) struct ScoreView<'a> {
    pub(super) km: &'a model::Model,
    pub(super) inc: &'a row_eval::IncrementalRows,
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
