//! Breakout weight repair loops for near-feasible integer assignments.

use milp_core::{clock, problem};
use milp_model::kernel::{model, trail};

use super::scoring;
use crate::{adapter_budget, row_eval, verify};

pub(super) fn breakout_weighted_penalty(
    inc: &row_eval::IncrementalRows,
    lin_weights: &[u64],
) -> u128 {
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

pub(super) struct BreakoutTarget<'a> {
    pub(super) km: &'a model::Model,
    pub(super) boxes: &'a [trail::ColBox],
    pub(super) obj_coeffs: &'a [i64],
    /// Setup sweeps of work without a 1% penalty drop that end the repair.
    pub(super) idle_sweeps: u64,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

pub(super) fn run_breakout_repair(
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

/// State of one breakout repair.
struct Repair<'a> {
    target: &'a BreakoutTarget<'a>,
    values: &'a mut [i64],
    inc: &'a mut row_eval::IncrementalRows,
    lin_weights: Vec<u64>,
    best_viols: usize,
    /// Empty until `best_viols == 0`.
    best_values: Vec<i64>,
    /// Scan operations of the round not charged yet.
    scan_ops: u64,
}

/// What one round over the violated rows did.
#[derive(Default)]
struct RoundMoves {
    improved: bool,
    /// Whether any column of a violated row had room to move.
    any_movable: bool,
}

pub(super) fn run_breakout_repair_with_rows(
    target: &BreakoutTarget<'_>,
    values: &mut [i64],
    inc: &mut row_eval::IncrementalRows,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<Vec<i64>> {
    // Weight table and initial sweep charge; best_values is only copied once feasible.
    let num_linear = target.km.num_linear();
    let best_viols = inc.total_violated();
    scoring::charge_dense_scan(frame, num_linear.saturating_add(values.len()));
    let mut repair = Repair {
        target,
        lin_weights: vec![1_u64; num_linear],
        best_viols,
        best_values: if best_viols == 0 {
            values.to_vec()
        } else {
            Vec::new()
        },
        values,
        inc,
        scan_ops: 0,
    };

    repair.run(frame);
    (repair.best_viols == 0).then_some(repair.best_values)
}

impl Repair<'_> {
    fn stopped(&self, frame: &clock::ClockFrame<'_>) -> bool {
        frame.is_expired() || clock::CancelToken::any_cancelled(self.target.cancel)
    }

    /// Counts one scan operation; returns `true` when it charged a full batch.
    fn tick(&mut self, frame: &mut clock::ClockFrame<'_>) -> bool {
        self.scan_ops = self.scan_ops.saturating_add(1);
        let full = self.scan_ops >= 64;
        if full {
            frame.record(clock::CounterFamily::Scan, self.scan_ops.div_ceil(8));
            self.scan_ops = 0;
        }
        full
    }

    /// Repairs until every row holds, no column can move, or the weighted penalty stalls.
    fn run(&mut self, frame: &mut clock::ClockFrame<'_>) {
        let mut best_penalty = breakout_weighted_penalty(self.inc, &self.lin_weights);
        // The O(nnz) row build and weight table are the repair's sweep: idleness is priced in
        // them, never in the remaining budget, so leftover budget does not stretch a plateau.
        let breakout_idle_work = frame
            .elapsed_sub_ticks()
            .max(1)
            .saturating_mul(self.target.idle_sweeps.max(1));
        let mut last_penalty_improve_sub = frame.elapsed_sub_ticks();

        while !self.stopped(frame) {
            if self.best_viols == 0 {
                self.polish_best(frame);
                return;
            }

            let mut moves = RoundMoves::default();
            self.repair_linear_rows(&mut moves, frame);
            self.repair_indicators(&mut moves, frame);
            self.repair_cardinalities(&mut moves, frame);
            frame.record(clock::CounterFamily::Scan, self.scan_ops.div_ceil(8).max(1));
            self.scan_ops = 0;
            if !moves.improved && !moves.any_movable {
                return;
            }
            if !moves.improved {
                self.bump_weights(frame);
            }

            let penalty_scan =
                u64::try_from(self.inc.violated_linear_rows().len().div_ceil(16)).unwrap_or(1);
            if penalty_scan > 0 {
                frame.record(clock::CounterFamily::Scan, penalty_scan);
            }
            let cur_p = breakout_weighted_penalty(self.inc, &self.lin_weights);
            let now_sub = frame.elapsed_sub_ticks();
            if cur_p.saturating_mul(100) < best_penalty.saturating_mul(99) {
                best_penalty = cur_p;
                last_penalty_improve_sub = now_sub;
            } else if now_sub.saturating_sub(last_penalty_improve_sub) >= breakout_idle_work {
                return;
            }
        }
    }

    /// Box of `col` when it has room to move.
    fn open_box(&self, col: usize) -> Option<(i64, i64)> {
        let (blo, bhi) = verify::box_bounds_i64(self.target.boxes.get(col)?);
        (blo < bhi).then_some((blo, bhi))
    }

    fn open_integer_box(&self, col: usize) -> Option<(i64, i64)> {
        let spec = self.target.km.columns().get(col)?;
        if spec.integrality != problem::column::Integrality::Integer {
            return None;
        }

        self.open_box(col)
    }

    /// Moves `col` to `cand` when that lowers the weighted violation; returns whether it did.
    fn try_move(
        &mut self,
        col: usize,
        (cur, cand): (i64, i64),
        moves: &mut RoundMoves,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let km = self.target.km;
        moves.any_movable = true;
        let dv = self
            .inc
            .delta_weighted_violation(km, col, cur, cand, &self.lin_weights);
        frame.record(
            clock::CounterFamily::Polish,
            scoring::column_touches(km, col),
        );
        if dv >= 0 {
            return false;
        }

        if let Some(cell) = self.values.get_mut(col) {
            *cell = cand;
        }
        self.inc
            .update_column(km, col, cur, cand, self.values, frame);
        moves.improved = true;
        let new_viols = self.inc.total_violated();
        if new_viols < self.best_viols {
            self.best_viols = new_viols;
            // Charge kept to preserve the work sequence.
            scoring::charge_dense_scan(frame, self.values.len());
            if new_viols == 0 {
                self.best_values = self.values.to_vec();
            }
        }

        true
    }

    /// Steps the columns of each violated linear row toward its violated side.
    fn repair_linear_rows(&mut self, moves: &mut RoundMoves, frame: &mut clock::ClockFrame<'_>) {
        for r_slot in self.inc.violated_linear_rows().to_vec() {
            if self.stopped(frame) {
                break;
            }
            self.tick(frame);
            if self.inc.linear_row_violation(r_slot) == 0 {
                continue;
            }
            let Some(r_act) = self.inc.linear_activity(r_slot) else {
                continue;
            };
            let (r_lo_opt, _) = self.inc.linear_range(r_slot);
            let raise = r_act < r_lo_opt.unwrap_or(i128::MIN);
            for term in self.target.km.linear_terms(r_slot) {
                if self.stopped(frame) || (self.tick(frame) && frame.is_expired()) {
                    break;
                }
                if term.coeff == 0 {
                    continue;
                }
                let col = term.column.slot();
                let Some((blo, bhi)) = self.open_integer_box(col) else {
                    continue;
                };
                let cur = self.values.get(col).copied().unwrap_or(blo);
                let step = if raise == (term.coeff > 0) {
                    1_i64
                } else {
                    -1_i64
                };
                let cand = cur.saturating_add(step).clamp(blo, bhi);
                if cand != cur {
                    self.try_move(col, (cur, cand), moves, frame);
                }
            }
        }
    }

    /// Flips the literal of each violated indicator, then steps the columns of its row.
    fn repair_indicators(&mut self, moves: &mut RoundMoves, frame: &mut clock::ClockFrame<'_>) {
        let km = self.target.km;
        for ind_slot in self.inc.violated_indicator_rows().to_vec() {
            if self.stopped(frame) {
                break;
            }
            self.tick(frame);
            let Some(ind) = km.indicators().get(ind_slot) else {
                continue;
            };
            self.try_flip(ind.literal.slot(), moves, frame);
            for term in km.indicator_terms(ind_slot) {
                if self.stopped(frame) || (self.tick(frame) && frame.is_expired()) {
                    break;
                }
                if term.coeff == 0 {
                    continue;
                }
                let col = term.column.slot();
                let Some((blo, bhi)) = self.open_integer_box(col) else {
                    continue;
                };
                let cur = self.values.get(col).copied().unwrap_or(blo);
                for delta in [-1_i64, 1_i64] {
                    let cand = cur.saturating_add(delta).clamp(blo, bhi);
                    if cand != cur && self.try_move(col, (cur, cand), moves, frame) {
                        break;
                    }
                }
            }
        }
    }

    fn repair_cardinalities(&mut self, moves: &mut RoundMoves, frame: &mut clock::ClockFrame<'_>) {
        for card_slot in self.inc.violated_cardinality_rows().to_vec() {
            if self.stopped(frame) {
                break;
            }
            self.tick(frame);
            for col_id in self.target.km.cardinality_columns(card_slot) {
                if self.stopped(frame) || (self.tick(frame) && frame.is_expired()) {
                    break;
                }
                self.try_flip(col_id.slot(), moves, frame);
            }
        }
    }

    /// Tries the other end of the box of `col`.
    fn try_flip(&mut self, col: usize, moves: &mut RoundMoves, frame: &mut clock::ClockFrame<'_>) {
        if let Some((blo, bhi)) = self.open_box(col) {
            let cur = self.values.get(col).copied().unwrap_or(blo);
            let flip = if cur == blo { bhi } else { blo };
            self.try_move(col, (cur, flip), moves, frame);
        }
    }

    /// Raises the weight of every violated linear row, halving all weights once one hits the cap.
    fn bump_weights(&mut self, frame: &mut clock::ClockFrame<'_>) {
        let mut need_halve = false;
        let mut scan = adapter_budget::BatchedScan::new(1);
        for &r in self.inc.violated_linear_rows() {
            if scan.add(1, frame.clock_mut()) && frame.is_expired() {
                break;
            }
            if let Some(w) = self.lin_weights.get_mut(r) {
                *w = w.saturating_add(1);
                need_halve |= *w >= super::JUMP_WEIGHT_CAP;
            }
        }
        scan.flush(frame.clock_mut());
        if need_halve {
            scoring::charge_dense_scan(frame, self.lin_weights.len());
            for w in &mut self.lin_weights {
                *w = (*w / 2).max(1);
            }
        }
    }

    /// Moves each integer column of the feasible point to its cheaper bound while all rows hold.
    fn polish_best(&mut self, frame: &mut clock::ClockFrame<'_>) {
        let km = self.target.km;
        let Some(mut inc) =
            row_eval::IncrementalRows::from_model_widened_continuous(km, &self.best_values, frame)
        else {
            return;
        };
        let mut scan = adapter_budget::BatchedScan::new(8);
        for (col, spec) in km.columns().iter().enumerate() {
            scan.add(1, frame.clock_mut());
            if self.stopped(frame) {
                break;
            }
            let cost = self.target.obj_coeffs.get(col).copied().unwrap_or(0);
            let Some((blo, bhi)) = self.open_integer_box(col).filter(|_| cost != 0) else {
                continue;
            };
            let cur = self.best_values.get(col).copied().unwrap_or(blo);
            let target_v = if cost > 0 { blo } else { bhi };
            if target_v == cur {
                continue;
            }
            let dv = inc.delta_weighted_violation(km, col, cur, target_v, &self.lin_weights);
            let deg = u64::try_from(km.col_linear_entries(spec.id).len()).unwrap_or(1);
            frame.record(clock::CounterFamily::Polish, deg.max(1));
            if dv > 0 {
                continue;
            }
            if let Some(cell) = self.best_values.get_mut(col) {
                *cell = target_v;
            }
            inc.update_column(km, col, cur, target_v, &self.best_values, frame);
            if !inc.is_all_satisfied() {
                if let Some(cell) = self.best_values.get_mut(col) {
                    *cell = cur;
                }
                inc.update_column(km, col, target_v, cur, &self.best_values, frame);
            }
        }
        scan.flush(frame.clock_mut());
    }
}
