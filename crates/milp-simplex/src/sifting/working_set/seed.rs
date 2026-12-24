//! Incremental scaled L2 norm initialization and deterministic working-set seeding.

use std::cmp::{Ordering, Reverse};

use milp_core::index::Key as _;

use crate::state::{self, partition};
use crate::{model, scale, session, slot};

impl super::WorkingSet {
    /// Computes scaled Euclidean norms `||a_tilde_j||_2`, records column nonzeros, and resets
    /// per-column masks and tenure counters for one batch starting at `*next_col`, returning
    /// `(scan_ops, finished)`.
    pub(crate) fn init_norms_step(
        &mut self,
        scaling: &scale::Scaling,
        next_col: &mut u32,
    ) -> Result<(u64, bool), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"sifting_working_set::init_norms",
        };
        let mut ops = 0_u64;
        if *next_col == 0 {
            self.active_struct.clear();
            self.round_snapshot.clear();
            self.active_nnz = 0;
            if let Some(logicals) = self.mask.get_mut(self.structurals as usize..) {
                logicals.fill(true);
            }
            ops = ops.saturating_add(u64::from(self.rows));
        }

        let start = *next_col;
        let end = start
            .saturating_add(super::NORM_BATCH)
            .min(self.structurals);
        let start_idx = start as usize;
        let end_idx = end as usize;
        let by_col = scaling.by_column();

        let norms_win = self.col_norms.get_mut(start_idx..end_idx).ok_or(missing)?;
        let nnz_win = self.col_nnz.get_mut(start_idx..end_idx).ok_or(missing)?;
        if let Some(mask_win) = self.mask.get_mut(start_idx..end_idx) {
            mask_win.fill(false);
        }
        if let Some(stale_win) = self.stale_rounds.get_mut(start_idx..end_idx) {
            stale_win.fill(0);
        }
        if let Some(round_win) = self.admitted_round.get_mut(start_idx..end_idx) {
            round_win.fill(0);
        }
        for (col, (norm_dst, nnz_dst)) in (start..end).zip(norms_win.iter_mut().zip(nnz_win)) {
            let (_, vals) = by_col.line_slices(col).ok_or(missing)?;
            ops = ops.saturating_add(vals.len() as u64 + 2);
            *norm_dst = stable_l2_norm(vals);
            *nnz_dst = u32::try_from(vals.len()).unwrap_or(u32::MAX);
        }
        *next_col = end;
        Ok((ops, *next_col >= self.structurals))
    }

    /// Advances initial `W_0` scoring by one deterministic column batch, returning `scan_ops`.
    pub(crate) fn seed_step(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        seed: &mut super::SeedBuilder,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"sifting_working_set::seed_step",
        };
        let start = seed.next_col;
        let end = start
            .saturating_add(super::SEED_BATCH)
            .min(self.structurals);
        let start_idx = start as usize;
        let end_idx = end as usize;
        let sides = state.partition().side_slice();
        let costs = state.costs().working_values();
        let primals = state.primal().values();
        let domain = state.domain();
        let ranges = model.ranges();
        let (fixed, fixed_count) = domain.fixed_bitmap();
        let has_fixed = fixed_count > 0;
        let by_col = scaling.by_column();
        let sides_win = sides.get(start_idx..end_idx).ok_or(missing)?;
        let costs_win = costs.get(start_idx..end_idx).ok_or(missing)?;
        let primals_win = primals.get(start_idx..end_idx).ok_or(missing)?;
        let norms_win = self.col_norms.get(start_idx..end_idx).ok_or(missing)?;
        let mut ops = 0_u64;

        for (col, (((&side, &cost), &x), &raw_norm)) in (start..end).zip(
            sides_win
                .iter()
                .zip(costs_win)
                .zip(primals_win)
                .zip(norms_win),
        ) {
            ops = ops.saturating_add(1);
            if side == 0 {
                continue;
            }
            if has_fixed && fixed.contains(col) {
                continue;
            }
            let var = slot::Var::from_slot(col);
            let norm = raw_norm.max(1.0);
            let (col_rows, col_vals) = by_col.line_slices(col).ok_or(missing)?;
            ops = ops.saturating_add(col_rows.len() as u64);
            let col_scale = (col_rows.len().max(1) as f64).sqrt();
            let denom = norm * col_scale;
            let is_free = domain.is_free_interior(var, x);
            let desire = if is_free {
                cost.abs() / denom
            } else {
                -f64::from(side) * cost / denom
            };
            if !desire.is_finite() {
                continue;
            }

            if seed.target > 0 {
                let cand = super::SeedCandidate { score: desire, var };
                if seed.heap.len() < seed.target {
                    seed.heap.push(Reverse(cand));
                } else if let Some(Reverse(worst)) = seed.heap.peek()
                    && cand > *worst
                {
                    let _ = seed.heap.pop();
                    seed.heap.push(Reverse(cand));
                }
            }

            if col_rows.is_empty() {
                continue;
            }
            let prefer = if is_free {
                -cost.abs() / denom
            } else {
                cost / denom
            };
            for (&row, &val) in col_rows.iter().zip(col_vals) {
                if val == 0.0 || ranges.get(row).is_none() {
                    continue;
                }
                let r_slot = row.slot();
                if let Some(cell) = seed.best_row_col.get_mut(r_slot) {
                    let replace = match *cell {
                        None => true,
                        Some((best_s, best_v)) => match prefer.total_cmp(&best_s) {
                            Ordering::Less => true,
                            Ordering::Equal => var < best_v,
                            Ordering::Greater => false,
                        },
                    };
                    if replace {
                        *cell = Some((prefer, var));
                    }
                }
            }
        }
        seed.next_col = end;
        Ok(ops)
    }

    /// Materializes `W_0` from completed `seed` alongside every currently basic structural variable,
    /// returning deterministic work units consumed.
    pub(crate) fn finalize_seed(
        &mut self,
        partition: &partition::Partition,
        seed: &mut super::SeedBuilder,
    ) -> u64 {
        self.active_struct.clear();
        self.active_nnz = 0;

        let struct_usize = self.structurals as usize;
        let basic_slice = partition.basic_slice();
        let mut ops = u64::try_from(basic_slice.len())
            .unwrap_or(u64::MAX)
            .saturating_add(u64::try_from(seed.best_row_col.len()).unwrap_or(u64::MAX));
        for &basic in basic_slice {
            if basic.slot() < struct_usize {
                self.mark_seed_active(basic);
            }
        }
        for slot in seed.best_row_col.iter().flatten() {
            let var = slot.1;
            if var.slot() < struct_usize {
                self.mark_seed_active(var);
            }
        }
        let max_size = seed.target.max(self.active_struct.len());
        let mut ranked: Vec<super::SeedCandidate> = seed.heap.drain().map(|Reverse(c)| c).collect();
        ops = ops.saturating_add(
            u64::try_from(ranked.len())
                .unwrap_or(u64::MAX)
                .saturating_mul(2),
        );
        ranked.sort_by(|a, b| b.cmp(a));
        for cand in ranked {
            if self.active_struct.len() >= max_size {
                break;
            }
            if cand.var.slot() < struct_usize {
                self.mark_seed_active(cand.var);
            }
        }
        ops = ops.saturating_add(
            u64::try_from(self.active_struct.len())
                .unwrap_or(u64::MAX)
                .saturating_mul(2),
        );
        self.active_struct.sort_unstable();
        self.active_struct.dedup();
        ops
    }
}

fn stable_l2_norm(vals: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &v in vals {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return 0.0;
    }
    let inv = 1.0 / max_abs;
    let mut sum_sq = 0.0_f64;
    for &v in vals {
        let ratio = v * inv;
        sum_sq += ratio * ratio;
    }
    let norm = max_abs * sum_sq.sqrt();
    if norm.is_finite() { norm } else { max_abs }
}
