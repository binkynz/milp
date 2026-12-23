//! Forward triangular solves (`U x = y`) over the row-wise upper factor.

use milp_core::index::Key as _;

use crate::factor::route::{self, queue};
use crate::sparse::scattered;
use crate::{policy, session, slot};

impl super::Upper {
    // U x = y, last pivot first. A reached set is worked through in the same order as the
    // sweep, so both give the same bits, and so is a walk, which takes the rows the pattern
    // holds through the queue as they are written: a row outside it holds zero, which the sweep
    // only reads. Every written row of `y` has strictly smaller rank and is taken and zeroed
    // before the solve finishes, so `y` does not track fill-in in its sparse index or bitmap.
    pub(crate) fn ftran(
        &mut self,
        y: &mut scattered::Scattered<slot::Row>,
        x: &mut scattered::Scattered<slot::Position>,
        route: route::Route,
        queue: &mut queue::Queue,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError { at: "upper::ftran" };
        let mut touched: u64 = 0;
        self.pack_columns_if_needed()?;

        match route {
            route::Route::Sweep(scattered::Mode::Dense) => {
                self.order.ensure_dense();
                let x_values = x.begin_dense_only_tidy();
                y.set_lost();
                let y_values = y.values_mut();
                let mut dense_count = 0_usize;
                let cols = self.entries.columns_view();
                for &pivot in self.order.dense_slice().iter().rev() {
                    if pivot.is_hole() {
                        continue;
                    }
                    let y_slot = y_values.get_mut(pivot.row.slot()).ok_or(missing)?;
                    let value = *y_slot;
                    if value.to_bits() == 0 {
                        touched += 1;
                        continue;
                    }
                    *y_slot = 0.0;
                    if value.abs() < policy::ZERO {
                        touched += 1;
                        continue;
                    }
                    let solved = value / pivot.diagonal;
                    if solved.abs() >= policy::ZERO || solved.is_nan() {
                        *x_values.get_mut(pivot.position.slot()).ok_or(missing)? = solved;
                        dense_count += 1;
                    }
                    let neg_solved = -solved;
                    let (rows, values) = cols.line(pivot.position.slot()).ok_or(missing)?;
                    touched += 1 + rows.len() as u64;
                    scatter_scaled(rows, values, neg_solved, y_values);
                }
                x.finish_dense_only_tidy(dense_count);
                if self.order.active() == y.values().len() {
                    y.mark_zeroed();
                }
                return Ok(touched);
            }
            route::Route::Sweep(scattered::Mode::Sparse) => {
                return self.ftran_sweep_sparse(y, x);
            }
            route::Route::Walk if y.tracking() != scattered::Index::Exact => {
                return self.ftran_sweep_sparse(y, x);
            }
            route::Route::Walk => {}
            route::Route::Reach => {}
        }

        let ranks = self.order.ranks();
        let walk = route == route::Route::Walk;
        let solved = match (queue::Queue::is_deep(ranks), walk) {
            (false, false) => queue.pass(ranks, |pass| self.ftran_pass::<false, false>(y, x, pass)),
            (false, true) => queue.pass(ranks, |pass| self.ftran_pass::<false, true>(y, x, pass)),
            (true, false) => queue.pass(ranks, |pass| self.ftran_pass::<true, false>(y, x, pass)),
            (true, true) => queue.pass(ranks, |pass| self.ftran_pass::<true, true>(y, x, pass)),
        };
        let scanned = if walk { queue::Queue::words(ranks) } else { 0 };
        Ok(solved.ok_or(missing)? + scanned)
    }

    // The pass over the rows `y` reaches. A walk marks a row when an entry fills it and counts what
    // it applies; otherwise every entry's row is marked and counted, zero or not, as a search ahead
    // of the solve would.
    #[inline]
    fn ftran_pass<const DEEP: bool, const WALK: bool>(
        &self,
        y: &mut scattered::Scattered<slot::Row>,
        x: &mut scattered::Scattered<slot::Position>,
        mut pass: queue::Pass<'_, false, DEEP>,
    ) -> Option<u64> {
        let ranks = self.order.rank_slice();
        let sequence = self.order.sequence_slice();
        let columns = self.entries.columns_view();
        for &row in y.keys_slice() {
            pass.seed(*ranks.get(row.slot())?)?;
        }
        let y = y.values_mut();
        let ranks = ranks.get(..y.len())?;
        let (x, listed) = x.listed_parts_mut();
        let mut touched = 0_u64;
        while let Some(rank) = pass.take() {
            let pivot = *sequence
                .get(rank as usize)
                .filter(|pivot| !pivot.is_hole())?;
            let y_slot = y.get_mut(pivot.row.slot())?;
            let value = *y_slot;
            *y_slot = 0.0;
            touched += 1;
            if value.abs() < policy::ZERO {
                if !WALK {
                    let (rows, _) = columns.line(pivot.position.slot())?;
                    touched += 1 + rows.len() as u64;
                    for &above in rows {
                        pass.mark(*ranks.get(above.slot())?)?;
                    }
                }
                continue;
            }
            let solved = value / pivot.diagonal;
            if solved.abs() >= policy::ZERO || solved.is_nan() {
                *x.get_mut(pivot.position.slot())? = solved;
                listed.push(pivot.position);
            }
            let scale = -solved;
            let (rows, values) = columns.line(pivot.position.slot())?;
            touched += if WALK {
                rows.len() as u64
            } else {
                1 + 2 * rows.len() as u64
            };
            for (&above, &entry) in rows.iter().zip(values) {
                let target = y.get_mut(above.slot())?;
                let before = *target;
                let after = before + entry * scale;
                *target = after;
                if !WALK || (before == 0.0 && after != 0.0) {
                    pass.mark(*ranks.get(above.slot())?)?;
                }
            }
        }
        pass.is_ordered().then_some(touched)
    }

    fn ftran_sweep_sparse(
        &mut self,
        y: &mut scattered::Scattered<slot::Row>,
        x: &mut scattered::Scattered<slot::Position>,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError { at: "upper::ftran" };
        let mut touched: u64 = 0;
        self.order.ensure_dense();
        let y_values = y.values_mut();
        let (x_values, x_index) = x.listed_parts_mut();
        let cols = self.entries.columns_view();
        for &pivot in self.order.dense_slice().iter().rev() {
            if pivot.is_hole() {
                continue;
            }
            let Some(y_slot) = y_values.get_mut(pivot.row.slot()) else {
                return Err(missing);
            };
            let value = *y_slot;
            if value.to_bits() == 0 {
                touched += 1;
                continue;
            }
            *y_slot = 0.0;
            if value.abs() < policy::ZERO {
                touched += 1;
                continue;
            }
            let solved = value / pivot.diagonal;
            if solved.abs() >= policy::ZERO || solved.is_nan() {
                *x_values.get_mut(pivot.position.slot()).ok_or(missing)? = solved;
                x_index.push(pivot.position);
            }
            let neg_solved = -solved;
            let Some((rows, values)) = cols.line(pivot.position.slot()) else {
                return Err(missing);
            };
            touched += 1 + rows.len() as u64;
            scatter_scaled(rows, values, neg_solved, y_values);
        }
        Ok(touched)
    }
}

#[inline]
fn scatter_scaled(rows: &[slot::Row], values: &[f64], scale: f64, dst: &mut [f64]) {
    let (r_chunks, r_rem) = rows.as_chunks::<4>();
    let (v_chunks, v_rem) = values.as_chunks::<4>();
    for (&[r0, r1, r2, r3], &[v0, v1, v2, v3]) in r_chunks.iter().zip(v_chunks) {
        if let Some(slot) = dst.get_mut(r0.slot()) {
            *slot += v0 * scale;
        }
        if let Some(slot) = dst.get_mut(r1.slot()) {
            *slot += v1 * scale;
        }
        if let Some(slot) = dst.get_mut(r2.slot()) {
            *slot += v2 * scale;
        }
        if let Some(slot) = dst.get_mut(r3.slot()) {
            *slot += v3 * scale;
        }
    }
    for (&r, &v) in r_rem.iter().zip(v_rem) {
        if let Some(slot) = dst.get_mut(r.slot()) {
            *slot += v * scale;
        }
    }
}
