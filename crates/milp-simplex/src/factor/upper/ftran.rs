//! Forward triangular solves (`U x = y`) over the row-wise upper factor.

use milp_core::index::Key as _;

use crate::factor::route;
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
        queue: &mut route::Queue,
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
            route::Route::Walk => {
                queue.open(self.order.ranks());
                let cols = self.entries.columns_view();
                let seq = self.order.sequence_slice();
                let order_ranks = self.order.rank_slice();
                for &row in y.keys_slice() {
                    let rank = *order_ranks.get(row.slot()).ok_or(missing)?;
                    queue.insert_backward(rank)?;
                }
                let y_values = y.values_mut();
                let limit = y_values.len().min(order_ranks.len());
                let y_bounded = y_values.get_mut(..limit).ok_or(missing)?;
                let ranks_bounded = order_ranks.get(..limit).ok_or(missing)?;
                let (x_values, x_index) = x.listed_parts_mut();
                if let Some(waiting) = queue.take_flat() {
                    // A row an entry fills has a rank below the one being solved, so its bit lands
                    // in this word or a lower one.
                    let route::Waiting {
                        words,
                        mut low,
                        high,
                    } = waiting;
                    let mut at = high;
                    let mut misplaced = false;
                    loop {
                        while let Some(word) = words.get_mut(at)
                            && *word != 0
                        {
                            let bit = 63 - word.leading_zeros();
                            *word ^= 1_u64 << bit;
                            let rank = (at << 6) + bit as usize;
                            let Some(pivot) = seq.get(rank).copied().filter(|p| !p.is_hole())
                            else {
                                words.fill(0);
                                return Err(missing);
                            };
                            let Some(y_slot) = y_bounded.get_mut(pivot.row.slot()) else {
                                words.fill(0);
                                return Err(missing);
                            };
                            let value = *y_slot;
                            *y_slot = 0.0;
                            if value.abs() < policy::ZERO {
                                touched += 1;
                                continue;
                            }
                            let solved = value / pivot.diagonal;
                            if solved.abs() >= policy::ZERO || solved.is_nan() {
                                let Some(slot) = x_values.get_mut(pivot.position.slot()) else {
                                    words.fill(0);
                                    return Err(missing);
                                };
                                *slot = solved;
                                x_index.push(pivot.position);
                            }
                            let neg_solved = -solved;
                            let Some((rows, values)) = cols.line(pivot.position.slot()) else {
                                words.fill(0);
                                return Err(missing);
                            };
                            touched += 1 + rows.len() as u64;
                            for (&above, &entry) in rows.iter().zip(values) {
                                let above_slot = above.slot();
                                if let Some(dst) = y_bounded.get_mut(above_slot) {
                                    let prev = *dst;
                                    let next = prev + entry * neg_solved;
                                    *dst = next;
                                    if prev == 0.0
                                        && next != 0.0
                                        && let Some(&above_rank) = ranks_bounded.get(above_slot)
                                    {
                                        let above_rank = above_rank as usize;
                                        let word = above_rank >> 6;
                                        misplaced |= above_rank >= rank;
                                        low = low.min(word);
                                        match words.get_mut(word) {
                                            Some(bits) => *bits |= 1_u64 << (above_rank & 63),
                                            None => misplaced = true,
                                        }
                                    }
                                }
                            }
                            if misplaced {
                                words.fill(0);
                                return Err(missing);
                            }
                        }
                        if at <= low {
                            break;
                        }
                        at -= 1;
                    }
                } else {
                    while let Some(rank) = queue.pop_backward() {
                        let Some(pivot) = seq.get(rank as usize).copied().filter(|p| !p.is_hole())
                        else {
                            return Err(missing);
                        };
                        let Some(y_slot) = y_bounded.get_mut(pivot.row.slot()) else {
                            return Err(missing);
                        };
                        let value = *y_slot;
                        if value.to_bits() != 0 {
                            *y_slot = 0.0;
                        }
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
                        for (&above, &entry) in rows.iter().zip(values) {
                            let above_slot = above.slot();
                            if let Some(dst) = y_bounded.get_mut(above_slot) {
                                let prev = *dst;
                                let next = prev + entry * neg_solved;
                                *dst = next;
                                if prev == 0.0
                                    && next != 0.0
                                    && let Some(&above_rank) = ranks_bounded.get(above_slot)
                                {
                                    queue.insert_backward(above_rank)?;
                                }
                            }
                        }
                    }
                }
                return Ok(touched + queue.close());
            }
            route::Route::Reach => {}
        }

        let by_row = self.pivots.by_row_slice();
        let cols = self.entries.columns_view();
        let enter = |row: slot::Row| {
            let &(position, place) = by_row.get(row.slot())?;
            Some(route::Visit {
                row,
                node: u32::try_from(position.slot()).ok()?,
                place,
            })
        };
        touched += self.reach.explore(
            y.keys_slice().iter().map(|&row| enter(row)),
            |node| cols.keys(node as usize),
            enter,
        )?;
        self.reach
            .sort(route::Direction::Backward, self.order.ranks())?;
        let seq = self.order.sequence_slice();
        let y_values = y.values_mut();
        let (x_values, x_index) = x.listed_parts_mut();
        for rank in self.reach.places() {
            let Some(pivot) = seq.get(rank as usize).copied().filter(|p| !p.is_hole()) else {
                return Err(missing);
            };
            let Some(y_slot) = y_values.get_mut(pivot.row.slot()) else {
                return Err(missing);
            };
            let value = *y_slot;
            if value.to_bits() != 0 {
                *y_slot = 0.0;
            }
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
            for (&above, &entry) in rows.iter().zip(values) {
                if let Some(dst) = y_values.get_mut(above.slot()) {
                    *dst += entry * neg_solved;
                }
            }
        }
        Ok(touched)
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
