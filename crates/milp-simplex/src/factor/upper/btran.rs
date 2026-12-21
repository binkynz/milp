//! Backward triangular solves (`Uᵀ z = w`) over the row-wise upper factor.

use super::Upper;
use crate::factor::route;
use crate::index::Key as _;
use crate::sparse::scattered;
use crate::{policy, session, slot};

impl Upper {
    // Uᵀ z = w, first pivot first, walked like the FTRAN.
    pub(crate) fn btran(
        &mut self,
        w: &mut scattered::Scattered<slot::Position>,
        z: &mut scattered::Scattered<slot::Row>,
        route: route::Route,
        queue: &mut route::Queue,
        rows: u32,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError { at: "upper::btran" };
        let mut touched: u64 = 0;
        self.pack_rows_if_needed()?;

        match route {
            route::Route::Sweep(scattered::Mode::Dense) => {
                self.order.ensure_dense();
                let z_values = z.begin_dense_only_tidy();
                w.set_lost();
                let w_values = w.values_mut();
                let mut dense_count = 0_usize;
                let rows_view = self.entries.rows_view();
                for &pivot in self.order.dense_slice() {
                    if pivot.is_hole() {
                        continue;
                    }
                    let w_slot = w_values.get_mut(pivot.position.slot()).ok_or(missing)?;
                    let value = *w_slot;
                    if value.to_bits() == 0 {
                        touched += 1;
                        continue;
                    }
                    *w_slot = 0.0;
                    if value.abs() < policy::ZERO {
                        touched += 1;
                        continue;
                    }
                    let solved = value / pivot.diagonal;
                    if solved.abs() >= policy::ZERO || solved.is_nan() {
                        *z_values.get_mut(pivot.row.slot()).ok_or(missing)? = solved;
                        dense_count += 1;
                    }
                    let neg_solved = -solved;
                    let (positions, values) = rows_view.line(pivot.row.slot()).ok_or(missing)?;
                    touched += 1 + positions.len() as u64;
                    for (&after, &entry) in positions.iter().zip(values) {
                        if let Some(dst) = w_values.get_mut(after.slot()) {
                            *dst += entry * neg_solved;
                        }
                    }
                }
                z.finish_dense_only_tidy(dense_count);
                let z_len = z.values().len();
                let leading = usize::try_from(rows).unwrap_or(z_len).min(z_len);
                if dense_count.saturating_mul(8) < leading {
                    touched += u64::try_from(z_len).unwrap_or(u64::MAX);
                    z.rebuild_listed_from_tidy_dense();
                }
                if self.order.active() == w.values().len() {
                    w.mark_zeroed();
                }
                return Ok(touched);
            }
            route::Route::Sweep(scattered::Mode::Sparse) => {
                return self.btran_sweep_sparse(w, z);
            }
            route::Route::Walk if w.tracking() != scattered::Index::Exact => {
                return self.btran_sweep_sparse(w, z);
            }
            route::Route::Walk => {
                queue.open(self.order.ranks(), route::Direction::Forward);
                let rows_view = self.entries.rows_view();
                let seq = self.order.sequence_slice();
                let by_pos = self.pivots.by_position_slice();
                for &position in w.keys_slice() {
                    let &(_, rank) = by_pos.get(position.slot()).ok_or(missing)?;
                    queue.insert_forward(rank)?;
                }
                let w_values = w.values_mut();
                let limit = w_values.len().min(by_pos.len());
                let w_bounded = w_values.get_mut(..limit).ok_or(missing)?;
                let pos_bounded = by_pos.get(..limit).ok_or(missing)?;
                let (z_values, z_member, z_index) = z.sparse_parts_mut();
                if queue.is_flat() {
                    while let Some(rank) = queue.pop_forward_flat() {
                        let Some(pivot) = seq.get(rank as usize).copied().filter(|p| !p.is_hole())
                        else {
                            return Err(missing);
                        };
                        let Some(w_slot) = w_bounded.get_mut(pivot.position.slot()) else {
                            return Err(missing);
                        };
                        let value = *w_slot;
                        if value.to_bits() != 0 {
                            *w_slot = 0.0;
                        }
                        if value.abs() < policy::ZERO {
                            touched += 1;
                            continue;
                        }
                        let solved = value / pivot.diagonal;
                        let row_slot = pivot.row.slot();
                        *z_values.get_mut(row_slot).ok_or(missing)? = solved;
                        z_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX));
                        z_index.push(pivot.row);
                        let neg_solved = -solved;
                        let Some((positions, values)) = rows_view.line(row_slot) else {
                            return Err(missing);
                        };
                        touched += 1 + positions.len() as u64;
                        for (&after, &entry) in positions.iter().zip(values) {
                            let after_slot = after.slot();
                            if let Some(dst) = w_bounded.get_mut(after_slot) {
                                let prev = *dst;
                                let next = prev + entry * neg_solved;
                                *dst = next;
                                if (prev.to_bits() << 1) == 0
                                    && (next.to_bits() << 1) != 0
                                    && let Some(&(_, after_rank)) = pos_bounded.get(after_slot)
                                {
                                    queue.insert_forward_flat(after_rank)?;
                                }
                            }
                        }
                    }
                } else {
                    while let Some(rank) = queue.pop_forward() {
                        let Some(pivot) = seq.get(rank as usize).copied().filter(|p| !p.is_hole())
                        else {
                            return Err(missing);
                        };
                        let Some(w_slot) = w_bounded.get_mut(pivot.position.slot()) else {
                            return Err(missing);
                        };
                        let value = *w_slot;
                        if value.to_bits() != 0 {
                            *w_slot = 0.0;
                        }
                        if value.abs() < policy::ZERO {
                            touched += 1;
                            continue;
                        }
                        let solved = value / pivot.diagonal;
                        let row_slot = pivot.row.slot();
                        *z_values.get_mut(row_slot).ok_or(missing)? = solved;
                        z_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX));
                        z_index.push(pivot.row);
                        let neg_solved = -solved;
                        let Some((positions, values)) = rows_view.line(row_slot) else {
                            return Err(missing);
                        };
                        touched += 1 + positions.len() as u64;
                        for (&after, &entry) in positions.iter().zip(values) {
                            let after_slot = after.slot();
                            if let Some(dst) = w_bounded.get_mut(after_slot) {
                                let prev = *dst;
                                let next = prev + entry * neg_solved;
                                *dst = next;
                                if (prev.to_bits() << 1) == 0
                                    && (next.to_bits() << 1) != 0
                                    && let Some(&(_, after_rank)) = pos_bounded.get(after_slot)
                                {
                                    queue.insert_forward(after_rank)?;
                                }
                            }
                        }
                    }
                }
                return Ok(touched + queue.close());
            }
            route::Route::Reach => {}
        }

        let by_pos = self.pivots.by_position_slice();
        let rows_view = self.entries.rows_view();
        {
            let (marks, generation, bfs, found) = self.reach.explore_parts_mut();
            for &position in w.keys_slice() {
                let &(row, rank) = by_pos.get(position.slot()).ok_or(missing)?;
                let mark = marks.get_mut(row.slot()).ok_or(missing)?;
                if *mark != generation {
                    *mark = generation;
                    bfs.push(row);
                    found.push(rank);
                }
            }
            let mut visited: u64 = 0;
            let mut head = 0_usize;
            while let Some(&row) = bfs.get(head) {
                head += 1;
                let Some(positions) = rows_view.keys(row.slot()) else {
                    bfs.clear();
                    return Err(missing);
                };
                visited = visited.saturating_add(1 + positions.len() as u64);
                for &after in positions {
                    let &(next_row, rank) = by_pos.get(after.slot()).ok_or(missing)?;
                    let mark = marks.get_mut(next_row.slot()).ok_or(missing)?;
                    if *mark != generation {
                        *mark = generation;
                        bfs.push(next_row);
                        found.push(rank);
                    }
                }
            }
            bfs.clear();
            touched += visited;
        }
        self.reach
            .sort(route::Direction::Forward, self.order.ranks())?;
        let seq = self.order.sequence_slice();
        let w_values = w.values_mut();
        let (z_values, z_member, z_index) = z.sparse_parts_mut();
        for rank in self.reach.places() {
            let pivot = seq
                .get(rank as usize)
                .copied()
                .filter(|p| !p.is_hole())
                .ok_or(missing)?;
            let w_slot = w_values.get_mut(pivot.position.slot()).ok_or(missing)?;
            let value = *w_slot;
            if value.to_bits() != 0 {
                *w_slot = 0.0;
            }
            if value.abs() < policy::ZERO {
                touched += 1;
                continue;
            }
            let solved = value / pivot.diagonal;
            let row_slot = pivot.row.slot();
            z_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX));
            z_index.push(pivot.row);
            *z_values.get_mut(row_slot).ok_or(missing)? = solved;
            let neg_solved = -solved;
            let (positions, values) = rows_view.line(row_slot).ok_or(missing)?;
            touched += 1 + positions.len() as u64;
            for (&after, &entry) in positions.iter().zip(values) {
                *w_values.get_mut(after.slot()).ok_or(missing)? += entry * neg_solved;
            }
        }
        Ok(touched)
    }

    fn btran_sweep_sparse(
        &mut self,
        w: &mut scattered::Scattered<slot::Position>,
        z: &mut scattered::Scattered<slot::Row>,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError { at: "upper::btran" };
        let mut touched: u64 = 0;
        self.order.ensure_dense();
        let w_values = w.values_mut();
        let (z_values, z_member, z_index) = z.sparse_parts_mut();
        let rows_view = self.entries.rows_view();
        for &pivot in self.order.dense_slice() {
            if pivot.is_hole() {
                continue;
            }
            let w_slot = w_values.get_mut(pivot.position.slot()).ok_or(missing)?;
            let value = *w_slot;
            if value.to_bits() == 0 {
                touched += 1;
                continue;
            }
            *w_slot = 0.0;
            if value.abs() < policy::ZERO {
                touched += 1;
                continue;
            }
            let solved = value / pivot.diagonal;
            let row_slot = pivot.row.slot();
            z_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX));
            z_index.push(pivot.row);
            *z_values.get_mut(row_slot).ok_or(missing)? = solved;
            let neg_solved = -solved;
            let (positions, values) = rows_view.line(row_slot).ok_or(missing)?;
            touched += 1 + positions.len() as u64;
            for (&after, &entry) in positions.iter().zip(values) {
                if let Some(dst) = w_values.get_mut(after.slot()) {
                    *dst += entry * neg_solved;
                }
            }
        }
        Ok(touched)
    }
}
