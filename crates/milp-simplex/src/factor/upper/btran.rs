//! Backward triangular solves (`Uᵀ z = w`) over the row-wise upper factor.

use milp_core::index::Key as _;

use crate::factor::route::{self, queue};
use crate::sparse::scattered;
use crate::{policy, session, slot};

impl super::Upper {
    // Uᵀ z = w, first pivot first, walked like the FTRAN.
    pub(crate) fn btran(
        &mut self,
        w: &mut scattered::Scattered<slot::Position>,
        z: &mut scattered::Scattered<slot::Row>,
        route: route::Route,
        queue: &mut queue::Queue,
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
                    scatter_scaled(positions, values, neg_solved, w_values);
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
            route::Route::Walk => {}
            route::Route::Reach => {}
        }

        let ranks = self.order.ranks();
        let walk = route == route::Route::Walk;
        let solved = match (queue::Queue::is_deep(ranks), walk) {
            (false, false) => queue.pass(ranks, |pass| self.btran_pass::<false, false>(w, z, pass)),
            (false, true) => queue.pass(ranks, |pass| self.btran_pass::<false, true>(w, z, pass)),
            (true, false) => queue.pass(ranks, |pass| self.btran_pass::<true, false>(w, z, pass)),
            (true, true) => queue.pass(ranks, |pass| self.btran_pass::<true, true>(w, z, pass)),
        };
        let scanned = if walk { queue::Queue::words(ranks) } else { 0 };
        Ok(solved.ok_or(missing)? + scanned)
    }

    // The pass over the positions `w` reaches, marked and counted like the FTRAN's.
    #[inline]
    fn btran_pass<const DEEP: bool, const WALK: bool>(
        &self,
        w: &mut scattered::Scattered<slot::Position>,
        z: &mut scattered::Scattered<slot::Row>,
        mut pass: queue::Pass<'_, true, DEEP>,
    ) -> Option<u64> {
        let places = self.pivots.by_position_slice();
        let sequence = self.order.sequence_slice();
        let lines = self.entries.rows_view();
        for &position in w.keys_slice() {
            pass.seed(places.get(position.slot())?.1)?;
        }
        let w = w.values_mut();
        let places = places.get(..w.len())?;
        let (z, member, listed) = z.sparse_parts_mut();
        let mut touched = 0_u64;
        while let Some(rank) = pass.take() {
            let pivot = *sequence
                .get(rank as usize)
                .filter(|pivot| !pivot.is_hole())?;
            let w_slot = w.get_mut(pivot.position.slot())?;
            let value = *w_slot;
            *w_slot = 0.0;
            touched += 1;
            let row = pivot.row.slot();
            if value.abs() < policy::ZERO {
                if !WALK {
                    let (positions, _) = lines.line(row)?;
                    touched += 1 + positions.len() as u64;
                    for &after in positions {
                        pass.mark(places.get(after.slot())?.1)?;
                    }
                }
                continue;
            }
            let solved = value / pivot.diagonal;
            *z.get_mut(row)? = solved;
            member.insert(u32::try_from(row).ok()?);
            listed.push(pivot.row);
            let scale = -solved;
            let (positions, values) = lines.line(row)?;
            touched += if WALK {
                positions.len() as u64
            } else {
                1 + 2 * positions.len() as u64
            };
            for (&after, &entry) in positions.iter().zip(values) {
                let target = w.get_mut(after.slot())?;
                let before = *target;
                let sum = before + entry * scale;
                *target = sum;
                if !WALK || (before == 0.0 && sum != 0.0) {
                    pass.mark(places.get(after.slot())?.1)?;
                }
            }
        }
        pass.is_ordered().then_some(touched)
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
            scatter_scaled(positions, values, neg_solved, w_values);
        }
        Ok(touched)
    }
}

#[inline]
fn scatter_scaled(positions: &[slot::Position], values: &[f64], scale: f64, dst: &mut [f64]) {
    let (p_chunks, p_rem) = positions.as_chunks::<4>();
    let (v_chunks, v_rem) = values.as_chunks::<4>();
    for (&[p0, p1, p2, p3], &[v0, v1, v2, v3]) in p_chunks.iter().zip(v_chunks) {
        if let Some(slot) = dst.get_mut(p0.slot()) {
            *slot += v0 * scale;
        }
        if let Some(slot) = dst.get_mut(p1.slot()) {
            *slot += v1 * scale;
        }
        if let Some(slot) = dst.get_mut(p2.slot()) {
            *slot += v2 * scale;
        }
        if let Some(slot) = dst.get_mut(p3.slot()) {
            *slot += v3 * scale;
        }
    }
    for (&p, &v) in p_rem.iter().zip(v_rem) {
        if let Some(slot) = dst.get_mut(p.slot()) {
            *slot += v * scale;
        }
    }
}
