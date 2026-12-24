//! Incremental dual and reduced-cost step updates across pivot rows.

use milp_core::index::Key as _;

use crate::sparse::scattered;
use crate::state::partition;
use crate::{session, slot};

// Long enough that a block's pass is compiled as one vector loop rather than unrolled lane by lane.
const DENSE_BLOCK: usize = 64;
const DENSE_BLOCK_SLOTS: u32 = 64;

impl super::Price {
    // The dual step y += θρ_r with d_j −= θα_rj over the nonbasic entries of the pivot row. The
    // leaving variable gets d_p = −θ, which has the sign the bound it leaves to needs. Every
    // nonbasic the step leaves beyond the tolerance on its current side is listed; `settle`, once
    // the pivot's flips, shifts and exchange are made, keeps only those still beyond.
    pub(crate) fn step(
        &mut self,
        theta: f64,
        (rho, row): (
            &scattered::Scattered<slot::Row>,
            &scattered::Scattered<slot::Var>,
        ),
        leaving: slot::Var,
        partition: &partition::Partition,
        tolerance: f64,
    ) -> Result<(), session::InvariantError> {
        self.step_inner(theta, (rho, row), Some(leaving), partition, tolerance)
    }

    pub(crate) fn step_primal(
        &mut self,
        theta: f64,
        (rho, row): (
            &scattered::Scattered<slot::Row>,
            &scattered::Scattered<slot::Var>,
        ),
        (entering, leaving): (slot::Var, slot::Var),
        partition: &partition::Partition,
    ) -> Result<(), session::InvariantError> {
        let saved = self.crossed.len();
        self.step_inner(theta, (rho, row), Some(leaving), partition, 0.0)?;
        self.crossed.truncate(saved);
        self.set_reduced(entering, 0.0)
    }

    /// Updates Phase I duals across a primal basis exchange (`y += theta * rho`,
    /// `d_N -= theta * row`, `d_entering = 0`, `d_leaving = -leaving_weight - theta`).
    pub(crate) fn step_phase1_exchange(
        &mut self,
        theta: f64,
        (rho, row): (
            &scattered::Scattered<slot::Row>,
            &scattered::Scattered<slot::Var>,
        ),
        (entering, leaving, leaving_weight): (slot::Var, slot::Var, f64),
        partition: &partition::Partition,
    ) -> Result<(), session::InvariantError> {
        let saved = self.crossed.len();
        self.step_inner(theta, (rho, row), Some(leaving), partition, 0.0)?;
        self.crossed.truncate(saved);
        self.set_reduced(leaving, -leaving_weight - theta)?;
        self.set_reduced(entering, 0.0)
    }

    /// Shifts `(y, d_N)` in place by a precomputed Phase I weight-delta BTRAN/price pair
    /// (`y += rho`, `d_N -= row`) without modifying any nonbasic reduced costs independently.
    pub(crate) fn shift_duals_primal(
        &mut self,
        rho: &scattered::Scattered<slot::Row>,
        row: &scattered::Scattered<slot::Var>,
        partition: &partition::Partition,
    ) -> Result<(), session::InvariantError> {
        if partition.vars() == 0 {
            return Ok(());
        }
        let saved = self.crossed.len();
        self.step_inner(1.0, (rho, row), None, partition, 0.0)?;
        self.crossed.truncate(saved);
        Ok(())
    }

    fn step_inner(
        &mut self,
        theta: f64,
        (rho, row): (
            &scattered::Scattered<slot::Row>,
            &scattered::Scattered<slot::Var>,
        ),
        leaving: Option<slot::Var>,
        partition: &partition::Partition,
        tolerance: f64,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: &"price::step" };
        if theta == 0.0 {
            return match leaving {
                Some(var) => self.set_reduced(var, -theta),
                None => Ok(()),
            };
        }

        let y = self.y.values_mut();
        let rho_values = rho.values();
        for &row in rho.keys_slice() {
            let slot = row.slot();
            let value = *rho_values.get(slot).ok_or(missing)?;
            *y.get_mut(slot).ok_or(missing)? += theta * value;
        }

        let sides = partition.side_slice();
        let reduced = self.d.values_mut();
        let row_values = row.values();
        let structurals = (partition.structurals() as usize).min(row_values.len());
        let all_lower_structurals = partition.upper_structurals() == 0;
        if row.is_dense_tidy() {
            let n = row_values.len();
            if sides.len() < n || reduced.len() < n {
                return Err(missing);
            }
            if all_lower_structurals {
                super::Price::step_dense_lower(
                    (
                        row_values.get(..structurals).ok_or(missing)?,
                        sides.get(..structurals).ok_or(missing)?,
                        reduced.get_mut(..structurals).ok_or(missing)?,
                    ),
                    (theta, tolerance),
                    &mut self.crossed,
                );
                super::Price::step_dense_general(
                    u32::try_from(structurals).map_err(|_| missing)?,
                    (
                        row_values.get(structurals..n).ok_or(missing)?,
                        sides.get(structurals..n).ok_or(missing)?,
                        reduced.get_mut(structurals..n).ok_or(missing)?,
                    ),
                    (theta, tolerance),
                    &mut self.crossed,
                );
            } else {
                super::Price::step_dense_general(
                    0,
                    (
                        row_values,
                        sides.get(..n).ok_or(missing)?,
                        reduced.get_mut(..n).ok_or(missing)?,
                    ),
                    (theta, tolerance),
                    &mut self.crossed,
                );
            }
        } else if all_lower_structurals {
            let neg_tol = -tolerance;
            let keys = row.keys_slice();
            if row.tracking() == scattered::Index::Listed {
                let (struct_keys, logical_keys) =
                    keys.split_at(keys.partition_point(|var| var.slot() < structurals));
                for &var in struct_keys {
                    let slot = var.slot();
                    if *sides.get(slot).ok_or(missing)? == 0 {
                        continue;
                    }
                    let alpha = *row_values.get(slot).ok_or(missing)?;
                    let d = reduced.get_mut(slot).ok_or(missing)?;
                    let next = *d - theta * alpha;
                    *d = next;
                    if next < neg_tol {
                        self.crossed.push(var);
                    }
                }
                for &var in logical_keys {
                    let slot = var.slot();
                    let side = *sides.get(slot).ok_or(missing)?;
                    if side == 0 {
                        continue;
                    }
                    let alpha = *row_values.get(slot).ok_or(missing)?;
                    let d = reduced.get_mut(slot).ok_or(missing)?;
                    let next = *d - theta * alpha;
                    *d = next;
                    if f64::from(side) * next < neg_tol {
                        self.crossed.push(var);
                    }
                }
            } else {
                for &var in keys {
                    let slot = var.slot();
                    let side = *sides.get(slot).ok_or(missing)?;
                    if side == 0 {
                        continue;
                    }
                    let alpha = *row_values.get(slot).ok_or(missing)?;
                    let d = reduced.get_mut(slot).ok_or(missing)?;
                    let next = *d - theta * alpha;
                    *d = next;
                    if slot < structurals {
                        if next < neg_tol {
                            self.crossed.push(var);
                        }
                    } else if f64::from(side) * next < neg_tol {
                        self.crossed.push(var);
                    }
                }
            }
        } else {
            let neg_tol = -tolerance;
            for &var in row.keys_slice() {
                let slot = var.slot();
                let (Some(&side), Some(&alpha), Some(d)) =
                    (sides.get(slot), row_values.get(slot), reduced.get_mut(slot))
                else {
                    return Err(missing);
                };
                if side == 0 {
                    continue;
                }
                let next = *d - theta * alpha;
                *d = next;
                if f64::from(side) * next < neg_tol {
                    self.crossed.push(var);
                }
            }
        }
        match leaving {
            Some(var) => self.set_reduced(var, -theta),
            None => Ok(()),
        }
    }

    #[inline]
    fn step_dense_lower(
        (alphas, sides, reduced): (&[f64], &[i8], &mut [f64]),
        (theta, tolerance): (f64, f64),
        crossed: &mut Vec<slot::Var>,
    ) {
        let neg_tol = -tolerance;
        let (alpha_chunks, alpha_rem) = alphas.as_chunks::<8>();
        let (side_chunks, side_rem) = sides.as_chunks::<8>();
        let (d_chunks, d_rem) = reduced.as_chunks_mut::<8>();
        let mut base = 0_u32;
        for ((alpha_chunk, side_chunk), ds) in alpha_chunks
            .iter()
            .zip(side_chunks)
            .zip(d_chunks.iter_mut())
        {
            let mut crossed_mask = 0_u8;
            if *side_chunk == [1_i8; 8] {
                for (offset, (&alpha, d)) in (0_u32..).zip(alpha_chunk.iter().zip(ds.iter_mut())) {
                    let next = *d - theta * alpha;
                    *d = next;
                    crossed_mask |= u8::from(next < neg_tol) << offset;
                }
            } else {
                for (offset, ((&alpha, &side), d)) in
                    (0_u32..).zip(alpha_chunk.iter().zip(side_chunk).zip(ds.iter_mut()))
                {
                    let active = (alpha != 0.0) & (side != 0);
                    let next = *d - theta * alpha;
                    *d = if active { next } else { *d };
                    crossed_mask |= u8::from(active & (next < neg_tol)) << offset;
                }
            }
            if crossed_mask != 0 {
                let mut m = crossed_mask;
                while m != 0 {
                    let bit = m.trailing_zeros();
                    m &= m - 1;
                    crossed.push(slot::Var::from_slot(base.saturating_add(bit)));
                }
            }
            base = base.saturating_add(8);
        }
        for (offset, ((&alpha, &side), d)) in
            (0_u32..).zip(alpha_rem.iter().zip(side_rem).zip(d_rem.iter_mut()))
        {
            if alpha != 0.0 && side != 0 {
                let next = *d - theta * alpha;
                *d = next;
                if next < neg_tol {
                    crossed.push(slot::Var::from_slot(base.saturating_add(offset)));
                }
            }
        }
    }

    #[inline]
    fn step_dense_general(
        mut base: u32,
        (alphas, sides, reduced): (&[f64], &[i8], &mut [f64]),
        (theta, tolerance): (f64, f64),
        crossed: &mut Vec<slot::Var>,
    ) {
        let neg_tol = -tolerance;
        let (alpha_blocks, alpha_rem) = alphas.as_chunks::<DENSE_BLOCK>();
        let (side_blocks, side_rem) = sides.as_chunks::<DENSE_BLOCK>();
        let (d_blocks, d_rem) = reduced.as_chunks_mut::<DENSE_BLOCK>();
        for ((alpha_block, side_block), ds) in alpha_blocks.iter().zip(side_blocks).zip(d_blocks) {
            // One flat pass moves the block and only notes whether anything crossed; a second reads
            // the crossed entries back from the moved values as a mask, since where they lie follows
            // no pattern a branch could.
            let mut crossings = 0_u64;
            for ((&alpha, &side), d) in alpha_block.iter().zip(side_block).zip(ds.iter_mut()) {
                let next = *d - theta * alpha;
                let active = (alpha != 0.0) & (side != 0);
                *d = if active { next } else { *d };
                crossings |= u64::from(active & (f64::from(side) * next < neg_tol));
            }
            if crossings != 0 {
                let mut mask = 0_u64;
                for (offset, ((&alpha, &side), &d)) in alpha_block
                    .iter()
                    .zip(side_block)
                    .zip(ds.iter())
                    .enumerate()
                {
                    let active = (alpha != 0.0) & (side != 0);
                    mask |= u64::from(active & (f64::from(side) * d < neg_tol)) << offset;
                }
                while mask != 0 {
                    let offset = mask.trailing_zeros();
                    mask &= mask - 1;
                    crossed.push(slot::Var::from_slot(base.saturating_add(offset)));
                }
            }
            base = base.saturating_add(DENSE_BLOCK_SLOTS);
        }
        for (offset, ((&alpha, &side), d)) in
            (0_u32..).zip(alpha_rem.iter().zip(side_rem).zip(d_rem.iter_mut()))
        {
            if alpha != 0.0 && side != 0 {
                super::Price::step_entry(
                    slot::Var::from_slot(base.saturating_add(offset)),
                    alpha,
                    side,
                    d,
                    (theta, tolerance),
                    crossed,
                );
            }
        }
    }

    #[inline]
    fn step_entry(
        var: slot::Var,
        alpha: f64,
        side: i8,
        d: &mut f64,
        (theta, tolerance): (f64, f64),
        crossed: &mut Vec<slot::Var>,
    ) {
        let next = *d - theta * alpha;
        *d = next;
        if f64::from(side) * next < -tolerance {
            crossed.push(var);
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::slot;
    use crate::state::price;

    // Every length around a block's edge gives the bits and the crossings, in order, that moving
    // one entry at a time gives.
    #[test]
    fn dense_blocks_move_and_list_what_single_entries_do() {
        let alphas = [
            0.0,
            1.0,
            -0.0,
            -2.5,
            1e-12,
            f64::NAN,
            3.0,
            f64::INFINITY,
            -1.0,
        ];
        let reduced = [0.0, -0.0, 0.4, -0.4, 1.0, -1.0, 1e-9];
        for length in [0_usize, 1, 63, 64, 65, 127, 128, 200] {
            for theta in [0.25, -0.25, 1e-3] {
                let alpha: Vec<f64> = alphas.iter().copied().cycle().take(length).collect();
                let side: Vec<i8> = [1, -1, 0, 1].iter().copied().cycle().take(length).collect();
                let start: Vec<f64> = reduced.iter().copied().cycle().take(length).collect();
                let (tolerance, base) = (1e-7, 11_u32);

                let mut moved = start.clone();
                let mut crossed = Vec::new();
                price::Price::step_dense_general(
                    base,
                    (&alpha, &side, &mut moved),
                    (theta, tolerance),
                    &mut crossed,
                );

                let mut single = start;
                let mut listed = Vec::new();
                for (at, ((&alpha, &side), d)) in
                    (base..).zip(alpha.iter().zip(&side).zip(&mut single))
                {
                    if alpha != 0.0 && side != 0 {
                        *d -= theta * alpha;
                        if f64::from(side) * *d < -tolerance {
                            listed.push(slot::Var::from_slot(at));
                        }
                    }
                }
                let bits = |values: &[f64]| -> Vec<Option<u64>> {
                    let ordered = |v: &f64| (!v.is_nan()).then_some(v.to_bits());
                    values.iter().map(ordered).collect()
                };
                assert_eq!(bits(&moved), bits(&single), "length={length} theta={theta}");
                assert_eq!(crossed, listed, "length={length} theta={theta}");
            }
        }
    }
}
