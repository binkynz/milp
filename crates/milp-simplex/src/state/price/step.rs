//! Incremental dual and reduced-cost step updates across pivot rows.

use crate::index::Key as _;
use crate::sparse::scattered;
use crate::state::partition;
use crate::{session, slot};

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
        let len_before = self.crossed.len();
        self.step_inner(theta, (rho, row), leaving, partition, tolerance)?;
        let _ = len_before;
        Ok(())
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
        self.step_inner(theta, (rho, row), leaving, partition, 0.0)?;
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
        self.step_inner(theta, (rho, row), leaving, partition, 0.0)?;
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
        // Reuse `step_inner` with `theta = 1.0`, restoring `d` at slot `leaving`? No: pick slot 0
        // and restore it immediately after so `step_inner` never loses any nonbasic reduced cost.
        let dummy = slot::Var::from_slot(0);
        let prev_d0 = self.d.get(dummy).copied().unwrap_or(0.0);
        let prev_side0 = partition.side_slice().first().copied().unwrap_or(0);
        let alpha0 = row.value(dummy).unwrap_or(0.0);
        self.step_inner(1.0, (rho, row), dummy, partition, 0.0)?;
        self.crossed.truncate(saved);
        let restored = if prev_side0 != 0 {
            prev_d0 - alpha0
        } else {
            0.0
        };
        self.set_reduced(dummy, restored)
    }

    fn step_inner(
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
        let missing = session::InvariantError { at: "price::step" };
        if theta == 0.0 {
            return self.set_reduced(leaving, -theta);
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
        self.set_reduced(leaving, -theta)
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
        let (alpha_chunks, alpha_rem) = alphas.as_chunks::<8>();
        let (side_chunks, side_rem) = sides.as_chunks::<8>();
        let (d_chunks, d_rem) = reduced.as_chunks_mut::<8>();
        for ((alpha_chunk, side_chunk), ds) in alpha_chunks
            .iter()
            .zip(side_chunks)
            .zip(d_chunks.iter_mut())
        {
            let any = alpha_chunk
                .iter()
                .fold(0_u64, |acc, v| acc | (v.to_bits() << 1))
                != 0;
            if any {
                let mut crossed_mask = 0_u8;
                for (offset, ((&alpha, &side), d)) in
                    (0_u32..).zip(alpha_chunk.iter().zip(side_chunk).zip(ds.iter_mut()))
                {
                    let active = (alpha != 0.0) & (side != 0);
                    let next = *d - theta * alpha;
                    *d = if active { next } else { *d };
                    crossed_mask |= u8::from(active & (f64::from(side) * next < neg_tol)) << offset;
                }
                while crossed_mask != 0 {
                    let bit = crossed_mask.trailing_zeros();
                    crossed_mask &= crossed_mask - 1;
                    crossed.push(slot::Var::from_slot(base.saturating_add(bit)));
                }
            }
            base = base.saturating_add(8);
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
