//! Duals and reduced costs recomputed from scratch.
//!
//! The dual step lists the nonbasics it leaves beyond the dual tolerance through a pivot-row entry too small to be a ratio-test candidate; the list is kept to those still beyond after the pivot and cleared when d is recomputed, so a carried acceptance or a verified start recomputes d before trusting it.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

use crate::index::{self, Key as _};
use crate::sparse::scattered;
use crate::state::{domain, partition};
use crate::{counter, scale, session, slot};

// Row duals y and reduced costs d, both under the working costs. An entry of a pivot row below
// the pivot tolerance is no ratio-test candidate, yet the dual step still moves its d_j, by as much
// as the step times the entry: such a nonbasic can end beyond the dual tolerance with nothing
// bounding it. Those are listed until d is next recomputed, so that what trusts the carried d
// (a carried acceptance, a verified start) knows to recompute it first.
#[derive(Debug, PartialEq)]
pub(crate) struct Price {
    y: index::Vec<slot::Row, f64>,
    d: index::Vec<slot::Var, f64>,
    crossed: Vec<slot::Var>,
}

impl Price {
    // The entries a copy of the prices writes: y, d and the crossed list.
    pub(crate) fn footprint(&self) -> u64 {
        counter::copied([self.y.len(), self.d.len(), self.crossed.len()])
    }

    pub(crate) fn new(rows: u32, vars: u32) -> Price {
        let mut y = index::Vec::new();
        y.fill(rows, 0.0);
        let mut d = index::Vec::new();
        d.fill(vars, 0.0);

        Price {
            y,
            d,
            crossed: Vec::new(),
        }
    }

    // A new row whose logical is basic: B⁻ᵀ keeps every old dual and gives the row 0, and the
    // basic logical's d is 0.
    pub(crate) fn append(&mut self) {
        self.y.push(0.0);
        self.d.push(0.0);
    }

    // y and d under costs multiplied by `factor`, a power of two, so exactly.
    pub(crate) fn scale(&mut self, factor: f64) -> counter::Pass {
        for y in self.y.values_mut() {
            *y *= factor;
        }
        for d in self.d.values_mut() {
            *d *= factor;
        }
        counter::Pass::over(u64::from(self.y.count()).saturating_add(u64::from(self.d.count())))
    }

    pub(crate) fn y(&self) -> &index::Vec<slot::Row, f64> {
        &self.y
    }

    pub(crate) fn dual(&self, row: slot::Row) -> Option<f64> {
        self.y.get(row).copied()
    }

    pub(crate) fn reduced_slice(&self) -> &[f64] {
        self.d.values()
    }

    pub(crate) fn reduced(&self, var: slot::Var) -> Result<f64, session::InvariantError> {
        self.d.get(var).copied().ok_or(session::InvariantError {
            at: "price::reduced",
        })
    }

    pub(crate) fn set_reduced(
        &mut self,
        var: slot::Var,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        *self.d.get_mut(var).ok_or(session::InvariantError {
            at: "price::set_reduced",
        })? = value;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn set_dual(
        &mut self,
        row: slot::Row,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        *self.y.get_mut(row).ok_or(session::InvariantError {
            at: "price::set_dual",
        })? = value;
        Ok(())
    }

    pub(crate) fn copy_duals_from_slice(
        &mut self,
        values: &[f64],
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "price::copy_duals_from_slice",
        };
        let dst = self.y.values_mut();
        if values.len() < dst.len() {
            return Err(missing);
        }
        if let Some(src) = values.get(..dst.len()) {
            dst.copy_from_slice(src);
        }
        Ok(())
    }

    pub(crate) fn add_reduced(
        &mut self,
        var: slot::Var,
        delta: f64,
    ) -> Result<(), session::InvariantError> {
        *self.d.get_mut(var).ok_or(session::InvariantError {
            at: "price::add_reduced",
        })? += delta;
        Ok(())
    }

    pub(crate) fn add_dual(
        &mut self,
        row: slot::Row,
        delta: f64,
    ) -> Result<(), session::InvariantError> {
        *self.y.get_mut(row).ok_or(session::InvariantError {
            at: "price::add_dual",
        })? += delta;
        Ok(())
    }

    // Takes y = B⁻ᵀc_B and recomputes reduced costs for columns matching `scope`.
    pub(crate) fn load_scoped(
        &mut self,
        solved: &scattered::Scattered<slot::Row>,
        scaling: &scale::Scaling,
        costs: &cost::Costs,
        partition: &partition::Partition,
        scope: partition::ColumnScope<'_>,
    ) -> Result<f64, session::InvariantError> {
        let (residual, _, _) = self.load_with_costs(
            solved,
            scaling,
            CostSource::Working(costs.working_slice()),
            partition,
            DotMode::Plain,
            scope,
        )?;
        Ok(residual)
    }

    pub(crate) fn load_compensated_scoped(
        &mut self,
        solved: &scattered::Scattered<slot::Row>,
        scaling: &scale::Scaling,
        costs: &cost::Costs,
        partition: &partition::Partition,
        scope: partition::ColumnScope<'_>,
    ) -> Result<(f64, f64), session::InvariantError> {
        let (residual, _, max_basic_abs) = self.load_with_costs(
            solved,
            scaling,
            CostSource::Working(costs.working_slice()),
            partition,
            DotMode::Compensated,
            scope,
        )?;
        Ok((residual, max_basic_abs))
    }

    pub(crate) fn load_phase1_scoped(
        &mut self,
        solved: &scattered::Scattered<slot::Row>,
        scaling: &scale::Scaling,
        w_basic: &[f64],
        partition: &partition::Partition,
        scope: partition::ColumnScope<'_>,
    ) -> Result<(f64, u64), session::InvariantError> {
        let (residual, scanned, _) = self.load_with_costs(
            solved,
            scaling,
            CostSource::PhaseI(w_basic),
            partition,
            DotMode::Plain,
            scope,
        )?;
        Ok((residual, scanned))
    }

    fn dot_structural_col(
        by_col: &crate::sparse::Lines<slot::Row, f64>,
        col: usize,
        y_values: &[f64],
        mode: DotMode,
        missing: session::InvariantError,
    ) -> Result<(f64, f64, usize), session::InvariantError> {
        let line = u32::try_from(col).map_err(|_| missing)?;
        let (col_rows, col_values) = by_col.line_slices(line).ok_or(missing)?;
        let (dot, abs_dot) = match mode {
            DotMode::Plain => {
                let mut dot = 0.0;
                for (&row, &value) in col_rows.iter().zip(col_values) {
                    if let Some(&y) = y_values.get(row.slot()) {
                        dot += value * y;
                    }
                }
                (dot, 0.0)
            }
            DotMode::Compensated => {
                let mut sum = 0.0;
                let mut comp = 0.0;
                let mut abs_sum = 0.0;
                for (&row, &value) in col_rows.iter().zip(col_values) {
                    if let Some(&y) = y_values.get(row.slot()) {
                        let prod = value * y;
                        neumaier_step(&mut sum, &mut comp, prod);
                        abs_sum += prod.abs();
                    }
                }
                (sum + comp, abs_sum)
            }
        };
        Ok((dot, abs_dot, col_rows.len()))
    }

    fn load_with_costs(
        &mut self,
        solved: &scattered::Scattered<slot::Row>,
        scaling: &scale::Scaling,
        costs: CostSource<'_>,
        partition: &partition::Partition,
        mode: DotMode,
        scope: partition::ColumnScope<'_>,
    ) -> Result<(f64, u64, f64), session::InvariantError> {
        let missing = session::InvariantError { at: "price::load" };
        self.crossed.clear();

        let solved_values = solved.values();
        let y_slice = self.y.values_mut();
        if solved_values.len() < y_slice.len() {
            return Err(missing);
        }
        if let Some(src) = solved_values.get(..y_slice.len()) {
            y_slice.copy_from_slice(src);
        }

        let y_values = self.y.values();
        let sides = partition.side_slice();
        let d_values = self.d.values_mut();
        let structurals = scaling.structurals() as usize;
        let structurals_u32 = scaling.structurals();
        let rows = scaling.rows() as usize;
        let total_vars = structurals.saturating_add(rows);
        if y_values.len() < rows || sides.len() < total_vars || d_values.len() < total_vars {
            return Err(missing);
        }
        if let CostSource::Working(working) = costs
            && working.len() < total_vars
        {
            return Err(missing);
        }

        let by_col = scaling.by_column();
        let mut residual: f64 = 0.0;
        let mut max_basic_abs: f64 = 0.0;
        let mut scanned = rows as u64;

        match scope {
            partition::ColumnScope::WorkingSet {
                structurals: active_struct,
                ..
            } => {
                for &basic in partition.basic_slice() {
                    let col = basic.slot();
                    if col >= structurals {
                        continue;
                    }
                    let (dot, abs_dot, nnz) =
                        Self::dot_structural_col(by_col, col, y_values, mode, missing)?;
                    scanned = scanned.saturating_add(nnz as u64 + 1);
                    let cost = costs.cost_of(basic, 0, partition)?;
                    let d = cost - dot;
                    let col_scale = cost.abs() + abs_dot;
                    if col_scale.is_nan() || col_scale > max_basic_abs {
                        max_basic_abs = col_scale;
                    }
                    if d.is_nan() || d.abs() > residual {
                        residual = d.abs();
                    }
                    *d_values.get_mut(col).ok_or(missing)? = 0.0;
                }
                for &var in active_struct {
                    let col = var.slot();
                    if col >= structurals {
                        continue;
                    }
                    let side = *sides.get(col).ok_or(missing)?;
                    if side == 0 {
                        continue;
                    }
                    let (dot, _, nnz) =
                        Self::dot_structural_col(by_col, col, y_values, mode, missing)?;
                    scanned = scanned.saturating_add(nnz as u64 + 1);
                    let cost = costs.cost_of(var, side, partition)?;
                    *d_values.get_mut(col).ok_or(missing)? = cost - dot;
                }
            }
            partition::ColumnScope::All | partition::ColumnScope::Mask(_) => {
                for col in 0..structurals {
                    let side = *sides.get(col).ok_or(missing)?;
                    let slot_col = u32::try_from(col).map_err(|_| missing)?;
                    let var = slot::Var::from_slot(slot_col);
                    if side != 0 && !scope.allows(var, structurals_u32) {
                        continue;
                    }
                    let (dot, abs_dot, nnz) =
                        Self::dot_structural_col(by_col, col, y_values, mode, missing)?;
                    scanned = scanned.saturating_add(nnz as u64 + 1);
                    let cost = costs.cost_of(var, side, partition)?;
                    let d = cost - dot;
                    let reduced = d_values.get_mut(col).ok_or(missing)?;
                    if side == 0 {
                        let col_scale = cost.abs() + abs_dot;
                        if col_scale.is_nan() || col_scale > max_basic_abs {
                            max_basic_abs = col_scale;
                        }
                        if d.is_nan() || d.abs() > residual {
                            residual = d.abs();
                        }
                        *reduced = 0.0;
                    } else {
                        *reduced = d;
                    }
                }
            }
        }

        for row in 0..rows {
            let slot = structurals.saturating_add(row);
            let slot_var = u32::try_from(slot).map_err(|_| missing)?;
            let y = *y_values.get(row).ok_or(missing)?;
            let dot = -y;
            let side = *sides.get(slot).ok_or(missing)?;
            let cost = costs.cost_of(slot::Var::from_slot(slot_var), side, partition)?;
            let d = cost - dot;
            let reduced = d_values.get_mut(slot).ok_or(missing)?;
            if side == 0 {
                let row_scale = cost.abs() + y.abs();
                if row_scale.is_nan() || row_scale > max_basic_abs {
                    max_basic_abs = row_scale;
                }
                if d.is_nan() || d.abs() > residual {
                    residual = d.abs();
                }
                *reduced = 0.0;
            } else {
                *reduced = d;
            }
        }
        Ok((residual, scanned, max_basic_abs))
    }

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
                Price::step_dense_lower(
                    (
                        row_values.get(..structurals).ok_or(missing)?,
                        sides.get(..structurals).ok_or(missing)?,
                        reduced.get_mut(..structurals).ok_or(missing)?,
                    ),
                    (theta, tolerance),
                    &mut self.crossed,
                );
                Price::step_dense_general(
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
                Price::step_dense_general(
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
                Price::step_entry(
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

    // True when d_j is on the side its nonbasic bound cannot accept, by any amount.
    pub(crate) fn wrong_signed(
        &self,
        var: slot::Var,
        partition: &partition::Partition,
    ) -> Result<bool, session::InvariantError> {
        let d = self.reduced(var)?;

        Ok(match partition.status(var)? {
            partition::Status::Lower => d < 0.0,
            partition::Status::Upper => d > 0.0,
            partition::Status::Basic(_) => false,
        })
    }

    // After a pivot's flips, shifts and exchange: keeps listed only the variables still non-fixed
    // nonbasics beyond the tolerance. A flipped candidate is then read on its new side and a
    // shifted one at zero, so only an entry the ratio test passed over stays listed.
    pub(crate) fn settle(
        &mut self,
        partition: &partition::Partition,
        domain: &domain::Domain,
        tolerance: f64,
    ) -> Result<(), session::InvariantError> {
        if self.crossed.is_empty() {
            return Ok(());
        }
        // A long step flips many candidates, each listed on its old side until here, so the list
        // is filtered once rather than searched at each push.
        let mut listed = std::mem::take(&mut self.crossed);
        let mut read = Ok(());
        listed.retain(
            |&var| match self.beyond(var, partition, domain, tolerance) {
                Ok(beyond) => beyond,
                Err(error) => {
                    read = Err(error);
                    false
                }
            },
        );
        listed.sort_unstable();
        listed.dedup();
        self.crossed = listed;
        read
    }

    // Whether a listed variable is still a non-fixed nonbasic beyond the tolerance: d may then
    // not be trusted as carried.
    pub(crate) fn crossed(
        &self,
        partition: &partition::Partition,
        domain: &domain::Domain,
        tolerance: f64,
    ) -> Result<bool, session::InvariantError> {
        for &var in &self.crossed {
            if self.beyond(var, partition, domain, tolerance)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    // Every non-fixed nonbasic's d_j has the sign its bound needs, within the tolerance; a solve
    // never pivots from anything else. A listed variable is left to whatever recomputes d: a
    // solve's spread may change while one is still beyond, and nothing trusts it as carried.
    pub(crate) fn ensure_feasible(
        &self,
        partition: &partition::Partition,
        domain: &domain::Domain,
        tolerance: f64,
    ) -> Result<counter::Pass, session::InvariantError> {
        for slot in 0..partition.vars() {
            let var = slot::Var::from_slot(slot);
            if self.beyond(var, partition, domain, tolerance)? && !self.crossed.contains(&var) {
                return Err(session::InvariantError {
                    at: "price::ensure_feasible",
                });
            }
        }
        Ok(counter::Pass::over(u64::from(partition.vars())))
    }

    // A non-fixed nonbasic whose d_j is on the side its bound cannot accept, beyond the tolerance.
    fn beyond(
        &self,
        var: slot::Var,
        partition: &partition::Partition,
        domain: &domain::Domain,
        tolerance: f64,
    ) -> Result<bool, session::InvariantError> {
        let infeasible = match partition.status(var)? {
            partition::Status::Lower => self.reduced(var)? < -tolerance,
            partition::Status::Upper => self.reduced(var)? > tolerance,
            partition::Status::Basic(_) => false,
        };
        Ok(infeasible && !domain.fixed(var)?)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DotMode {
    Plain,
    Compensated,
}

fn neumaier_step(sum: &mut f64, comp: &mut f64, value: f64) {
    let next = *sum + value;
    if sum.abs() >= value.abs() {
        *comp += (*sum - next) + value;
    } else {
        *comp += (value - next) + *sum;
    }
    *sum = next;
}

#[derive(Clone, Copy)]
enum CostSource<'a> {
    Working(&'a [f64]),
    PhaseI(&'a [f64]),
}

impl CostSource<'_> {
    fn cost_of(
        self,
        var: slot::Var,
        side: i8,
        partition: &partition::Partition,
    ) -> Result<f64, session::InvariantError> {
        let missing = session::InvariantError { at: "price::load" };
        match self {
            CostSource::Working(working) => working.get(var.slot()).copied().ok_or(missing),
            CostSource::PhaseI(w_basic) => {
                if side != 0 {
                    return Ok(0.0);
                }
                match partition.status(var)? {
                    partition::Status::Basic(pos) => {
                        w_basic.get(pos.slot()).copied().ok_or(missing)
                    }
                    partition::Status::Lower | partition::Status::Upper => Ok(0.0),
                }
            }
        }
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Price {
    fn clone(&self) -> Price {
        Price {
            y: self.y.clone(),
            d: self.d.clone(),
            crossed: self.crossed.clone(),
        }
    }

    fn clone_from(&mut self, source: &Price) {
        self.y.clone_from(&source.y);
        self.d.clone_from(&source.d);
        self.crossed.clone_from(&source.crossed);
    }
}

/// True, perturbed and shifted working costs (cost shifting).
///
/// Restore touches only altered variables; `Support` sums the working objective only over variables whose working cost may be nonzero (path-identical).
///
/// # References
///
/// - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
/// - Philip E. Gill, Walter Murray, Michael A. Saunders, Margaret H. Wright (1989). A practical anti-cycling procedure for linearly constrained optimization. Mathematical Programming 45(1-3):437-474.
pub(crate) mod cost {
    use crate::index::{self, Key as _};
    use crate::model::{self, objective};
    use crate::{counter, scale, session, slot};

    // The active objective's true costs in its scaled units, and the working costs the iterations
    // price with: true costs plus the perturbation plus the shifts, kept equal to their sum. The
    // variables whose working cost moved off the true one are listed, so restoring touches only them,
    // and the support holds every variable whose working cost may be nonzero.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Costs {
        vectors: CostVectors,
        tracking: CostTracking,
        active: ActiveObjective,
    }

    #[derive(Clone, Debug, PartialEq)]
    struct CostVectors {
        base: index::Vec<slot::Var, f64>,
        perturbation: index::Vec<slot::Var, f64>,
        shift: index::Vec<slot::Var, f64>,
        working: index::Vec<slot::Var, f64>,
    }

    #[derive(Clone, Debug, PartialEq)]
    struct CostTracking {
        altered: Vec<slot::Var>,
        listed: index::Vec<slot::Var, Listed>,
        support: Support,
    }

    #[derive(Clone, Debug, PartialEq)]
    struct HeldCostVectors {
        perturbation: index::Vec<slot::Var, f64>,
        shift: index::Vec<slot::Var, f64>,
        working: index::Vec<slot::Var, f64>,
    }

    /// Minimal held working-cost delta, reusing buffers in place across repeated holds.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct HeldCosts {
        altered: Option<(HeldCostVectors, CostTracking)>,
        #[cfg(debug_assertions)]
        objective: objective::Id,
    }

    impl HeldCosts {
        #[cfg(debug_assertions)]
        pub(crate) fn objective(&self) -> objective::Id {
            self.objective
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct ActiveObjective {
        id: objective::Id,
        // The exponent the active objective is scaled by now, and the one its activation chose.
        exponent: i32,
        activated: i32,
    }

    // The variables whose working cost may be nonzero, one bit each in variable order: every one
    // with a true cost, and every one the perturbation or a shift has moved since. Every other
    // working cost is zero, so a sum over the working costs that visits only these, in order, leaves
    // out zero terms alone.
    #[derive(Debug, PartialEq, Eq)]
    pub(crate) struct Support {
        words: Vec<u64>,
    }

    impl Costs {
        pub(crate) fn new(vars: u32) -> Costs {
            let mut zeros = index::Vec::new();
            zeros.fill(vars, 0.0);
            let mut listed = index::Vec::new();
            listed.fill(vars, Listed::No);

            Costs {
                vectors: CostVectors {
                    base: zeros.clone(),
                    perturbation: zeros.clone(),
                    shift: zeros.clone(),
                    working: zeros,
                },
                tracking: CostTracking {
                    altered: Vec::new(),
                    listed,
                    support: Support::new(vars),
                },
                active: ActiveObjective {
                    id: objective::Id::new(0),
                    exponent: 0,
                    activated: 0,
                },
            }
        }

        // A new row's logical, which costs nothing in every objective.
        pub(crate) fn append(&mut self) {
            self.vectors.base.push(0.0);
            self.vectors.perturbation.push(0.0);
            self.vectors.shift.push(0.0);
            self.vectors.working.push(0.0);
            self.tracking.listed.push(Listed::No);
            self.tracking.support.append(self.vectors.working.count());
        }

        pub(crate) fn activate(
            &mut self,
            model: &model::Model,
            scaling: &scale::Scaling,
            objective: objective::Id,
        ) -> bool {
            let Some(costs) = model.objective(objective) else {
                return false;
            };
            let exponent = scaling.objective_exponent(costs);
            let factor = scale::Scaling::power(-exponent);

            self.vectors.base.values_mut().fill(0.0);
            for &(var, cost) in costs {
                if let Some(slot) = self.vectors.base.get_mut(var) {
                    *slot = cost as f64 * factor * scaling.column_factor(var);
                }
            }
            self.tracking.support.rebuild(self.vectors.base.values());
            self.active = ActiveObjective {
                id: objective,
                exponent,
                activated: exponent,
            };
            self.vectors.perturbation.values_mut().fill(0.0);
            self.vectors.shift.values_mut().fill(0.0);
            self.vectors
                .working
                .values_mut()
                .copy_from_slice(self.vectors.base.values());
            self.tracking.listed.values_mut().fill(Listed::No);
            self.tracking.altered.clear();
            true
        }

        pub(crate) fn objective(&self) -> objective::Id {
            self.active.id
        }

        // The active objective is scaled by 2^-exponent.
        pub(crate) fn exponent(&self) -> i32 {
            self.active.exponent
        }

        pub(crate) fn activated(&self) -> i32 {
            self.active.activated
        }

        // The active objective at 2^-exponent instead: every cost, true, perturbed, shifted and
        // working, multiplied by the power of two between the two exponents, which is exact for
        // costs of at most 2^46 at any exponent from 0 to 62, so going back is bit for bit.
        pub(crate) fn rescale(&mut self, exponent: i32) -> counter::Pass {
            let factor = scale::Scaling::power(self.active.exponent.saturating_sub(exponent));
            for values in [
                &mut self.vectors.base,
                &mut self.vectors.perturbation,
                &mut self.vectors.shift,
                &mut self.vectors.working,
            ] {
                for value in values.values_mut() {
                    *value *= factor;
                }
            }
            self.active.exponent = exponent;
            counter::Pass::over(u64::from(self.vectors.working.count()))
        }

        pub(crate) fn restore(&mut self) {
            for &var in &self.tracking.altered {
                if let (Some(perturbation), Some(shift), Some(working), Some(&base), Some(listed)) = (
                    self.vectors.perturbation.get_mut(var),
                    self.vectors.shift.get_mut(var),
                    self.vectors.working.get_mut(var),
                    self.vectors.base.get(var),
                    self.tracking.listed.get_mut(var),
                ) {
                    *perturbation = 0.0;
                    *shift = 0.0;
                    *working = base;
                    *listed = Listed::No;
                    if base == 0.0 {
                        self.tracking.support.remove(var);
                    }
                }
            }
            self.tracking.altered.clear();
        }

        // Back to the working costs of a hold under the same objective. The true costs are the
        // held ones, so unaltered held costs need only the listed ones restored.
        // The entries a full copy of the costs writes: its four cost vectors, the altered list,
        // the listed flags and the support's words.
        pub(crate) fn footprint(&self) -> u64 {
            let vectors = &self.vectors;
            let tracking = &self.tracking;
            counter::copied([
                vectors.base.len(),
                vectors.perturbation.len(),
                vectors.shift.len(),
                vectors.working.len(),
                tracking.altered.len(),
                tracking.listed.len(),
                tracking.support.words.len(),
            ])
        }

        // The entries `resume` from `held` writes: the altered variables alone when the hold had
        // none, otherwise every vector it copies but the true costs.
        pub(crate) fn resumed_footprint(&self, held: &Costs) -> u64 {
            if held.tracking.altered.is_empty() {
                return counter::copied([self.tracking.altered.len()]);
            }
            let tracking = &held.tracking;
            counter::copied([
                held.vectors.perturbation.len(),
                held.vectors.shift.len(),
                held.vectors.working.len(),
                tracking.altered.len(),
                tracking.listed.len(),
                tracking.support.words.len(),
            ])
        }

        #[cfg(test)]
        pub(crate) fn resume(&mut self, held: &Costs) {
            if held.tracking.altered.is_empty() {
                self.restore();
                return;
            }

            self.vectors
                .perturbation
                .clone_from(&held.vectors.perturbation);
            self.vectors.shift.clone_from(&held.vectors.shift);
            self.vectors.working.clone_from(&held.vectors.working);
            self.tracking.altered.clone_from(&held.tracking.altered);
            self.tracking.listed.clone_from(&held.tracking.listed);
            self.tracking.support.clone_from(&held.tracking.support);
        }

        pub(crate) fn capture_hold(&self) -> HeldCosts {
            let mut held = HeldCosts {
                altered: None,
                #[cfg(debug_assertions)]
                objective: self.active.id,
            };
            self.overwrite_hold(&mut held);
            held
        }

        pub(crate) fn overwrite_hold(&self, held: &mut HeldCosts) {
            #[cfg(debug_assertions)]
            {
                held.objective = self.active.id;
            }
            if self.tracking.altered.is_empty() {
                held.altered = None;
                return;
            }
            match &mut held.altered {
                Some((vectors, tracking)) => {
                    vectors.perturbation.clone_from(&self.vectors.perturbation);
                    vectors.shift.clone_from(&self.vectors.shift);
                    vectors.working.clone_from(&self.vectors.working);
                    tracking.altered.clone_from(&self.tracking.altered);
                    tracking.listed.clone_from(&self.tracking.listed);
                    tracking.support.clone_from(&self.tracking.support);
                }
                None => {
                    held.altered = Some((
                        HeldCostVectors {
                            perturbation: self.vectors.perturbation.clone(),
                            shift: self.vectors.shift.clone(),
                            working: self.vectors.working.clone(),
                        },
                        self.tracking.clone(),
                    ));
                }
            }
        }

        pub(crate) fn resumed_hold_footprint(&self, held: &HeldCosts) -> u64 {
            match &held.altered {
                None => counter::copied([self.tracking.altered.len()]),
                Some((vectors, tracking)) => counter::copied([
                    vectors.perturbation.len(),
                    vectors.shift.len(),
                    vectors.working.len(),
                    tracking.altered.len(),
                    tracking.listed.len(),
                    tracking.support.words.len(),
                ]),
            }
        }

        pub(crate) fn resume_hold(&mut self, held: &HeldCosts) {
            let Some((vectors, tracking)) = &held.altered else {
                self.restore();
                return;
            };
            self.vectors.perturbation.clone_from(&vectors.perturbation);
            self.vectors.shift.clone_from(&vectors.shift);
            self.vectors.working.clone_from(&vectors.working);
            self.tracking.altered.clone_from(&tracking.altered);
            self.tracking.listed.clone_from(&tracking.listed);
            self.tracking.support.clone_from(&tracking.support);
        }

        pub(crate) fn altered(&self) -> bool {
            !self.tracking.altered.is_empty()
        }

        pub(crate) fn altered_count(&self) -> usize {
            self.tracking.altered.len()
        }

        pub(crate) fn altered_at(&self, slot: usize) -> Option<slot::Var> {
            self.tracking.altered.get(slot).copied()
        }

        #[cfg(test)]
        pub(crate) fn differs(&self) -> bool {
            self.vectors.working.values() != self.vectors.base.values()
        }

        pub(crate) fn base(&self, var: slot::Var) -> Result<f64, session::InvariantError> {
            self.vectors
                .base
                .get(var)
                .copied()
                .ok_or(session::InvariantError { at: "cost::base" })
        }

        pub(crate) fn largest(&self) -> f64 {
            self.vectors
                .base
                .values()
                .iter()
                .fold(0.0, |largest: f64, cost| largest.max(cost.abs()))
        }

        pub(crate) fn working_slice(&self) -> &[f64] {
            self.vectors.working.values()
        }

        pub(crate) fn working(&self, var: slot::Var) -> Result<f64, session::InvariantError> {
            self.vectors
                .working
                .get(var)
                .copied()
                .ok_or(session::InvariantError {
                    at: "cost::working",
                })
        }

        pub(crate) fn working_values(&self) -> &[f64] {
            self.vectors.working.values()
        }

        pub(crate) fn support(&self) -> &Support {
            &self.tracking.support
        }

        pub(crate) fn shift(
            &mut self,
            var: slot::Var,
            delta: f64,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError { at: "cost::shift" };
            if delta != 0.0 {
                self.alter(var)?;
            }

            *self.vectors.shift.get_mut(var).ok_or(missing)? += delta;
            *self.vectors.working.get_mut(var).ok_or(missing)? += delta;
            Ok(())
        }

        // Replaces the variable's perturbation and returns how far its working cost moved.
        pub(crate) fn perturb(
            &mut self,
            var: slot::Var,
            value: f64,
        ) -> Result<f64, session::InvariantError> {
            let missing = session::InvariantError {
                at: "cost::perturb",
            };
            if value != 0.0 {
                self.alter(var)?;
            }
            let previous = self.vectors.perturbation.get_mut(var).ok_or(missing)?;
            let delta = value - *previous;

            *previous = value;
            *self.vectors.working.get_mut(var).ok_or(missing)? += delta;
            Ok(delta)
        }

        // Lists the variable the first time its working cost leaves the true one.
        fn alter(&mut self, var: slot::Var) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError { at: "cost::alter" };
            let listed = self.tracking.listed.get_mut(var).ok_or(missing)?;

            if *listed == Listed::No {
                *listed = Listed::Yes;
                self.tracking.altered.push(var);
            }
            self.tracking.support.insert(var)
        }
    }

    impl Support {
        const BITS: u32 = u64::BITS;

        // Bitmask words of the variables whose working cost may be nonzero.
        pub(crate) fn words(&self) -> &[u64] {
            &self.words
        }

        // What a pass over the members reads: the words, and a member each.
        pub(crate) fn reads(&self) -> u64 {
            self.words
                .iter()
                .map(|word| u64::from(word.count_ones()))
                .sum::<u64>()
                .saturating_add(self.words.len() as u64)
        }

        fn new(vars: u32) -> Support {
            Support {
                words: vec![0; vars.div_ceil(Support::BITS) as usize],
            }
        }

        // Room for one more variable, outside the support.
        fn append(&mut self, vars: u32) {
            self.words.resize(vars.div_ceil(Support::BITS) as usize, 0);
        }

        // Exactly the variables whose cost here is not zero.
        fn rebuild(&mut self, costs: &[f64]) {
            self.words.clear();
            self.words
                .extend(costs.chunks(Support::BITS as usize).map(|chunk| {
                    (0..).zip(chunk).fold(
                        0,
                        |word: u64, (bit, &cost)| {
                            if cost == 0.0 { word } else { word | 1 << bit }
                        },
                    )
                }));
        }

        fn insert(&mut self, var: slot::Var) -> Result<(), session::InvariantError> {
            let word = self
                .words
                .get_mut(var.slot() / Support::BITS as usize)
                .ok_or(session::InvariantError {
                    at: "support::insert",
                })?;
            *word |= Support::bit(var);
            Ok(())
        }

        // A variable outside the words is no member, so there is nothing to remove.
        fn remove(&mut self, var: slot::Var) {
            if let Some(word) = self.words.get_mut(var.slot() / Support::BITS as usize) {
                *word &= !Support::bit(var);
            }
        }

        fn bit(var: slot::Var) -> u64 {
            1 << (var.slot() % Support::BITS as usize)
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Support {
        fn clone(&self) -> Support {
            Support {
                words: self.words.clone(),
            }
        }

        fn clone_from(&mut self, source: &Support) {
            self.words.clone_from(&source.words);
        }
    }

    // Whether a variable is already on the list of altered working costs.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Listed {
        No,
        Yes,
    }
}
