//! Sparse exact 384-bit [`Value`] basis factorization and linear solves.
//!
//! Factors the reduced active structural submatrix `M = A_{R_NB, V_B}` where `V_B` are
//! the basic structural variables and `R_NB` are the rows with nonbasic logicals. Uses
//! Markowitz elimination with singleton fast paths and checked [`Value`] arithmetic,
//! avoiding arbitrary-precision heap dependencies so `milp-simplex` stays `wasm32`-clean.

use milp_core::clock::Ops;
use milp_core::domain::{Endpoint, Interval};
use milp_core::index::IndexVec;
use milp_core::util::i64_to_f64;
use milp_exact::value::Value;
use milp_exact::wide::Wide;

use crate::counter::{RunControl, StopKind};
use crate::error::Error;
use crate::model::Model;
use crate::scale::Scaling;
use crate::slot::{Row, Var};
use crate::state::{self, Partition, State, Status};
use crate::vector::Table;

/// Minimum fill cap in stored `L` + `U` entries before aborting with overflow.
const MIN_FILL_CAP: usize = 64_000;
/// Per-dimension fill multiplier for the exact LU fill guard.
const FILL_PER_DIM: usize = 256;
/// Flush exact work ops and poll cooperative stops every this many elimination ops.
const OP_FLUSH_INTERVAL: u64 = 1_024;
/// Relative tolerance for snapping normalized Farkas RHS entries to `{-1, 0, +1}`.
const UNIT_SNAP_TOL: f64 = 1e-4;

/// Result of attempting an exact sparse LU factorization of the basis.
#[derive(Debug)]
pub(super) enum FactorOutcome {
    /// Factorization completed exactly within 384-bit [`Value`] range.
    Factored(ExactBasis),
    /// Active basis submatrix is mathematically singular.
    Singular,
    /// Intermediate arithmetic or fill cap exceeded 384-bit / budget limits.
    Overflow,
    /// Cooperative stop condition fired during elimination.
    Stopped(StopKind),
}

/// One stored elimination step of `E_{k-1} ... E_0 M = U`.
#[derive(Clone, Debug)]
struct ElimStep {
    piv_row: usize,
    piv_col: usize,
    diag: Value,
    /// `(row, multiplier)` entries in column `piv_col` below the pivot.
    l_entries: Vec<(usize, Value)>,
    /// `(col, value)` entries in row `piv_row` right of the pivot.
    u_entries: Vec<(usize, Value)>,
}

/// Exact sparse Markowitz LU factorization of the reduced basis `A_{R_NB, V_B}`.
#[derive(Clone, Debug)]
pub(super) struct ExactBasis {
    dim: usize,
    basic_vars: Vec<Var>,
    nb_rows: Vec<Row>,
    basic_var_slot: IndexVec<Var, Option<usize>>,
    nb_row_slot: IndexVec<Row, Option<usize>>,
    steps: Vec<ElimStep>,
}

/// Active sparse matrix workspace used during exact Markowitz elimination.
struct ElimWork {
    dim: usize,
    rows: Vec<Vec<(usize, Value)>>,
    cols: Vec<Vec<usize>>,
    row_active: Vec<bool>,
    col_active: Vec<bool>,
    fill_used: usize,
    fill_cap: usize,
    pending_ops: u64,
    steps: Vec<ElimStep>,
}

enum SubtractStatus {
    Ok,
    Overflow,
}

enum StepStatus {
    Ok,
    Singular,
    Overflow,
    Stopped(StopKind),
}

impl ElimWork {
    fn from_model(
        model: &Model,
        basic_vars: &[Var],
        nb_row_slot: &IndexVec<Row, Option<usize>>,
    ) -> Result<ElimWork, Error> {
        let dim = basic_vars.len();
        let mut rows: Vec<Vec<(usize, Value)>> = vec![Vec::new(); dim];
        let mut cols: Vec<Vec<usize>> = vec![Vec::new(); dim];
        let mut nnz = 0_usize;

        for (col_idx, &var) in basic_vars.iter().enumerate() {
            let (col_rows, col_coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
            for (&row, &coeff) in col_rows.iter().zip(col_coeffs) {
                if coeff == 0 {
                    continue;
                }
                let Some(row_idx) = nb_row_slot.at(row)? else {
                    continue;
                };
                rows.get_mut(row_idx)
                    .ok_or(Error::DimensionMismatch)?
                    .push((col_idx, Value::from_i64(coeff)));
                cols.get_mut(col_idx)
                    .ok_or(Error::DimensionMismatch)?
                    .push(row_idx);
                nnz = nnz.saturating_add(1);
            }
        }

        let fill_cap = MIN_FILL_CAP.max(dim.saturating_mul(FILL_PER_DIM));
        Ok(ElimWork {
            dim,
            rows,
            cols,
            row_active: vec![true; dim],
            col_active: vec![true; dim],
            fill_used: nnz,
            fill_cap,
            pending_ops: 0,
            steps: Vec::with_capacity(dim),
        })
    }

    fn flush_ops(&mut self, control: &mut RunControl<'_>) {
        if self.pending_ops > 0 {
            let ops = self.pending_ops;
            self.pending_ops = 0;
            let _ = control.record_exact_check(Ops::new(ops));
        }
    }

    fn charge_and_poll(&mut self, control: &mut RunControl<'_>) -> Option<StopKind> {
        self.pending_ops = self.pending_ops.saturating_add(1);
        if self.pending_ops >= OP_FLUSH_INTERVAL {
            self.flush_ops(control);
            return control.stop_reason();
        }
        None
    }

    fn col_degree(&self, c: usize) -> usize {
        self.cols.get(c).map_or(0, Vec::len)
    }

    fn is_unit_value(val: &Value) -> bool {
        if !val.is_integer() {
            return false;
        }
        let num = val.numerator();
        num == Wide::ONE || num.checked_neg() == Some(Wide::ONE)
    }

    fn find_pivot(&self) -> Option<(usize, usize)> {
        // Singleton row fast path (lowest index, zero fill); fail fast on empty row.
        for r in 0..self.dim {
            if !self.row_active.get(r).copied().unwrap_or(false) {
                continue;
            }
            match self.rows.get(r).map(Vec::as_slice) {
                Some([]) | None => return None,
                Some(&[(c, _)]) => return Some((r, c)),
                Some(_) => {}
            }
        }
        // Singleton column fast path (lowest index, zero fill); fail fast on empty col.
        for c in 0..self.dim {
            if !self.col_active.get(c).copied().unwrap_or(false) {
                continue;
            }
            match self.cols.get(c).map(Vec::as_slice) {
                Some([]) | None => return None,
                Some(&[r]) => return Some((r, c)),
                Some(_) => {}
            }
        }

        // Minimum Markowitz cost across active rows; tie-break by unit pivot then (r, c).
        let mut best: Option<(usize, bool, usize, usize)> = None;
        for r in 0..self.dim {
            if !self.row_active.get(r).copied().unwrap_or(false) {
                continue;
            }
            let entries = self.rows.get(r)?;
            let r_cost = entries.len().saturating_sub(1);
            for &(c, ref val) in entries {
                let c_cost = self.col_degree(c).saturating_sub(1);
                let cost = r_cost.saturating_mul(c_cost);
                let not_unit = !Self::is_unit_value(val);
                let candidate = (cost, not_unit, r, c);
                if best.is_none_or(|cur| candidate < cur) {
                    best = Some(candidate);
                }
            }
        }
        best.map(|(_, _, r, c)| (r, c))
    }

    fn eliminate_step(
        &mut self,
        piv_row: usize,
        piv_col: usize,
        control: &mut RunControl<'_>,
    ) -> StepStatus {
        let pivot_entries = self
            .rows
            .get_mut(piv_row)
            .map(std::mem::take)
            .unwrap_or_default();
        let mut diag: Option<Value> = None;
        let mut u_entries: Vec<(usize, Value)> = Vec::with_capacity(pivot_entries.len());
        for (c, val) in pivot_entries {
            if c == piv_col {
                diag = Some(val);
            } else {
                u_entries.push((c, val));
            }
            if let Some(col_vec) = self.cols.get_mut(c) {
                col_vec.retain(|&row| row != piv_row);
            }
        }
        let Some(diag) = diag else {
            return StepStatus::Singular;
        };
        if diag.is_zero() {
            return StepStatus::Singular;
        }
        if let Some(active) = self.row_active.get_mut(piv_row) {
            *active = false;
        }
        if let Some(active) = self.col_active.get_mut(piv_col) {
            *active = false;
        }

        let affected_rows = self
            .cols
            .get_mut(piv_col)
            .map(std::mem::take)
            .unwrap_or_default();
        let mut l_entries: Vec<(usize, Value)> = Vec::with_capacity(affected_rows.len());

        for r in affected_rows {
            if !self.row_active.get(r).copied().unwrap_or(false) {
                continue;
            }
            let Some(a_rc) = self.take_entry(r, piv_col) else {
                continue;
            };
            let Some(factor) = a_rc.checked_div(&diag) else {
                return StepStatus::Overflow;
            };
            if factor.is_zero() {
                continue;
            }
            l_entries.push((r, factor));
            if let Some(stop) = self.charge_and_poll(control) {
                return StepStatus::Stopped(stop);
            }
            for &(c, ref u_val) in &u_entries {
                if let Some(stop) = self.charge_and_poll(control) {
                    return StepStatus::Stopped(stop);
                }
                let Some(delta) = factor.checked_mul(u_val) else {
                    return StepStatus::Overflow;
                };
                if delta.is_zero() {
                    continue;
                }
                match self.subtract_entry(r, c, &delta) {
                    SubtractStatus::Ok => {}
                    SubtractStatus::Overflow => return StepStatus::Overflow,
                }
            }
        }

        self.steps.push(ElimStep {
            piv_row,
            piv_col,
            diag,
            l_entries,
            u_entries,
        });
        StepStatus::Ok
    }

    fn take_entry(&mut self, row: usize, col: usize) -> Option<Value> {
        let entries = self.rows.get_mut(row)?;
        let pos = entries.iter().position(|&(c, _)| c == col)?;
        Some(entries.swap_remove(pos).1)
    }

    fn subtract_entry(&mut self, row: usize, col: usize, delta: &Value) -> SubtractStatus {
        let Some(entries) = self.rows.get_mut(row) else {
            return SubtractStatus::Overflow;
        };
        if let Some(pos) = entries.iter().position(|&(c, _)| c == col) {
            let Some((_, cur)) = entries.get(pos) else {
                return SubtractStatus::Overflow;
            };
            let Some(updated) = cur.checked_sub(delta) else {
                return SubtractStatus::Overflow;
            };
            if updated.is_zero() {
                entries.swap_remove(pos);
                if let Some(col_vec) = self.cols.get_mut(col) {
                    col_vec.retain(|&r| r != row);
                }
            } else if let Some(slot) = entries.get_mut(pos) {
                slot.1 = updated;
            }
            return SubtractStatus::Ok;
        }
        if self.fill_used >= self.fill_cap {
            return SubtractStatus::Overflow;
        }
        let Some(neg) = delta.checked_neg() else {
            return SubtractStatus::Overflow;
        };
        self.fill_used = self.fill_used.saturating_add(1);
        entries.push((col, neg));
        if let Some(col_vec) = self.cols.get_mut(col) {
            col_vec.push(row);
        }
        SubtractStatus::Ok
    }
}

impl ExactBasis {
    /// Factors the active structural basis submatrix `A_{R_NB, V_B}` exactly over [`Value`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if the basis partition counts disagree.
    pub(super) fn factor(
        model: &Model,
        partition: &Partition,
        control: &mut RunControl<'_>,
    ) -> Result<FactorOutcome, Error> {
        let var_count = model.var_count();
        let row_count = model.row_count();
        let mut basic_vars: Vec<Var> = Vec::new();
        let mut basic_var_slot: IndexVec<Var, Option<usize>> = IndexVec::with_capacity(var_count);
        basic_var_slot.fill(var_count, None);
        for var in model.bounds().keys() {
            let col = state::structural_col(var);
            if partition.is_basic(col) {
                *basic_var_slot.at_mut(var)? = Some(basic_vars.len());
                basic_vars.push(var);
            }
        }

        let mut nb_rows: Vec<Row> = Vec::new();
        let mut nb_row_slot: IndexVec<Row, Option<usize>> = IndexVec::with_capacity(row_count);
        nb_row_slot.fill(row_count, None);
        for row in model.row_bounds().keys() {
            let col = state::logical_col(var_count, row)?;
            if !partition.is_basic(col) {
                *nb_row_slot.at_mut(row)? = Some(nb_rows.len());
                nb_rows.push(row);
            }
        }

        if basic_vars.len() != nb_rows.len() {
            return Err(Error::DimensionMismatch);
        }
        let dim = basic_vars.len();
        if dim == 0 {
            return Ok(FactorOutcome::Factored(ExactBasis {
                dim: 0,
                basic_vars,
                nb_rows,
                basic_var_slot,
                nb_row_slot,
                steps: Vec::new(),
            }));
        }

        let mut work = ElimWork::from_model(model, &basic_vars, &nb_row_slot)?;
        for _ in 0..dim {
            if let Some(stop) = control.stop_reason() {
                work.flush_ops(control);
                return Ok(FactorOutcome::Stopped(stop));
            }
            let Some((piv_row, piv_col)) = work.find_pivot() else {
                work.flush_ops(control);
                return Ok(FactorOutcome::Singular);
            };
            match work.eliminate_step(piv_row, piv_col, control) {
                StepStatus::Ok => {}
                StepStatus::Singular => {
                    work.flush_ops(control);
                    return Ok(FactorOutcome::Singular);
                }
                StepStatus::Overflow => {
                    work.flush_ops(control);
                    return Ok(FactorOutcome::Overflow);
                }
                StepStatus::Stopped(stop) => {
                    work.flush_ops(control);
                    return Ok(FactorOutcome::Stopped(stop));
                }
            }
        }

        work.flush_ops(control);
        Ok(FactorOutcome::Factored(ExactBasis {
            dim,
            basic_vars,
            nb_rows,
            basic_var_slot,
            nb_row_slot,
            steps: work.steps,
        }))
    }

    /// Solves `M x = rhs` for the reduced basis matrix `M = A_{R_NB, V_B}`.
    fn solve_forward(&self, rhs: &mut [Value]) -> Option<Vec<Value>> {
        if rhs.len() != self.dim {
            return None;
        }
        for step in &self.steps {
            let pivot_rhs = rhs.get(step.piv_row).copied()?;
            if pivot_rhs.is_zero() {
                continue;
            }
            for &(r, factor) in &step.l_entries {
                let delta = factor.checked_mul(&pivot_rhs)?;
                let target = rhs.get_mut(r)?;
                *target = target.checked_sub(&delta)?;
            }
        }
        let mut out = vec![Value::ZERO; self.dim];
        for step in self.steps.iter().rev() {
            let mut sum = rhs.get(step.piv_row).copied()?;
            for &(c, val) in &step.u_entries {
                let x_c = out.get(c).copied()?;
                let term = val.checked_mul(&x_c)?;
                sum = sum.checked_sub(&term)?;
            }
            let x_val = sum.checked_div(&step.diag)?;
            let target = out.get_mut(step.piv_col)?;
            *target = x_val;
        }
        Some(out)
    }

    /// Solves `M^T y = rhs` for the reduced basis matrix `M = A_{R_NB, V_B}`.
    fn solve_transpose(&self, rhs: &mut [Value]) -> Option<Vec<Value>> {
        if rhs.len() != self.dim {
            return None;
        }
        let mut w = vec![Value::ZERO; self.dim];
        for step in &self.steps {
            let w_val = rhs.get(step.piv_col).copied()?.checked_div(&step.diag)?;
            let target = w.get_mut(step.piv_row)?;
            *target = w_val;
            if w_val.is_zero() {
                continue;
            }
            for &(c, val) in &step.u_entries {
                let term = val.checked_mul(&w_val)?;
                let acc = rhs.get_mut(c)?;
                *acc = acc.checked_sub(&term)?;
            }
        }
        for step in self.steps.iter().rev() {
            let mut val = w.get(step.piv_row).copied()?;
            for &(r, factor) in &step.l_entries {
                let w_r = w.get(r).copied()?;
                let term = factor.checked_mul(&w_r)?;
                val = val.checked_sub(&term)?;
            }
            let target = w.get_mut(step.piv_row)?;
            *target = val;
        }
        Some(w)
    }

    /// Computes exact primal values matching the nonbasic bounds and active basis equations.
    pub(super) fn solve_primal(
        &self,
        model: &Model,
        state: &State,
        scaling: &Scaling,
    ) -> Result<Option<IndexVec<Var, Value>>, Error> {
        let var_count = model.var_count();
        let mut primal: IndexVec<Var, Value> = IndexVec::with_capacity(var_count);
        primal.fill(var_count, Value::ZERO);

        for var in model.bounds().keys() {
            let col = state::structural_col(var);
            let status = state
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            if status.is_basic() {
                continue;
            }
            let unscaled = scaling.unscale_primal(var, state.primal().at(col)?);
            let Some(val) = Self::exact_nonbasic_value(status, model.var_bounds(var), unscaled)
            else {
                return Ok(None);
            };
            *primal.at_mut(var)? = val;
        }

        let mut rhs = vec![Value::ZERO; self.dim];
        for (row_idx, &row) in self.nb_rows.iter().enumerate() {
            let logical_col = state::logical_col(var_count, row)?;
            let status = state
                .partition()
                .status(logical_col)
                .ok_or(Error::DimensionMismatch)?;
            let unscaled_s = scaling.unscale_row_value(row, state.primal().at(logical_col)?);
            let Some(mut acc) =
                Self::exact_nonbasic_value(status, model.row_bound(row), unscaled_s)
            else {
                return Ok(None);
            };
            let (vars, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
            for (&var, &coeff) in vars.iter().zip(coeffs) {
                if coeff == 0 || self.basic_var_slot.at(var)?.is_some() {
                    continue;
                }
                let x = primal.at(var)?;
                let Some(next) = Value::from_i64(coeff)
                    .checked_mul(&x)
                    .and_then(|term| acc.checked_sub(&term))
                else {
                    return Ok(None);
                };
                acc = next;
            }
            if let Some(slot) = rhs.get_mut(row_idx) {
                *slot = acc;
            }
        }

        let Some(basic_vals) = self.solve_forward(&mut rhs) else {
            return Ok(None);
        };
        for (&var, val) in self.basic_vars.iter().zip(basic_vals) {
            *primal.at_mut(var)? = val;
        }
        Ok(Some(primal))
    }

    /// Solves `B^T y = c_B` exactly, leaving basic logical rows at zero.
    pub(super) fn solve_dual(&self, model: &Model) -> Result<Option<IndexVec<Row, Value>>, Error> {
        let row_count = model.row_count();
        let mut dual: IndexVec<Row, Value> = IndexVec::with_capacity(row_count);
        dual.fill(row_count, Value::ZERO);

        let mut rhs: Vec<Value> = Vec::with_capacity(self.dim);
        for &var in &self.basic_vars {
            let c_min = model.min_obj_coeff(var).ok_or(Error::InvalidCoefficient)?;
            rhs.push(Value::from_i64(c_min));
        }

        let Some(nb_duals) = self.solve_transpose(&mut rhs) else {
            return Ok(None);
        };
        for (&row, val) in self.nb_rows.iter().zip(nb_duals) {
            *dual.at_mut(row)? = val;
        }
        Ok(Some(dual))
    }

    /// Reconstructs an exact Farkas dual ray by snapping `B^T y` to `{-1, 0, +1}` and
    /// solving `B^T y = snapped`.
    pub(super) fn solve_farkas(
        &self,
        model: &Model,
        approx_farkas: &IndexVec<Row, f64>,
    ) -> Result<Option<Vec<(Row, Value)>>, Error> {
        let row_count = model.row_count();
        let mut g_basic_vars: Vec<f64> = Vec::with_capacity(self.dim);
        let mut max_abs = 0.0_f64;

        for &var in &self.basic_vars {
            let (rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
            let mut sum = 0.0_f64;
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                let y = approx_farkas.at(row)?;
                sum += i64_to_f64(coeff) * y;
            }
            if !sum.is_finite() {
                return Ok(None);
            }
            max_abs = milp_core::util::f64_max(max_abs, sum.abs());
            g_basic_vars.push(sum);
        }

        let mut basic_logicals: Vec<(Row, f64)> = Vec::new();
        for row in model.row_bounds().keys() {
            if self.nb_row_slot.at(row)?.is_none() {
                let g_val = -approx_farkas.at(row)?;
                if !g_val.is_finite() {
                    return Ok(None);
                }
                max_abs = milp_core::util::f64_max(max_abs, g_val.abs());
                basic_logicals.push((row, g_val));
            }
        }

        if !max_abs.is_finite() || max_abs <= 0.0 {
            return Ok(None);
        }

        let mut dual: IndexVec<Row, Value> = IndexVec::with_capacity(row_count);
        dual.fill(row_count, Value::ZERO);
        let mut any_nonzero = false;

        for (row, raw_g) in basic_logicals {
            let Some(snapped) = Self::snap_unit(raw_g / max_abs) else {
                return Ok(None);
            };
            any_nonzero |= snapped != 0;
            let Some(y_val) = Value::from_i64(snapped).checked_neg() else {
                return Ok(None);
            };
            *dual.at_mut(row)? = y_val;
        }

        let mut rhs: Vec<Value> = Vec::with_capacity(self.dim);
        for (&var, raw_g) in self.basic_vars.iter().zip(g_basic_vars) {
            let Some(snapped) = Self::snap_unit(raw_g / max_abs) else {
                return Ok(None);
            };
            any_nonzero |= snapped != 0;
            let mut acc = Value::from_i64(snapped);
            let (rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                if self.nb_row_slot.at(row)?.is_some() {
                    continue;
                }
                let y = dual.at(row)?;
                if y.is_zero() {
                    continue;
                }
                let Some(next) = Value::from_i64(coeff)
                    .checked_mul(&y)
                    .and_then(|term| acc.checked_sub(&term))
                else {
                    return Ok(None);
                };
                acc = next;
            }
            rhs.push(acc);
        }

        if !any_nonzero {
            return Ok(None);
        }
        let Some(nb_duals) = self.solve_transpose(&mut rhs) else {
            return Ok(None);
        };
        for (&row, val) in self.nb_rows.iter().zip(nb_duals) {
            *dual.at_mut(row)? = val;
        }
        let nonzeros: Vec<(Row, Value)> = dual
            .iter()
            .filter(|(_, val)| !val.is_zero())
            .map(|(row, &val)| (row, val))
            .collect();
        Ok((!nonzeros.is_empty()).then_some(nonzeros))
    }

    /// Reconstructs an exact recession ray from `approx_ray` by fixing the normalized
    /// nonbasic structural and logical components and solving `M d_{V_B} = d_s - A_{R_NB, V_NB} d_{V_NB}`.
    pub(super) fn solve_recession_ray(
        &self,
        model: &Model,
        approx_ray: &IndexVec<Var, f64>,
    ) -> Result<Option<Vec<(Var, Value)>>, Error> {
        let var_count = model.var_count();
        let mut max_nb = 0.0_f64;
        for var in model.bounds().keys() {
            if self.basic_var_slot.at(var)?.is_some() {
                continue;
            }
            let val = approx_ray.at(var)?;
            if !val.is_finite() {
                return Ok(None);
            }
            max_nb = milp_core::util::f64_max(max_nb, val.abs());
        }
        let mut nb_logical_raw: Vec<f64> = Vec::with_capacity(self.dim);
        for &row in &self.nb_rows {
            let (vars, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
            let mut sum = 0.0_f64;
            for (&var, &coeff) in vars.iter().zip(coeffs) {
                let val = approx_ray.at(var)?;
                sum += i64_to_f64(coeff) * val;
            }
            if !sum.is_finite() {
                return Ok(None);
            }
            max_nb = milp_core::util::f64_max(max_nb, sum.abs());
            nb_logical_raw.push(sum);
        }
        if !max_nb.is_finite() || max_nb <= 0.0 {
            return Ok(None);
        }

        let mut dir: IndexVec<Var, Value> = IndexVec::with_capacity(var_count);
        dir.fill(var_count, Value::ZERO);
        for var in model.bounds().keys() {
            if self.basic_var_slot.at(var)?.is_some() {
                continue;
            }
            let raw = approx_ray.at(var)?;
            let Some(val) = Self::exact_ray_entry(raw / max_nb) else {
                return Ok(None);
            };
            *dir.at_mut(var)? = val;
        }

        let mut rhs: Vec<Value> = Vec::with_capacity(self.dim);
        for (&row, raw_s) in self.nb_rows.iter().zip(nb_logical_raw) {
            let Some(mut acc) = Self::exact_ray_entry(raw_s / max_nb) else {
                return Ok(None);
            };
            let (vars, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
            for (&var, &coeff) in vars.iter().zip(coeffs) {
                if coeff == 0 || self.basic_var_slot.at(var)?.is_some() {
                    continue;
                }
                let d_nb = dir.at(var)?;
                if d_nb.is_zero() {
                    continue;
                }
                let Some(next) = Value::from_i64(coeff)
                    .checked_mul(&d_nb)
                    .and_then(|term| acc.checked_sub(&term))
                else {
                    return Ok(None);
                };
                acc = next;
            }
            rhs.push(acc);
        }

        let Some(basic_dirs) = self.solve_forward(&mut rhs) else {
            return Ok(None);
        };
        for (&var, val) in self.basic_vars.iter().zip(basic_dirs) {
            *dir.at_mut(var)? = val;
        }
        let nonzeros: Vec<(Var, Value)> = dir
            .iter()
            .filter(|(_, val)| !val.is_zero())
            .map(|(var, &val)| (var, val))
            .collect();
        Ok((!nonzeros.is_empty()).then_some(nonzeros))
    }

    fn snap_unit(normalized: f64) -> Option<i64> {
        if !normalized.is_finite() {
            return None;
        }
        if normalized.abs() <= UNIT_SNAP_TOL {
            Some(0)
        } else if (normalized - 1.0).abs() <= UNIT_SNAP_TOL {
            Some(1)
        } else if (normalized + 1.0).abs() <= UNIT_SNAP_TOL {
            Some(-1)
        } else {
            None
        }
    }

    fn exact_ray_entry(normalized: f64) -> Option<Value> {
        if let Some(snapped) = Self::snap_unit(normalized) {
            Some(Value::from_i64(snapped))
        } else {
            Value::from_f64(normalized)
        }
    }

    fn exact_nonbasic_value(
        status: Status,
        interval: Option<&Interval<i64>>,
        unscaled: f64,
    ) -> Option<Value> {
        match status {
            Status::AtLower | Status::Fixed => match *interval?.lower() {
                Endpoint::Finite(lo) => Some(Value::from_i64(lo)),
                Endpoint::Unbounded => None,
            },
            Status::AtUpper => match *interval?.upper() {
                Endpoint::Finite(hi) => Some(Value::from_i64(hi)),
                Endpoint::Unbounded => None,
            },
            Status::SuperBasic => {
                if unscaled == 0.0 {
                    Some(Value::ZERO)
                } else {
                    Value::from_f64(unscaled)
                }
            }
            Status::Basic { .. } => None,
        }
    }
}
