//! Dual loading and reduced-cost recomputation with plain or compensated dot products.

use milp_core::index::Key as _;
use milp_core::util;

use crate::sparse::scattered;
use crate::state::{cost, partition};
use crate::{scale, session, slot};

impl super::Price {
    // Takes y = B⁻ᵀc_B and recomputes reduced costs for columns matching `scope`.
    pub(crate) fn load_scoped(
        &mut self,
        solved: &scattered::Scattered<slot::Row>,
        scaling: &scale::Scaling,
        costs: &cost::Costs,
        partition: &partition::Partition,
        scope: partition::scope::ColumnScope<'_>,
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

    /// [`Self::load_scoped`] over every column that also adds `A x` to compensated row sums.
    pub(crate) fn load_summing(
        &mut self,
        solved: &scattered::Scattered<slot::Row>,
        scaling: &scale::Scaling,
        costs: &cost::Costs,
        partition: &partition::Partition,
        (x, (sums, comps)): (&[f64], (&mut [f64], &mut [f64])),
    ) -> Result<f64, session::InvariantError> {
        let seed = self.load_solved(solved)?;
        let mut x = x.iter();
        self.load_all_plain_working(
            scaling,
            costs.working_slice(),
            partition,
            seed,
            |rows, entries| {
                let value = x.next().copied().unwrap_or(f64::NAN);
                if value == 0.0 {
                    return;
                }
                for (&row, &entry) in rows.iter().zip(entries) {
                    if let (Some(sum), Some(comp)) =
                        (sums.get_mut(row.slot()), comps.get_mut(row.slot()))
                    {
                        util::neumaier_add(sum, comp, entry * value);
                    }
                }
            },
        )
    }

    /// [`Self::load_scoped`] over every column from the rows of a tracked, tidy `solved` alone. A
    /// column's terms are met in the same row order as its own walk meets them, and the zero terms
    /// left out change no sum, so `d` is the same bit for bit.
    pub(crate) fn load_by_rows(
        &mut self,
        solved: &scattered::Scattered<slot::Row>,
        scaling: &scale::Scaling,
        costs: &cost::Costs,
        partition: &partition::Partition,
    ) -> Result<f64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"price::load_by_rows",
        };
        if solved.pattern() != scattered::Pattern::Tidy
            || solved.tracking() == scattered::Index::Lost
        {
            return Err(missing);
        }
        let seed = self.load_solved(solved)?;
        let structurals = scaling.structurals() as usize;
        let dots = self.d.values_mut().get_mut(..structurals).ok_or(missing)?;
        dots.fill(0.0);
        let by_row = scaling.by_row();
        for (row, y) in solved.entries() {
            let line = u32::try_from(row.slot()).map_err(|_| missing)?;
            let (vars, values) = by_row.line_slices(line).ok_or(missing)?;
            for (&var, &value) in vars.iter().zip(values) {
                *dots.get_mut(var.slot()).ok_or(missing)? += value * y;
            }
        }

        let working = costs.working_slice();
        let mut residual = seed;
        let (Some(sides), Some(working)) = (
            partition.side_slice().get(..structurals),
            working.get(..structurals),
        ) else {
            return Err(missing);
        };
        for ((&side, &cost), reduced) in sides.iter().zip(working).zip(dots) {
            *reduced = settle_reduced(cost - *reduced, side, &mut residual);
        }
        self.load_logicals(scaling, costs.working_slice(), partition, residual)
    }

    pub(crate) fn load_compensated_scoped(
        &mut self,
        solved: &scattered::Scattered<slot::Row>,
        scaling: &scale::Scaling,
        costs: &cost::Costs,
        partition: &partition::Partition,
        scope: partition::scope::ColumnScope<'_>,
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
        scope: partition::scope::ColumnScope<'_>,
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
                        util::neumaier_add(&mut sum, &mut comp, prod);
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
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<(f64, u64, f64), session::InvariantError> {
        let missing = session::InvariantError { at: &"price::load" };
        let seed = self.load_solved(solved)?;

        if let (partition::scope::ColumnScope::All, DotMode::Plain, CostSource::Working(working)) =
            (scope, mode, costs)
        {
            let residual =
                self.load_all_plain_working(scaling, working, partition, seed, |_, _| {})?;
            return Ok((residual, 0, 0.0));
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
        let mut residual = seed;
        let mut max_basic_abs: f64 = 0.0;
        let mut scanned = rows as u64;

        match scope {
            partition::scope::ColumnScope::WorkingSet {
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
            partition::scope::ColumnScope::All | partition::scope::ColumnScope::Mask(_) => {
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

    // The residual the basics start from: NaN, which none of theirs replaces, if an entry of y is
    // not finite, since a row without a basic would leave it seed.
    fn load_solved(
        &mut self,
        solved: &scattered::Scattered<slot::Row>,
    ) -> Result<f64, session::InvariantError> {
        self.crossed.clear();

        let y = self.y.values_mut();
        let solved = solved
            .values()
            .get(..y.len())
            .ok_or(session::InvariantError { at: &"price::load" })?;
        y.copy_from_slice(solved);
        Ok(if y.iter().all(|value| value.is_finite()) {
            0.0
        } else {
            f64::NAN
        })
    }

    // `seed` is what `load_solved` returned; `visit` sees every structural column in order.
    fn load_all_plain_working(
        &mut self,
        scaling: &scale::Scaling,
        working: &[f64],
        partition: &partition::Partition,
        seed: f64,
        mut visit: impl FnMut(&[slot::Row], &[f64]),
    ) -> Result<f64, session::InvariantError> {
        let missing = session::InvariantError { at: &"price::load" };
        let y_values = self.y.values();
        let sides = partition.side_slice();
        let d_values = self.d.values_mut();
        let structurals = scaling.structurals() as usize;
        let rows = scaling.rows() as usize;
        let total_vars = structurals.checked_add(rows).ok_or(missing)?;
        if y_values.len() < rows
            || sides.len() < total_vars
            || d_values.len() < total_vars
            || working.len() < total_vars
        {
            return Err(missing);
        }

        let by_col = scaling.by_column();
        let mut residual = seed;

        if let (Some(struct_sides), Some(struct_working), Some(struct_d)) = (
            sides.get(..structurals),
            working.get(..structurals),
            d_values.get_mut(..structurals),
        ) {
            for (col, ((&side, &cost), reduced)) in
                (0_u32..).zip(struct_sides.iter().zip(struct_working).zip(struct_d))
            {
                let (col_rows, col_values) = by_col.line_slices(col).ok_or(missing)?;
                let mut dot = 0.0;
                for (&row, &value) in col_rows.iter().zip(col_values) {
                    if let Some(&y) = y_values.get(row.slot()) {
                        dot += value * y;
                    }
                }
                visit(col_rows, col_values);
                *reduced = settle_reduced(cost - dot, side, &mut residual);
            }
        }
        self.load_logicals(scaling, working, partition, residual)
    }

    // The logicals' part of a load under the working costs: a logical's column is -1 in its row.
    fn load_logicals(
        &mut self,
        scaling: &scale::Scaling,
        working: &[f64],
        partition: &partition::Partition,
        mut residual: f64,
    ) -> Result<f64, session::InvariantError> {
        let missing = session::InvariantError { at: &"price::load" };
        let y_values = self.y.values();
        let sides = partition.side_slice();
        let d_values = self.d.values_mut();
        let structurals = scaling.structurals() as usize;
        let rows = scaling.rows() as usize;
        let total_vars = structurals.checked_add(rows).ok_or(missing)?;
        if let (Some(log_y), Some(log_sides), Some(log_working), Some(log_d)) = (
            y_values.get(..rows),
            sides.get(structurals..total_vars),
            working.get(structurals..total_vars),
            d_values.get_mut(structurals..total_vars),
        ) {
            for (((&y, &side), &cost), reduced) in
                log_y.iter().zip(log_sides).zip(log_working).zip(log_d)
            {
                let dot = -y;
                *reduced = settle_reduced(cost - dot, side, &mut residual);
            }
            Ok(residual)
        } else {
            Err(missing)
        }
    }
}

// The reduced cost a load keeps: a nonbasic's own, and a basic's zero with `d` in the residual.
#[inline]
fn settle_reduced(d: f64, side: i8, residual: &mut f64) -> f64 {
    if side != 0 {
        return d;
    }
    if d.is_nan() || d.abs() > *residual {
        *residual = d.abs();
    }
    0.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DotMode {
    Plain,
    Compensated,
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
        let missing = session::InvariantError { at: &"price::load" };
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
