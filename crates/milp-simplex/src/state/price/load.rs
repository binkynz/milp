//! Dual loading and reduced-cost recomputation with plain or compensated dot products.

use std::cmp::Ordering;
use std::hint::select_unpredictable;

use milp_core::index::Key as _;
use milp_core::util;

use crate::sparse::scattered;
use crate::state::{cost, partition};
use crate::{scale, session, slot, sparse};

// Reduced costs being loaded: the slices read and written, and what their basics show.
struct Loading<'a> {
    by_col: &'a sparse::Lines<slot::Row, f64>,
    y_values: &'a [f64],
    d_values: &'a mut [f64],
    costs: CostSource<'a>,
    partition: &'a partition::Partition,
    mode: DotMode,
    // The largest reduced cost of a basic, and the largest sum of magnitudes behind one.
    residual: f64,
    largest: f64,
    scanned: u64,
}

impl Loading<'_> {
    #[inline]
    fn structural(&mut self, var: slot::Var, side: i8) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: &"price::load" };
        let col = var.slot();
        let (dot, abs_dot, nnz) =
            super::Price::dot_structural_col(self.by_col, col, self.y_values, self.mode, missing)?;
        self.scanned = self.scanned.saturating_add(nnz as u64 + 1);
        let cost = self.costs.cost_of(var, side, self.partition)?;
        self.settle(col, side, cost - dot, cost.abs() + abs_dot)
    }

    #[inline]
    fn logical(
        &mut self,
        row: usize,
        slot: usize,
        side: i8,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: &"price::load" };
        let var = slot::Var::from_slot(u32::try_from(slot).map_err(|_| missing)?);
        let y = *self.y_values.get(row).ok_or(missing)?;
        let dot = -y;
        let cost = self.costs.cost_of(var, side, self.partition)?;
        self.settle(slot, side, cost - dot, cost.abs() + y.abs())
    }

    // Stores a nonbasic's reduced cost, and zero for a basic, whose own is an error.
    #[inline]
    fn settle(
        &mut self,
        slot: usize,
        side: i8,
        d: f64,
        magnitude: f64,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: &"price::load" };
        let reduced = self.d_values.get_mut(slot).ok_or(missing)?;
        if side != 0 {
            *reduced = d;
            return Ok(());
        }
        *reduced = 0.0;
        if magnitude.is_nan() || magnitude > self.largest {
            self.largest = magnitude;
        }
        if d.is_nan() || d.abs() > self.residual {
            self.residual = d.abs();
        }
        Ok(())
    }
}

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
                        add_compensated(sum, comp, entry * value);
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
        by_col: &sparse::Lines<slot::Row, f64>,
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

        let structurals = scaling.structurals() as usize;
        let rows = scaling.rows() as usize;
        let total_vars = structurals.saturating_add(rows);
        let sides = partition.side_slice();
        let mut loading = Loading {
            by_col: scaling.by_column(),
            y_values: self.y.values(),
            d_values: self.d.values_mut(),
            costs,
            partition,
            mode,
            residual: seed,
            largest: 0.0,
            scanned: rows as u64,
        };
        if loading.y_values.len() < rows
            || sides.len() < total_vars
            || loading.d_values.len() < total_vars
        {
            return Err(missing);
        }
        if let CostSource::Working(working) = costs
            && working.len() < total_vars
        {
            return Err(missing);
        }

        match scope {
            partition::scope::ColumnScope::WorkingSet {
                structurals: active_struct,
                ..
            } => {
                for &basic in partition.basic_slice() {
                    if basic.slot() < structurals {
                        loading.structural(basic, 0)?;
                    }
                }
                for &var in active_struct {
                    let col = var.slot();
                    if col >= structurals {
                        continue;
                    }
                    let side = *sides.get(col).ok_or(missing)?;
                    if side != 0 {
                        loading.structural(var, side)?;
                    }
                }
            }
            partition::scope::ColumnScope::All | partition::scope::ColumnScope::Mask(_) => {
                for (col, &side) in (0..scaling.structurals()).zip(sides) {
                    let var = slot::Var::from_slot(col);
                    if side == 0 || scope.allows(var, scaling.structurals()) {
                        loading.structural(var, side)?;
                    }
                }
            }
        }

        for row in 0..rows {
            let slot = structurals.saturating_add(row);
            let side = *sides.get(slot).ok_or(missing)?;
            loading.logical(row, slot, side)?;
        }
        Ok((loading.residual, loading.scanned, loading.largest))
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

// `util::neumaier_add` without its branch: which of the two is larger follows no pattern a processor
// can predict.
#[inline]
fn add_compensated(sum: &mut f64, comp: &mut f64, term: f64) {
    let next = *sum + term;
    let held = sum.abs() >= term.abs();
    let large = select_unpredictable(held, *sum, term);
    let small = select_unpredictable(held, term, *sum);
    *comp += (large - next) + small;
    *sum = next;
}

// The reduced cost a load keeps: a nonbasic's own, and a basic's zero with `d` in the residual.
#[inline]
fn settle_reduced(d: f64, side: i8, residual: &mut f64) -> f64 {
    // Sides follow no pattern a processor can predict: masks pick, and one comparison, true for a
    // NaN too, finds the few that may raise the residual. A NaN residual stays.
    let nonbasic = u64::from(side != 0).wrapping_neg();
    let own = f64::from_bits(d.abs().to_bits() & !nonbasic);
    if own.partial_cmp(residual).is_none_or(Ordering::is_gt) && !residual.is_nan() {
        *residual = own;
    }
    f64::from_bits(d.to_bits() & nonbasic)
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

#[cfg(test)]
mod tests {
    use milp_core::util;

    const VALUES: [f64; 10] = [
        0.0,
        -0.0,
        1.0,
        -1.0 / 3.0,
        1.0e-17,
        3.0e16,
        -7.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];

    #[test]
    fn the_branchless_kernels_give_the_plain_ones_bits() {
        for first in VALUES {
            for second in VALUES {
                let (mut ours, mut plain) = ([first, 0.25], [first, 0.25]);
                let [sum, comp] = &mut ours;
                super::add_compensated(sum, comp, second);
                let [sum, comp] = &mut plain;
                util::neumaier_add(sum, comp, second);
                for (ours, plain) in ours.into_iter().zip(plain) {
                    assert!(ours.to_bits() == plain.to_bits() || (ours.is_nan() && plain.is_nan()));
                }

                for side in [-1, 0, 1] {
                    let (d, seed) = (first, second.abs());
                    let mut residual = seed;
                    let kept = super::settle_reduced(d, side, &mut residual);
                    let raised = side == 0 && (d.is_nan() || d.abs() > seed);
                    let (d, expected) = (
                        if side == 0 { 0.0 } else { d },
                        if raised { first.abs() } else { seed },
                    );
                    assert_eq!(kept.to_bits(), d.to_bits());
                    assert!(residual == expected || (residual.is_nan() && expected.is_nan()));
                }
            }
        }
    }
}
