//! Recomputation of x, y and d with accuracy checks and incremental reduced-cost restoration.
//!
//! Solve-error test on at most SOLVE_ERROR_COLUMNS basic columns with exact solution all-ones; dual-only check skips recomputing x and its residual when no nonbasic flips after cost restoration; `restore_carried` restores altered working costs back to true costs on a carried iterate without a BTRAN or full matrix pass whenever no basic variable was altered (`y` stays bit-identical, untouched nonbasics keep their reduced costs, and altered nonbasics recompute `d_j = c_j - a_j^T y` directly from `y` and flip if wrong-signed), falling back to a full reprice whenever any altered variable is basic or a value is non-finite, charging every inspected entry; NaN fails every check.
//!
//! # References
//!
//! - Robert E. Bixby (2002). Solving real-world linear programs: a decade and more of progress. Operations Research 50(1):3-15.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

use crate::dual::{basis, inverse};
use crate::engine::{self, tolerance};
use crate::factor::route;
use crate::index::Key as _;
use crate::sparse::scattered;
use crate::{counter, scale, slot, state};

// Recomputes x, y and d from scratch on the factored basis and measures how far the result is
// from solving the system it claims to. Every check folds with a comparison that a NaN fails, so
// a non-finite value anywhere fails the check instead of slipping past it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Recompute {
    rows: scattered::Scattered<slot::Row>,
    positions: scattered::Scattered<slot::Position>,
    solved: scattered::Scattered<slot::Position>,
    duals: scattered::Scattered<slot::Row>,
    passed: counter::Pass,
}

impl Recompute {
    pub(crate) fn new(rows: u32) -> Recompute {
        Recompute {
            rows: scattered::Scattered::new(rows),
            positions: scattered::Scattered::new(rows),
            solved: scattered::Scattered::new(rows),
            duals: scattered::Scattered::new(rows),
            passed: counter::Pass::NONE,
        }
    }

    // Room for the scaling's rows; the passes counted so far stay.
    pub(crate) fn grow(&mut self, rows: u32) {
        *self = Recompute {
            passed: self.passed,
            ..Recompute::new(rows)
        };
    }

    pub(crate) fn take_passed(&mut self) -> u64 {
        std::mem::take(&mut self.passed).count()
    }

    // Whatever `recomputes` does is left out of the passes counted, so that a check debug builds
    // add does not change the work they count.
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn unobserved<T>(&mut self, recomputes: impl FnOnce(&mut Recompute) -> T) -> T {
        let passed = self.passed;

        let result = recomputes(self);
        self.passed = passed;
        result
    }

    // Restores altered working costs back to true costs on a carried iterate without a full BTRAN
    // or matrix pass whenever no basic cost was altered: y stays bit-for-bit identical, untouched
    // nonbasics keep their reduced costs, and each altered nonbasic recomputes d_j = c_j - a_j^T y
    // directly from y and flips if wrong-signed. Falls back to a full reprice whenever any altered
    // variable is basic or any recomputed reduced cost is not finite, charging every inspected
    // entry.
    pub(crate) fn restore_carried(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        tolerance: f64,
    ) -> Result<basis::Restored, engine::InvariantError> {
        let missing = engine::InvariantError {
            at: "restoration::apply",
        };
        let count = state.costs().altered_count();
        let mut touched: u64 = 0;
        for slot in 0..count {
            let var = state.costs().altered_at(slot).ok_or(missing)?;
            touched = touched.saturating_add(1);
            if state.partition().is_basic(var)? {
                self.charge(counter::Pass::over(touched));
                return Ok(basis::Restored::Fallback);
            }
        }

        for slot in 0..count {
            let var = state.costs().altered_at(slot).ok_or(missing)?;
            let (dot, entries) = scaling.dot_counted(var, state.price().y())?;
            touched = touched.saturating_add(entries);
            let d = state.costs().base(var)? - dot;
            if !d.is_finite() {
                self.charge(counter::Pass::over(touched));
                return Ok(basis::Restored::Fallback);
            }
            state.set_reduced(var, d)?;
        }

        self.charge(counter::Pass::over(touched));
        for slot in 0..count {
            let var = state.costs().altered_at(slot).ok_or(missing)?;
            let _ = state.placement().flip_if_infeasible(var, tolerance)?;
        }
        state.restore_costs();
        Ok(basis::Restored::Carried)
    }

    // x_B = B⁻¹(−N x_N), with every nonbasic first moved onto the bound its status names.
    pub(crate) fn primal(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<(), engine::InvariantError> {
        let missing = engine::InvariantError {
            at: "recompute::primal",
        };
        state.placement().settle_nonbasics()?;
        self.pass_over(scaling, state);

        self.rows.clear();
        self.rows.set_lost();
        let sides = state.partition().side_slice();
        let values = state.primal().values();
        let structurals = scaling.structurals() as usize;
        let rows = scaling.rows() as usize;
        let by_col = scaling.by_column();
        let row_values = self.rows.values_mut();
        if row_values.len() < rows {
            return Err(missing);
        }
        for col in 0..structurals {
            if *sides.get(col).ok_or(missing)? == 0 {
                continue;
            }
            let value = *values.get(col).ok_or(missing)?;
            if value != 0.0 {
                let line = u32::try_from(col).map_err(|_| missing)?;
                let (col_rows, col_vals) = by_col.line_slices(line).ok_or(missing)?;
                let times = -value;
                for (&row, &entry) in col_rows.iter().zip(col_vals) {
                    *row_values.get_mut(row.slot()).ok_or(missing)? += entry * times;
                }
            }
        }
        for row in 0..rows {
            let slot = structurals.saturating_add(row);
            if *sides.get(slot).ok_or(missing)? == 0 {
                continue;
            }
            let value = *values.get(slot).ok_or(missing)?;
            if value != 0.0 {
                *row_values.get_mut(row).ok_or(missing)? += (-1.0) * (-value);
            }
        }
        self.rows.tidy();

        inverse.ftran(&self.rows, &mut self.solved, route::Purpose::Primal)?;
        state.load_basics(&self.solved)?;
        state.settle_moved();
        Ok(())
    }

    // y = B⁻ᵀc_B under the working costs and d from it.
    pub(crate) fn duals(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerance: f64,
    ) -> Result<Residual, engine::InvariantError> {
        self.pass_over(scaling, state);
        self.positions.clear();
        let mut largest: f64 = 0.0;
        for (position, var) in state.partition().positions() {
            let cost = state.costs().working(var)?;

            largest = Recompute::larger(largest, cost);
            if cost != 0.0 {
                self.positions
                    .add(position, cost, scattered::Mode::Sparse)?;
            }
        }
        self.positions.tidy();
        inverse.btran(&self.positions, &mut self.duals, route::Purpose::Dual)?;

        let residual = state.load_duals(&self.duals, scaling)?;
        Ok(Residual::of(residual, tolerance * (1.0 + largest)))
    }

    // y and d under the working costs, then every nonbasic flipped to the bound its d_j selects.
    pub(crate) fn reprice(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &tolerance::Tolerances,
    ) -> Result<(), engine::InvariantError> {
        self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
        self.flip_infeasible(state, tolerances)?;
        Ok(())
    }

    // ‖[A −I] x‖∞ against the scale of x and A.
    pub(crate) fn primal_residual(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<Residual, engine::InvariantError> {
        let missing = engine::InvariantError {
            at: "recompute::primal_residual",
        };
        self.pass_over(scaling, state);
        self.rows.clear();
        self.rows.set_lost();
        let values = state.primal().values();
        let structurals = scaling.structurals() as usize;
        let rows = scaling.rows() as usize;
        let by_col = scaling.by_column();
        let row_values = self.rows.values_mut();
        if row_values.len() < rows {
            return Err(missing);
        }
        let mut largest: f64 = 0.0;
        for col in 0..structurals {
            let value = *values.get(col).ok_or(missing)?;
            largest = Recompute::larger(largest, value);
            if value != 0.0 {
                let line = u32::try_from(col).map_err(|_| missing)?;
                let (col_rows, col_vals) = by_col.line_slices(line).ok_or(missing)?;
                for (&row, &entry) in col_rows.iter().zip(col_vals) {
                    *row_values.get_mut(row.slot()).ok_or(missing)? += entry * value;
                }
            }
        }
        for row in 0..rows {
            let value = *values.get(structurals.saturating_add(row)).ok_or(missing)?;
            largest = Recompute::larger(largest, value);
            if value != 0.0 {
                *row_values.get_mut(row).ok_or(missing)? += -value;
            }
        }

        let residual = row_values
            .iter()
            .fold(0.0, |residual, &value| Recompute::larger(residual, value));
        self.rows.clear();
        Ok(Residual::of(
            residual,
            tolerance * (1.0 + largest * scaling.largest()),
        ))
    }

    // x, y and d from scratch, flipping what the fresh d left dual infeasible.
    pub(crate) fn check(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &tolerance::Tolerances,
    ) -> Result<Health, engine::InvariantError> {
        self.primal(inverse, scaling, state)?;
        let dual = self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
        if self.flip_infeasible(state, tolerances)? > 0 {
            self.primal(inverse, scaling, state)?;
        }

        let primal = self.primal_residual(scaling, state, tolerances.acceptance.residual)?;
        let solve = self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
        Ok(Health::of(primal.and(dual), solve))
    }

    // y and d from scratch right after a full check verified x on this exact factor and true costs
    // were restored: skips recomputing x and its residual when no nonbasic flips, returning the
    // flip count alongside the health verdict.
    pub(crate) fn check_duals(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &tolerance::Tolerances,
    ) -> Result<(Health, u32), engine::InvariantError> {
        let dual = self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
        let flipped = self.flip_infeasible(state, tolerances)?;
        let primal = if flipped > 0 {
            self.primal(inverse, scaling, state)?;
            self.primal_residual(scaling, state, tolerances.acceptance.residual)?
        } else {
            Residual::Within
        };
        let solve = self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
        Ok((Health::of(primal.and(dual), solve), flipped))
    }

    // Solves for the sum of at most SOLVE_ERROR_COLUMNS basic columns spread evenly over the
    // positions, whose exact solution is one at their positions and zero elsewhere, and measures
    // how far the factor misses it. A factor that passed and has taken no update since is not
    // tested again.
    pub(crate) fn solve_error(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<Residual, engine::InvariantError> {
        if inverse.tested() {
            return Ok(Residual::Within);
        }
        let missing = engine::InvariantError {
            at: "recompute::solve_error",
        };
        let rows = state.partition().rows();
        let stride = rows.div_ceil(tolerance::SOLVE_ERROR_COLUMNS).max(1) as usize;

        self.rows.clear();
        for (_, var) in state.partition().positions().step_by(stride) {
            scaling.add_column(var, 1.0, &mut self.rows)?;
        }
        self.rows.tidy();
        inverse.ftran(&self.rows, &mut self.solved, route::Purpose::Primal)?;
        self.charge(counter::Pass::over(self.rows.count() as u64));
        self.rows.clear();

        let mut error: f64 = 0.0;
        for (position, value) in self.solved.entries() {
            let expected = if position.slot() % stride == 0 {
                1.0
            } else {
                0.0
            };
            error = Recompute::larger(error, value - expected);
        }
        for (position, _) in state.partition().positions().step_by(stride) {
            let value = self.solved.value(position).ok_or(missing)?;
            error = Recompute::larger(error, value - 1.0);
        }

        let residual = Residual::of(error, tolerance);
        if residual == Residual::Within {
            inverse.pass_test();
        }
        Ok(residual)
    }

    // max(largest, |value|), except that a NaN wins: f64::max would drop it.
    pub(crate) fn larger(largest: f64, value: f64) -> f64 {
        let magnitude = value.abs();

        if magnitude.is_nan() || magnitude > largest {
            magnitude
        } else {
            largest
        }
    }

    fn charge(&mut self, pass: counter::Pass) {
        self.passed = self.passed.plus(pass);
    }

    fn pass_over(&mut self, scaling: &scale::Scaling, state: &state::State) {
        let nonzeros = scaling.by_column().nonzeros() as u64;

        self.charge(counter::Pass::over(
            u64::from(state.partition().vars()).saturating_add(nonzeros),
        ));
    }

    // Moves every nonbasic the current d leaves dual infeasible to the bound its sign selects;
    // returns how many moved.
    fn flip_infeasible(
        &mut self,
        state: &mut state::State,
        tolerances: &tolerance::Tolerances,
    ) -> Result<u32, engine::InvariantError> {
        self.charge(counter::Pass::over(u64::from(state.partition().vars())));

        state
            .placement()
            .flip_infeasible(tolerances.feasibility.dual)
    }
}

// What a from-scratch recomputation found: x, y and d solve their systems and the factor solves
// the all-ones test, or only the test fails, or the residuals themselves fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Health {
    Clean,
    SolveError,
    Residual,
}

impl Health {
    pub(crate) fn of(residuals: Residual, solve: Residual) -> Health {
        match (residuals, solve) {
            (Residual::Within, Residual::Within) => Health::Clean,
            (Residual::Within, Residual::Beyond) => Health::SolveError,
            (Residual::Beyond, _) => Health::Residual,
        }
    }
}

// Whether a recomputed quantity is within its tolerance of the system it claims to solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Residual {
    Within,
    Beyond,
}

impl Residual {
    // A NaN compares false, so it lands beyond.
    pub(crate) fn of(residual: f64, limit: f64) -> Residual {
        if residual <= limit {
            Residual::Within
        } else {
            Residual::Beyond
        }
    }

    pub(crate) fn and(self, other: Residual) -> Residual {
        match (self, other) {
            (Residual::Within, Residual::Within) => Residual::Within,
            _ => Residual::Beyond,
        }
    }
}
