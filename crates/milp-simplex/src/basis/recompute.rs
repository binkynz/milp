//! Basis primal, dual, and residual recomputation helpers shared across engines.
//!
//! Recomputes `x_B`, `y`, `d`, iterative primal refinement, and compensated residual checks from a
//! factored basis [`super::inverse::Inverse`], charging every structural scan to
//! [`crate::counter::Counters`].

mod carried;
mod primal;

use milp_core::index::Key as _;
use milp_core::util;

use crate::basis::{self, inverse, maintenance};
use crate::factor::route;
use crate::sparse::scattered;
use crate::state::{self, partition};
use crate::{counter, policy, scale, session, slot};

/// Recomputes `x`, `y` and `d` from scratch on the factored basis and measures how far the result
/// is from solving the system it claims to. Every check folds with a comparison that a NaN fails,
/// so a non-finite value anywhere fails the check instead of slipping past it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Recompute {
    pub(super) rows: scattered::Scattered<slot::Row>,
    comp: Vec<f64>,
    pub(super) positions: scattered::Scattered<slot::Position>,
    pub(super) solved: scattered::Scattered<slot::Position>,
    pub(super) duals: scattered::Scattered<slot::Row>,
    passed: counter::Pass,
    // Where `primal` rests the fully free nonbasics.
    settle: primal::SettleKind,
    held: Held,
}

/// What the last recomputations left of one iterate, with the residual its `y` and `d` had. Every
/// method that writes the buffers or the iterate drops it; a pivot or a move made elsewhere does
/// not, so [`maintenance::Standing::Computed`] must vouch for it too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    Nothing,
    /// `y` and `d`, by [`Recompute::reprice`].
    Duals(maintenance::Residual),
    /// Those, then `x_B` solved from the `-N x_N` still in `rows`.
    Iterate(maintenance::Residual),
}

impl Recompute {
    pub(crate) fn new(rows: u32) -> Recompute {
        Recompute {
            rows: scattered::Scattered::new(rows),
            comp: Vec::new(),
            positions: scattered::Scattered::new(rows),
            solved: scattered::Scattered::new(rows),
            duals: scattered::Scattered::new(rows),
            passed: counter::Pass::NONE,
            settle: primal::SettleKind::Standard,
            held: Held::Nothing,
        }
    }

    pub(crate) fn settle_on_bounds(&mut self) {
        self.settle = primal::SettleKind::Standard;
    }

    pub(crate) fn settle_preserving_free(&mut self) {
        self.settle = primal::SettleKind::PreserveFree;
    }

    pub(crate) fn preserves_free(&self) -> bool {
        self.settle == primal::SettleKind::PreserveFree
    }

    /// Room for the scaling's rows; the passes counted so far stay.
    pub(crate) fn grow(&mut self, rows: u32) {
        *self = Recompute {
            passed: self.passed,
            ..Recompute::new(rows)
        };
    }

    pub(crate) fn take_passed(&mut self) -> u64 {
        std::mem::take(&mut self.passed).count()
    }

    /// Whatever `recomputes` does is left out of the passes counted, so that a check debug builds
    /// add does not change the work they count.
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn unobserved<T>(&mut self, recomputes: impl FnOnce(&mut Recompute) -> T) -> T {
        let passed = self.passed;

        let result = recomputes(self);
        self.passed = passed;
        result
    }

    /// Restores altered working costs back to true costs on a carried iterate without a full BTRAN
    /// or matrix pass whenever no basic cost was altered: `y` stays bit-for-bit identical,
    /// untouched nonbasics keep their reduced costs, and each altered nonbasic recomputes
    /// `d_j = c_j - a_j^T y` directly from `y` and flips if wrong-signed. Falls back to a full
    /// reprice whenever any altered variable is basic or any recomputed reduced cost is not finite,
    /// charging every inspected entry.
    pub(crate) fn restore_carried(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        tolerance: f64,
    ) -> Result<basis::verify::Restored, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"restoration::apply",
        };
        self.drop_held();
        let count = state.costs().altered_count();
        let mut touched: u64 = 0;
        for slot in 0..count {
            let var = state.costs().altered_at(slot).ok_or(missing)?;
            touched = touched.saturating_add(1);
            if state.partition().is_basic(var)? {
                self.charge(counter::Pass::over(touched));
                return Ok(basis::verify::Restored::Fallback);
            }
        }

        for slot in 0..count {
            let var = state.costs().altered_at(slot).ok_or(missing)?;
            let (dot, entries) = scaling.dot_counted(var, state.price().y())?;
            touched = touched.saturating_add(entries);
            let d = state.costs().base(var)? - dot;
            if !d.is_finite() {
                self.charge(counter::Pass::over(touched));
                return Ok(basis::verify::Restored::Fallback);
            }
            state.set_reduced(var, d)?;
        }

        self.charge(counter::Pass::over(touched));
        for slot in 0..count {
            let var = state.costs().altered_at(slot).ok_or(missing)?;
            let _ = state.placement().flip_if_infeasible(var, tolerance)?;
        }
        state.restore_costs();
        Ok(basis::verify::Restored::Carried)
    }

    /// `y = B⁻ᵀc_B` under the working costs and `d` from it.
    pub(crate) fn duals(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerance: f64,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.duals_scoped(
            inverse,
            scaling,
            state,
            tolerance,
            partition::scope::ColumnScope::All,
        )
    }

    /// Restricted variant of [`Recompute::duals`] updating reduced costs only inside `scope`.
    pub(crate) fn duals_scoped(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerance: f64,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        let largest = self.solve_duals(inverse, state)?;
        let residual = match self.sparse_dual_entries(scaling, scope)? {
            Some(entries) => {
                self.pass_touching(state, entries);
                state.load_duals_by_rows(&self.duals, scaling)?
            }
            None => {
                self.pass_over_scoped(scaling, state, scope);
                state.load_duals_scoped(&self.duals, scaling, scope)?
            }
        };
        Ok(maintenance::Residual::of(
            residual,
            tolerance * (1.0 + largest),
        ))
    }

    // The entries in the rows of a sparse `y`, when walking those costs less than every column.
    fn sparse_dual_entries(
        &self,
        scaling: &scale::Scaling,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<Option<u64>, session::InvariantError> {
        if scope.is_restricted()
            || self.duals.pattern() != scattered::Pattern::Tidy
            || self.duals.tracking() == scattered::Index::Lost
        {
            return Ok(None);
        }
        let missing = session::InvariantError {
            at: &"recompute::sparse_dual_entries",
        };
        let limit = scaling.by_column().nonzeros() / 2;
        let mut entries = self.duals.count();
        for &row in self.duals.keys_slice() {
            if entries > limit {
                return Ok(None);
            }
            let line = u32::try_from(row.slot()).map_err(|_| missing)?;
            entries = entries.saturating_add(scaling.by_row().length(line).ok_or(missing)?);
        }
        Ok((entries <= limit).then_some(u64::try_from(entries).unwrap_or(u64::MAX)))
    }

    // `y = B⁻ᵀc_B` under the working costs into `self.duals`; returns the largest basic cost.
    fn solve_duals(
        &mut self,
        inverse: &mut inverse::Inverse,
        state: &state::State,
    ) -> Result<f64, session::InvariantError> {
        self.drop_held();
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
        Ok(largest)
    }

    /// `y` and `d` under the working costs, then every nonbasic flipped to the bound its `d_j` selects.
    pub(crate) fn reprice(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<(), session::InvariantError> {
        let dual = self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
        self.flip_infeasible(state, tolerances)?;
        self.held = Held::Duals(dual);
        Ok(())
    }

    /// `x`, `y` and `d` from scratch on a clean routine refactor: checks basic consistency against
    /// the held `rhs = -N x_N` first and falls back to full `[A -I]x` only if needed.
    pub(crate) fn check_routine(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<maintenance::Health, session::InvariantError> {
        self.primal(inverse, scaling, state)?;
        let dual = self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
        if self.flip_infeasible(state, tolerances)? > 0 {
            self.apply_flips(inverse, scaling, state)?;
        }

        let primal = match self.basic_residual(scaling, state, tolerances.acceptance.residual)? {
            maintenance::Residual::Within => maintenance::Residual::Within,
            maintenance::Residual::Beyond => {
                self.primal_residual(scaling, state, tolerances.acceptance.residual)?
            }
        };
        let solve = self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
        Ok(maintenance::Health::of(primal.and(dual), solve))
    }

    /// Checks the `x`, `y` and `d` that [`Recompute::reprice`] and then [`Recompute::primal`] left,
    /// without solving for them again. `false` unless all of it stands: with nothing held, an update
    /// on the factor, an altered cost, a move since, a nonbasic that flips, or a residual or test
    /// solve beyond tolerance, only [`Recompute::check`] can tell.
    pub(crate) fn check_held(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<bool, session::InvariantError> {
        let held = std::mem::replace(&mut self.held, Held::Nothing);
        let unmoved = state.moved().tracking() == state::primal::Tracking::Tracked
            && state.moved().is_empty();
        if held != Held::Iterate(maintenance::Residual::Within)
            || inverse.updates() > 0
            || state.costs().altered()
            || !unmoved
            || self.preserves_free()
            || self.flip_infeasible(state, tolerances)? > 0
        {
            return Ok(false);
        }

        let tolerance = tolerances.acceptance.residual;
        if self.basic_residual(scaling, state, tolerance)? == maintenance::Residual::Beyond
            && self.primal_residual(scaling, state, tolerance)? == maintenance::Residual::Beyond
        {
            return Ok(false);
        }
        let solve = self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
        Ok(solve == maintenance::Residual::Within)
    }

    /// `x`, `y` and `d` from scratch, flipping what the fresh `d` left dual infeasible.
    pub(crate) fn check(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<maintenance::Health, session::InvariantError> {
        self.check_inner(
            inverse,
            scaling,
            state,
            tolerances,
            maintenance::NonbasicAdjust::FlipDualInfeasible,
            partition::scope::ColumnScope::All,
        )
    }

    /// Recomputes `x`, `y` and `d` from scratch without flipping any nonbasic bound assignment,
    /// confining nonbasic dual checks to `scope` (for primal simplex and working-set sifting).
    pub(crate) fn check_preserving_bounds_scoped(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<maintenance::Health, session::InvariantError> {
        self.check_inner(
            inverse,
            scaling,
            state,
            tolerances,
            maintenance::NonbasicAdjust::Preserve,
            scope,
        )
    }

    fn check_inner(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
        adjust: maintenance::NonbasicAdjust,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<maintenance::Health, session::InvariantError> {
        let settle = match adjust {
            maintenance::NonbasicAdjust::FlipDualInfeasible => self.settle,
            maintenance::NonbasicAdjust::Preserve => primal::SettleKind::PreserveFree,
        };
        self.primal_with_settle(inverse, scaling, state, settle, None)?;
        let dual = self.duals_scoped(
            inverse,
            scaling,
            state,
            tolerances.acceptance.residual,
            scope,
        )?;
        if adjust == maintenance::NonbasicAdjust::FlipDualInfeasible
            && self.flip_infeasible(state, tolerances)? > 0
        {
            self.primal(inverse, scaling, state)?;
        }

        let primal = self.primal_residual(scaling, state, tolerances.acceptance.residual)?;
        let solve = self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
        Ok(maintenance::Health::of(primal.and(dual), solve))
    }

    /// `y` and `d` from scratch right after a full check verified `x` on this exact factor and true
    /// costs were restored: skips recomputing `x` and its residual when no nonbasic flips, returning
    /// the flip count alongside the health verdict.
    pub(crate) fn check_duals(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<(maintenance::Health, u32), session::InvariantError> {
        let dual = self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
        let flipped = self.flip_infeasible(state, tolerances)?;
        let primal = if flipped > 0 {
            self.primal(inverse, scaling, state)?;
            self.primal_residual(scaling, state, tolerances.acceptance.residual)?
        } else {
            maintenance::Residual::Within
        };
        let solve = self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
        Ok((maintenance::Health::of(primal.and(dual), solve), flipped))
    }

    /// Checks `y` and `d` under the current factor without flipping any nonbasic variable:
    /// returns whether the factor is clean and whether any non-fixed nonbasic (or interior free
    /// nonbasic) is dual-infeasible beyond tolerance.
    pub(crate) fn check_duals_preserving(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<(maintenance::Health, bool), session::InvariantError> {
        let dual = self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
        self.charge(counter::Pass::over(u64::from(state.partition().vars())));
        let infeasible = self.any_dual_infeasible(state, tolerances.numerical.feasibility.dual)?;
        let solve = self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
        Ok((maintenance::Health::of(dual, solve), infeasible))
    }

    fn any_dual_infeasible(
        &self,
        state: &state::State,
        tolerance: f64,
    ) -> Result<bool, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"recompute::any_dual_infeasible",
        };
        let partition = state.partition();
        let domain = state.domain();
        let price = state.price();
        let vars = partition.vars();
        let sides = partition.side_slice();
        let reduced = price.reduced_slice();
        for slot in 0..vars {
            let var = slot::Var::from_slot(slot);
            let side = *sides.get(slot as usize).ok_or(missing)?;
            let d = *reduced.get(slot as usize).ok_or(missing)?;
            if side == 0 || domain.fixed(var)? {
                continue;
            }
            if !d.is_finite() || f64::from(side) * d < -tolerance {
                return Ok(true);
            }
        }
        if self.preserves_free() {
            let primal = state.primal();
            for var in domain.free() {
                let (d, value) = (price.reduced(var)?, primal.value(var)?);
                if partition.is_basic(var)?
                    || d.is_nan()
                    || d.abs() <= tolerance
                    || !domain.is_free_interior(var, value)
                {
                    continue;
                }
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Solves for the sum of at most `SOLVE_ERROR_COLUMNS` basic columns spread evenly over the
    /// positions, whose exact solution is one at their positions and zero elsewhere, and measures
    /// how far the factor misses it. A factor that passed and has taken no update since is not tested
    /// again.
    pub(crate) fn solve_error(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        if inverse.tested() {
            return Ok(maintenance::Residual::Within);
        }
        let missing = session::InvariantError {
            at: &"recompute::solve_error",
        };
        let rows = state.partition().rows();
        let stride = rows.div_ceil(policy::SOLVE_ERROR_COLUMNS).max(1) as usize;

        self.drop_held();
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

        let residual = maintenance::Residual::of(error, tolerance);
        if residual == maintenance::Residual::Within {
            inverse.pass_test();
        }
        Ok(residual)
    }

    /// `max(largest, |value|)`, except that a NaN wins: `f64::max` would drop it.
    pub(crate) fn larger(largest: f64, value: f64) -> f64 {
        let magnitude = value.abs();

        if magnitude.is_nan() || magnitude > largest {
            magnitude
        } else {
            largest
        }
    }

    /// The iterate is about to change, or the buffers to be written over.
    pub(super) fn drop_held(&mut self) {
        self.held = Held::Nothing;
    }

    pub(super) fn charge(&mut self, pass: counter::Pass) {
        self.passed = self.passed.plus(pass);
    }

    // A pass over every variable that also read `entries` of the matrix.
    pub(super) fn pass_touching(&mut self, state: &state::State, entries: u64) {
        self.charge(counter::Pass::over(
            u64::from(state.partition().vars()).saturating_add(entries),
        ));
    }

    pub(super) fn pass_over(&mut self, scaling: &scale::Scaling, state: &state::State) {
        let nonzeros = scaling.by_column().nonzeros() as u64;

        self.charge(counter::Pass::over(
            u64::from(state.partition().vars()).saturating_add(nonzeros),
        ));
    }

    pub(super) fn pass_over_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        scope: partition::scope::ColumnScope<'_>,
    ) {
        match scope {
            partition::scope::ColumnScope::WorkingSet {
                structurals,
                nonzeros,
                ..
            } => {
                let active_count = u64::try_from(structurals.len()).unwrap_or(u64::MAX);
                let touched = active_count
                    .saturating_add(u64::from(scaling.rows()))
                    .saturating_add(nonzeros);
                self.charge(counter::Pass::over(touched));
            }
            partition::scope::ColumnScope::Mask(_) => {
                let by_col = scaling.by_column();
                let col_count = scaling.structurals();
                let mut active_count = 0_u64;
                let mut active_nnz = 0_u64;
                for col in 0..col_count {
                    let var = slot::Var::from_slot(col);
                    if scope.allows(var, col_count) {
                        active_count = active_count.saturating_add(1);
                        if let Some((col_rows, _)) = by_col.line_slices(col) {
                            active_nnz = active_nnz.saturating_add(col_rows.len() as u64);
                        }
                    }
                }
                let touched = active_count
                    .saturating_add(u64::from(scaling.rows()))
                    .saturating_add(active_nnz);
                self.charge(counter::Pass::over(touched));
            }
            partition::scope::ColumnScope::All => self.pass_over(scaling, state),
        }
    }

    /// Moves every nonbasic the current `d` leaves dual infeasible to the bound its sign selects;
    /// returns how many moved.
    pub(super) fn flip_infeasible(
        &mut self,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<u32, session::InvariantError> {
        self.charge(counter::Pass::over(u64::from(state.partition().vars())));

        let tolerance = tolerances.numerical.feasibility.dual;
        let mut placement = state.placement();
        let left = if self.preserves_free() {
            placement.leave_free(tolerance)?
        } else {
            0
        };
        Ok(placement.flip_infeasible(tolerance)?.saturating_add(left))
    }
}

pub(super) fn dot_col_y(
    col_rows: &[slot::Row],
    col_vals: &[f64],
    y_slice: &[f64],
    missing: session::InvariantError,
) -> Result<f64, session::InvariantError> {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (&r, &a) in col_rows.iter().zip(col_vals) {
        let yv = *y_slice.get(r.slot()).ok_or(missing)?;
        util::neumaier_add(&mut sum, &mut comp, a * yv);
    }
    Ok(sum + comp)
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;
    use milp_core::util;

    use super as recompute;
    use crate::basis::{inverse, maintenance};
    use crate::factor::route;
    use crate::model::{builder, fixture};
    use crate::sparse::scattered;
    use crate::state::{self, partition};
    use crate::{policy, scale, slot};

    fn build_scaled_problem(rows: u32, cols: u32, wide: bool) -> (scale::Scaling, state::State) {
        let mut b = builder::Builder::new();
        let mut vars = Vec::new();
        for c in 0..cols {
            let hi = if wide && c == 0 { 1_i64 << 48 } else { 6 };
            vars.push(b.column(fixture::bounds(0, hi)).unwrap());
        }
        for r in 0..rows {
            let mut terms = Vec::new();
            for (c, &v) in vars.iter().enumerate() {
                let c_u32 = u32::try_from(c).unwrap();
                if (c_u32 + r) % 2 == 0 || c_u32 == r % cols {
                    let coeff = if (c_u32 + r) % 3 == 0 { -2 } else { 3 };
                    terms.push((v, coeff));
                }
            }
            b.row(fixture::terms(terms), fixture::between(-4, 18))
                .unwrap();
        }
        let obj = vars
            .iter()
            .enumerate()
            .map(|(c, &v)| (v, if c % 2 == 0 { 1 } else { -2 }));
        let (b, _) = b.objective(fixture::terms(obj)).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let st = state::State::slack(&model, &scaling);
        (scaling, st)
    }

    fn expected_rhs_and_residual(
        scaling: &scale::Scaling,
        st: &state::State,
        compensated: bool,
        rhs_shift: Option<&[f64]>,
    ) -> Vec<f64> {
        let rows = scaling.rows() as usize;
        let structurals = scaling.structurals() as usize;
        let by_col = scaling.by_column();
        let sides = st.partition().side_slice();
        let values = st.primal().values();
        let mut rhs = vec![0.0_f64; rows];
        let mut comp = vec![0.0_f64; rows];

        for col in 0..structurals {
            if *sides.get(col).unwrap() == 0 {
                continue;
            }
            let val = *values.get(col).unwrap();
            if val == 0.0 {
                continue;
            }
            let (col_rows, col_vals) = by_col.line_slices(u32::try_from(col).unwrap()).unwrap();
            let times = -val;
            for (&r, &entry) in col_rows.iter().zip(col_vals) {
                let s = r.slot();
                if compensated {
                    util::neumaier_add(
                        rhs.get_mut(s).unwrap(),
                        comp.get_mut(s).unwrap(),
                        entry * times,
                    );
                } else {
                    *rhs.get_mut(s).unwrap() += entry * times;
                }
            }
        }
        for row in 0..rows {
            let slot = structurals + row;
            if *sides.get(slot).unwrap() == 0 {
                continue;
            }
            let val = *values.get(slot).unwrap();
            if val != 0.0 {
                let term = (-1.0) * (-val);
                if compensated {
                    util::neumaier_add(rhs.get_mut(row).unwrap(), comp.get_mut(row).unwrap(), term);
                } else {
                    *rhs.get_mut(row).unwrap() += term;
                }
            }
        }
        if let Some(shifts) = rhs_shift {
            for (row, &shift) in shifts.iter().take(rows).enumerate() {
                if shift != 0.0 {
                    if compensated {
                        util::neumaier_add(
                            rhs.get_mut(row).unwrap(),
                            comp.get_mut(row).unwrap(),
                            shift,
                        );
                    } else {
                        *rhs.get_mut(row).unwrap() += shift;
                    }
                }
            }
        }
        if compensated {
            for (sum, c) in rhs.iter_mut().zip(comp.iter().copied()) {
                *sum += c;
            }
        }
        rhs
    }

    #[test]
    fn primal_and_basic_residual_match_scalar_reference_bit_for_bit() {
        for &(rows, cols, wide) in &[
            (1_u32, 3_u32, false),
            (8, 12, false),
            (17, 24, false),
            (17, 24, true),
        ] {
            let (scaling, mut st) = build_scaled_problem(rows, cols, wide);
            let mut inv = inverse::Inverse::new(&scaling, policy::SimplexPolicy::default());
            inv.refactor(&mut st, &scaling, None).unwrap();

            for c in 0..cols.min(rows) / 2 {
                let v = slot::Var::from_slot(c);
                let pos = slot::Position::from_slot(c);
                let side = if c % 2 == 0 {
                    partition::Status::Lower
                } else {
                    partition::Status::Upper
                };
                let mut col_rhs = scattered::Scattered::new(rows);
                scaling.add_column(v, 1.0, &mut col_rhs).unwrap();
                col_rhs.tidy();
                let mut col_tab = scattered::Scattered::new(rows);
                inv.ftran(&col_rhs, &mut col_tab, route::Purpose::Primal)
                    .unwrap();
                if col_tab.value(pos).unwrap_or(0.0).abs() > 1e-3 {
                    st.placement().pivot(pos, v, &col_tab, side).unwrap();
                    inv.refactor(&mut st, &scaling, None).unwrap();
                }
            }
            for c in 0..cols {
                let v = slot::Var::from_slot(c);
                if !st.partition().is_basic(v).unwrap() && c % 2 == 1 {
                    st.placement().rest(v, partition::Status::Upper).unwrap();
                }
            }
            for r in 0..rows {
                let logical = slot::Var::from_slot(cols + r);
                if !st.partition().is_basic(logical).unwrap() {
                    let status = if r % 2 == 0 {
                        partition::Status::Lower
                    } else {
                        partition::Status::Upper
                    };
                    st.placement().rest(logical, status).unwrap();
                }
            }

            let mut recompute = recompute::Recompute::new(rows);
            recompute.primal(&mut inv, &scaling, &mut st).unwrap();
            let primal_work = recompute.take_passed();
            let expected_primal_work = u64::from(st.partition().vars())
                + (0..cols)
                    .filter(|&col| {
                        let var = slot::Var::from_slot(col);
                        !st.partition().is_basic(var).unwrap()
                            && st.primal().value(var).unwrap() != 0.0
                    })
                    .map(|col| scaling.by_column().length(col).unwrap() as u64)
                    .sum::<u64>();
            assert_eq!(primal_work, expected_primal_work);

            let compensated = scaling.width() == scale::Width::Wide;
            let mut ref_res = expected_rhs_and_residual(&scaling, &st, compensated, None);
            let mut ref_rhs = scattered::Scattered::new(rows);
            for (r, &v) in ref_res.iter().enumerate() {
                if v != 0.0 {
                    ref_rhs
                        .add(
                            slot::Row::from_slot(u32::try_from(r).unwrap()),
                            v,
                            scattered::Mode::Dense,
                        )
                        .unwrap();
                }
            }
            ref_rhs.tidy();
            let mut ref_solved = scattered::Scattered::new(rows);
            inv.ftran(&ref_rhs, &mut ref_solved, route::Purpose::Primal)
                .unwrap();
            for (pos, var) in st.partition().positions() {
                assert_eq!(
                    st.primal().value(var).unwrap().to_bits(),
                    ref_solved.value(pos).unwrap().to_bits(),
                    "primal rows={rows}, wide={wide}, pos={}",
                    pos.slot()
                );
            }

            // Check basic_residual against expected residual vector.
            let tol = policy::SimplexPolicy::default().acceptance.residual;
            let verdict = recompute.basic_residual(&scaling, &st, tol).unwrap();
            assert_eq!(verdict, maintenance::Residual::Within);
            let residual_work = recompute.take_passed();

            let mut touched = 0_u64;
            let mut ref_comp = vec![0.0_f64; rows as usize];
            if compensated {
                ref_comp.fill(0.0);
            }
            for &var in st.partition().basic_slice() {
                let slot = var.slot();
                let val = *st.primal().values().get(slot).unwrap();
                if val != 0.0 {
                    if slot < cols as usize {
                        let (col_rows, col_vals) = scaling
                            .by_column()
                            .line_slices(u32::try_from(slot).unwrap())
                            .unwrap();
                        touched += col_rows.len() as u64;
                        for (&r, &entry) in col_rows.iter().zip(col_vals) {
                            if compensated {
                                util::neumaier_add(
                                    ref_res.get_mut(r.slot()).unwrap(),
                                    ref_comp.get_mut(r.slot()).unwrap(),
                                    -(entry * val),
                                );
                            } else {
                                *ref_res.get_mut(r.slot()).unwrap() -= entry * val;
                            }
                        }
                    } else {
                        let r = slot - cols as usize;
                        touched += 1;
                        if compensated {
                            util::neumaier_add(
                                ref_res.get_mut(r).unwrap(),
                                ref_comp.get_mut(r).unwrap(),
                                val,
                            );
                        } else {
                            *ref_res.get_mut(r).unwrap() += val;
                        }
                    }
                }
            }
            assert_eq!(residual_work, u64::from(rows) + touched);

            // Also test shifted preserve-free primal recompute.
            let shifts: Vec<f64> = (0..rows)
                .map(|r| if r % 3 == 0 { 0.25 } else { 0.0 })
                .collect();
            recompute
                .primal_preserving_free_shifted(&mut inv, &scaling, &mut st, &shifts)
                .unwrap();
            let shifted_rhs = expected_rhs_and_residual(&scaling, &st, true, Some(&shifts));
            let mut shifted_solved = scattered::Scattered::new(rows);
            let mut rhs_scattered = scattered::Scattered::new(rows);
            for (r, &v) in shifted_rhs.iter().enumerate() {
                if v != 0.0 {
                    rhs_scattered
                        .add(
                            slot::Row::from_slot(u32::try_from(r).unwrap()),
                            v,
                            scattered::Mode::Dense,
                        )
                        .unwrap();
                }
            }
            rhs_scattered.tidy();
            inv.ftran(&rhs_scattered, &mut shifted_solved, route::Purpose::Primal)
                .unwrap();
            for (pos, var) in st.partition().positions() {
                assert_eq!(
                    st.primal().value(var).unwrap().to_bits(),
                    shifted_solved.value(pos).unwrap().to_bits(),
                    "rows={rows}, wide={wide}, pos={}",
                    pos.slot()
                );
            }
        }
    }

    fn build_single_flip_problem(
        rows: u32,
        cols: u32,
        flip_col: u32,
        flip_hi: i64,
    ) -> (scale::Scaling, state::State) {
        build_single_flip_problem_bounds(rows, cols, flip_col, 0, flip_hi)
    }

    fn build_single_flip_problem_bounds(
        rows: u32,
        cols: u32,
        flip_col: u32,
        flip_lo: i64,
        flip_hi: i64,
    ) -> (scale::Scaling, state::State) {
        let mut b = builder::Builder::new();
        let mut vars = Vec::new();
        for c in 0..cols {
            let (lo, hi) = if c == flip_col {
                (flip_lo, flip_hi)
            } else {
                (0, 6)
            };
            vars.push(b.column(fixture::bounds(lo, hi)).unwrap());
        }
        for r in 0..rows {
            let mut terms = Vec::new();
            for (c, &v) in vars.iter().enumerate() {
                let c_u32 = u32::try_from(c).unwrap();
                if c_u32 == r % cols || c_u32 == (r + 1) % cols {
                    terms.push((v, 2));
                }
            }
            b.row(fixture::terms(terms), fixture::between(-4, 20))
                .unwrap();
        }
        let obj = vars.iter().enumerate().map(|(c, &v)| {
            (
                v,
                if u32::try_from(c).unwrap() == flip_col {
                    -2
                } else {
                    1
                },
            )
        });
        let (b, _) = b.objective(fixture::terms(obj)).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let st = state::State::slack(&model, &scaling);
        (scaling, st)
    }

    // What `check_routine` passes over from the slack basis, whose y is zero, when a flip has it
    // compute x twice, but for the nonzero nonbasics' columns: two primal passes, the duals, the
    // flip scan, the basic residual and the test solve over every row.
    fn full_routine(scaling: &scale::Scaling, st: &state::State) -> u64 {
        let basics = st
            .partition()
            .positions()
            .filter(|&(_, var)| st.primal().value(var).unwrap() != 0.0)
            .count() as u64;
        4 * u64::from(st.partition().vars()) + 2 * u64::from(scaling.rows()) + basics
    }

    #[test]
    fn check_routine_ignores_preexisting_dirty_moved_and_applies_sparse_flip() {
        let (scaling, mut st) = build_single_flip_problem(16, 20, 1, 6);
        let mut inv = inverse::Inverse::new(&scaling, policy::SimplexPolicy::default());
        inv.refactor(&mut st, &scaling, None).unwrap();

        // Establish a clean tracked baseline first.
        let mut recompute = recompute::Recompute::new(scaling.rows());
        let policy = policy::SimplexPolicy::default();
        recompute.primal(&mut inv, &scaling, &mut st).unwrap();
        let _ = recompute.take_passed();
        drop(inv.take_delta());

        // Dirty `state.moved` before `check_routine` by moving nonbasic x0 from Lower (0) to
        // Upper (6). Inside `check_routine`, the initial `primal()` settles `state.moved`
        // (discarding this pre-existing dirty entry) and computes `x` with x0 = 6, x1 = 0; then
        // `flip_infeasible` flips x0 back to Lower (0) because d_0 = +1 > 0 and flips x1 to
        // Upper (6) because d_1 = -2 < 0, and `apply_flips` applies only those flips.
        let x0 = slot::Var::from_slot(0);
        let x1 = slot::Var::from_slot(1);
        st.placement().rest(x0, partition::Status::Upper).unwrap();
        assert!(st.moved().has_nonbasics());
        assert_eq!(st.moved().tracking(), state::primal::Tracking::Tracked);

        let health = recompute
            .check_routine(&mut inv, &scaling, &mut st, &policy)
            .unwrap();
        assert_eq!(health, maintenance::Health::Clean);
        let routine_touched = inv.take_delta().touched;
        assert!(
            routine_touched.linear.by_purpose.ftran.moved > 0,
            "expected normal sparse flip to use Purpose::Moved FTRAN"
        );
        assert!(
            st.moved().is_empty(),
            "check_routine must settle moved after incremental flips"
        );
        assert_eq!(st.moved().tracking(), state::primal::Tracking::Tracked);
        assert_eq!(st.partition().status(x0).unwrap(), partition::Status::Lower);
        assert_eq!(st.partition().status(x1).unwrap(), partition::Status::Upper);

        // Compare every basic variable against a fresh from-scratch `primal()` (proving neither
        // the pre-existing dirty move on x0 nor the flip on x1 was double-applied).
        let got: Vec<u64> = st
            .partition()
            .positions()
            .map(|(_, v)| st.primal().value(v).unwrap().to_bits())
            .collect();
        let _ = recompute.take_passed();
        recompute.primal(&mut inv, &scaling, &mut st).unwrap();
        let expected: Vec<u64> = st
            .partition()
            .positions()
            .map(|(_, v)| st.primal().value(v).unwrap().to_bits())
            .collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn check_routine_falls_back_to_full_primal_on_large_bound_flip() {
        // `1 << 46` triggers `Width::Wide` where column scaling is capped at `2^16`, so the
        // scaled flip delta (`>= 2^30`) exceeds the `1.0e4` jump guard.
        let (scaling, mut st) = build_single_flip_problem(8, 10, 1, 1_i64 << 46);
        let x1 = slot::Var::from_slot(1);
        let scaled_span = (1_i64 << 46) as f64 * scaling.box_factor(x1);
        assert!(scaled_span > 1.0e4);
        let mut inv = inverse::Inverse::new(&scaling, policy::SimplexPolicy::default());
        inv.refactor(&mut st, &scaling, None).unwrap();

        let mut recompute = recompute::Recompute::new(scaling.rows());
        let policy = policy::SimplexPolicy::default();
        drop(inv.take_delta());
        let _ = recompute.take_passed();

        let health = recompute
            .check_routine(&mut inv, &scaling, &mut st, &policy)
            .unwrap();
        assert_eq!(health, maintenance::Health::Clean);
        let touched = inv.take_delta().touched;
        let routine_passes = recompute.take_passed();
        assert_eq!(
            touched.linear.by_purpose.ftran.moved, 0,
            "large bound flip must fall back to full primal instead of Purpose::Moved"
        );
        assert_eq!(st.partition().status(x1).unwrap(), partition::Status::Upper);
        assert!(st.moved().is_empty());
        assert_eq!(st.moved().tracking(), state::primal::Tracking::Tracked);

        // Residual matches fresh full recompute exactly.
        assert_eq!(
            recompute
                .primal_residual(&scaling, &st, policy.acceptance.residual)
                .unwrap(),
            maintenance::Residual::Within
        );
        // x1 rests at zero in the first primal pass and at its upper bound in the second.
        let column = scaling.by_column().length(1).unwrap() as u64;
        assert_eq!(routine_passes, full_routine(&scaling, &st) + column);
    }

    #[test]
    fn check_routine_falls_back_to_full_primal_on_symmetric_wide_box_flip() {
        // Symmetric wide bounds `[-2^46, 2^46]` trigger `Width::Wide` while bypassing
        // `has_large_jump(1.0e4)` because `|current - origin| = 2|origin| << 1e4 * (1 + |origin|)`.
        let half_span = 1_i64 << 46;
        let (scaling, mut st) = build_single_flip_problem_bounds(8, 10, 1, -half_span, half_span);
        assert_eq!(scaling.width(), scale::Width::Wide);
        let x1 = slot::Var::from_slot(1);
        assert_eq!(st.partition().status(x1).unwrap(), partition::Status::Lower);

        let mut inv = inverse::Inverse::new(&scaling, policy::SimplexPolicy::default());
        inv.refactor(&mut st, &scaling, None).unwrap();
        let mut recompute = recompute::Recompute::new(scaling.rows());
        let policy = policy::SimplexPolicy::default();
        recompute.primal(&mut inv, &scaling, &mut st).unwrap();

        // Confirm `has_large_jump(1.0e4)` alone does not flag this symmetric flip.
        st.placement().rest(x1, partition::Status::Upper).unwrap();
        assert_eq!(st.moved().tracking(), state::primal::Tracking::Tracked);
        assert!(st.moved().has_nonbasics());
        assert!(
            !st.moved().has_large_jump(1.0e4),
            "symmetric wide-box flip must bypass the jump guard"
        );
        st.placement().rest(x1, partition::Status::Lower).unwrap();
        st.settle_moved();

        drop(inv.take_delta());
        let _ = recompute.take_passed();

        let health = recompute
            .check_routine(&mut inv, &scaling, &mut st, &policy)
            .unwrap();
        assert_eq!(health, maintenance::Health::Clean);
        let touched = inv.take_delta().touched;
        let routine_passes = recompute.take_passed();
        assert_eq!(
            touched.linear.by_purpose.ftran.moved, 0,
            "Width::Wide symmetric flip must fall back to compensated full primal"
        );
        assert_eq!(st.partition().status(x1).unwrap(), partition::Status::Upper);
        assert!(st.moved().is_empty());
        assert_eq!(st.moved().tracking(), state::primal::Tracking::Tracked);

        assert_eq!(
            recompute
                .primal_residual(&scaling, &st, policy.acceptance.residual)
                .unwrap(),
            maintenance::Residual::Within
        );
        // x1 rests at a nonzero bound in both primal passes.
        let column = scaling.by_column().length(1).unwrap() as u64;
        assert_eq!(routine_passes, full_routine(&scaling, &st) + 2 * column);

        let got: Vec<u64> = st
            .partition()
            .positions()
            .map(|(_, v)| st.primal().value(v).unwrap().to_bits())
            .collect();
        recompute.primal(&mut inv, &scaling, &mut st).unwrap();
        let expected: Vec<u64> = st
            .partition()
            .positions()
            .map(|(_, v)| st.primal().value(v).unwrap().to_bits())
            .collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn check_routine_sparse_flip_skips_second_full_primal_pass() {
        let (scaling, mut st) = build_single_flip_problem(24, 30, 0, 6);
        let mut inv = inverse::Inverse::new(&scaling, policy::SimplexPolicy::default());
        inv.refactor(&mut st, &scaling, None).unwrap();
        let mut recompute = recompute::Recompute::new(scaling.rows());
        let policy = policy::SimplexPolicy::default();
        drop(inv.take_delta());
        let _ = recompute.take_passed();

        let health = recompute
            .check_routine(&mut inv, &scaling, &mut st, &policy)
            .unwrap();
        assert_eq!(health, maintenance::Health::Clean);
        let touched = inv.take_delta().touched;
        let routine_passes = recompute.take_passed();
        assert!(
            touched.linear.by_purpose.ftran.moved > 0,
            "single sparse flip must take incremental Purpose::Moved path"
        );
        assert_eq!(
            st.partition().status(slot::Var::from_slot(0)).unwrap(),
            partition::Status::Upper
        );
        // The flip reads x0 and its column and writes its rows, in place of a second pass.
        let column = scaling.by_column().length(0).unwrap() as u64;
        let vars = u64::from(st.partition().vars());
        assert_eq!(
            routine_passes,
            full_routine(&scaling, &st) - vars + 1 + 2 * column
        );

        let got: Vec<u64> = st
            .partition()
            .positions()
            .map(|(_, v)| st.primal().value(v).unwrap().to_bits())
            .collect();
        recompute.primal(&mut inv, &scaling, &mut st).unwrap();
        let expected: Vec<u64> = st
            .partition()
            .positions()
            .map(|(_, v)| st.primal().value(v).unwrap().to_bits())
            .collect();
        assert_eq!(got, expected);
    }

    // A sparse y is priced from its rows alone, to the bit what the walk over every column gives.
    #[test]
    fn sparse_duals_match_the_column_walk_and_are_charged_by_their_rows() {
        let mut sparse = 0;
        for (rows, cols) in [(12_u32, 18_u32), (40, 60), (64, 30)] {
            let (scaling, mut st) = build_single_flip_problem(rows, cols, 1, 6);
            let mut inv = inverse::Inverse::new(&scaling, policy::SimplexPolicy::default());
            inv.refactor(&mut st, &scaling, None).unwrap();
            for c in 0..4 {
                let var = slot::Var::from_slot(c);
                let mut rhs = scattered::Scattered::new(rows);
                scaling.add_column(var, 1.0, &mut rhs).unwrap();
                rhs.tidy();
                let mut column = scattered::Scattered::new(rows);
                inv.ftran(&rhs, &mut column, route::Purpose::Primal)
                    .unwrap();
                let position = slot::Position::from_slot(c);
                if column.value(position).unwrap().abs() > 1e-3 {
                    st.placement()
                        .pivot(position, var, &column, partition::Status::Lower)
                        .unwrap();
                    inv.refactor(&mut st, &scaling, None).unwrap();
                }

                let mut recompute = recompute::Recompute::new(rows);
                let mut by_columns = st.clone();
                let within = recompute.duals(&mut inv, &scaling, &mut st, 1e-9).unwrap();
                assert_eq!(within, maintenance::Residual::Within);
                let all = partition::scope::ColumnScope::All;
                let _ = by_columns
                    .load_duals_scoped(&recompute.duals, &scaling, all)
                    .unwrap();
                let bits = |st: &state::State| -> Vec<u64> {
                    let reduced = st.price().reduced_slice().iter();
                    reduced.map(|d| d.to_bits()).collect()
                };
                assert_eq!(bits(&st), bits(&by_columns), "rows={rows}, c={c}");

                let read = recompute.take_passed();
                let vars = u64::from(st.partition().vars());
                let nonzeros = scaling.by_column().nonzeros() as u64;
                let in_rows: u64 = recompute
                    .duals
                    .keys_slice()
                    .iter()
                    .map(|row| {
                        let line = u32::try_from(row.slot()).unwrap();
                        1 + scaling.by_row().length(line).unwrap() as u64
                    })
                    .sum();
                if in_rows <= nonzeros / 2 {
                    sparse += 1;
                    assert!(in_rows > 0);
                    assert_eq!(read, vars + in_rows);
                } else {
                    assert_eq!(read, vars + nonzeros);
                }
            }
        }
        assert!(sparse > 0);
    }
}
