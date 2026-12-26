//! Primal recomputation and residual checks for [`super::Recompute`].

use milp_core::index::Key as _;
use milp_core::util;

use crate::basis::{inverse, maintenance};
use crate::factor::route;
use crate::sparse::scattered;
use crate::{counter, scale, session, slot, state};

/// Nonbasic settlement mode during `Recompute::primal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SettleKind {
    Standard,
    PreserveFree,
}

// `row_values += scale * column`. One plain loop, because most columns hold only a few entries.
#[inline]
fn add_scaled_col(rows: &[slot::Row], values: &[f64], scale: f64, row_values: &mut [f64]) {
    for (&row, &entry) in rows.iter().zip(values) {
        if let Some(dst) = row_values.get_mut(row.slot()) {
            *dst += entry * scale;
        }
    }
}

// The sides and values of the variables, zero sides being basic.
struct Nonbasics<'a> {
    structurals: (&'a [i8], &'a [f64]),
    logicals: (&'a [i8], &'a [f64]),
}

impl<'a> Nonbasics<'a> {
    fn of(scaling: &scale::Scaling, state: &'a state::State) -> Option<Nonbasics<'a>> {
        let sides = state.partition().side_slice();
        let values = state.primal().values();
        let split = scaling.structurals() as usize;
        let end = split.checked_add(scaling.rows() as usize)?;
        Some(Nonbasics {
            structurals: (sides.get(..split)?, values.get(..split)?),
            logicals: (sides.get(split..end)?, values.get(split..end)?),
        })
    }

    // The nonbasic structurals off zero, each with its value.
    #[inline]
    fn moved_structurals(&self) -> impl Iterator<Item = (u32, f64)> {
        let (sides, values) = self.structurals;
        (0_u32..)
            .zip(sides.iter().zip(values))
            .filter(|&(_, (&side, &value))| side != 0 && value != 0.0)
            .map(|(col, (_, &value))| (col, value))
    }
}

impl super::Recompute {
    /// `x_B = B⁻¹(−N x_N)`, with every nonbasic first moved onto the bound its status names, but
    /// for the free ones a retreat rests at zero.
    pub(crate) fn primal(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<(), session::InvariantError> {
        self.primal_with_settle(inverse, scaling, state, self.settle, None)
    }

    /// `x_B = B⁻¹(−N x_N)` keeping doubly-steered free nonbasics at interior `0.0` (for primal
    /// simplex).
    pub(crate) fn primal_preserving_free(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<(), session::InvariantError> {
        self.primal_with_settle(inverse, scaling, state, SettleKind::PreserveFree, None)
    }

    /// `x_B = B⁻¹(rhs_shift − N x_N)` preserving doubly-steered free nonbasics and active interior
    /// RHS perturbation offsets across routine refactorizations.
    pub(crate) fn primal_preserving_free_shifted(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        rhs_shift: &[f64],
    ) -> Result<(), session::InvariantError> {
        self.primal_with_settle(
            inverse,
            scaling,
            state,
            SettleKind::PreserveFree,
            Some(rhs_shift),
        )
    }

    pub(super) fn primal_with_settle(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        settle: SettleKind,
        rhs_shift: Option<&[f64]>,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"recompute::primal",
        };
        let held = std::mem::replace(&mut self.held, super::Held::Nothing);
        match settle {
            SettleKind::Standard => state.placement().settle_nonbasics()?,
            SettleKind::PreserveFree => state.placement().settle_nonbasics_preserving_free()?,
        }
        let mut touched: u64 = 0;
        self.rows.clear();
        self.rows.set_lost();
        let nonbasics = Nonbasics::of(scaling, state).ok_or(missing)?;
        let rows = scaling.rows() as usize;
        if self.rows.values_mut().len() < rows
            || rhs_shift.is_some_and(|shifts| shifts.len() < rows)
        {
            return Err(missing);
        }
        let shifts = rhs_shift.and_then(|shifts| shifts.get(..rows));
        if scaling.width() == scale::Width::Wide || settle == SettleKind::PreserveFree {
            self.gather_compensated(scaling, &nonbasics, shifts, &mut touched)
        } else {
            self.gather(scaling, &nonbasics, shifts, &mut touched)
        }
        .ok_or(missing)?;
        self.rows.tidy();
        self.pass_touching(state, touched);

        inverse.ftran(&self.rows, &mut self.solved, route::Purpose::Primal)?;
        state.load_basics(&self.solved)?;
        state.settle_moved();
        if let (super::Held::Duals(dual), SettleKind::Standard, None) = (held, settle, rhs_shift) {
            self.held = super::Held::Iterate(dual);
        }
        Ok(())
    }

    // `rows = shifts − N x_N`, counting the matrix entries read.
    fn gather(
        &mut self,
        scaling: &scale::Scaling,
        nonbasics: &Nonbasics<'_>,
        shifts: Option<&[f64]>,
        touched: &mut u64,
    ) -> Option<()> {
        let by_col = scaling.by_column();
        let row_values = self.rows.values_mut();
        for (col, value) in nonbasics.moved_structurals() {
            let (rows, entries) = by_col.line_slices(col)?;
            *touched = touched.saturating_add(rows.len() as u64);
            add_scaled_col(rows, entries, -value, row_values);
        }
        let (sides, values) = nonbasics.logicals;
        for ((&side, &value), dst) in sides.iter().zip(values).zip(row_values.iter_mut()) {
            if side != 0 && value != 0.0 {
                *dst += (-1.0) * (-value);
            }
        }
        for (&shift, dst) in shifts.into_iter().flatten().zip(row_values.iter_mut()) {
            if shift != 0.0 {
                *dst += shift;
            }
        }
        Some(())
    }

    // As `gather`, with every sum compensated.
    fn gather_compensated(
        &mut self,
        scaling: &scale::Scaling,
        nonbasics: &Nonbasics<'_>,
        shifts: Option<&[f64]>,
        touched: &mut u64,
    ) -> Option<()> {
        let row_count = scaling.rows() as usize;
        self.comp.resize(row_count, 0.0);
        self.comp.fill(0.0);
        let by_col = scaling.by_column();
        let row_values = self.rows.values_mut();
        for (col, value) in nonbasics.moved_structurals() {
            let (rows, entries) = by_col.line_slices(col)?;
            *touched = touched.saturating_add(rows.len() as u64);
            let times = -value;
            for (&row, &entry) in rows.iter().zip(entries) {
                let slot = row.slot();
                if let (Some(sum), Some(comp)) = (row_values.get_mut(slot), self.comp.get_mut(slot))
                {
                    util::neumaier_add(sum, comp, entry * times);
                }
            }
        }
        let (sides, values) = nonbasics.logicals;
        let sums = row_values.iter_mut().zip(self.comp.iter_mut());
        for ((&side, &value), (sum, comp)) in sides.iter().zip(values).zip(sums) {
            if side != 0 && value != 0.0 {
                util::neumaier_add(sum, comp, (-1.0) * (-value));
            }
        }
        let sums = row_values.iter_mut().zip(self.comp.iter_mut());
        for (&shift, (sum, comp)) in shifts.into_iter().flatten().zip(sums) {
            if shift != 0.0 {
                util::neumaier_add(sum, comp, shift);
            }
        }
        for (sum, &comp) in row_values.iter_mut().zip(&self.comp) {
            *sum += comp;
        }
        Some(())
    }

    /// Applies dual-infeasible nonbasic flips recorded since the immediately preceding `primal`
    /// incrementally via a single `Purpose::Moved` FTRAN while keeping `self.rows` synchronized
    /// with `-N x_N`, falling back to full `primal` whenever move tracking was lost, the scaling
    /// width is `Width::Wide`, or any flip exceeds the jump guard.
    pub(super) fn apply_flips(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<(), session::InvariantError> {
        if state.moved().tracking() != state::primal::Tracking::Tracked
            || scaling.width() == scale::Width::Wide
            || state.moved().has_large_jump(1.0e4)
        {
            return self.primal(inverse, scaling, state);
        }
        if !state.moved().has_nonbasics() {
            state.settle_moved();
            return Ok(());
        }

        let missing = session::InvariantError {
            at: &"recompute::apply_flips",
        };
        self.drop_held();
        let mut scanned: u64 = 0;
        self.duals.clear();
        for (var, delta) in state.moved().nonbasics() {
            if delta != 0.0 {
                scanned = scanned.saturating_add(1);
                for (row, value) in scaling.entries(var)? {
                    scanned = scanned.saturating_add(1);
                    self.duals
                        .add(row, value * delta, scattered::Mode::Sparse)?;
                }
            }
        }
        self.duals.tidy();
        let touched = self.duals.count() as u64;
        self.charge(counter::Pass::over(scanned.saturating_add(touched)));

        if touched == 0 {
            self.duals.clear();
            state.settle_moved();
            return Ok(());
        }

        inverse.ftran(&self.duals, &mut self.solved, route::Purpose::Moved)?;
        state.placement().follow(&self.solved)?;

        let row_values = self.rows.values_mut();
        for (row, delta) in self.duals.entries() {
            let dst = row_values.get_mut(row.slot()).ok_or(missing)?;
            *dst -= delta;
        }
        self.duals.clear();
        state.settle_moved();
        Ok(())
    }

    /// `‖[A −I] x‖∞` against the scale of `x` and `A`.
    pub(crate) fn primal_residual(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        let (largest, touched) = self.accumulate_full_residual(scaling, state, 1.0)?;
        self.pass_touching(state, touched);
        let rows = scaling.rows() as usize;
        let residual = self
            .rows
            .values()
            .iter()
            .take(rows)
            .fold(0.0, |residual, &value| {
                super::Recompute::larger(residual, value)
            });
        self.rows.clear();
        Ok(maintenance::Residual::of(
            residual,
            tolerance * (1.0 + largest * scaling.largest()),
        ))
    }

    pub(in crate::basis) fn accumulate_full_residual(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        sign: f64,
    ) -> Result<(f64, u64), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"recompute::primal_residual",
        };
        self.drop_held();
        self.rows.clear();
        self.rows.set_lost();
        let values = state.primal().values();
        let structurals = scaling.structurals() as usize;
        let rows = scaling.rows() as usize;
        let by_col = scaling.by_column();
        let compensated = scaling.width() == scale::Width::Wide || sign < 0.0;
        if compensated {
            self.comp.resize(rows, 0.0);
            self.comp.fill(0.0);
        }
        let row_values = self.rows.values_mut();
        if row_values.len() < rows {
            return Err(missing);
        }
        let mut largest: f64 = 0.0;
        let mut touched: u64 = 0;
        for col in 0..structurals {
            let value = *values.get(col).ok_or(missing)?;
            largest = super::Recompute::larger(largest, value);
            if value != 0.0 {
                let line = u32::try_from(col).map_err(|_| missing)?;
                let (col_rows, col_vals) = by_col.line_slices(line).ok_or(missing)?;
                touched = touched.saturating_add(col_rows.len() as u64);
                if compensated {
                    for (&row, &entry) in col_rows.iter().zip(col_vals) {
                        let slot = row.slot();
                        let sum = row_values.get_mut(slot).ok_or(missing)?;
                        let comp = self.comp.get_mut(slot).ok_or(missing)?;
                        util::neumaier_add(sum, comp, sign * entry * value);
                    }
                } else {
                    for (&row, &entry) in col_rows.iter().zip(col_vals) {
                        *row_values.get_mut(row.slot()).ok_or(missing)? += entry * value;
                    }
                }
            }
        }
        for row in 0..rows {
            let value = *values.get(structurals.saturating_add(row)).ok_or(missing)?;
            largest = super::Recompute::larger(largest, value);
            if value != 0.0 {
                if compensated {
                    let sum = row_values.get_mut(row).ok_or(missing)?;
                    let comp = self.comp.get_mut(row).ok_or(missing)?;
                    util::neumaier_add(sum, comp, -sign * value);
                } else {
                    *row_values.get_mut(row).ok_or(missing)? += -value;
                }
            }
        }
        if compensated {
            for (sum, comp) in row_values
                .iter_mut()
                .take(rows)
                .zip(self.comp.iter().copied())
            {
                *sum += comp;
            }
        }
        Ok((largest, touched))
    }

    /// Basic-column primal consistency `‖B x_B - rhs‖∞` using the `rhs = -N x_N` held in
    /// `self.rows` by the immediately preceding `recompute::primal`. Falls back to full
    /// `primal_residual` if exceeded.
    pub(super) fn basic_residual(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"recompute::basic_residual",
        };
        self.drop_held();
        self.rows.set_lost();
        let values = state.primal().values();
        let structurals = scaling.structurals() as usize;
        let rows = scaling.rows() as usize;
        let by_col = scaling.by_column();
        let compensated = scaling.width() == scale::Width::Wide;
        if compensated {
            self.comp.resize(rows, 0.0);
            self.comp.fill(0.0);
        }
        let row_values = self.rows.values_mut();
        if row_values.len() < rows || (compensated && self.comp.len() < rows) {
            return Err(missing);
        }
        let mut largest: f64 = 0.0;
        let mut touched: u64 = 0;
        for &var in state.partition().basic_slice() {
            let slot = var.slot();
            let value = *values.get(slot).ok_or(missing)?;
            largest = super::Recompute::larger(largest, value);
            if value != 0.0 {
                if slot < structurals {
                    let line = u32::try_from(slot).map_err(|_| missing)?;
                    let (col_rows, col_vals) = by_col.line_slices(line).ok_or(missing)?;
                    touched = touched.saturating_add(col_rows.len() as u64);
                    if compensated {
                        for (&row, &entry) in col_rows.iter().zip(col_vals) {
                            let row_slot = row.slot();
                            if let (Some(sum), Some(comp)) =
                                (row_values.get_mut(row_slot), self.comp.get_mut(row_slot))
                            {
                                util::neumaier_add(sum, comp, -(entry * value));
                            }
                        }
                    } else {
                        add_scaled_col(col_rows, col_vals, -value, row_values);
                    }
                } else {
                    let row_slot = slot.saturating_sub(structurals);
                    touched = touched.saturating_add(1);
                    if compensated {
                        if let (Some(sum), Some(comp)) =
                            (row_values.get_mut(row_slot), self.comp.get_mut(row_slot))
                        {
                            util::neumaier_add(sum, comp, value);
                        }
                    } else if let Some(dst) = row_values.get_mut(row_slot) {
                        *dst += value;
                    }
                }
            }
        }
        if compensated {
            for (sum, comp) in row_values
                .iter_mut()
                .take(rows)
                .zip(self.comp.iter().copied())
            {
                *sum += comp;
            }
        }

        let residual = row_values.iter().fold(0.0, |residual, &value| {
            super::Recompute::larger(residual, value)
        });
        self.rows.clear();
        self.charge(counter::Pass::over(
            u64::from(scaling.rows()).saturating_add(touched),
        ));
        Ok(maintenance::Residual::of(
            residual,
            tolerance * 0.5 * (1.0 + largest * scaling.largest()),
        ))
    }
}
