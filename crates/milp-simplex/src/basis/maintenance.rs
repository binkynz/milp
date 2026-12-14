//! Basis iterate maintenance: from-scratch recomputation, drift trust, and clean-basis fallback.
//!
//! Provides exact recomputation of `x_B`, `y`, and `d` from the factored basis with optional
//! Neumaier compensated right-hand-side accumulation when wide or steered columns mix extreme
//! magnitudes (`±2^53` stand-in bounds) with unit-scale entries, alongside copy-on-write clean
//! basis snapshots for singular backtrack and bounded carry trust across warm starts.
//!
//! # References
//!
//! - Robert E. Bixby (2002). Solving real-world linear programs: a decade and more of progress. Operations Research 50(1):3-15.
//! - Arnold Neumaier (1974). Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen. Computing 12(1):69-81.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

use std::sync::Arc;

use crate::basis::{self, inverse, recovery};
use crate::factor::route;
use crate::index::Key as _;
use crate::sparse::scattered;
use crate::state::partition;
use crate::{counter, policy, scale, session, slot, state};

/// Neumaier pairwise-compensated accumulation step so wide `±2^53` nonbasic terms never mask small
/// unit-scale entries on the same row.
#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, term: f64) {
    let next = *sum + term;
    let delta = if sum.abs() >= term.abs() {
        (*sum - next) + term
    } else {
        (term - next) + *sum
    };
    *comp += delta;
    *sum = next;
}

/// Controls whether basis verification flips dual-infeasible nonbasic variables (`Dual`) or
/// strictly preserves nonbasic bound assignments (`Primal`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NonbasicAdjust {
    /// Dual mode: flip nonbasic variables whose recomputed reduced cost violates dual feasibility.
    FlipDualInfeasible,
    /// Primal mode: keep every nonbasic variable on its current bound and recompute `(x_B, y, d)` only.
    Preserve,
}

/// Nonbasic settlement mode during `Recompute::primal`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SettleKind {
    Standard,
    PreserveFree,
}

/// Tag identifying the statistical provenance of saved pricing weights in [`Fallback`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum WeightTag {
    #[default]
    Exact,
    Unweighed,
    Reference,
}

/// Coordinates basis maintenance state: from-scratch recomputation, clean fallback snapshot, and
/// carry-drift trust tracking.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Maintenance {
    pub(crate) recompute: Recompute,
    pub(crate) fallback: Fallback,
    pub(crate) trust: Trust,
}

impl Maintenance {
    pub(crate) fn new(rows: u32, drift_limit: u32) -> Maintenance {
        Maintenance {
            recompute: Recompute::new(rows),
            fallback: Fallback::Empty,
            trust: Trust::new(drift_limit),
        }
    }

    pub(crate) fn resume(&mut self, held: &Maintenance) {
        self.fallback.clone_from(&held.fallback);
        self.trust.resume(&held.trust);
    }

    #[cfg(test)]
    pub(crate) fn resumes_as(&self, other: &Maintenance) -> bool {
        (&self.fallback, self.trust) == (&other.fallback, other.trust)
    }

    pub(crate) fn grow(&mut self, rows: u32) {
        self.recompute.grow(rows);
    }
}

/// Keeps the last clean refactorisation's basis and pricing weights in a shared snapshot that updates
/// in place when unshared, avoiding repeated allocations across refactorisations while remaining
/// cheap to hold.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum Fallback {
    #[default]
    Empty,
    /// Saved, and not left yet: going back would rebuild the same singular basis.
    Saved(Arc<SavedFallback>),
    Left(Arc<SavedFallback>, recovery::Change),
}

impl Fallback {
    pub(crate) fn save(&mut self, partition: &partition::Partition, weights: (&[f64], WeightTag)) {
        let mut reused = match std::mem::replace(self, Fallback::Empty) {
            Fallback::Saved(arc) | Fallback::Left(arc, _) => Some(arc),
            Fallback::Empty => None,
        };
        if let Some(arc) = reused.as_mut()
            && let Some(saved) = Arc::get_mut(arc)
        {
            saved.update(partition, weights);
            if let Some(arc) = reused {
                *self = Fallback::Saved(arc);
            }
            return;
        }
        *self = Fallback::Saved(Arc::new(SavedFallback::new(partition, weights)));
    }

    pub(crate) fn changed(&mut self, change: recovery::Change) {
        *self = match std::mem::replace(self, Fallback::Empty) {
            Fallback::Saved(saved) => Fallback::Left(saved, change),
            kept @ (Fallback::Empty | Fallback::Left(..)) => kept,
        };
    }

    pub(crate) fn take(&mut self) -> Option<(SavedFallback, recovery::Change)> {
        match std::mem::replace(self, Fallback::Empty) {
            Fallback::Left(saved, change) => Some((Arc::unwrap_or_clone(saved), change)),
            Fallback::Empty | Fallback::Saved(_) => None,
        }
    }
}

/// A basis that factorised without repair, with its pricing weights and provenance tag.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SavedFallback {
    partition: partition::Partition,
    weights: Vec<f64>,
    tag: WeightTag,
}

impl SavedFallback {
    fn new(partition: &partition::Partition, (weights, tag): (&[f64], WeightTag)) -> SavedFallback {
        SavedFallback {
            partition: partition.clone(),
            weights: weights.to_vec(),
            tag,
        }
    }

    fn update(&mut self, partition: &partition::Partition, (weights, tag): (&[f64], WeightTag)) {
        self.partition.clone_from(partition);
        self.weights.clear();
        self.weights.extend_from_slice(weights);
        self.tag = tag;
    }

    /// Restores the partition into `state` and yields the saved weights and tag for the caller's
    /// pricing state; the factor is the caller's to rebuild.
    pub(crate) fn restore(
        self,
        state: &mut state::State,
    ) -> Result<(Vec<f64>, WeightTag), session::InvariantError> {
        state.placement().restore(self.partition)?;
        Ok((self.weights, self.tag))
    }
}

/// Recomputes `x`, `y` and `d` from scratch on the factored basis and measures how far the result
/// is from solving the system it claims to. Every check folds with a comparison that a NaN fails,
/// so a non-finite value anywhere fails the check instead of slipping past it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Recompute {
    rows: scattered::Scattered<slot::Row>,
    comp: Vec<f64>,
    positions: scattered::Scattered<slot::Position>,
    solved: scattered::Scattered<slot::Position>,
    duals: scattered::Scattered<slot::Row>,
    passed: counter::Pass,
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
        }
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
    ) -> Result<basis::Restored, session::InvariantError> {
        let missing = session::InvariantError {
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

    /// `x_B = B⁻¹(−N x_N)`, with every nonbasic first moved onto the bound its status names.
    pub(crate) fn primal(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<(), session::InvariantError> {
        self.primal_with_settle(inverse, scaling, state, SettleKind::Standard, None)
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

    fn primal_with_settle(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        settle: SettleKind,
        rhs_shift: Option<&[f64]>,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "recompute::primal",
        };
        match settle {
            SettleKind::Standard => state.placement().settle_nonbasics()?,
            SettleKind::PreserveFree => state.placement().settle_nonbasics_preserving_free()?,
        }
        self.pass_over(scaling, state);

        self.rows.clear();
        self.rows.set_lost();
        let sides = state.partition().side_slice();
        let values = state.primal().values();
        let structurals = scaling.structurals() as usize;
        let rows = scaling.rows() as usize;
        let by_col = scaling.by_column();
        let compensated =
            scaling.width() == scale::Width::Wide || settle == SettleKind::PreserveFree;
        if compensated {
            self.comp.resize(rows, 0.0);
            self.comp.fill(0.0);
        }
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
                if compensated {
                    for (&row, &entry) in col_rows.iter().zip(col_vals) {
                        let slot = row.slot();
                        let sum = row_values.get_mut(slot).ok_or(missing)?;
                        let comp = self.comp.get_mut(slot).ok_or(missing)?;
                        neumaier_add(sum, comp, entry * times);
                    }
                } else {
                    for (&row, &entry) in col_rows.iter().zip(col_vals) {
                        *row_values.get_mut(row.slot()).ok_or(missing)? += entry * times;
                    }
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
                let term = (-1.0) * (-value);
                if compensated {
                    let sum = row_values.get_mut(row).ok_or(missing)?;
                    let comp = self.comp.get_mut(row).ok_or(missing)?;
                    neumaier_add(sum, comp, term);
                } else {
                    *row_values.get_mut(row).ok_or(missing)? += term;
                }
            }
        }
        if let Some(shifts) = rhs_shift {
            if shifts.len() < rows {
                return Err(missing);
            }
            for (row, &shift) in shifts.iter().take(rows).enumerate() {
                if shift != 0.0 {
                    if compensated {
                        let sum = row_values.get_mut(row).ok_or(missing)?;
                        let comp = self.comp.get_mut(row).ok_or(missing)?;
                        neumaier_add(sum, comp, shift);
                    } else {
                        *row_values.get_mut(row).ok_or(missing)? += shift;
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
        self.rows.tidy();

        inverse.ftran(&self.rows, &mut self.solved, route::Purpose::Primal)?;
        state.load_basics(&self.solved)?;
        state.settle_moved();
        Ok(())
    }

    /// `y = B⁻ᵀc_B` under the working costs and `d` from it.
    pub(crate) fn duals(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerance: f64,
    ) -> Result<Residual, session::InvariantError> {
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

    /// `y` and `d` under the working costs, then every nonbasic flipped to the bound its `d_j` selects.
    pub(crate) fn reprice(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<(), session::InvariantError> {
        self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
        self.flip_infeasible(state, tolerances)?;
        Ok(())
    }

    /// `‖[A −I] x‖∞` against the scale of `x` and `A`.
    pub(crate) fn primal_residual(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<Residual, session::InvariantError> {
        self.pass_over(scaling, state);
        let largest = self.accumulate_full_residual(scaling, state, 1.0)?;
        let rows = scaling.rows() as usize;
        let residual = self
            .rows
            .values()
            .iter()
            .take(rows)
            .fold(0.0, |residual, &value| Recompute::larger(residual, value));
        self.rows.clear();
        Ok(Residual::of(
            residual,
            tolerance * (1.0 + largest * scaling.largest()),
        ))
    }

    /// Applies bounded compensated iterative refinement (`r = -([A −I] x)`, `dx_B = B⁻¹ r`,
    /// `x_B += dx_B`) on the current clean factor so extreme-scale or borderline-conditioned
    /// vertices satisfy strict unscaled activity bounds without disturbing [`Recompute::primal`].
    pub(crate) fn refine_primals(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "recompute::refine_primals",
        };
        let rows = scaling.rows();
        let row_count = rows as usize;
        for _ in 0..6 {
            self.pass_over(scaling, state);
            let _largest = self.accumulate_full_residual(scaling, state, -1.0)?;
            let max_res = self
                .rows
                .values()
                .iter()
                .take(row_count)
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            if max_res == 0.0 || !max_res.is_finite() {
                self.rows.clear();
                break;
            }
            // Power-of-two scaling preserves every mantissa bit while preventing sub-`ZERO`
            // residuals and solution components on small-magnitude basic variables from being
            // dropped by `tidy` or sparse `ftran` before they update near-zero `x_B`.
            let max_exp = max_res.log2().floor().clamp(-120.0, 20.0) as i32;
            let shift = (10_i32.saturating_sub(max_exp)).clamp(0, 60);
            let scale = 2.0_f64.powi(shift);
            let inv_scale = 2.0_f64.powi(-shift);
            if shift > 0 {
                let row_values = self.rows.values_mut().get_mut(..row_count).ok_or(missing)?;
                for v in row_values {
                    if *v != 0.0 && v.is_finite() {
                        *v *= scale;
                    }
                }
            }
            self.rows.tidy();
            if self.rows.keys_slice().is_empty() {
                self.rows.clear();
                break;
            }
            inverse.ftran(&self.rows, &mut self.solved, route::Purpose::Primal)?;
            let mut changed = false;
            if self.solved.tracking() == scattered::Index::Lost {
                for slot in 0..rows {
                    let pos = slot::Position::from_slot(slot);
                    let dx = self.solved.value(pos).unwrap_or(0.0) * inv_scale;
                    if dx != 0.0 && dx.is_finite() {
                        let basic = state.partition().basic_at(pos)?;
                        let prev = state.primal().value(basic)?;
                        state.primal_mut().add(basic, dx)?;
                        if state.primal().value(basic)?.to_bits() != prev.to_bits() {
                            changed = true;
                        }
                    }
                }
            } else {
                for &pos in self.solved.keys_slice() {
                    let dx = self.solved.value(pos).unwrap_or(0.0) * inv_scale;
                    if dx != 0.0 && dx.is_finite() {
                        let basic = state.partition().basic_at(pos)?;
                        let prev = state.primal().value(basic)?;
                        state.primal_mut().add(basic, dx)?;
                        if state.primal().value(basic)?.to_bits() != prev.to_bits() {
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                self.rows.clear();
                break;
            }
        }
        self.rows.clear();
        Ok(())
    }

    fn accumulate_full_residual(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        sign: f64,
    ) -> Result<f64, session::InvariantError> {
        let missing = session::InvariantError {
            at: "recompute::primal_residual",
        };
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
        for col in 0..structurals {
            let value = *values.get(col).ok_or(missing)?;
            largest = Recompute::larger(largest, value);
            if value != 0.0 {
                let line = u32::try_from(col).map_err(|_| missing)?;
                let (col_rows, col_vals) = by_col.line_slices(line).ok_or(missing)?;
                if compensated {
                    for (&row, &entry) in col_rows.iter().zip(col_vals) {
                        let slot = row.slot();
                        let sum = row_values.get_mut(slot).ok_or(missing)?;
                        let comp = self.comp.get_mut(slot).ok_or(missing)?;
                        neumaier_add(sum, comp, sign * entry * value);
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
            largest = Recompute::larger(largest, value);
            if value != 0.0 {
                if compensated {
                    let sum = row_values.get_mut(row).ok_or(missing)?;
                    let comp = self.comp.get_mut(row).ok_or(missing)?;
                    neumaier_add(sum, comp, -sign * value);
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
        Ok(largest)
    }

    /// Basic-column primal consistency `‖B x_B - rhs‖∞` using the `rhs = -N x_N` held in
    /// `self.rows` by the immediately preceding `recompute::primal`. Falls back to full
    /// `primal_residual` if exceeded.
    fn basic_residual(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<Residual, session::InvariantError> {
        let missing = session::InvariantError {
            at: "recompute::basic_residual",
        };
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
        if row_values.len() < rows {
            return Err(missing);
        }
        let mut largest: f64 = 0.0;
        let mut touched: u64 = 0;
        for &var in state.partition().basic_slice() {
            let slot = var.slot();
            let value = *values.get(slot).ok_or(missing)?;
            largest = Recompute::larger(largest, value);
            if value != 0.0 {
                if slot < structurals {
                    let line = u32::try_from(slot).map_err(|_| missing)?;
                    let (col_rows, col_vals) = by_col.line_slices(line).ok_or(missing)?;
                    touched = touched.saturating_add(col_rows.len() as u64);
                    if compensated {
                        for (&row, &entry) in col_rows.iter().zip(col_vals) {
                            let row_slot = row.slot();
                            let sum = row_values.get_mut(row_slot).ok_or(missing)?;
                            let comp = self.comp.get_mut(row_slot).ok_or(missing)?;
                            neumaier_add(sum, comp, -(entry * value));
                        }
                    } else {
                        for (&row, &entry) in col_rows.iter().zip(col_vals) {
                            *row_values.get_mut(row.slot()).ok_or(missing)? -= entry * value;
                        }
                    }
                } else {
                    let row_slot = slot.saturating_sub(structurals);
                    touched = touched.saturating_add(1);
                    if compensated {
                        let sum = row_values.get_mut(row_slot).ok_or(missing)?;
                        let comp = self.comp.get_mut(row_slot).ok_or(missing)?;
                        neumaier_add(sum, comp, value);
                    } else {
                        *row_values.get_mut(row_slot).ok_or(missing)? += value;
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

        let residual = row_values
            .iter()
            .fold(0.0, |residual, &value| Recompute::larger(residual, value));
        self.rows.clear();
        self.charge(counter::Pass::over(
            u64::from(scaling.rows()).saturating_add(touched),
        ));
        Ok(Residual::of(
            residual,
            tolerance * 0.5 * (1.0 + largest * scaling.largest()),
        ))
    }

    /// `x`, `y` and `d` from scratch on a clean routine refactor: checks basic consistency against
    /// the held `rhs = -N x_N` first and falls back to full `[A -I]x` only if needed.
    pub(crate) fn check_routine(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<Health, session::InvariantError> {
        self.primal(inverse, scaling, state)?;
        let dual = self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
        if self.flip_infeasible(state, tolerances)? > 0 {
            self.primal(inverse, scaling, state)?;
        }

        let primal = match self.basic_residual(scaling, state, tolerances.acceptance.residual)? {
            Residual::Within => Residual::Within,
            Residual::Beyond => {
                self.primal_residual(scaling, state, tolerances.acceptance.residual)?
            }
        };
        let solve = self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
        Ok(Health::of(primal.and(dual), solve))
    }

    /// `x`, `y` and `d` from scratch, flipping what the fresh `d` left dual infeasible.
    pub(crate) fn check(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<Health, session::InvariantError> {
        self.check_inner(
            inverse,
            scaling,
            state,
            tolerances,
            NonbasicAdjust::FlipDualInfeasible,
        )
    }

    /// `x`, `y` and `d` from scratch without flipping any nonbasic bound assignment (for primal simplex).
    pub(crate) fn check_preserving_bounds(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<Health, session::InvariantError> {
        self.check_inner(
            inverse,
            scaling,
            state,
            tolerances,
            NonbasicAdjust::Preserve,
        )
    }

    fn check_inner(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
        adjust: NonbasicAdjust,
    ) -> Result<Health, session::InvariantError> {
        let settle = match adjust {
            NonbasicAdjust::FlipDualInfeasible => SettleKind::Standard,
            NonbasicAdjust::Preserve => SettleKind::PreserveFree,
        };
        self.primal_with_settle(inverse, scaling, state, settle, None)?;
        let dual = self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
        if adjust == NonbasicAdjust::FlipDualInfeasible
            && self.flip_infeasible(state, tolerances)? > 0
        {
            self.primal(inverse, scaling, state)?;
        }

        let primal = self.primal_residual(scaling, state, tolerances.acceptance.residual)?;
        let solve = self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
        Ok(Health::of(primal.and(dual), solve))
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
    ) -> Result<(Health, u32), session::InvariantError> {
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
    ) -> Result<Residual, session::InvariantError> {
        if inverse.tested() {
            return Ok(Residual::Within);
        }
        let missing = session::InvariantError {
            at: "recompute::solve_error",
        };
        let rows = state.partition().rows();
        let stride = rows.div_ceil(policy::SOLVE_ERROR_COLUMNS).max(1) as usize;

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

    /// `max(largest, |value|)`, except that a NaN wins: `f64::max` would drop it.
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

    /// Moves every nonbasic the current `d` leaves dual infeasible to the bound its sign selects;
    /// returns how many moved.
    fn flip_infeasible(
        &mut self,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<u32, session::InvariantError> {
        self.charge(counter::Pass::over(u64::from(state.partition().vars())));

        state
            .placement()
            .flip_infeasible(tolerances.numerical.feasibility.dual)
    }
}

/// What a from-scratch recomputation found: `x`, `y` and `d` solve their systems and the factor
/// solves the all-ones test, or only the test fails, or the residuals themselves fail.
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

/// Whether a recomputed quantity is within its tolerance of the system it claims to solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Residual {
    Within,
    Beyond,
}

impl Residual {
    /// A NaN compares false, so it lands beyond.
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

/// How far the iterate can be trusted without recomputing it, and what that makes the current solve
/// check. The check is fixed when a solve begins, from the standing it begins with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Trust {
    standing: Standing,
    check: Check,
    limit: u32,
}

impl Trust {
    pub(crate) fn new(limit: u32) -> Trust {
        Trust {
            standing: Standing::Unverified,
            check: Check::Every,
            limit,
        }
    }

    pub(crate) fn resume(&mut self, held: &Trust) {
        *self = *held;
    }

    pub(crate) fn begin(&mut self) {
        self.check = match self.standing {
            Standing::Verified(_) => Check::Guarded,
            Standing::Unverified | Standing::Priced => Check::Every,
        };
    }

    pub(crate) fn check(&self) -> Check {
        self.check
    }

    pub(crate) fn priced(&mut self) {
        self.standing = Standing::Priced;
    }

    pub(crate) fn standing(&self) -> Standing {
        self.standing
    }

    pub(crate) fn accept(&self) -> Accept {
        match self.check {
            Check::Guarded if !self.standing.due(self.limit) => Accept::Carry,
            Check::Guarded | Check::Every => Accept::Recheck,
        }
    }

    /// An incremental update of `x`, `y` or `d`: a pivot, or `x_B` following moved bounds.
    pub(crate) fn updated(&mut self) {
        self.standing = self.standing.updated();
    }

    pub(crate) fn distrust(&mut self) {
        self.standing = Standing::Unverified;
    }

    pub(crate) fn verified(&mut self, verified: basis::Verified) {
        self.standing = match verified {
            basis::Verified::Trusted(_) => Standing::Verified(Drift::NONE),
            basis::Verified::Carried => self.standing,
            basis::Verified::Trouble(_) | basis::Verified::Cancelled => Standing::Unverified,
        };
    }
}

/// How many incremental updates `x`, `y` and `d` have taken since they were last recomputed from
/// scratch and checked. Each adds the rounding of its solves, so a verified iterate is trusted only
/// for so many.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Drift(u32);

impl Drift {
    const NONE: Drift = Drift(0);

    pub(crate) fn reaches(self, limit: u32) -> bool {
        self.0 >= limit
    }

    fn updated(self) -> Drift {
        Drift(self.0.saturating_add(1))
    }
}

/// What an acceptance does with the iterate: carry it as the pivots left it, or recompute it from
/// scratch and check it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Accept {
    Carry,
    Recheck,
}

/// Which acceptances and routine refactorisations of a solve recompute and check `x`, `y` and `d`.
/// A solve that starts from a verified iterate carries it, checking only when the drift guard is
/// due; any other solve checks at every one, as a cold solve must.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Check {
    Every,
    Guarded,
}

/// How far the iterate can be trusted without recomputing it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Standing {
    /// Set by something the checks have not seen since: a new factor, a new basis, new costs, or
    /// numerical trouble. The next acceptance recomputes `x`, `y` and `d` and checks them.
    Unverified,
    /// `y` and `d` were freshly computed on the current factor under true costs (after an objective
    /// switch), so the next solve's prologue need not reprice them again; `x_B` and acceptance still
    /// run in full.
    Priced,
    /// Recomputed from scratch and checked, then carried by incremental updates.
    Verified(Drift),
}

impl Standing {
    fn updated(self) -> Standing {
        match self {
            Standing::Unverified | Standing::Priced => Standing::Unverified,
            Standing::Verified(drift) => Standing::Verified(drift.updated()),
        }
    }

    /// Whether an acceptance must recompute and check before it trusts the iterate.
    fn due(self, limit: u32) -> bool {
        match self {
            Standing::Unverified | Standing::Priced => true,
            Standing::Verified(drift) => drift.reaches(limit),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super as maintenance;
    use crate::basis::{inverse, recovery};
    use crate::index::Key as _;
    use crate::model::{builder, column, fixture, row};
    use crate::policy;
    use crate::scale;
    use crate::slot;
    use crate::state::{self, partition};

    #[test]
    fn save_reuses_unique_snapshot_and_isolates_shared_hold() {
        let mut p1 = partition::Partition::slack(3, 2);
        let mut p2 = p1.clone();
        p2.exchange(
            slot::Position::from_slot(0),
            slot::Var::from_slot(0),
            partition::Status::Lower,
        )
        .unwrap();

        let mut fb = maintenance::Fallback::Empty;
        fb.save(&p1, (&[1.0, 1.0], maintenance::WeightTag::Exact));
        let ptr_before = match &fb {
            maintenance::Fallback::Saved(arc) => Arc::as_ptr(arc),
            _ => panic!("expected saved"),
        };
        let change = recovery::Change::new(slot::Position::from_slot(0), slot::Var::from_slot(0));
        fb.changed(change);

        // Unshared: `save` reuses the same Arc allocation in place.
        fb.save(&p2, (&[2.0, 3.0], maintenance::WeightTag::Unweighed));
        let ptr_reused = match &fb {
            maintenance::Fallback::Saved(arc) => Arc::as_ptr(arc),
            _ => panic!("expected saved"),
        };
        assert_eq!(ptr_before, ptr_reused);

        // Shared (held): `save` allocates a fresh snapshot and leaves the held snapshot untouched.
        let held = fb.clone();
        p1.exchange(
            slot::Position::from_slot(1),
            slot::Var::from_slot(1),
            partition::Status::Upper,
        )
        .unwrap();
        fb.save(&p1, (&[1.0, 1.0], maintenance::WeightTag::Exact));
        let ptr_fresh = match &fb {
            maintenance::Fallback::Saved(arc) => Arc::as_ptr(arc),
            _ => panic!("expected saved"),
        };
        assert_ne!(ptr_reused, ptr_fresh);
        assert_ne!(fb, held);
    }

    #[test]
    fn neumaier_rhs_preserves_unit_term_alongside_steered_magnitude() {
        // Row: x0 + x1 + x2 - s = 0 with x0, x2 near ±2^53 and x1 in [3, 10].
        // After wide column/row scaling (x0, x2 ~ 2^45 in row equation vs x1 = 3 * 2^-8),
        // plain f64 summation loses 3 * 2^-8 below 2^45's ULP (2^-7), while Neumaier
        // compensated summation preserves the exact model slack s = 3.0.
        let big = (1_i64 << 53) - 100;
        let mut b = builder::Builder::new();
        let x0 = b
            .column(column::Bounds::new(big, big + 100).unwrap())
            .unwrap();
        let x1 = b.column(column::Bounds::new(3, 10).unwrap()).unwrap();
        let x2 = b
            .column(column::Bounds::new(-big, -big + 100).unwrap())
            .unwrap();
        b.row(
            fixture::terms([(x0, 1), (x1, 1), (x2, 1)]),
            row::Range::AtLeast(-100),
        )
        .unwrap();
        let (b, _) = b.objective(fixture::terms([(x1, 1)])).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        let mut inverse = inverse::Inverse::new(&scaling, policy::SimplexPolicy::default());
        inverse.refactor(&mut state, &scaling, None).unwrap();

        let mut recompute = maintenance::Recompute::new(model.rows());
        recompute
            .primal(&mut inverse, &scaling, &mut state)
            .unwrap();
        let row0 = slot::Row::from_slot(0);
        let s_var = scaling.logical_of(row0).unwrap();
        let s_model = state.primal().value(s_var).unwrap()
            * scale::Scaling::power(scaling.exponent(row0).unwrap());
        assert!(
            (s_model - 3.0).abs() < 1e-6,
            "expected compensated basic slack == 3.0, got {s_model}"
        );
        assert_eq!(
            recompute.primal_residual(&scaling, &state, 1e-9).unwrap(),
            maintenance::Residual::Within
        );
    }

    #[test]
    fn refine_primals_recovers_sub_zero_threshold_violation_on_near_zero_basic() {
        // Construct x in [-1, 1], row 1e9 * s? Wait: construct a well-scaled narrow matrix where
        // exact x_1 = 0, x_0 = 1/3, or RHS leaves s0 = -1.0e-15 (below policy::ZERO = 1e-14)
        // when state.primal() has 0.0 for s0 via cancellation: scaling column by 1e15 or exact FTRAN.
        let mut b = builder::Builder::new();
        let x0 = b.column(column::Bounds::new(0, 1000).unwrap()).unwrap();
        let x1 = b.column(column::Bounds::new(0, 1000).unwrap()).unwrap();
        let r0 = b
            .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtLeast(0))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, 1), (x1, 1)])).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        let mut inverse = inverse::Inverse::new(&scaling, policy::SimplexPolicy::default());
        inverse.refactor(&mut state, &scaling, None).unwrap();

        let row0: slot::Row = r0.into();
        let s_var = scaling.logical_of(row0).unwrap();
        let x0_var: slot::Var = x0.into();
        let x1_var: slot::Var = x1.into();
        // Set x0 + x1 = -1e-15 * s_coeff via fractional nonbasic x0 slightly below 0 + x1 canceling:
        // Use x0 = 1.0 - 1.0e-15, x1 = -1.0 (in model/scaled units since coeff=1), and wrong s = 0.0.
        state.primal_mut().set(x0_var, 1.0 - 1.0e-15).unwrap();
        state.primal_mut().set(x1_var, -1.0).unwrap();
        state.primal_mut().set(s_var, 0.0).unwrap();

        let mut recompute = maintenance::Recompute::new(model.rows());
        recompute
            .refine_primals(&mut inverse, &scaling, &mut state)
            .unwrap();
        let refined = state.primal().value(s_var).unwrap();
        assert!(
            refined < -5.0e-16,
            "power-of-2 scaled refine_primals must recover sub-1e-14 residual onto near-zero basic var, got {refined:.3e}"
        );
    }
}
