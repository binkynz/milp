//! Exact integer LP dualization for canonical non-ranged LPs with zero-or-unbounded variable
//! domains (`[0, +inf)`, `(-inf, 0]`, `(-inf, +inf)`, `[0, 0]`).
//!
//! Primal (oriented for minimization with `c = min_var_obj`, `offset = min_obj_offset`):
//!   `min c^T x + offset` subject to `l_r <= A x <= u_r`, `l_c <= x <= u_c`.
//!
//! Exact dual (`sense = Maximize`):
//!   `max b^T y + offset` subject to transposed constraints on `A^T y` against `c`.
//!
//! When solved, the dual model's primal vector `y` is the original model's minimization-oriented
//! dual multiplier vector, and the negated minimization-oriented dual vector `-z` of the dual
//! model is the original model's primal solution.

use milp_core::clock::{CounterFamily, Ops, RunControl, StopKind};
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, Endpoint, Interval, ObjSense};
use milp_core::index::{BitSet, IndexVec, TableKind};

use super::postsolve::{DualizedPostsolve, Postsolve};
use super::{
    Orientation, PresolveResult, PresolvedLp, PrimalDualPair, RawFarkas, RawRay, RawSolution,
};
use crate::cert::{CertScalar, CertValue};
use crate::error::{CertError, Error};
use crate::lp::Model;
use crate::policy::{Method, Policy};

/// Exact dual formulation paired with its implied original primal dimensions for uncrushing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DualizedModel {
    model: Model,
}

impl DualizedModel {
    /// Exact dual LP model oriented with [`ObjSense::Maximize`].
    ///
    /// Its objective equals the original primal model's minimization-oriented objective, so for
    /// [`ObjSense::Maximize`] primals the dual objective coefficients and `obj_offset` are negated
    /// relative to the original sense.
    #[must_use]
    pub(crate) const fn model(&self) -> &Model {
        &self.model
    }

    /// Structural variable count of the original primal model.
    #[must_use]
    pub(crate) fn orig_var_count(&self) -> usize {
        self.model.row_count()
    }

    /// Constraint row count of the original primal model.
    #[must_use]
    pub(crate) fn orig_row_count(&self) -> usize {
        self.model.var_count()
    }

    /// Selects primal or dual presolve orientation while metering structural scans on `control`.
    pub(crate) fn select_orientation(
        model: &Model,
        policy: &Policy,
        control: &mut RunControl<'_>,
    ) -> Result<Orientation, Error> {
        let mut builder = DualBuilder::metered(model, control);
        if !builder.can_dualize()? {
            return Ok(Orientation::Primal);
        }
        let method = policy.method();
        if matches!(method, Method::Primal | Method::Dual) {
            return Ok(
                if model.row_count() >= model.var_count().saturating_mul(4) {
                    Orientation::Dualized
                } else {
                    Orientation::Primal
                },
            );
        }
        let s_ata = builder.clique_cost(
            model
                .all_row_bounds()
                .keys()
                .map(|r| model.row(r).map_or(0, |(cols, _)| cols.len())),
        )?;
        let s_aat = builder.clique_cost(
            model
                .all_var_bounds()
                .keys()
                .map(|c| model.col(c).map_or(0, |(rows, _)| rows.len())),
        )?;
        let dualize = match method {
            Method::Barrier => s_ata < s_aat,
            Method::Auto => {
                model.row_count() >= model.var_count().saturating_mul(4) && s_ata <= s_aat
            }
            Method::Primal | Method::Dual => false,
        };
        Ok(if dualize {
            Orientation::Dualized
        } else {
            Orientation::Primal
        })
    }

    /// Attempts unmetered exact zero-slack integer dualization of `model`.
    ///
    /// Returns `Ok(None)` when `model` contains ranged rows (`lo < hi`, both finite) or nonzero
    /// finite variable bounds.
    /// # Errors
    /// Propagates capacity or dimension errors from model construction.
    #[cfg(test)]
    pub(crate) fn try_build(model: &Model) -> Result<Option<Self>, Error> {
        match DualBuilder::unmetered(model).build()? {
            DualBuild::Built(dualized) => Ok(Some(*dualized)),
            DualBuild::Unsupported => Ok(None),
            DualBuild::Stopped(_) => Err(Error::DimensionMismatch),
        }
    }

    /// Attempts metered exact zero-slack integer dualization of `model`.
    pub(super) fn build_metered(
        model: &Model,
        control: &mut RunControl<'_>,
    ) -> Result<DualBuild, Error> {
        DualBuilder::metered(model, control).build()
    }

    /// Maps an exact `(primal, min-oriented dual)` solution of `self.model` back to the original
    /// primal model's `(primal, min-oriented dual)` vectors.
    #[cfg(test)]
    pub(crate) fn uncrush_primal_dual<S: CertScalar>(
        &self,
        dual_primal: &IndexVec<LpCol, S>,
        dual_dual: &IndexVec<LpRow, S>,
    ) -> Result<PrimalDualPair<S>, Error> {
        Self::uncrush_primal_dual_with(
            self.orig_var_count(),
            self.orig_row_count(),
            dual_primal,
            dual_dual,
            |z| z.checked_neg().ok_or(Error::ExactOverflow),
        )
    }

    /// Maps a sparse unbounded recession ray of `self.model` (`Maximize` sense) to a sparse
    /// Farkas dual ray for the original primal model.
    pub(crate) fn uncrush_farkas<S: CertScalar>(
        &self,
        dual_ray: &[(LpCol, S)],
    ) -> Result<Vec<(LpRow, S)>, Error> {
        Self::uncrush_farkas_pairs(self.orig_row_count(), dual_ray, S::is_zero)
    }

    pub(super) fn presolve(
        self,
        model: &Model,
        control: &mut RunControl<'_>,
    ) -> Result<PresolveResult, Error> {
        match super::PresolveResult::run_primal(self.model(), control)? {
            PresolveResult::Reduced(lp) => {
                let mut stats = lp.stats;
                stats.orig_vars = model.var_count();
                stats.orig_rows = model.row_count();
                let postsolve = match lp.postsolve {
                    Postsolve::Primal(inner) => {
                        Postsolve::Dualized(Box::new(DualizedPostsolve::new(inner, self)))
                    }
                    Postsolve::Dualized(_) => return Err(Error::DimensionMismatch),
                };
                Ok(PresolveResult::Reduced(Box::new(PresolvedLp {
                    model: lp.model,
                    postsolve,
                    stats,
                })))
            }
            PresolveResult::Solved(raw) => {
                Ok(PresolveResult::Solved(self.uncrush_raw_solution(&raw)?))
            }
            PresolveResult::Unbounded(ray) => {
                Ok(PresolveResult::Infeasible(self.uncrush_raw_farkas(&ray)?))
            }
            // Dual infeasibility allows either primal unboundedness or infeasibility.
            PresolveResult::Infeasible(_) => super::PresolveResult::run_primal(model, control),
            PresolveResult::Stopped(kind) => Ok(PresolveResult::Stopped(kind)),
        }
    }

    pub(super) fn uncrush_raw_solution(&self, raw: &RawSolution) -> Result<RawSolution, Error> {
        let (primal, dual) = Self::uncrush_primal_dual_with(
            self.orig_var_count(),
            self.orig_row_count(),
            &raw.primal,
            &raw.dual,
            |z| z.checked_neg().ok_or(Error::ExactOverflow),
        )?;
        Ok(RawSolution { primal, dual })
    }

    pub(super) fn uncrush_raw_farkas(&self, raw: &RawRay) -> Result<RawFarkas, Error> {
        let dual_ray =
            Self::uncrush_farkas_pairs(self.orig_row_count(), &raw.ray, CertValue::is_zero)?;
        Ok(RawFarkas { dual_ray })
    }

    pub(super) fn uncrush_primal_dual_with<T: Clone>(
        orig_var_count: usize,
        orig_row_count: usize,
        dual_primal: &IndexVec<LpCol, T>,
        dual_dual: &IndexVec<LpRow, T>,
        negate: impl Fn(&T) -> Result<T, Error>,
    ) -> Result<PrimalDualPair<T>, Error> {
        if dual_primal.len() != orig_row_count || dual_dual.len() != orig_var_count {
            return Err(Error::DimensionMismatch);
        }
        let mut orig_primal = IndexVec::with_capacity(orig_var_count);
        for (_, z) in dual_dual.iter() {
            let _ = orig_primal.push(negate(z)?)?;
        }
        let mut orig_dual = IndexVec::with_capacity(orig_row_count);
        for (_, y) in dual_primal.iter() {
            let _ = orig_dual.push(y.clone())?;
        }
        Ok((orig_primal, orig_dual))
    }

    fn uncrush_farkas_pairs<T: Clone>(
        orig_row_count: usize,
        dual_ray: &[(LpCol, T)],
        is_zero: impl Fn(&T) -> bool,
    ) -> Result<Vec<(LpRow, T)>, Error> {
        let row_u32 = TableKind::Rows.check_u32(orig_row_count)?;
        let mut seen = BitSet::new(row_u32);
        let mut out = Vec::with_capacity(dual_ray.len());
        for (dual_col, val) in dual_ray {
            if dual_col.index() >= orig_row_count {
                return Err(Error::DimensionMismatch);
            }
            let orig_row = LpRow::new(dual_col.get());
            if !seen.insert(orig_row) {
                return Err(Error::InvalidCertificate(CertError::DuplicateRow));
            }
            if !is_zero(val) {
                out.push((orig_row, val.clone()));
            }
        }
        Ok(out)
    }
}

pub(super) enum DualBuild {
    Built(Box<DualizedModel>),
    Unsupported,
    Stopped(StopKind),
}

struct ScanMeter<'a, 'b> {
    control: Option<&'a mut RunControl<'b>>,
    pending: u64,
}

impl<'a, 'b> ScanMeter<'a, 'b> {
    fn new(control: Option<&'a mut RunControl<'b>>) -> Self {
        Self {
            control,
            pending: 0,
        }
    }

    fn tick(&mut self, ops: u64) -> Option<StopKind> {
        self.pending = self.pending.saturating_add(ops);
        if self.pending >= 1024 {
            return self.flush();
        }
        None
    }

    fn flush(&mut self) -> Option<StopKind> {
        if self.pending == 0 {
            return None;
        }
        let charge = self.pending;
        self.pending = 0;
        let ctrl = self.control.as_deref_mut()?;
        if let Some(stop) = ctrl.check_stop() {
            return Some(stop);
        }
        let _ = ctrl.record(CounterFamily::Scan, Ops::new(charge));
        None
    }

    fn step_now(&mut self, ops: u64) -> Option<StopKind> {
        let ctrl = self.control.as_deref_mut()?;
        if let Some(stop) = ctrl.check_stop() {
            return Some(stop);
        }
        let _ = ctrl.record(CounterFamily::Scan, Ops::new(ops));
        None
    }
}

struct DualBuilder<'a, 'b> {
    model: &'a Model,
    meter: ScanMeter<'a, 'b>,
}

impl<'a, 'b> DualBuilder<'a, 'b> {
    fn metered(model: &'a Model, control: &'a mut RunControl<'b>) -> Self {
        Self {
            model,
            meter: ScanMeter::new(Some(control)),
        }
    }

    #[cfg(test)]
    fn unmetered(model: &'a Model) -> Self {
        Self {
            model,
            meter: ScanMeter::new(None),
        }
    }

    fn can_dualize(&mut self) -> Result<bool, Error> {
        if self.model.row_count() == 0 || self.model.var_count() == 0 {
            return Ok(false);
        }
        for row in self.model.all_row_bounds().keys() {
            if let Some(stop) = self.meter.tick(1) {
                return Err(Error::LimitReached(stop));
            }
            let Some(iv) = self.model.row_bounds(row) else {
                if let Some(stop) = self.meter.flush() {
                    return Err(Error::LimitReached(stop));
                }
                return Ok(false);
            };
            if Self::dual_var_spec(iv).is_none() {
                if let Some(stop) = self.meter.flush() {
                    return Err(Error::LimitReached(stop));
                }
                return Ok(false);
            }
        }
        for col in self.model.all_var_bounds().keys() {
            if let Some(stop) = self.meter.tick(1) {
                return Err(Error::LimitReached(stop));
            }
            let Some(iv) = self.model.var_bounds(col) else {
                if let Some(stop) = self.meter.flush() {
                    return Err(Error::LimitReached(stop));
                }
                return Ok(false);
            };
            if Self::dual_row_spec(iv, Coeff::ZERO).is_none() {
                if let Some(stop) = self.meter.flush() {
                    return Err(Error::LimitReached(stop));
                }
                return Ok(false);
            }
        }
        if let Some(stop) = self.meter.flush() {
            return Err(Error::LimitReached(stop));
        }
        Ok(true)
    }

    fn clique_cost(&mut self, degrees: impl Iterator<Item = usize>) -> Result<u128, Error> {
        let mut acc = 0_u128;
        for d in degrees {
            if let Some(stop) = self.meter.tick(1) {
                return Err(Error::LimitReached(stop));
            }
            let d128 = d as u128;
            let term = d128.saturating_mul(d128.saturating_sub(1)) / 2;
            acc = acc.saturating_add(term);
        }
        if let Some(stop) = self.meter.flush() {
            return Err(Error::LimitReached(stop));
        }
        Ok(acc)
    }

    fn build(&mut self) -> Result<DualBuild, Error> {
        let orig_row_count = self.model.row_count();
        let mut builder = Model::builder().with_sense(ObjSense::Maximize);
        builder.set_obj_offset_coeff(self.model.min_obj_offset());

        // Original rows become dual variables.
        let mut dual_cols = Vec::with_capacity(orig_row_count);
        for row in self.model.all_row_bounds().keys() {
            if let Some(stop) = self.meter.step_now(1) {
                return Ok(DualBuild::Stopped(stop));
            }
            let iv = self.model.row_bounds(row).ok_or(Error::DimensionMismatch)?;
            let Some((dual_bounds, dual_obj)) = Self::dual_var_spec(iv) else {
                return Ok(DualBuild::Unsupported);
            };
            dual_cols.push(builder.add_var_coeff(dual_bounds, dual_obj)?);
        }

        // Original columns become dual constraints with exact transposed entries.
        for col in self.model.all_var_bounds().keys() {
            if let Some(stop) = self.meter.step_now(1) {
                return Ok(DualBuild::Stopped(stop));
            }
            let iv = self.model.var_bounds(col).ok_or(Error::DimensionMismatch)?;
            let raw_c = self.model.obj_coeff(col).ok_or(Error::DimensionMismatch)?;
            let min_c = match self.model.sense() {
                ObjSense::Minimize => raw_c,
                ObjSense::Maximize => -raw_c,
            };
            let Some(dual_row_bounds) = Self::dual_row_spec(iv, min_c) else {
                return Ok(DualBuild::Unsupported);
            };
            let (rows, coeffs) = self.model.col(col).ok_or(Error::DimensionMismatch)?;
            let mut entries = Vec::with_capacity(rows.len());
            for (&orig_row, &coeff) in rows.iter().zip(coeffs) {
                if let Some(stop) = self.meter.step_now(1) {
                    return Ok(DualBuild::Stopped(stop));
                }
                if !coeff.is_zero() {
                    let dual_col = *dual_cols
                        .get(orig_row.index())
                        .ok_or(Error::DimensionMismatch)?;
                    entries.push((dual_col, coeff));
                }
            }
            let _ = builder.add_row_entries_coeff(dual_row_bounds, &entries)?;
        }

        Ok(DualBuild::Built(Box::new(DualizedModel {
            model: builder.build()?,
        })))
    }

    fn dual_var_spec(row_iv: Interval<Coeff>) -> Option<(Interval<Coeff>, Coeff)> {
        match (*row_iv.lower(), *row_iv.upper()) {
            (Endpoint::Finite(b), Endpoint::Unbounded) => {
                Some((Interval::at_least(Coeff::ZERO), b))
            }
            (Endpoint::Unbounded, Endpoint::Finite(b)) => Some((Interval::at_most(Coeff::ZERO), b)),
            (Endpoint::Finite(l), Endpoint::Finite(u)) if l.get() == u.get() => {
                Some((Interval::unbounded(), l))
            }
            (Endpoint::Unbounded, Endpoint::Unbounded) => {
                Some((Interval::point(Coeff::ZERO), Coeff::ZERO))
            }
            // Ranged rows require auxiliary dual slack variables; defer to primal presolve.
            (Endpoint::Finite(_), Endpoint::Finite(_)) => None,
        }
    }

    fn dual_row_spec(var_iv: Interval<Coeff>, min_c: Coeff) -> Option<Interval<Coeff>> {
        match (*var_iv.lower(), *var_iv.upper()) {
            (Endpoint::Finite(l), Endpoint::Unbounded) if l.is_zero() => {
                Some(Interval::at_most(min_c))
            }
            (Endpoint::Unbounded, Endpoint::Finite(u)) if u.is_zero() => {
                Some(Interval::at_least(min_c))
            }
            (Endpoint::Unbounded, Endpoint::Unbounded) => Some(Interval::point(min_c)),
            (Endpoint::Finite(l), Endpoint::Finite(u)) if l.is_zero() && u.is_zero() => {
                Some(Interval::unbounded())
            }
            _ => None,
        }
    }
}
