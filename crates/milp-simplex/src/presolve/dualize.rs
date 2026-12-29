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

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::{BitSet, IndexVec};

use super::{
    Orientation, PresolveResult, PresolvedLp, PrimalDualPair, RawFarkas, RawRay, RawSolution,
};
use crate::cert::{CertScalar, CertValue};
use crate::lp::Model;
use crate::types::{Coeff, Error, LpCol, LpRow, Policy, RunControl, SolveStrategy, StopKind};

/// Exact dual formulation paired with its implied original primal dimensions for uncrushing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DualizedModel {
    model: Model,
}

impl DualizedModel {
    /// Exact dual LP model oriented with [`ObjSense::Maximize`].
    ///
    /// Its objective equals the original primal model's minimization-oriented objective, so for
    /// [`ObjSense::Maximize`] primals the dual objective coefficients and `obj_offset` are negated
    /// relative to the original sense.
    #[must_use]
    pub const fn model(&self) -> &Model {
        &self.model
    }

    /// Structural variable count of the original primal model.
    #[must_use]
    pub fn orig_var_count(&self) -> usize {
        self.model.row_count()
    }

    /// Constraint row count of the original primal model.
    #[must_use]
    pub fn orig_row_count(&self) -> usize {
        self.model.var_count()
    }

    /// Maps an exact `(primal, min-oriented dual)` solution of `self.model` back to the original
    /// primal model's `(primal, min-oriented dual)` vectors.
    pub(crate) fn uncrush_primal_dual<S: CertScalar>(
        &self,
        dual_primal: &IndexVec<LpCol, S>,
        dual_dual: &IndexVec<LpRow, S>,
    ) -> Result<PrimalDualPair<S>, Error> {
        uncrush_primal_dual_with(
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
        uncrush_farkas_pairs(self.orig_row_count(), dual_ray, S::is_zero)
    }

    pub(super) fn uncrush_raw_solution(&self, raw: &RawSolution) -> Result<RawSolution, Error> {
        let (primal, dual) = uncrush_primal_dual_with(
            self.orig_var_count(),
            self.orig_row_count(),
            &raw.primal,
            &raw.dual,
            |z| z.checked_neg().ok_or(Error::ExactOverflow),
        )?;
        Ok(RawSolution { primal, dual })
    }

    pub(super) fn uncrush_raw_farkas(&self, raw: &RawRay) -> Result<RawFarkas, Error> {
        let dual_ray = uncrush_farkas_pairs(self.orig_row_count(), &raw.ray, CertValue::is_zero)?;
        Ok(RawFarkas { dual_ray })
    }
}

pub(super) enum DualBuild {
    Built(Box<DualizedModel>),
    Unsupported,
    Stopped(StopKind),
}

fn uncrush_primal_dual_with<T: Clone>(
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
    let row_u32 = crate::types::checked_u32(orig_row_count, milp_core::index::TableKind::Rows)?;
    let mut seen = BitSet::new(row_u32);
    let mut out = Vec::with_capacity(dual_ray.len());
    for (dual_col, val) in dual_ray {
        if dual_col.index() >= orig_row_count {
            return Err(Error::DimensionMismatch);
        }
        let orig_row = LpRow::new(dual_col.get());
        if !seen.insert(orig_row) {
            return Err(Error::InvalidCertificate(
                crate::types::CertError::DuplicateRow,
            ));
        }
        if !is_zero(val) {
            out.push((orig_row, val.clone()));
        }
    }
    Ok(out)
}

fn meter_step(control: &mut Option<&mut RunControl<'_>>, ops: u64) -> Option<StopKind> {
    let ctrl = control.as_deref_mut()?;
    if let Some(stop) = ctrl.check_stop() {
        return Some(stop);
    }
    let _ = ctrl.record(CounterFamily::Scan, Ops::new(ops));
    None
}

/// Returns `true` when `model` satisfies the zero-slack exact dualization preconditions.
fn can_dualize(model: &Model, control: &mut Option<&mut RunControl<'_>>) -> Result<bool, Error> {
    if model.row_count() == 0 || model.var_count() == 0 {
        return Ok(false);
    }
    let mut ops = 0_u64;
    let flush = |pending: &mut u64, ctrl: &mut Option<&mut RunControl<'_>>| -> Result<(), Error> {
        if *pending > 0 {
            let charge = *pending;
            *pending = 0;
            if let Some(stop) = meter_step(ctrl, charge) {
                return Err(Error::LimitReached(stop));
            }
        }
        Ok(())
    };
    for row in model.all_row_bounds().keys() {
        ops = ops.saturating_add(1);
        if ops >= 1024 {
            flush(&mut ops, control)?;
        }
        let Some(iv) = model.row_bounds(row) else {
            flush(&mut ops, control)?;
            return Ok(false);
        };
        if matches!(
            (*iv.lower(), *iv.upper()),
            (Endpoint::Finite(l), Endpoint::Finite(u)) if l != u
        ) {
            flush(&mut ops, control)?;
            return Ok(false);
        }
    }
    for col in model.all_var_bounds().keys() {
        ops = ops.saturating_add(1);
        if ops >= 1024 {
            flush(&mut ops, control)?;
        }
        let Some(iv) = model.var_bounds(col) else {
            flush(&mut ops, control)?;
            return Ok(false);
        };
        let ok = match (*iv.lower(), *iv.upper()) {
            (Endpoint::Finite(l), Endpoint::Unbounded) => l.is_zero(),
            (Endpoint::Unbounded, Endpoint::Finite(u)) => u.is_zero(),
            (Endpoint::Unbounded, Endpoint::Unbounded) => true,
            (Endpoint::Finite(l), Endpoint::Finite(u)) => l.is_zero() && u.is_zero(),
        };
        if !ok {
            flush(&mut ops, control)?;
            return Ok(false);
        }
    }
    flush(&mut ops, control)?;
    Ok(true)
}

/// Normal-equation clique cost `sum d*(d-1)/2` over an iterator of line degrees.
fn clique_cost_metered(
    degrees: impl Iterator<Item = usize>,
    control: &mut Option<&mut RunControl<'_>>,
) -> Result<u128, Error> {
    let mut acc = 0_u128;
    let mut ops = 0_u64;
    for d in degrees {
        ops = ops.saturating_add(1);
        if ops >= 1024 {
            if let Some(stop) = meter_step(control, ops) {
                return Err(Error::LimitReached(stop));
            }
            ops = 0;
        }
        let d128 = d as u128;
        let term = d128.saturating_mul(d128.saturating_sub(1)) / 2;
        acc = acc.saturating_add(term);
    }
    if ops > 0
        && let Some(stop) = meter_step(control, ops)
    {
        return Err(Error::LimitReached(stop));
    }
    Ok(acc)
}

fn select_orientation_inner(
    model: &Model,
    policy: &Policy,
    control: &mut Option<&mut RunControl<'_>>,
) -> Result<Orientation, Error> {
    if !can_dualize(model, control)? {
        return Ok(Orientation::Primal);
    }
    let strategy = policy.strategy();
    if matches!(strategy, SolveStrategy::Simplex) {
        return Ok(
            if model.row_count() >= model.var_count().saturating_mul(4) {
                Orientation::Dualized
            } else {
                Orientation::Primal
            },
        );
    }
    let s_ata = clique_cost_metered(
        model
            .all_row_bounds()
            .keys()
            .map(|r| model.row(r).map_or(0, |(cols, _)| cols.len())),
        control,
    )?;
    let s_aat = clique_cost_metered(
        model
            .all_var_bounds()
            .keys()
            .map(|c| model.col(c).map_or(0, |(rows, _)| rows.len())),
        control,
    )?;
    let dualize = match strategy {
        SolveStrategy::Barrier => s_ata < s_aat,
        SolveStrategy::Auto => {
            model.row_count() >= model.var_count().saturating_mul(4) && s_ata <= s_aat
        }
        SolveStrategy::Simplex => false,
    };
    Ok(if dualize {
        Orientation::Dualized
    } else {
        Orientation::Primal
    })
}

/// Selects primal or dual presolve orientation while metering structural scans on `control`.
#[expect(
    clippy::redundant_pub_crate,
    reason = "re-exported as pub(crate) from crate::presolve"
)]
pub(crate) fn select_orientation_metered(
    model: &Model,
    policy: &Policy,
    control: &mut RunControl<'_>,
) -> Result<Orientation, Error> {
    select_orientation_inner(model, policy, &mut Some(control))
}

/// Selects primal or dual presolve orientation using scale-free structural cost rules.
#[cfg_attr(not(test), expect(dead_code, reason = "used by orientation tests"))]
#[expect(
    clippy::redundant_pub_crate,
    reason = "re-exported as pub(crate) from crate::presolve"
)]
pub(crate) fn select_orientation(model: &Model, policy: &Policy) -> Result<Orientation, Error> {
    select_orientation_inner(model, policy, &mut None)
}

/// Attempts exact zero-slack integer dualization of `model`.
///
/// Returns `Ok(None)` when `model` contains ranged rows (`lo < hi`, both finite) or nonzero
/// finite variable bounds.
/// # Errors
/// Propagates capacity or dimension errors from model construction.
pub fn try_dualize_model(model: &Model) -> Result<Option<DualizedModel>, Error> {
    match build_dual_model_inner(model, None)? {
        DualBuild::Built(dualized) => Ok(Some(*dualized)),
        DualBuild::Unsupported => Ok(None),
        DualBuild::Stopped(_) => Err(Error::InvalidModel(
            crate::types::ModelError::DualizationStopped,
        )),
    }
}

pub(super) fn build_dual_model_metered(
    model: &Model,
    control: &mut RunControl<'_>,
) -> Result<DualBuild, Error> {
    build_dual_model_inner(model, Some(control))
}

fn build_dual_model_inner(
    model: &Model,
    mut control: Option<&mut RunControl<'_>>,
) -> Result<DualBuild, Error> {
    let orig_row_count = model.row_count();
    let mut builder = Model::builder().with_sense(ObjSense::Maximize);
    builder.set_obj_offset_coeff(model.min_obj_offset());

    // Original rows become dual variables.
    let mut dual_cols = Vec::with_capacity(orig_row_count);
    for row in model.all_row_bounds().keys() {
        if let Some(stop) = meter_step(&mut control, 1) {
            return Ok(DualBuild::Stopped(stop));
        }
        let iv = model.row_bounds(row).ok_or(Error::DimensionMismatch)?;
        let Some((dual_bounds, dual_obj)) = dual_var_spec(iv)? else {
            return Ok(DualBuild::Unsupported);
        };
        dual_cols.push(builder.add_var_coeff(dual_bounds, dual_obj)?);
    }

    // Original columns become dual constraints with exact transposed entries.
    for col in model.all_var_bounds().keys() {
        if let Some(stop) = meter_step(&mut control, 1) {
            return Ok(DualBuild::Stopped(stop));
        }
        let iv = model.var_bounds(col).ok_or(Error::DimensionMismatch)?;
        let raw_c = model.obj_coeff(col).ok_or(Error::DimensionMismatch)?;
        let min_c = match model.sense() {
            ObjSense::Minimize => raw_c,
            ObjSense::Maximize => -raw_c,
        };
        let Some(dual_row_bounds) = dual_row_spec(iv, min_c)? else {
            return Ok(DualBuild::Unsupported);
        };
        let (rows, coeffs) = model.col(col).ok_or(Error::DimensionMismatch)?;
        let mut entries = Vec::with_capacity(rows.len());
        for (&orig_row, &coeff) in rows.iter().zip(coeffs) {
            if let Some(stop) = meter_step(&mut control, 1) {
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

fn half_bounded(lower: Endpoint<Coeff>, upper: Endpoint<Coeff>) -> Result<Interval<Coeff>, Error> {
    Interval::new(lower, upper)
        .map_err(|_| Error::InvalidBound(crate::types::BoundError::InvalidHalfBounded))
}

fn dual_var_spec(row_iv: Interval<Coeff>) -> Result<Option<(Interval<Coeff>, Coeff)>, Error> {
    match (*row_iv.lower(), *row_iv.upper()) {
        (Endpoint::Finite(b), Endpoint::Unbounded) => Ok(Some((
            half_bounded(Endpoint::Finite(Coeff::ZERO), Endpoint::Unbounded)?,
            b,
        ))),
        (Endpoint::Unbounded, Endpoint::Finite(b)) => Ok(Some((
            half_bounded(Endpoint::Unbounded, Endpoint::Finite(Coeff::ZERO))?,
            b,
        ))),
        (Endpoint::Finite(l), Endpoint::Finite(u)) if l == u => {
            Ok(Some((Interval::unbounded(), l)))
        }
        (Endpoint::Unbounded, Endpoint::Unbounded) => {
            Ok(Some((Interval::point(Coeff::ZERO), Coeff::ZERO)))
        }
        // Ranged rows require auxiliary dual slack variables; defer to primal presolve.
        (Endpoint::Finite(_), Endpoint::Finite(_)) => Ok(None),
    }
}

fn dual_row_spec(var_iv: Interval<Coeff>, min_c: Coeff) -> Result<Option<Interval<Coeff>>, Error> {
    match (*var_iv.lower(), *var_iv.upper()) {
        (Endpoint::Finite(l), Endpoint::Unbounded) if l.is_zero() => Ok(Some(half_bounded(
            Endpoint::Unbounded,
            Endpoint::Finite(min_c),
        )?)),
        (Endpoint::Unbounded, Endpoint::Finite(u)) if u.is_zero() => Ok(Some(half_bounded(
            Endpoint::Finite(min_c),
            Endpoint::Unbounded,
        )?)),
        (Endpoint::Unbounded, Endpoint::Unbounded) => Ok(Some(Interval::point(min_c))),
        (Endpoint::Finite(l), Endpoint::Finite(u)) if l.is_zero() && u.is_zero() => {
            Ok(Some(Interval::unbounded()))
        }
        _ => Ok(None),
    }
}

pub(super) fn presolve_dualized(
    model: &Model,
    dualized: DualizedModel,
    control: &mut RunControl<'_>,
) -> Result<PresolveResult, Error> {
    match super::presolve_primal(dualized.model(), control)? {
        PresolveResult::Reduced(lp) => {
            let mut stats = lp.stats;
            stats.orig_vars = model.var_count();
            stats.orig_rows = model.row_count();
            Ok(PresolveResult::Reduced(Box::new(PresolvedLp {
                model: lp.model,
                postsolve: lp.postsolve.with_dualized(dualized),
                stats,
                orientation: Orientation::Dualized,
            })))
        }
        PresolveResult::Solved(raw) => {
            Ok(PresolveResult::Solved(dualized.uncrush_raw_solution(&raw)?))
        }
        PresolveResult::Unbounded(ray) => Ok(PresolveResult::Infeasible(
            dualized.uncrush_raw_farkas(&ray)?,
        )),
        // Dual infeasibility allows either primal unboundedness or infeasibility.
        PresolveResult::Infeasible(_) => super::presolve_primal(model, control),
        PresolveResult::Stopped(kind) => Ok(PresolveResult::Stopped(kind)),
    }
}
