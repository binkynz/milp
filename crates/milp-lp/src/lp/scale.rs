//! Bounded damped Ruiz/geometric dyadic equilibration over exact validated power-of-two exponents.
//!
//! Transform: `A' = A * 2^(r+c)`, `x' = x * 2^(-c)`, `b' = b * 2^r`,
//! `c' = c_min * 2^(c+cost_exp)`, `y' = y * 2^(cost_exp-r)`.

use std::num::NonZeroU32;

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, Interval};
use milp_core::index::IndexVec;
use milp_core::util::{i64_to_f64, usize_to_u64};
use milp_exact::dyadic::{floor_log2_i64, mul_pow2};

use super::WorkingView;
use crate::error::Error;
use crate::lp::{Col, ColumnKind};
use crate::policy::{MAX_SCALING_EXP, ScaleExp, ScalingMode};

const CONVERGENCE_PATIENCE: u32 = 3;

/// Validated signed dyadic power-of-two scaling exponent in `-60..=60`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub(crate) struct SignedScaleExp(i8);

impl SignedScaleExp {
    pub(crate) const ZERO: Self = Self(0);

    #[must_use]
    pub(crate) fn clamped(value: i32, limit: ScaleExp) -> Self {
        let hi = i32::from(limit.get());
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped to [-limit, limit] within -60..=60"
        )]
        let raw = value.clamp(-hi, hi) as i8;
        debug_assert!((-MAX_SCALING_EXP..=MAX_SCALING_EXP).contains(&raw));
        Self(raw)
    }

    #[must_use]
    pub(crate) const fn get(self) -> i8 {
        self.0
    }
}

/// Dyadic power-of-two scaling exponents for rows, structural columns, and objective costs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Scaling {
    row_exps: IndexVec<LpRow, SignedScaleExp>,
    col_exps: IndexVec<LpCol, SignedScaleExp>,
    cost_exp: SignedScaleExp,
    limit: ScaleExp,
}

impl Scaling {
    /// Returns identity scaling (all exponents zero).
    /// # Errors
    /// Returns [`Error::Capacity`] if `var_count` or `row_count` exceeds `u32::MAX`.
    pub(crate) fn identity(var_count: usize, row_count: usize) -> Result<Self, Error> {
        Ok(Self {
            row_exps: IndexVec::try_constant(row_count, SignedScaleExp::ZERO)?,
            col_exps: IndexVec::try_constant(var_count, SignedScaleExp::ZERO)?,
            cost_exp: SignedScaleExp::ZERO,
            limit: ScaleExp::ZERO,
        })
    }

    /// Computes scaling exponents according to `mode`.
    /// # Errors
    /// Returns [`Error::Capacity`] if model dimensions exceed `u32::MAX`.
    pub(crate) fn compute(
        view: WorkingView<'_>,
        mode: ScalingMode,
        max_exp: ScaleExp,
        max_passes: NonZeroU32,
    ) -> Result<Self, Error> {
        match mode {
            ScalingMode::Off => Self::identity(view.model().var_count(), view.model().row_count()),
            ScalingMode::Equilibrate => Self::equilibrate(view, max_exp, max_passes),
        }
    }

    /// Metered variant of [`Self::compute`] charging equilibration scans to `control`.
    /// # Errors
    /// Returns [`Error::Capacity`] on overflow or [`Error::LimitReached`] on stop.
    pub(crate) fn compute_metered(
        view: WorkingView<'_>,
        mode: ScalingMode,
        max_exp: ScaleExp,
        max_passes: NonZeroU32,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        match mode {
            ScalingMode::Off => Self::identity(view.model().var_count(), view.model().row_count()),
            ScalingMode::Equilibrate => {
                Self::equilibrate_inner(view, max_exp, max_passes, Some(control))
            }
        }
    }

    /// Computes bounded alternating row/column damped Ruiz/geometric dyadic equilibration.
    /// # Errors
    /// Returns [`Error::Capacity`] if model dimensions exceed `u32::MAX`.
    pub(crate) fn equilibrate(
        view: WorkingView<'_>,
        max_exp: ScaleExp,
        max_passes: NonZeroU32,
    ) -> Result<Self, Error> {
        Self::equilibrate_inner(view, max_exp, max_passes, None)
    }

    fn equilibrate_inner(
        view: WorkingView<'_>,
        limit: ScaleExp,
        max_passes: NonZeroU32,
        mut control: Option<&mut RunControl<'_>>,
    ) -> Result<Self, Error> {
        let model = view.model();
        let mut scaling = Self {
            row_exps: IndexVec::try_constant(model.row_count(), SignedScaleExp::ZERO)?,
            col_exps: IndexVec::try_constant(model.var_count(), SignedScaleExp::ZERO)?,
            cost_exp: SignedScaleExp::ZERO,
            limit,
        };
        if limit == ScaleExp::ZERO || model.nnz() == 0 {
            scaling.update_cost_exp(view);
            return Ok(scaling);
        }

        let pass_ops = usize_to_u64(
            model
                .nnz()
                .saturating_add(model.row_count())
                .saturating_add(model.var_count()),
        )
        .div_ceil(32)
        .max(1);
        let passes = max_passes.get();
        let mut col_ranges = IndexVec::with_capacity(model.var_count());
        let mut best = scaling.clone();
        let mut last_spread = scaling.log2_spread(view);
        let mut best_spread = last_spread;
        let mut stalled = 0_u32;

        for pass in 0..passes {
            if pass > 0 && last_spread <= 1 {
                break;
            }
            if let Some(ctrl) = control.as_deref_mut() {
                ctrl.charge_ops_or_stop(CounterFamily::Setup, Ops::new(pass_ops))?;
            }
            let kind = if pass + 1 == passes {
                PassKind::GeoSnap
            } else if pass < 2 && best_spread > 2 {
                PassKind::RuizGeoDamped
            } else {
                PassKind::GeoDamped
            };
            let row_changed = scaling.update_row_exps(view, kind);
            let col_changed = scaling.update_col_exps(view, &mut col_ranges, kind);
            if !row_changed && !col_changed {
                break;
            }
            last_spread = scaling.log2_spread(view);
            if last_spread < best_spread {
                best_spread = last_spread;
                best = scaling.clone();
                stalled = 0;
            } else {
                stalled = stalled.saturating_add(1);
                if stalled >= CONVERGENCE_PATIENCE {
                    break;
                }
            }
        }
        if best_spread < last_spread {
            scaling = best;
        }
        scaling.update_cost_exp(view);
        Ok(scaling)
    }

    /// Extends this base scaling to cover appended cut rows `base_rows..view.model().row_count()`
    /// in `O(cut_nnz)` reusing the base column and objective exponents verbatim.
    ///
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] if `base_rows` mismatches `self` or
    /// [`Error::Capacity`] if row count overflows `u32`.
    pub(crate) fn extend_with_rows(
        &self,
        view: WorkingView<'_>,
        base_rows: usize,
    ) -> Result<Self, Error> {
        let model = view.model();
        if base_rows != self.row_exps.len()
            || model.var_count() != self.col_exps.len()
            || model.row_count() < base_rows
        {
            return Err(Error::DimensionMismatch);
        }
        let mut row_exps = IndexVec::with_capacity(model.row_count());
        for (_, &exp) in self.row_exps.iter() {
            let _ = row_exps.push(exp)?;
        }
        for row in model.all_row_bounds().keys().skip(base_rows) {
            let exp = if self.limit == ScaleExp::ZERO {
                SignedScaleExp::ZERO
            } else {
                let mut mat = None;
                if let Some((cols, coeffs)) = model.row(row) {
                    for (&col, &coeff) in cols.iter().zip(coeffs) {
                        if let Some(mag) = floor_log2_i64(coeff.get())
                            && let Some(&c_exp) = self.col_exps.get(col)
                        {
                            ExpRange::widen(&mut mat, mag.saturating_add(i32::from(c_exp.get())));
                        }
                    }
                }
                if let Some(mut mat) = mat {
                    if let Some(rhs) = view.row_bounds(row).and_then(interval_mag_range) {
                        mat.fold_range(rhs);
                    }
                    mat.step_toward(SignedScaleExp::ZERO, self.limit, PassKind::GeoSnap)
                } else {
                    SignedScaleExp::ZERO
                }
            };
            let _ = row_exps.push(exp)?;
        }
        Ok(Self {
            row_exps,
            col_exps: self.col_exps.clone(),
            cost_exp: self.cost_exp,
            limit: self.limit,
        })
    }

    /// Row scaling exponent in `[-limit, limit]`.
    #[must_use]
    pub(crate) fn row_exp(&self, row: LpRow) -> Option<i8> {
        self.row_exps.get(row).map(|e| e.get())
    }
    /// Structural column scaling exponent in `[-limit, limit]`.
    #[must_use]
    pub(crate) fn col_exp(&self, col: LpCol) -> Option<i8> {
        self.col_exps.get(col).map(|e| e.get())
    }
    /// Global objective cost scaling exponent in `[-limit, limit]`.
    #[must_use]
    pub(crate) const fn cost_exp(&self) -> i8 {
        self.cost_exp.get()
    }
    /// Validated global objective cost scaling exponent.
    #[must_use]
    pub(crate) const fn signed_cost_exp(&self) -> SignedScaleExp {
        self.cost_exp
    }
    /// Enforced absolute exponent cap.
    #[must_use]
    pub(crate) const fn limit(&self) -> i8 {
        self.limit.get()
    }

    /// Scales matrix coefficient `A[row, col]` by `2^(row_exp + col_exp)`.
    #[must_use]
    pub(crate) fn scale_entry(&self, row: LpRow, col: LpCol, coeff: Coeff) -> Option<f64> {
        let exp = i32::from(self.row_exp(row)?) + i32::from(self.col_exp(col)?);
        Some(mul_pow2(i64_to_f64(coeff.get()), exp))
    }
    /// Scales an exact minimization-sense cost coefficient by `2^(col_exp + cost_exp)`.
    #[must_use]
    pub(crate) fn scale_cost(&self, col: LpCol, min_cost: Coeff) -> Option<f64> {
        let exp = i32::from(self.col_exp(col)?) + i32::from(self.cost_exp.get());
        Some(mul_pow2(i64_to_f64(min_cost.get()), exp))
    }
    /// Scales an exact row bound by `2^(row_exp)`.
    #[must_use]
    pub(crate) fn scale_row_bound(&self, row: LpRow, bound: Coeff) -> Option<f64> {
        Some(mul_pow2(
            i64_to_f64(bound.get()),
            i32::from(self.row_exp(row)?),
        ))
    }
    /// Scales an exact structural variable bound by `2^(-col_exp)`.
    #[must_use]
    pub(crate) fn scale_var_bound(&self, col: LpCol, bound: Coeff) -> Option<f64> {
        Some(mul_pow2(
            i64_to_f64(bound.get()),
            -i32::from(self.col_exp(col)?),
        ))
    }
    /// Converts unscaled primal value to scaled space (`x' = x * 2^(-col_exp)`).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn scale_primal(&self, col: LpCol, value: f64) -> Option<f64> {
        Some(mul_pow2(value, -i32::from(self.col_exp(col)?)))
    }
    /// Converts scaled primal value back to model space (`x = x' * 2^(col_exp)`).
    #[must_use]
    pub(crate) fn unscale_primal(&self, col: LpCol, value: f64) -> Option<f64> {
        Some(mul_pow2(value, i32::from(self.col_exp(col)?)))
    }
    /// Converts unscaled dual value to scaled space (`y' = y * 2^(cost_exp - row_exp)`).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn scale_dual(&self, row: LpRow, value: f64) -> Option<f64> {
        Some(mul_pow2(
            value,
            i32::from(self.cost_exp.get()) - i32::from(self.row_exp(row)?),
        ))
    }
    /// Converts scaled dual value back to model space (`y = y' * 2^(row_exp - cost_exp)`).
    #[must_use]
    pub(crate) fn unscale_dual(&self, row: LpRow, value: f64) -> Option<f64> {
        Some(mul_pow2(
            value,
            i32::from(self.row_exp(row)?) - i32::from(self.cost_exp.get()),
        ))
    }

    /// Primal dyadic exponent for extended column `col` (`col_exp` for structural, `-row_exp`
    /// for logical), used when unscaling tableau rows.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `col` is out of bounds.
    pub(crate) fn primal_scale_exp(&self, col: Col) -> Result<i32, Error> {
        match col
            .classify(self.col_exps.len(), self.row_exps.len())
            .ok_or(Error::DimensionMismatch)?
        {
            ColumnKind::Structural(lp_col) => self
                .col_exp(lp_col)
                .map(i32::from)
                .ok_or(Error::DimensionMismatch),
            ColumnKind::Logical(lp_row) => self
                .row_exp(lp_row)
                .map(|e| -i32::from(e))
                .ok_or(Error::DimensionMismatch),
        }
    }

    /// Unscales all structural primal entries from extended space when every entry is finite.
    #[must_use]
    pub(crate) fn unscale_primal_vec(
        &self,
        primal: &IndexVec<Col, f64>,
    ) -> Option<IndexVec<LpCol, f64>> {
        let mut out = IndexVec::with_capacity(self.col_exps.len());
        for lp_col in self.col_exps.keys() {
            let scaled = *primal.get(Col::structural(lp_col))?;
            let val = self.unscale_primal(lp_col, scaled)?;
            if !val.is_finite() {
                return None;
            }
            out.push(val).ok()?;
        }
        Some(out)
    }

    /// Unscales all dual row multipliers when every entry is finite.
    #[must_use]
    pub(crate) fn unscale_dual_vec(
        &self,
        dual: &IndexVec<LpRow, f64>,
    ) -> Option<IndexVec<LpRow, f64>> {
        let mut out = IndexVec::with_capacity(self.row_exps.len());
        for lp_row in self.row_exps.keys() {
            let scaled = *dual.get(lp_row)?;
            let val = self.unscale_dual(lp_row, scaled)?;
            if !val.is_finite() {
                return None;
            }
            out.push(val).ok()?;
        }
        Some(out)
    }

    fn log2_spread(&self, view: WorkingView<'_>) -> i32 {
        let model = view.model();
        let mut global = None;
        for (row, &r_exp) in self.row_exps.iter() {
            let Some((cols, coeffs)) = model.row(row) else {
                continue;
            };
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                if let Some(mag) = floor_log2_i64(coeff.get())
                    && let Some(&c_exp) = self.col_exps.get(col)
                {
                    ExpRange::widen(
                        &mut global,
                        mag.saturating_add(i32::from(r_exp.get()))
                            .saturating_add(i32::from(c_exp.get())),
                    );
                }
            }
        }
        global.map_or(0, |r| r.hi.saturating_sub(r.lo))
    }

    fn update_row_exps(&mut self, view: WorkingView<'_>, kind: PassKind) -> bool {
        let model = view.model();
        let mut changed = false;
        for (row, slot) in self.row_exps.iter_mut() {
            let Some((cols, coeffs)) = model.row(row) else {
                continue;
            };
            let mut mat = None;
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                if let Some(mag) = floor_log2_i64(coeff.get())
                    && let Some(&c_exp) = self.col_exps.get(col)
                {
                    ExpRange::widen(&mut mat, mag.saturating_add(i32::from(c_exp.get())));
                }
            }
            if let Some(mut mat) = mat {
                if let Some(rhs) = view.row_bounds(row).and_then(interval_mag_range) {
                    mat.fold_range(rhs);
                }
                let next = mat.step_toward(*slot, self.limit, kind);
                if *slot != next {
                    *slot = next;
                    changed = true;
                }
            }
        }
        changed
    }

    fn update_col_exps(
        &mut self,
        view: WorkingView<'_>,
        col_ranges: &mut IndexVec<LpCol, Option<ExpRange>>,
        kind: PassKind,
    ) -> bool {
        let model = view.model();
        col_ranges.fill(model.var_count(), None);
        for (row, &r_exp) in self.row_exps.iter() {
            let Some((cols, coeffs)) = model.row(row) else {
                continue;
            };
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                if let Some(mag) = floor_log2_i64(coeff.get())
                    && let Some(slot) = col_ranges.get_mut(col)
                {
                    ExpRange::widen(slot, mag.saturating_add(i32::from(r_exp.get())));
                }
            }
        }
        let mut changed = false;
        for (col, slot) in self.col_exps.iter_mut() {
            let Some(mut mat) = col_ranges.get(col).copied().flatten() else {
                continue;
            };
            if let Some(m) = view
                .min_var_obj(col)
                .map(Coeff::get)
                .and_then(floor_log2_i64)
            {
                mat.fold_range(ExpRange { lo: m, hi: m });
            }
            if let Some(bnd) = view.var_bounds(col).and_then(interval_mag_range) {
                mat.fold_range(ExpRange {
                    lo: bnd.hi.saturating_neg(),
                    hi: bnd.lo.saturating_neg(),
                });
            }
            let next = mat.step_toward(*slot, self.limit, kind);
            if *slot != next {
                *slot = next;
                changed = true;
            }
        }
        changed
    }

    fn update_cost_exp(&mut self, view: WorkingView<'_>) {
        if self.limit == ScaleExp::ZERO {
            self.cost_exp = SignedScaleExp::ZERO;
            return;
        }
        let mut range = None;
        for (col, &c_exp) in self.col_exps.iter() {
            if let Some(m) = view
                .min_var_obj(col)
                .map(Coeff::get)
                .and_then(floor_log2_i64)
            {
                ExpRange::widen(&mut range, m.saturating_add(i32::from(c_exp.get())));
            }
        }
        self.cost_exp = range.map_or(SignedScaleExp::ZERO, |r| {
            SignedScaleExp::clamped(r.center().saturating_neg(), self.limit)
        });
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PassKind {
    RuizGeoDamped,
    GeoDamped,
    GeoSnap,
}

#[derive(Clone, Copy)]
struct ExpRange {
    lo: i32,
    hi: i32,
}

impl ExpRange {
    fn widen(range: &mut Option<Self>, v: i32) {
        *range = Some(match *range {
            Some(c) => Self {
                lo: c.lo.min(v),
                hi: c.hi.max(v),
            },
            None => Self { lo: v, hi: v },
        });
    }
    const fn center(self) -> i32 {
        self.lo
            .saturating_add(self.hi)
            .saturating_add(1)
            .div_euclid(2)
    }
    fn step_toward(
        self,
        current: SignedScaleExp,
        limit: ScaleExp,
        kind: PassKind,
    ) -> SignedScaleExp {
        let geo = self.center().saturating_neg();
        let target = SignedScaleExp::clamped(
            match kind {
                PassKind::RuizGeoDamped => {
                    geo.saturating_add(self.hi.saturating_neg()).div_euclid(2)
                }
                PassKind::GeoDamped | PassKind::GeoSnap => geo,
            },
            limit,
        );
        if kind == PassKind::GeoSnap {
            return target;
        }
        let delta = i32::from(target.get()).saturating_sub(i32::from(current.get()));
        let step = if delta.abs() <= 1 { delta } else { delta / 2 };
        SignedScaleExp::clamped(i32::from(current.get()).saturating_add(step), limit)
    }
    fn fold_range(&mut self, other: Self) {
        let (min_b, max_b) = (self.lo.saturating_sub(2), self.hi.saturating_add(2));
        self.lo = self.lo.min(other.lo.clamp(min_b, max_b));
        self.hi = self.hi.max(other.hi.clamp(min_b, max_b));
    }
}

fn interval_mag_range(interval: Interval<Coeff>) -> Option<ExpRange> {
    let mut range = None;
    for end in [interval.lower(), interval.upper()] {
        if let Some(m) = end
            .as_finite()
            .copied()
            .map(Coeff::get)
            .and_then(floor_log2_i64)
        {
            ExpRange::widen(&mut range, m);
        }
    }
    range
}
