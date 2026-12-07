//! Incremental [`lp::Solver`] execution, trail management, row appends, and exact helpers.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive as _;

use milp_core::model::{column as core_column, level as core_level};
use milp_core::{clock, domain, invariant, scale};
use milp_exact::number;
use milp_lp::solver as lp_solver;

use crate::lp::build;
use crate::{exact, exec, lp, model, solve};

static NEXT_SOLVER_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) struct ScalingState {
    pub(crate) col_scales: Vec<number::Rational>,
    pub(crate) row_scales: Vec<number::Rational>,
    pub(crate) obj_scale: Option<scale::ObjectiveRescale>,
}

pub(crate) struct TrailEntry {
    stamp: u64,
    var_idx: usize,
    prev_unscaled: (Option<exact::Rational>, Option<exact::Rational>),
}

pub(crate) struct SolverMirror {
    solver_id: u64,
    scale_gen: u64,
    next_stamp: u64,
    pivots_offset: u64,
    bounds: Vec<(Option<i64>, Option<i64>)>,
    rows: Vec<lp::MirrorRow>,
    obj: lp::MirrorObjective,
    trail: Vec<TrailEntry>,
}

impl SolverMirror {
    pub(crate) fn new(
        bounds: Vec<(Option<i64>, Option<i64>)>,
        rows: Vec<lp::MirrorRow>,
        obj: lp::MirrorObjective,
    ) -> Self {
        Self {
            solver_id: NEXT_SOLVER_ID.fetch_add(1, Ordering::Relaxed),
            scale_gen: 0,
            next_stamp: 1,
            pivots_offset: 0,
            bounds,
            rows,
            obj,
            trail: Vec::new(),
        }
    }

    fn record_tighten(
        &mut self,
        var_idx: usize,
        prev_unscaled: (Option<exact::Rational>, Option<exact::Rational>),
    ) {
        let stamp = self.next_stamp;
        self.next_stamp = self.next_stamp.wrapping_add(1);
        self.trail.push(TrailEntry {
            stamp,
            var_idx,
            prev_unscaled,
        });
    }
}

impl lp::Solver {
    pub(crate) fn from_parts(
        inner: lp_solver::LpSolver,
        scaling: ScalingState,
        mirror: SolverMirror,
    ) -> Self {
        let model_vars = inner.num_vars();
        let model_rows = inner.num_rows();

        Self {
            inner,
            model_vars,
            model_rows,
            scaling,
            mirror,
        }
    }
}

impl fmt::Debug for lp::Solver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("lp::Solver")
            .field("num_vars", &self.num_vars())
            .field("num_rows", &self.num_rows())
            .field("pivots", &self.pivots())
            .finish_non_exhaustive()
    }
}

impl lp::Solver {
    /// Lowers a pure single-level LP [`model::Model`] into an incremental [`lp::Solver`].
    pub fn from_model(mdl: &model::Model) -> Result<Self, lp::Error> {
        if mdl.num_levels() != 1 {
            return Err(lp::Error::NotPureLp {
                reason: "model has multiple objective levels; only single-level models lower to lp::Solver",
            });
        }
        if !mdl.lazy_specs().is_empty() {
            return Err(lp::Error::NotPureLp {
                reason: "model registers lazy constraint families",
            });
        }
        let problem = mdl.base_problem();
        if !problem.indicators().records().is_empty() {
            return Err(lp::Error::NotPureLp {
                reason: "model contains indicator constraints",
            });
        }

        let mut inner_builder = lp_solver::LpBuilder::new();
        let mut lp_vars = Vec::with_capacity(problem.columns().len());
        let mut scaled_bounds = Vec::with_capacity(problem.columns().len());
        for (_, col) in problem.columns().iter() {
            if col.integrality() != core_column::Integrality::Continuous {
                return Err(lp::Error::NotPureLp {
                    reason: "model contains integer variables",
                });
            }
            let lower = match col.lower() {
                core_column::Side::Finite(v) => Some(v),
                core_column::Side::Free => None,
            };
            let upper = match col.upper() {
                core_column::Side::Finite(v) => Some(v),
                core_column::Side::Free => None,
            };
            let lo_ep = build::endpoint_from_opt(lower)?;
            let hi_ep = build::endpoint_from_opt(upper)?;
            let var = inner_builder
                .add_var(lo_ep, hi_ep)
                .map(lp::Var::from_inner)
                .map_err(lp::Error::from)?;
            lp_vars.push(var);
            scaled_bounds.push((lower, upper));
        }

        let mut scaled_rows = Vec::with_capacity(mdl.num_rows());
        for (_, row) in problem.rows().iter().take(mdl.num_rows()) {
            let terms: Vec<(lp::Var, i64)> = row
                .terms()
                .iter()
                .map(|&(col_id, coeff)| {
                    let col_idx = usize::try_from(col_id.get()).map_err(|_| lp::Error::Overflow)?;
                    let var = lp_vars.get(col_idx).copied().ok_or(lp::Error::Invariant(
                        solve::InvariantError::new(invariant::Error::new(&"milp::lp::row_column")),
                    ))?;
                    Ok((var, coeff))
                })
                .collect::<Result<_, lp::Error>>()?;
            let (lo, hi) = row.bounds();
            let range = build::scaled_bounds_to_model_range(lo, hi)?;
            let domain_range = build::domain_range_from_model(range)?;
            let mapped = terms.iter().map(|&(v, c)| (v.to_inner(), c));
            inner_builder
                .add_row(mapped, domain_range)
                .map_err(lp::Error::from)?;
            scaled_rows.push(lp::MirrorRow { terms, range });
        }

        let sense = mdl
            .senses()
            .first()
            .copied()
            .unwrap_or(model::Sense::Minimize);
        let level_ref = problem
            .objectives()
            .level(core_level::Id::new(0))
            .ok_or_else(|| {
                lp::Error::Invariant(solve::InvariantError::new(invariant::Error::new(
                    &"milp::lp::level_0",
                )))
            })?;
        let obj = problem
            .objectives()
            .objective(level_ref.objective())
            .ok_or_else(|| {
                lp::Error::Invariant(solve::InvariantError::new(invariant::Error::new(
                    &"milp::lp::objective_0",
                )))
            })?;
        let obj_terms: Vec<(lp::Var, i64)> = obj
            .terms()
            .iter()
            .map(|&(col_id, raw_coeff)| {
                let col_idx = usize::try_from(col_id.get()).map_err(|_| lp::Error::Overflow)?;
                let var = lp_vars.get(col_idx).copied().ok_or(lp::Error::Invariant(
                    solve::InvariantError::new(invariant::Error::new(&"milp::lp::obj_column")),
                ))?;
                let coeff = match sense {
                    model::Sense::Minimize => raw_coeff,
                    model::Sense::Maximize => raw_coeff.checked_neg().ok_or(lp::Error::Overflow)?,
                };
                Ok((var, coeff))
            })
            .collect::<Result<_, lp::Error>>()?;

        let obj_scale = mdl
            .rescale()
            .and_then(|rs| rs.objectives().first().cloned());
        let inner_offset = if obj_scale.is_some() {
            0
        } else {
            let orig_offset_i128 = match sense {
                model::Sense::Minimize => level_ref.offset(),
                model::Sense::Maximize => level_ref
                    .offset()
                    .checked_neg()
                    .ok_or(lp::Error::Overflow)?,
            };
            i64::try_from(orig_offset_i128).map_err(|_| lp::Error::Overflow)?
        };
        let raw_sense = build::raw_sense_from_model(sense);
        let mapped_obj = obj_terms.iter().map(|&(v, c)| (v.to_inner(), c));
        inner_builder
            .set_objective_with_offset(raw_sense, mapped_obj, inner_offset)
            .map_err(lp::Error::from)?;

        let inner = inner_builder.build()?;
        let col_scales = match mdl.rescale() {
            Some(rs) => rs.column_scales().to_vec(),
            None => vec![number::Rational::one(); mdl.num_vars()],
        };
        let row_scales = match mdl.row_scales() {
            Some(rs) => rs.to_vec(),
            None => vec![number::Rational::one(); mdl.num_rows()],
        };

        let mut built = Self::from_parts(
            inner,
            ScalingState {
                col_scales,
                row_scales,
                obj_scale,
            },
            SolverMirror::new(
                scaled_bounds,
                scaled_rows,
                lp::MirrorObjective {
                    sense,
                    terms: obj_terms,
                    offset: inner_offset,
                },
            ),
        );
        built.model_vars = mdl.num_vars();
        built.model_rows = mdl.num_rows();

        Ok(built)
    }

    /// Maps a [`model::Var`] from the source [`model::Model`] to its [`lp::Var`] handle in this solver.
    #[must_use]
    pub fn var_for(&self, var: model::Var) -> Option<lp::Var> {
        (var.index() < self.model_vars)
            .then(|| self.inner.var(var.index()).map(lp::Var::from_inner))
            .flatten()
    }

    /// Maps a [`model::Constraint`] from the source [`model::Model`] to its [`lp::Row`] handle.
    #[must_use]
    pub fn row_for(&self, constraint: model::Constraint) -> Option<lp::Row> {
        (constraint.index() < self.model_rows)
            .then(|| self.inner.row(constraint.index()).map(lp::Row::from_inner))
            .flatten()
    }

    /// Returns the number of variables in this LP.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.inner.num_vars()
    }

    /// Returns the number of constraint rows in this LP.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.inner.num_rows()
    }

    /// Returns the [`lp::Var`] handle at zero-based index `index`, or `None` if out of range.
    #[must_use]
    pub fn var(&self, index: usize) -> Option<lp::Var> {
        self.inner.var(index).map(lp::Var::from_inner)
    }

    /// Returns the [`lp::Row`] handle at zero-based index `index`, or `None` if out of range.
    #[must_use]
    pub fn row(&self, index: usize) -> Option<lp::Row> {
        self.inner.row(index).map(lp::Row::from_inner)
    }

    /// Returns total dual simplex pivots performed across all solves on this solver.
    #[must_use]
    pub fn pivots(&self) -> u64 {
        self.mirror
            .pivots_offset
            .saturating_add(self.inner.pivots())
    }

    /// Returns the currently active integer [`model::Bounds`] of `var`, or `None` if unknown or if
    /// either active endpoint is fractional.
    #[must_use]
    pub fn bounds(&self, var: lp::Var) -> Option<model::Bounds> {
        let rat = self.bounds_rational(var)?;
        let lo_opt = match rat.lower_ref() {
            Some(r) => Some(r.as_i128().and_then(|v| i64::try_from(v).ok())?),
            None => None,
        };
        let hi_opt = match rat.upper_ref() {
            Some(r) => Some(r.as_i128().and_then(|v| i64::try_from(v).ok())?),
            None => None,
        };

        bounds_from_sides(lo_opt, hi_opt).ok()
    }

    /// Returns the currently active exact rational [`model::Bounds<exact::Rational>`] of `var`, or
    /// `None` if unknown.
    #[must_use]
    pub fn bounds_rational(&self, var: lp::Var) -> Option<model::Bounds<exact::Rational>> {
        let (lo, hi) = self.inner.bounds(var.to_inner())?;
        let col_scale = self.scaling.col_scales.get(var.index())?;
        let lo_rat = endpoint_to_unscaled_rational(lo, col_scale);
        let hi_rat = endpoint_to_unscaled_rational(hi, col_scale);

        model::Bounds::new(lo_rat, hi_rat).ok()
    }

    /// Captures an undo-trail [`lp::Mark`] for subsequent bound tightenings.
    #[must_use]
    pub fn mark(&self) -> lp::Mark {
        lp::Mark {
            solver_id: self.mirror.solver_id,
            scale_gen: self.mirror.scale_gen,
            top_stamp: self.mirror.trail.last().map_or(0, |e| e.stamp),
            top_len: self.mirror.trail.len(),
            inner: self.inner.mark(),
        }
    }

    /// Unwinds all trailed bound tightenings made since `mark` while keeping the basis warm.
    pub fn undo(&mut self, mark: lp::Mark) -> Result<(), lp::Error> {
        if mark.solver_id != self.mirror.solver_id || mark.top_len > self.mirror.trail.len() {
            return Err(lp::Error::StaleMark);
        }
        if mark.top_len > 0
            && self
                .mirror
                .trail
                .get(mark.top_len - 1)
                .is_none_or(|e| e.stamp != mark.top_stamp)
        {
            return Err(lp::Error::StaleMark);
        }

        if mark.scale_gen == self.mirror.scale_gen {
            self.inner.undo(mark.inner).map_err(lp::Error::from)?;
            let mut touched: Vec<usize> = self
                .mirror
                .trail
                .get(mark.top_len..)
                .into_iter()
                .flatten()
                .map(|entry| entry.var_idx)
                .collect();
            touched.sort_unstable();
            touched.dedup();
            for var_idx in touched {
                if let Some(slot) = u32::try_from(var_idx).ok()
                    && let Some(var) = self.inner.var(slot as usize)
                    && let Some((lo, hi)) = self.inner.bounds(var)
                    && let Some(dst) = self.mirror.bounds.get_mut(var_idx)
                {
                    *dst = (lo.finite(), hi.finite());
                }
            }
            self.mirror.trail.truncate(mark.top_len);

            return Ok(());
        }

        let mut restored_bounds = self.mirror.bounds.clone();
        if let Some(popped) = self.mirror.trail.get(mark.top_len..) {
            for entry in popped.iter().rev() {
                let col_scale = self
                    .scaling
                    .col_scales
                    .get(entry.var_idx)
                    .ok_or(lp::Error::StaleMark)?;
                let lo_prime = entry
                    .prev_unscaled
                    .0
                    .as_ref()
                    .map(|r| scale_unscaled_bound(&r.to_number(), col_scale))
                    .transpose()?;
                let hi_prime = entry
                    .prev_unscaled
                    .1
                    .as_ref()
                    .map(|r| scale_unscaled_bound(&r.to_number(), col_scale))
                    .transpose()?;
                if let Some(dst) = restored_bounds.get_mut(entry.var_idx) {
                    *dst = (lo_prime, hi_prime);
                }
            }
        }

        let rebuilt = rebuild_inner(
            &restored_bounds,
            &self.mirror.rows,
            &self.mirror.obj,
            self.inner.options(),
        )?;
        self.mirror.pivots_offset = self
            .mirror
            .pivots_offset
            .saturating_add(self.inner.pivots());
        self.inner = rebuilt;
        self.mirror.bounds = restored_bounds;
        self.mirror.trail.truncate(mark.top_len);
        self.mirror.scale_gen = self.mirror.scale_gen.wrapping_add(1);

        Ok(())
    }

    /// Tightens one side of `var`'s active interval in place and records it on the undo trail.
    pub fn tighten<T: exact::Scalar>(
        &mut self,
        var: lp::Var,
        side: lp::Side,
        value: T,
    ) -> Result<lp::Tightened, lp::Error> {
        let idx = var.index();
        let Some(s_old) = self.scaling.col_scales.get(idx).cloned() else {
            return Err(lp::Error::UnknownVar(var));
        };
        let Some(&cur_prime) = self.mirror.bounds.get(idx) else {
            return Err(lp::Error::UnknownVar(var));
        };

        let val_rat = match exact::into_scalar_value(value) {
            exact::ScalarValue::Int(val) if s_old.as_ratio_i128() == Some((1, 1)) => {
                let prev_unscaled = (
                    cur_prime.0.map(exact::Rational::from),
                    cur_prime.1.map(exact::Rational::from),
                );
                let res = self
                    .inner
                    .tighten(var.to_inner(), side.to_inner(), val)
                    .map(lp::Tightened::from_inner)
                    .map_err(lp::Error::from)?;
                if res == lp::Tightened::Applied {
                    if let Some(slot) = self.mirror.bounds.get_mut(idx) {
                        match side {
                            lp::Side::Lower => slot.0 = Some(val),
                            lp::Side::Upper => slot.1 = Some(val),
                        }
                    }
                    self.mirror.record_tighten(idx, prev_unscaled);
                }
                return Ok(res);
            }
            scalar => scalar.into_rational().to_number(),
        };

        let prod = &val_rat * &s_old;
        if prod.is_integer() {
            let val_prime = prod
                .as_i128()
                .and_then(|v| i64::try_from(v).ok())
                .ok_or(lp::Error::Overflow)?;
            let prev_unscaled = (
                cur_prime.0.map(|v| unscale_endpoint_rational(v, &s_old)),
                cur_prime.1.map(|v| unscale_endpoint_rational(v, &s_old)),
            );
            let res = self
                .inner
                .tighten(var.to_inner(), side.to_inner(), val_prime)
                .map(lp::Tightened::from_inner)
                .map_err(lp::Error::from)?;
            if res == lp::Tightened::Applied {
                if let Some(slot) = self.mirror.bounds.get_mut(idx) {
                    match side {
                        lp::Side::Lower => slot.0 = Some(val_prime),
                        lp::Side::Upper => slot.1 = Some(val_prime),
                    }
                }
                self.mirror.record_tighten(idx, prev_unscaled);
            }
            return Ok(res);
        }

        let cur_lo_rat = cur_prime.0.map(|v| {
            number::Rational::from(v)
                .checked_div(&s_old)
                .unwrap_or_default()
        });
        let cur_hi_rat = cur_prime.1.map(|v| {
            number::Rational::from(v)
                .checked_div(&s_old)
                .unwrap_or_default()
        });

        match side {
            lp::Side::Lower => {
                if let Some(lo) = &cur_lo_rat {
                    if &val_rat < lo {
                        return Err(lp::Error::WidensBound);
                    }
                    if &val_rat == lo {
                        return Ok(lp::Tightened::Unchanged);
                    }
                }
                if cur_hi_rat.as_ref().is_some_and(|hi| &val_rat > hi) {
                    return Ok(lp::Tightened::Empty);
                }
            }
            lp::Side::Upper => {
                if let Some(hi) = &cur_hi_rat {
                    if &val_rat > hi {
                        return Err(lp::Error::WidensBound);
                    }
                    if &val_rat == hi {
                        return Ok(lp::Tightened::Unchanged);
                    }
                }
                if cur_lo_rat.as_ref().is_some_and(|lo| &val_rat < lo) {
                    return Ok(lp::Tightened::Empty);
                }
            }
        }

        let prod_big = prod.to_big_rational();
        let k_big = prod_big.denom().clone();
        let s_new = number::Rational::from_big(
            s_old.to_big_rational() * BigRational::from_integer(k_big.clone()),
        );
        let val_prime = bigint_to_bound_i64(prod_big.numer().clone())?;
        let new_col_bounds = match side {
            lp::Side::Lower => {
                let hi_prime = cur_prime
                    .1
                    .map(|hi| bigint_to_bound_i64(BigInt::from(hi) * &k_big))
                    .transpose()?;
                (Some(val_prime), hi_prime)
            }
            lp::Side::Upper => {
                let lo_prime = cur_prime
                    .0
                    .map(|lo| bigint_to_bound_i64(BigInt::from(lo) * &k_big))
                    .transpose()?;
                (lo_prime, Some(val_prime))
            }
        };

        let mut next_bounds = self.mirror.bounds.clone();
        if let Some(slot) = next_bounds.get_mut(idx) {
            *slot = new_col_bounds;
        }

        let k_rat = exact::Rational::from_number(number::Rational::from_big(
            BigRational::from_integer(k_big),
        ));
        let rescaled_rows =
            rescale_rows_for_column(&self.mirror.rows, &self.scaling.row_scales, var, &k_rat)?;
        let rescaled_obj = rescale_objective_for_column(
            &self.mirror.obj,
            self.scaling.obj_scale.as_ref(),
            var,
            &k_rat,
        )?;

        let rebuilt = rebuild_inner(
            &next_bounds,
            &rescaled_rows.rows,
            &rescaled_obj.obj,
            self.inner.options(),
        )?;
        let prev_unscaled = (
            cur_lo_rat.map(exact::Rational::from_number),
            cur_hi_rat.map(exact::Rational::from_number),
        );

        self.mirror.pivots_offset = self
            .mirror
            .pivots_offset
            .saturating_add(self.inner.pivots());
        self.inner = rebuilt;
        if let Some(slot) = self.scaling.col_scales.get_mut(idx) {
            *slot = s_new;
        }
        self.scaling.row_scales = rescaled_rows.row_scales;
        self.scaling.obj_scale = rescaled_obj.obj_scale;
        self.mirror.bounds = next_bounds;
        self.mirror.rows = rescaled_rows.rows;
        self.mirror.obj = rescaled_obj.obj;
        self.mirror.scale_gen = self.mirror.scale_gen.wrapping_add(1);
        self.mirror.record_tighten(idx, prev_unscaled);

        Ok(lp::Tightened::Applied)
    }

    /// Tightens `var`'s lower bound (`x >= lower`) over any [`exact::Scalar`] (`i64`,
    /// [`exact::Rational`], or [`exact::Decimal`]).
    pub fn tighten_lower<T: exact::Scalar>(
        &mut self,
        var: lp::Var,
        lower: T,
    ) -> Result<lp::Tightened, lp::Error> {
        self.tighten(var, lp::Side::Lower, lower)
    }

    /// Tightens `var`'s upper bound (`x <= upper`) over any [`exact::Scalar`] (`i64`,
    /// [`exact::Rational`], or [`exact::Decimal`]).
    pub fn tighten_upper<T: exact::Scalar>(
        &mut self,
        var: lp::Var,
        upper: T,
    ) -> Result<lp::Tightened, lp::Error> {
        self.tighten(var, lp::Side::Upper, upper)
    }

    /// Appends a permanent constraint row warm-started from the current basis.
    pub fn add_row(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, i64)>,
        range: model::Range,
    ) -> Result<lp::Row, lp::Error> {
        let prepared = build::prepare_lp_int_row(&self.scaling.col_scales, terms, range)?;
        self.push_scaled_row(prepared.terms, prepared.range, prepared.row_scale)
    }

    /// Appends `sum(a_i * x_i) <= rhs` warm-started from the current basis over any
    /// [`exact::Scalar`] (`i64`, [`exact::Rational`], or [`exact::Decimal`]).
    ///
    /// Fractional values are losslessly cleared to minimal coprime integers.
    pub fn add_le<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::Error> {
        self.add_scalar_row(terms, None, Some(rhs))
    }

    /// Appends `sum(a_i * x_i) >= rhs` warm-started from the current basis over any
    /// [`exact::Scalar`] (`i64`, [`exact::Rational`], or [`exact::Decimal`]).
    ///
    /// Fractional values are losslessly cleared to minimal coprime integers.
    pub fn add_ge<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::Error> {
        self.add_scalar_row(terms, Some(rhs), None)
    }

    /// Appends `sum(a_i * x_i) == rhs` warm-started from the current basis over any
    /// [`exact::Scalar`] (`i64`, [`exact::Rational`], or [`exact::Decimal`]).
    ///
    /// Fractional values are losslessly cleared to minimal coprime integers.
    pub fn add_eq<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::Error> {
        self.add_scalar_row(terms, Some(rhs.clone()), Some(rhs))
    }

    /// Appends `lower <= sum(a_i * x_i) <= upper` warm-started from the current basis over any
    /// [`exact::Scalar`] (`i64`, [`exact::Rational`], or [`exact::Decimal`]).
    ///
    /// Fractional values are losslessly cleared to minimal coprime integers.
    pub fn add_range<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        lower: T,
        upper: T,
    ) -> Result<lp::Row, lp::Error> {
        self.add_scalar_row(terms, Some(lower), Some(upper))
    }

    fn add_scalar_row<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        lower: Option<T>,
        upper: Option<T>,
    ) -> Result<lp::Row, lp::Error> {
        let prepared = build::prepare_lp_scalar_row(&self.scaling.col_scales, terms, lower, upper)?;
        self.push_scaled_row(prepared.terms, prepared.range, prepared.row_scale)
    }

    fn push_scaled_row(
        &mut self,
        terms: Vec<(lp::Var, i64)>,
        range: model::Range,
        row_scale: number::Rational,
    ) -> Result<lp::Row, lp::Error> {
        let domain_range = build::domain_range_from_model(range)?;
        let mapped = terms.iter().map(|&(v, c)| (v.to_inner(), c));
        let row = self
            .inner
            .add_row(mapped, domain_range)
            .map(lp::Row::from_inner)
            .map_err(lp::Error::from)?;
        self.scaling.row_scales.push(row_scale);
        self.mirror.rows.push(lp::MirrorRow { terms, range });

        Ok(row)
    }

    /// Solves the current LP warm-started from the active basis.
    pub fn solve(&mut self) -> Result<lp::Outcome, lp::Error> {
        let out = self.inner.solve()?;
        Ok(lp::Outcome::from_inner_scaled(
            &out,
            &self.scaling.col_scales,
            &self.scaling.row_scales,
            self.scaling.obj_scale.as_ref(),
        ))
    }

    /// Solves the current LP warm-started from the active basis with a cap of `max_pivots`.
    pub fn solve_with_pivots(&mut self, max_pivots: u32) -> Result<lp::Outcome, lp::Error> {
        let out = self.inner.solve_with_pivots(max_pivots)?;
        Ok(lp::Outcome::from_inner_scaled(
            &out,
            &self.scaling.col_scales,
            &self.scaling.row_scales,
            self.scaling.obj_scale.as_ref(),
        ))
    }

    /// Solves the current LP while polling a cooperative [`exec::CancelToken`].
    pub fn solve_with_cancel(
        &mut self,
        max_pivots: u32,
        cancel: &exec::CancelToken,
    ) -> Result<lp::Outcome, lp::Error> {
        let mut clock =
            clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let out = self.inner.solve_with_cancel(
            max_pivots,
            &mut clock,
            Some(cancel.as_core().as_atomic()),
        )?;

        Ok(lp::Outcome::from_inner_scaled(
            &out,
            &self.scaling.col_scales,
            &self.scaling.row_scales,
            self.scaling.obj_scale.as_ref(),
        ))
    }
}

fn bounds_from_sides(lower: Option<i64>, upper: Option<i64>) -> Result<model::Bounds, lp::Error> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => model::Bounds::between(lo, hi).map_err(lp::Error::from),
        (Some(lo), None) => model::Bounds::at_least(lo).map_err(lp::Error::from),
        (None, Some(hi)) => model::Bounds::at_most(hi).map_err(lp::Error::from),
        (None, None) => Ok(model::Bounds::free()),
    }
}

fn unscale_endpoint_rational(value: i64, col_scale: &number::Rational) -> exact::Rational {
    if col_scale.as_ratio_i128() == Some((1, 1)) {
        return exact::Rational::from(value);
    }
    let rat = number::Rational::from(value)
        .checked_div(col_scale)
        .unwrap_or_else(|| number::Rational::from(value));

    exact::Rational::from_number(rat)
}

fn endpoint_to_unscaled_rational(
    endpoint: domain::Endpoint,
    col_scale: &number::Rational,
) -> Option<exact::Rational> {
    endpoint
        .finite()
        .map(|v| unscale_endpoint_rational(v, col_scale))
}

fn bigint_to_bound_i64(value: BigInt) -> Result<i64, lp::Error> {
    let small = value.to_i64().ok_or(lp::Error::Overflow)?;
    if !(model::Bounds::MIN..=model::Bounds::MAX).contains(&small) {
        return Err(lp::Error::Bounds(model::BoundsError::LimitExceeded {
            bound: small,
        }));
    }

    Ok(small)
}

fn scale_unscaled_bound(
    unscaled: &number::Rational,
    col_scale: &number::Rational,
) -> Result<i64, lp::Error> {
    let prod = unscaled * col_scale;
    let val = prod
        .as_i128()
        .and_then(|v| i64::try_from(v).ok())
        .ok_or(lp::Error::Overflow)?;
    if !(model::Bounds::MIN..=model::Bounds::MAX).contains(&val) {
        return Err(lp::Error::Bounds(model::BoundsError::LimitExceeded {
            bound: val,
        }));
    }

    Ok(val)
}

fn map_scaling_err(err: exact::ScalingError) -> lp::Error {
    match err {
        exact::ScalingError::CrossedRange => lp::Error::CrossedRange,
        exact::ScalingError::Overflow => lp::Error::Overflow,
        exact::ScalingError::CoefficientLimitExceeded { coefficient } => {
            lp::Error::CoefficientLimitExceeded { coefficient }
        }
    }
}

struct RescaledRows {
    rows: Vec<lp::MirrorRow>,
    row_scales: Vec<number::Rational>,
}

struct RescaledObjective {
    obj: lp::MirrorObjective,
    obj_scale: Option<scale::ObjectiveRescale>,
}

fn rescale_rows_for_column(
    rows: &[lp::MirrorRow],
    row_scales: &[number::Rational],
    target_var: lp::Var,
    k_rat: &exact::Rational,
) -> Result<RescaledRows, lp::Error> {
    let mut next_rows = Vec::with_capacity(rows.len());
    let mut next_scales = Vec::with_capacity(rows.len());

    for (idx, row) in rows.iter().enumerate() {
        let old_alpha = row_scales
            .get(idx)
            .cloned()
            .unwrap_or_else(number::Rational::one);
        if !row.terms.iter().any(|&(v, c)| v == target_var && c != 0) {
            next_rows.push(row.clone());
            next_scales.push(old_alpha);
            continue;
        }
        let mut rat_terms = Vec::with_capacity(row.terms.len());
        for &(v, c) in &row.terms {
            let rat_c = if v == target_var {
                exact::Rational::from(c)
                    .checked_div(k_rat)
                    .ok_or(lp::Error::Overflow)?
            } else {
                exact::Rational::from(c)
            };
            rat_terms.push((v, rat_c));
        }
        let lower = row.range.lower().map(exact::Rational::from);
        let upper = row.range.upper().map(exact::Rational::from);
        let (scaled, beta) = exact::scale_rational_row_with_scale(rat_terms, lower, upper)
            .map_err(map_scaling_err)?;
        let next_range = build::scaled_bounds_to_model_range(scaled.lower, scaled.upper)?;
        next_rows.push(lp::MirrorRow {
            terms: scaled.terms,
            range: next_range,
        });
        next_scales.push(old_alpha * beta);
    }

    Ok(RescaledRows {
        rows: next_rows,
        row_scales: next_scales,
    })
}

fn rescale_objective_for_column(
    obj: &lp::MirrorObjective,
    obj_scale: Option<&scale::ObjectiveRescale>,
    target_var: lp::Var,
    k_rat: &exact::Rational,
) -> Result<RescaledObjective, lp::Error> {
    if !obj.terms.iter().any(|&(v, c)| v == target_var && c != 0) {
        return Ok(RescaledObjective {
            obj: obj.clone(),
            obj_scale: obj_scale.cloned(),
        });
    }

    let mut rat_terms = Vec::with_capacity(obj.terms.len());
    for &(v, c) in &obj.terms {
        let rat_c = if v == target_var {
            exact::Rational::from(c)
                .checked_div(k_rat)
                .ok_or(lp::Error::Overflow)?
        } else {
            exact::Rational::from(c)
        };
        rat_terms.push((v, rat_c));
    }
    let scaled =
        exact::scale_rational_level(rat_terms, exact::zero_scalar()).map_err(map_scaling_err)?;
    let new_obj_scale = match obj_scale {
        Some(old_rs) => Some(scale::ObjectiveRescale::new(
            old_rs.sense(),
            old_rs.sigma() * &scaled.sigma,
            old_rs.constant().clone(),
        )),
        None if scaled.sigma.as_ratio_i128() == Some((1, 1)) => None,
        None => Some(scale::ObjectiveRescale::new(
            build::raw_sense_from_model(obj.sense),
            scaled.sigma,
            number::Rational::from(obj.offset),
        )),
    };
    let next_offset = if new_obj_scale.is_some() {
        0
    } else {
        obj.offset
    };

    Ok(RescaledObjective {
        obj: lp::MirrorObjective {
            sense: obj.sense,
            terms: scaled.terms,
            offset: next_offset,
        },
        obj_scale: new_obj_scale,
    })
}

fn rebuild_inner(
    bounds: &[(Option<i64>, Option<i64>)],
    rows: &[lp::MirrorRow],
    obj: &lp::MirrorObjective,
    options: lp_solver::LpOptions,
) -> Result<lp_solver::LpSolver, lp::Error> {
    let mut builder = lp_solver::LpBuilder::new();
    for &(lo, hi) in bounds {
        let lo_ep = build::endpoint_from_opt(lo)?;
        let hi_ep = build::endpoint_from_opt(hi)?;
        builder.add_var(lo_ep, hi_ep).map_err(lp::Error::from)?;
    }
    for row in rows {
        let domain_range = build::domain_range_from_model(row.range)?;
        let mapped = row.terms.iter().map(|&(v, c)| (v.to_inner(), c));
        builder
            .add_row(mapped, domain_range)
            .map_err(lp::Error::from)?;
    }
    let raw_sense = build::raw_sense_from_model(obj.sense);
    let mapped_obj = obj.terms.iter().map(|&(v, c)| (v.to_inner(), c));
    builder
        .set_objective_with_offset(raw_sense, mapped_obj, obj.offset)
        .map_err(lp::Error::from)?;

    builder.build_with_options(options).map_err(lp::Error::from)
}
