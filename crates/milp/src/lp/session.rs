//! Incremental LP solver session wrapping [`milp_simplex::session::Session`], exact rational
//! basis reconstruction, dual/reduced-cost unscaling, trailed bounds, and unbounded ray checks.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_core::{clock, domain, scale};
use milp_exact::{integer, linear, number, rational as exact_rational};
use milp_simplex::{
    bound as simplex_bound, model as simplex_model, policy as simplex_policy,
    session as simplex_session, solve as simplex_solve,
};

use crate::{exact, lp, model, outcome};

static NEXT_LP_SOLVER_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub(crate) struct MirrorRow {
    pub(crate) terms: Vec<(usize, i64)>,
    pub(crate) range: Option<domain::Range>,
    pub(crate) scale: number::Rational,
}

#[derive(Clone)]
pub(crate) struct MirrorObjective {
    pub(crate) sense: model::Sense,
    pub(crate) terms: Vec<(usize, i64)>,
    pub(crate) rescale: scale::ObjectiveRescale,
}

struct MirrorView<'a> {
    prime_bounds: &'a [(Option<i64>, Option<i64>)],
    rows: &'a [MirrorRow],
    objective: &'a MirrorObjective,
    col_scales: &'a [number::Rational],
    col_ids: &'a [simplex_model::column::Id],
    row_ids: &'a [Option<simplex_model::row::Id>],
}

enum ExtractedView {
    Unbounded(lp::LpRay),
    Optimal {
        safe_dual: Option<exact::Rational>,
        duals: Vec<exact::Rational>,
        reduced_costs: Vec<exact::Rational>,
    },
}

#[derive(Clone)]
struct TrailEntry {
    scale_gen: u64,
    var_idx: usize,
    prev_scaled_bounds: (Option<i64>, Option<i64>),
    prev_col_scale: number::Rational,
    prev_full_bounds: Option<Vec<(Option<i64>, Option<i64>)>>,
    prev_rows: Option<Vec<MirrorRow>>,
    prev_obj: Option<MirrorObjective>,
    prev_col_scales: Option<Vec<number::Rational>>,
}

/// Incremental warm-started exact LP solver backed by dual simplex and exact basis rational
/// reconstruction.
pub struct LpSolver {
    solver_id: u64,
    session: simplex_session::Session,
    policy: simplex_policy::SimplexPolicy,
    col_ids: Vec<simplex_model::column::Id>,
    row_ids: Vec<Option<simplex_model::row::Id>>,
    model_vars: usize,
    model_rows: usize,
    prime_bounds: Vec<(Option<i64>, Option<i64>)>,
    rows: Vec<MirrorRow>,
    objective: MirrorObjective,
    col_scales: Vec<number::Rational>,
    scale_gen: u64,
    pivots_offset: u64,
    work_sub_ticks: u64,
    trail: Vec<TrailEntry>,
}

impl fmt::Debug for LpSolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LpSolver")
            .field("num_vars", &self.num_vars())
            .field("num_rows", &self.num_rows())
            .field("pivots", &self.pivots())
            .field("work_units", &self.work_units())
            .finish()
    }
}

pub(crate) fn build_solver(
    prime_bounds: Vec<(Option<i64>, Option<i64>)>,
    rows: Vec<MirrorRow>,
    objective: MirrorObjective,
    col_scales: Vec<number::Rational>,
    policy: simplex_policy::SimplexPolicy,
) -> Result<LpSolver, lp::LpError> {
    let (sess, col_ids, row_ids) =
        lp::build::rebuild_simplex_session(&prime_bounds, &rows, &objective, policy)?;
    let model_vars = col_ids.len();
    let model_rows = rows.len();

    Ok(LpSolver {
        solver_id: NEXT_LP_SOLVER_ID.fetch_add(1, Ordering::Relaxed),
        session: sess,
        policy,
        col_ids,
        row_ids,
        model_vars,
        model_rows,
        prime_bounds,
        rows,
        objective,
        col_scales,
        scale_gen: 0,
        pivots_offset: 0,
        work_sub_ticks: 0,
        trail: Vec::new(),
    })
}

impl LpSolver {
    /// Lowers a pure single-level continuous [`model::BuiltModel`] into an incremental
    /// [`LpSolver`].
    pub fn from_built(built: &model::BuiltModel) -> Result<Self, lp::LpError> {
        lp::build::build_from_built(built)
    }

    /// Maps a [`model::Var`] from the source [`model::BuiltModel`] into an [`lp::Var`] handle.
    #[must_use]
    pub fn var_for(&self, var: model::Var) -> Option<lp::Var> {
        (var.index() < self.model_vars)
            .then(|| u32::try_from(var.index()).ok().map(lp::Var::from_slot))
            .flatten()
    }

    /// Maps a [`model::Constraint`] from the source [`model::BuiltModel`] into an [`lp::Row`].
    #[must_use]
    pub fn row_for(&self, constraint: model::Constraint) -> Option<lp::Row> {
        (constraint.index() < self.model_rows)
            .then(|| {
                u32::try_from(constraint.index())
                    .ok()
                    .map(lp::Row::from_slot)
            })
            .flatten()
    }

    /// Returns the number of structural LP variables.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.prime_bounds.len()
    }

    /// Returns the number of user-declared and appended rows.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.rows.len()
    }

    /// Returns cumulative dual simplex pivots performed across solves.
    #[must_use]
    pub fn pivots(&self) -> u64 {
        self.pivots_offset
            .saturating_add(self.session.counters().pivots)
    }

    /// Returns cumulative deterministic work units expended across solves
    /// (`1` work unit = `1,024` sub-ticks).
    #[must_use]
    pub const fn work_units(&self) -> u64 {
        clock::DetClock::sub_ticks_to_work_units(self.work_sub_ticks)
    }

    /// Returns the active unscaled exact variable box of `var`, or `None` if unknown.
    #[must_use]
    pub fn bounds(&self, var: lp::Var) -> Option<model::Bounds<exact::Rational>> {
        let &(lo_opt, hi_opt) = self.prime_bounds.get(var.index())?;
        let scale = self.col_scales.get(var.index())?;
        let lo = lo_opt.map(|v| {
            let num = number::Rational::from(i128::from(v));
            exact::Rational::from_number(
                num.checked_div(scale)
                    .unwrap_or_else(number::Rational::zero),
            )
        });
        let hi = hi_opt.map(|v| {
            let num = number::Rational::from(i128::from(v));
            exact::Rational::from_number(
                num.checked_div(scale)
                    .unwrap_or_else(number::Rational::zero),
            )
        });

        model::Bounds::new(lo, hi).ok()
    }

    /// Solves the active LP from the current basis in exact arithmetic.
    pub fn solve(&mut self) -> Result<lp::LpSolution, lp::LpError> {
        self.solve_with(&lp::LpOptions::default())
    }

    /// Solves the active LP with optional pivot limit, deterministic work-unit limit,
    /// objective cutoff, and cancellation token.
    pub fn solve_with(&mut self, opts: &lp::LpOptions) -> Result<lp::LpSolution, lp::LpError> {
        let mut budget = match opts.pivot_limit {
            Some(p) => simplex_solve::Budget::new(simplex_solve::Pivots::new(p)),
            None => simplex_solve::Budget::new(simplex_solve::Pivots::new(u32::MAX)),
        };
        if let Some(work_units) = opts.work_limit {
            budget = budget.with_work(clock::QuantizedCap::from_sub_ticks(
                clock::DetClock::work_units_to_sub_ticks(work_units.get()),
            ));
        }

        let mut req = simplex_solve::Request::new(budget)
            .with_bound(simplex_policy::BoundEvaluationPolicy::Each);
        if let Some(ref cutoff) = opts.cutoff {
            let scaled = self.objective.rescale.scale(cutoff.as_number());
            let cutoff_i64 = scaled.ceil_bigint().to_i64();
            req = req.with_cutoff(cutoff_i64);
        }

        let cancel_atomic = opts.cancel.as_ref().map(|c| c.as_core().as_atomic());
        let mut work_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let outcome_raw = self
            .session
            .solve_with_clock(req, cancel_atomic, &mut work_clock)
            .map_err(lp::map_simplex_solve_err)?;
        self.work_sub_ticks = self
            .work_sub_ticks
            .saturating_add(work_clock.spent_sub_ticks());
        let work_units = clock::DetClock::sub_ticks_to_work_units(self.work_sub_ticks);

        match outcome_raw {
            simplex_solve::Outcome::Optimal(view) => {
                let mirror = MirrorView {
                    prime_bounds: &self.prime_bounds,
                    rows: &self.rows,
                    objective: &self.objective,
                    col_scales: &self.col_scales,
                    col_ids: &self.col_ids,
                    row_ids: &self.row_ids,
                };
                let extracted = extract_from_view(&mirror, &view)?;
                let _ = view;
                self.finish_optimal(extracted)
            }
            simplex_solve::Outcome::Infeasible(farkas) => {
                let (raw_mults, margin) = lp::multiplier_to_rational(farkas);
                let mut unscaled_mults = Vec::with_capacity(raw_mults.len());
                for (srow, mult) in raw_mults {
                    if let Some(row_slot) = self.find_user_row(srow) {
                        let rs = self
                            .rows
                            .get(row_slot)
                            .map(|r| exact::Rational::from_number(r.scale.clone()))
                            .unwrap_or(exact::Rational::ONE);
                        unscaled_mults.push((
                            lp::Row::from_slot(u32::try_from(row_slot).unwrap_or(u32::MAX)),
                            mult * rs,
                        ));
                    }
                }
                Ok(lp::LpSolution {
                    status: lp::Status::Infeasible,
                    stop_reason: Some(outcome::StopReason::Completed),
                    objective: None,
                    safe_dual_bound: None,
                    primals: Vec::new(),
                    duals: Vec::new(),
                    reduced_costs: Vec::new(),
                    basis: Vec::new(),
                    farkas: Some(lp::FarkasProof {
                        multipliers: unscaled_mults,
                        margin,
                    }),
                    ray: None,
                    pivots: self.pivots(),
                    work_units,
                })
            }
            simplex_solve::Outcome::Cutoff(safe) => {
                let bound = exact::Rational::from_number(
                    self.objective
                        .rescale
                        .unscale(&number::Rational::from_value(safe.value())),
                );
                Ok(lp::LpSolution {
                    status: lp::Status::Cutoff,
                    stop_reason: Some(outcome::StopReason::Completed),
                    objective: None,
                    safe_dual_bound: Some(bound),
                    primals: Vec::new(),
                    duals: Vec::new(),
                    reduced_costs: Vec::new(),
                    basis: Vec::new(),
                    farkas: None,
                    ray: None,
                    pivots: self.pivots(),
                    work_units,
                })
            }
            simplex_solve::Outcome::Unsolved(unsolved) => {
                let stop_reason = match unsolved.cause {
                    simplex_solve::Cause::Budget => outcome::StopReason::WorkLimit,
                    simplex_solve::Cause::Cancelled => outcome::StopReason::Cancelled,
                    _ => outcome::StopReason::Aborted,
                };
                let bound = unsolved.bound.map(|s| {
                    exact::Rational::from_number(
                        self.objective
                            .rescale
                            .unscale(&number::Rational::from_value(s.value())),
                    )
                });
                Ok(lp::LpSolution {
                    status: lp::Status::Unsolved,
                    stop_reason: Some(stop_reason),
                    objective: None,
                    safe_dual_bound: bound,
                    primals: Vec::new(),
                    duals: Vec::new(),
                    reduced_costs: Vec::new(),
                    basis: Vec::new(),
                    farkas: None,
                    ray: None,
                    pivots: self.pivots(),
                    work_units,
                })
            }
            _ => Ok(lp::LpSolution {
                status: lp::Status::Unsolved,
                stop_reason: Some(outcome::StopReason::Aborted),
                objective: None,
                safe_dual_bound: None,
                primals: Vec::new(),
                duals: Vec::new(),
                reduced_costs: Vec::new(),
                basis: Vec::new(),
                farkas: None,
                ray: None,
                pivots: self.pivots(),
                work_units,
            }),
        }
    }

    /// Captures a reversible checkpoint for subsequent [`LpSolver::tighten`] calls.
    #[must_use]
    pub fn mark(&self) -> lp::Mark {
        lp::Mark {
            solver_id: self.solver_id,
            scale_gen: self.scale_gen,
            top_len: self.trail.len(),
            simplex_mark: self.session.mark(),
        }
    }

    /// Unwinds bound tightenings performed since `mark`, preserving warm basis state when possible.
    pub fn undo(&mut self, mark: lp::Mark) -> Result<(), lp::LpError> {
        if mark.solver_id != self.solver_id || mark.top_len > self.trail.len() {
            return Err(lp::LpError::StaleMark);
        }
        let target_len = mark.top_len;
        let same_scale = mark.scale_gen == self.scale_gen
            && self
                .trail
                .get(target_len..)
                .is_some_and(|slice| slice.iter().all(|e| e.prev_full_bounds.is_none()));

        if same_scale {
            self.session
                .undo(mark.simplex_mark)
                .map_err(|_| lp::LpError::StaleMark)?;
            while self.trail.len() > target_len {
                if let Some(entry) = self.trail.pop()
                    && let Some(slot) = self.prime_bounds.get_mut(entry.var_idx)
                {
                    *slot = entry.prev_scaled_bounds;
                }
            }
            return Ok(());
        }

        let snap = self.session.basis(simplex_session::basis::Weights::Keep);
        while self.trail.len() > target_len {
            let Some(entry) = self.trail.pop() else {
                break;
            };
            if let (Some(full_b), Some(prev_r), Some(prev_o), Some(prev_cs)) = (
                entry.prev_full_bounds,
                entry.prev_rows,
                entry.prev_obj,
                entry.prev_col_scales,
            ) {
                self.prime_bounds = full_b;
                self.rows = prev_r;
                self.objective = prev_o;
                self.col_scales = prev_cs;
                self.scale_gen = entry.scale_gen;
            } else {
                if let Some(slot) = self.prime_bounds.get_mut(entry.var_idx) {
                    *slot = entry.prev_scaled_bounds;
                }
                if let Some(cs) = self.col_scales.get_mut(entry.var_idx) {
                    *cs = entry.prev_col_scale;
                }
            }
        }

        let (mut rebuilt, col_ids, row_ids) = lp::build::rebuild_simplex_session(
            &self.prime_bounds,
            &self.rows,
            &self.objective,
            self.policy,
        )?;
        let _ = rebuilt.load(&snap);
        self.pivots_offset = self
            .pivots_offset
            .saturating_add(self.session.counters().pivots);
        self.session = rebuilt;
        self.col_ids = col_ids;
        self.row_ids = row_ids;

        Ok(())
    }

    /// Tightens `side` bound of `var` to `value`, recording the change on the undo trail.
    pub fn tighten<T: exact::Scalar>(
        &mut self,
        var: lp::Var,
        side: lp::Side,
        value: T,
    ) -> Result<lp::Tightened, lp::LpError> {
        let idx = var.index();
        let Some(&cur_pair) = self.prime_bounds.get(idx) else {
            return Err(lp::LpError::UnknownVar(var));
        };
        let Some(col_scale) = self.col_scales.get(idx).cloned() else {
            return Err(lp::LpError::UnknownVar(var));
        };

        let rat_val = exact::into_scalar_value(value).into_rational();
        let scaled = rat_val.as_number() * &col_scale;
        if let Some(scaled_i64) = scaled.as_i128().and_then(|v| i64::try_from(v).ok())
            && domain::Bounds::admits(i128::from(scaled_i64))
        {
            let sid = *self.col_ids.get(idx).ok_or(lp::LpError::UnknownVar(var))?;
            let res = self
                .session
                .tighten(sid, side.to_core(), scaled_i64)
                .map_err(|err| match err {
                    simplex_bound::Error::Widens { .. } => lp::LpError::WidensBound {
                        reason: "bound does not tighten active side",
                    },
                    other => lp::LpError::Simplex {
                        detail: other.to_string(),
                    },
                })?;

            match res {
                simplex_bound::Tightened::Applied => {
                    self.trail.push(TrailEntry {
                        scale_gen: self.scale_gen,
                        var_idx: idx,
                        prev_scaled_bounds: cur_pair,
                        prev_col_scale: col_scale,
                        prev_full_bounds: None,
                        prev_rows: None,
                        prev_obj: None,
                        prev_col_scales: None,
                    });
                    if let Some(slot) = self.prime_bounds.get_mut(idx) {
                        match side {
                            lp::Side::Lower => slot.0 = Some(scaled_i64),
                            lp::Side::Upper => slot.1 = Some(scaled_i64),
                        }
                    }
                    return Ok(lp::Tightened::Applied);
                }
                simplex_bound::Tightened::Unchanged => return Ok(lp::Tightened::Unchanged),
                simplex_bound::Tightened::Empty => return Ok(lp::Tightened::Empty),
            }
        }

        // Fractional tighten wrt current `col_scale`: rescale column `idx` by denominator `d`.
        let cur_unscaled = self.bounds(var).ok_or(lp::LpError::UnknownVar(var))?;
        match side {
            lp::Side::Lower => {
                if let Some(cur_lo) = cur_unscaled.lower_ref()
                    && rat_val < *cur_lo
                {
                    return Err(lp::LpError::WidensBound {
                        reason: "lower bound is smaller than current lower bound",
                    });
                }
                if let Some(cur_lo) = cur_unscaled.lower_ref()
                    && rat_val == *cur_lo
                {
                    return Ok(lp::Tightened::Unchanged);
                }
                if let Some(cur_hi) = cur_unscaled.upper_ref()
                    && rat_val > *cur_hi
                {
                    return Ok(lp::Tightened::Empty);
                }
            }
            lp::Side::Upper => {
                if let Some(cur_hi) = cur_unscaled.upper_ref()
                    && rat_val > *cur_hi
                {
                    return Err(lp::LpError::WidensBound {
                        reason: "upper bound is larger than current upper bound",
                    });
                }
                if let Some(cur_hi) = cur_unscaled.upper_ref()
                    && rat_val == *cur_hi
                {
                    return Ok(lp::Tightened::Unchanged);
                }
                if let Some(cur_lo) = cur_unscaled.lower_ref()
                    && rat_val < *cur_lo
                {
                    return Ok(lp::Tightened::Empty);
                }
            }
        }

        let target_big = scaled.to_big_rational();
        let mult = BigRational::from_integer(target_big.denom().clone());
        let mult_rat = number::Rational::from_big(mult);
        let new_scale = &col_scale * &mult_rat;

        let new_lo = if side == lp::Side::Lower {
            target_big
                .numer()
                .to_i64()
                .ok_or(lp::LpError::Overflow)
                .map(Some)?
        } else {
            cur_pair
                .0
                .map(|v| {
                    (number::Rational::from(i128::from(v)) * &mult_rat)
                        .as_i128()
                        .and_then(|x| i64::try_from(x).ok())
                        .ok_or(lp::LpError::Overflow)
                })
                .transpose()?
        };
        let new_hi = if side == lp::Side::Upper {
            target_big
                .numer()
                .to_i64()
                .ok_or(lp::LpError::Overflow)
                .map(Some)?
        } else {
            cur_pair
                .1
                .map(|v| {
                    (number::Rational::from(i128::from(v)) * &mult_rat)
                        .as_i128()
                        .and_then(|x| i64::try_from(x).ok())
                        .ok_or(lp::LpError::Overflow)
                })
                .transpose()?
        };

        let mut next_bounds = self.prime_bounds.clone();
        if let Some(slot) = next_bounds.get_mut(idx) {
            *slot = (new_lo, new_hi);
        }
        let mut next_scales = self.col_scales.clone();
        if let Some(cs) = next_scales.get_mut(idx) {
            *cs = new_scale.clone();
        }

        let snap = self.session.basis(simplex_session::basis::Weights::Keep);
        let next_rows = rescale_mirror_rows_for_col(&self.rows, idx, &mult_rat)?;
        let next_obj = rescale_mirror_obj_for_col(&self.objective, idx, &mult_rat)?;
        let (mut rebuilt, col_ids, row_ids) =
            lp::build::rebuild_simplex_session(&next_bounds, &next_rows, &next_obj, self.policy)?;
        let _ = rebuilt.load(&snap);

        self.trail.push(TrailEntry {
            scale_gen: self.scale_gen,
            var_idx: idx,
            prev_scaled_bounds: cur_pair,
            prev_col_scale: col_scale,
            prev_full_bounds: Some(std::mem::replace(&mut self.prime_bounds, next_bounds)),
            prev_rows: Some(std::mem::replace(&mut self.rows, next_rows)),
            prev_obj: Some(std::mem::replace(&mut self.objective, next_obj)),
            prev_col_scales: Some(std::mem::replace(&mut self.col_scales, next_scales)),
        });
        self.scale_gen = self.scale_gen.wrapping_add(1);
        self.pivots_offset = self
            .pivots_offset
            .saturating_add(self.session.counters().pivots);
        self.session = rebuilt;
        self.col_ids = col_ids;
        self.row_ids = row_ids;

        Ok(lp::Tightened::Applied)
    }

    /// Tightens the lower bound of `var` (`x >= value`).
    pub fn tighten_lower<T: exact::Scalar>(
        &mut self,
        var: lp::Var,
        value: T,
    ) -> Result<lp::Tightened, lp::LpError> {
        self.tighten(var, lp::Side::Lower, value)
    }

    /// Tightens the upper bound of `var` (`x <= value`).
    pub fn tighten_upper<T: exact::Scalar>(
        &mut self,
        var: lp::Var,
        value: T,
    ) -> Result<lp::Tightened, lp::LpError> {
        self.tighten(var, lp::Side::Upper, value)
    }

    /// Appends a linear constraint row in place while keeping the current basis warm.
    pub fn add_row(&mut self, row: lp::LpRowSpec) -> Result<lp::Row, lp::LpError> {
        let (terms, lower, upper) = row.into_parts()?;

        self.append_rational_row(terms, lower, upper)
    }

    /// Appends `terms <= rhs` in place while keeping the current basis warm.
    pub fn add_le<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::LpError> {
        let rat_terms: Vec<(lp::Var, exact::Rational)> = terms
            .into_iter()
            .map(|(v, c)| (v, exact::into_scalar_value(c).into_rational()))
            .collect();
        let hi = Some(exact::into_scalar_value(rhs).into_rational());

        self.append_rational_row(rat_terms, None, hi)
    }

    /// Appends `terms >= rhs` in place while keeping the current basis warm.
    pub fn add_ge<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::LpError> {
        let rat_terms: Vec<(lp::Var, exact::Rational)> = terms
            .into_iter()
            .map(|(v, c)| (v, exact::into_scalar_value(c).into_rational()))
            .collect();
        let lo = Some(exact::into_scalar_value(rhs).into_rational());

        self.append_rational_row(rat_terms, lo, None)
    }

    /// Appends `terms == rhs` in place while keeping the current basis warm.
    pub fn add_eq<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::LpError> {
        let rat_terms: Vec<(lp::Var, exact::Rational)> = terms
            .into_iter()
            .map(|(v, c)| (v, exact::into_scalar_value(c).into_rational()))
            .collect();
        let v = exact::into_scalar_value(rhs).into_rational();

        self.append_rational_row(rat_terms, Some(v.clone()), Some(v))
    }

    /// Replaces the active objective in place while retaining the warm basis and LU factorization.
    pub fn replace_objective(
        &mut self,
        sense: model::Sense,
        expr: impl Into<lp::LpExpr>,
    ) -> Result<(), lp::LpError> {
        let (terms, constant) = expr.into().into_parts()?;
        let next_obj =
            lp::build::scale_lp_objective_from_public(sense, terms, constant, &self.col_scales)?;
        let st =
            simplex_model::term::Terms::from_values(next_obj.terms.iter().filter_map(
                |&(slot, coeff)| self.col_ids.get(slot).copied().map(|sid| (sid, coeff)),
            ))
            .map_err(|e| lp::LpError::Simplex {
                detail: e.to_string(),
            })?;
        self.session
            .replace_objective(st)
            .map_err(|e| lp::LpError::Simplex {
                detail: e.to_string(),
            })?;
        self.objective = next_obj;

        Ok(())
    }

    fn append_rational_row(
        &mut self,
        terms: Vec<(lp::Var, exact::Rational)>,
        lower: Option<exact::Rational>,
        upper: Option<exact::Rational>,
    ) -> Result<lp::Row, lp::LpError> {
        if let (Some(lo), Some(hi)) = (&lower, &upper)
            && lo > hi
        {
            return Err(lp::LpError::Build(model::BuildError::EmptyBounds));
        }

        let num_vars = self.num_vars();
        let mut combined: BTreeMap<usize, BigRational> = BTreeMap::new();
        for (v, c) in terms {
            if v.index() >= num_vars {
                return Err(lp::LpError::UnknownVar(v));
            }
            if c.is_zero() {
                continue;
            }
            let cs = self
                .col_scales
                .get(v.index())
                .ok_or(lp::LpError::UnknownVar(v))?;
            let term_rat = c.into_big() / cs.to_big_rational();
            let next = match combined.remove(&v.index()) {
                Some(prev) => prev + term_rat,
                None => term_rat,
            };
            if !next.is_zero() {
                combined.insert(v.index(), next);
            }
        }

        let slot = u32::try_from(self.rows.len()).map_err(|_| lp::LpError::Overflow)?;
        if combined.is_empty() {
            if let Some(ref lo) = lower
                && lo.is_positive()
            {
                return Err(lp::LpError::Build(model::BuildError::UnreachableRow));
            }
            if let Some(ref hi) = upper
                && hi.is_negative()
            {
                return Err(lp::LpError::Build(model::BuildError::UnreachableRow));
            }
            self.rows.push(MirrorRow {
                terms: Vec::new(),
                range: None,
                scale: number::Rational::one(),
            });
            self.row_ids.push(None);
            return Ok(lp::Row::from_slot(slot));
        }

        let rat_iter = combined
            .into_iter()
            .map(|(idx, big)| (idx, exact::Rational::from_big(big)));
        let (scaled, factor) = exact::scale::scale_rational_row_with_scale(rat_iter, lower, upper)?;
        let domain_range = lp::build::opt_bounds_to_domain_range(scaled.lower, scaled.upper)?;
        let st = simplex_model::term::Terms::from_values(scaled.terms.iter().filter_map(
            |&(col_idx, coeff)| self.col_ids.get(col_idx).copied().map(|sid| (sid, coeff)),
        ))
        .map_err(|e| lp::LpError::Simplex {
            detail: e.to_string(),
        })?;
        let rid = self
            .session
            .append_row(st, domain_range)
            .map_err(|e| lp::LpError::Simplex {
                detail: e.to_string(),
            })?;
        self.rows.push(MirrorRow {
            terms: scaled.terms,
            range: Some(domain_range),
            scale: factor,
        });
        self.row_ids.push(Some(rid));

        Ok(lp::Row::from_slot(slot))
    }

    fn finish_optimal(&self, extracted: ExtractedView) -> Result<lp::LpSolution, lp::LpError> {
        let (safe_dual, duals, reduced_costs) = match extracted {
            ExtractedView::Unbounded(ray) => {
                return Ok(lp::LpSolution {
                    status: lp::Status::Unbounded,
                    stop_reason: Some(outcome::StopReason::Completed),
                    objective: None,
                    safe_dual_bound: None,
                    primals: Vec::new(),
                    duals: Vec::new(),
                    reduced_costs: Vec::new(),
                    basis: Vec::new(),
                    farkas: None,
                    ray: Some(ray),
                    pivots: self.pivots(),
                    work_units: self.work_units(),
                });
            }
            ExtractedView::Optimal {
                safe_dual,
                duals,
                reduced_costs,
            } => (safe_dual, duals, reduced_costs),
        };

        let basis_snap = self.session.basis(simplex_session::basis::Weights::Drop);
        let scaled_primals =
            self.reconstruct_exact_primals(&basis_snap)
                .ok_or_else(|| lp::LpError::Simplex {
                    detail: String::from("exact basis rational reconstruction failed"),
                })?;
        let unscaled_primals: Vec<exact::Rational> = scaled_primals
            .iter()
            .zip(&self.col_scales)
            .map(|(x_s, cs)| {
                let ratio = x_s.checked_div(cs).unwrap_or_else(number::Rational::zero);
                exact::Rational::from_number(ratio)
            })
            .collect();

        let scaled_obj = self.compute_scaled_objective(&scaled_primals);
        let orig_obj = exact::Rational::from_number(self.objective.rescale.unscale(&scaled_obj));

        let mut basis = Vec::with_capacity(self.num_vars());
        for &sid in &self.col_ids {
            let st = basis_snap
                .status(sid)
                .map(lp::BasisStatus::from_simplex)
                .unwrap_or(lp::BasisStatus::Basic);
            basis.push(st);
        }

        Ok(lp::LpSolution {
            status: lp::Status::Optimal,
            stop_reason: Some(outcome::StopReason::Completed),
            objective: Some(orig_obj),
            safe_dual_bound: safe_dual,
            primals: unscaled_primals,
            duals,
            reduced_costs,
            basis,
            farkas: None,
            ray: None,
            pivots: self.pivots(),
            work_units: self.work_units(),
        })
    }

    fn reconstruct_exact_primals(
        &self,
        basis_snap: &simplex_session::basis::Snapshot,
    ) -> Option<Vec<number::Rational>> {
        let num_vars = self.num_vars();
        let mut fixed: Vec<Option<i64>> = Vec::with_capacity(num_vars);
        let mut basic_slot: Vec<Option<usize>> = vec![None; num_vars];
        let mut basic_cols: Vec<usize> = Vec::new();

        for (c_idx, (&(lo, hi), &sid)) in self.prime_bounds.iter().zip(&self.col_ids).enumerate() {
            let st = basis_snap.status(sid)?;
            let val = match st {
                simplex_session::basis::Status::Basic => {
                    let b_idx = basic_cols.len();
                    if let Some(slot) = basic_slot.get_mut(c_idx) {
                        *slot = Some(b_idx);
                    }
                    basic_cols.push(c_idx);
                    None
                }
                simplex_session::basis::Status::Lower => match lo {
                    Some(v) => Some(v),
                    None => hi.is_none().then_some(0),
                },
                simplex_session::basis::Status::Upper => match hi {
                    Some(v) => Some(v),
                    None => lo.is_none().then_some(0),
                },
            };
            if st != simplex_session::basis::Status::Basic && val.is_none() {
                return None;
            }
            fixed.push(val);
        }

        let mut eqs: Vec<(BTreeMap<usize, BigRational>, BigRational)> = Vec::new();
        for (row, opt_rid) in self.rows.iter().zip(&self.row_ids) {
            let Some(rid) = opt_rid else {
                continue;
            };
            let Some(row_st) = basis_snap.row_status_at(rid.get()) else {
                continue;
            };
            if row_st == simplex_session::basis::Status::Basic {
                continue;
            }
            let range = row.range?;
            let (lo, hi) = clipped_row_bounds(&row.terms, &self.prime_bounds, range);
            let rhs_i128 = match row_st {
                simplex_session::basis::Status::Lower => lo?,
                simplex_session::basis::Status::Upper => hi?,
                simplex_session::basis::Status::Basic => return None,
            };
            let mut rhs = BigRational::from_integer(BigInt::from(rhs_i128));
            let mut map = BTreeMap::new();
            for &(c_idx, coeff) in &row.terms {
                match fixed.get(c_idx).copied().flatten() {
                    Some(fv) => {
                        rhs -= BigRational::from_integer(BigInt::from(coeff) * BigInt::from(fv));
                    }
                    None => {
                        let b_idx = basic_slot.get(c_idx).copied().flatten()?;
                        map.insert(b_idx, BigRational::from_integer(BigInt::from(coeff)));
                    }
                }
            }
            eqs.push((map, rhs));
        }

        if basic_cols.is_empty() && eqs.is_empty() {
            return Some(
                fixed
                    .into_iter()
                    .map(|v| number::Rational::from(i128::from(v.unwrap_or(0))))
                    .collect(),
            );
        }
        if eqs.len() < basic_cols.len() {
            return None;
        }

        let solved = linear::solve_rational_scaled_with(
            eqs,
            linear::DixonPolicy::AlwaysFirst,
            linear::Limit::Unlimited,
            None,
        )?;
        let (numer_map, common_den) = solved.solution;
        if common_den.is_zero() {
            return None;
        }

        let mut out = Vec::with_capacity(num_vars);
        for (c_idx, &mv) in fixed.iter().enumerate() {
            match mv {
                Some(v) => out.push(number::Rational::from(i128::from(v))),
                None => {
                    let b_idx = basic_slot.get(c_idx).copied().flatten()?;
                    let numer = numer_map.get(&b_idx)?.clone();
                    let rat =
                        number::Rational::from_bigint_parts(numer, common_den.clone()).ok()?;
                    out.push(rat);
                }
            }
        }

        Some(out)
    }

    fn compute_scaled_objective(&self, scaled_primals: &[number::Rational]) -> number::Rational {
        let mut total = number::Rational::from(0_i128);
        for &(c_idx, coeff) in &self.objective.terms {
            if let Some(x) = scaled_primals.get(c_idx) {
                total = total + number::Rational::from(i128::from(coeff)) * x;
            }
        }

        total
    }

    fn find_user_row(&self, rid: simplex_model::row::Id) -> Option<usize> {
        self.row_ids.iter().position(|opt| *opt == Some(rid))
    }
}

fn extract_from_view(
    mirror: &MirrorView<'_>,
    view: &simplex_solve::solution::View<'_>,
) -> Result<ExtractedView, lp::LpError> {
    let safe_opt = view.safe().map_err(|e| lp::LpError::Simplex {
        detail: e.to_string(),
    })?;

    let has_free_side = mirror
        .prime_bounds
        .iter()
        .any(|&(lo, hi)| lo.is_none() || hi.is_none());
    if has_free_side
        && safe_opt.is_none()
        && let Some(ray) = extract_unbounded_ray_mirror(mirror, view)
    {
        return Ok(ExtractedView::Unbounded(ray));
    }

    let safe_dual = safe_opt.map(|sb| {
        exact::Rational::from_number(
            mirror
                .objective
                .rescale
                .unscale(&number::Rational::from_value(sb.value())),
        )
    });

    let sign = match mirror.objective.sense {
        model::Sense::Minimize => number::Rational::one(),
        model::Sense::Maximize => number::Rational::from(-1_i128),
    };
    let sigma = mirror.objective.rescale.sigma();

    let mut duals = vec![exact::Rational::ZERO; mirror.rows.len()];
    if let Ok(Some((_, mults))) = view.safe_multipliers() {
        for &(rid, m) in mults.iter() {
            if let Some(user_slot) = mirror.row_ids.iter().position(|opt| *opt == Some(rid)) {
                let row_scale = mirror
                    .rows
                    .get(user_slot)
                    .map(|r| r.scale.clone())
                    .unwrap_or_else(number::Rational::one);
                let raw_y = lp::dyadic_parts_to_rational(m.numerator(), m.exponent());
                let signed_row = &sign * &row_scale;
                let ratio = signed_row
                    .checked_div(sigma)
                    .unwrap_or_else(number::Rational::zero);
                let factor = exact::Rational::from_number(ratio);
                if let Some(dst) = duals.get_mut(user_slot) {
                    *dst = raw_y * factor;
                }
            }
        }
    }

    let mut reduced_costs = Vec::with_capacity(mirror.prime_bounds.len());
    for (idx, &sid) in mirror.col_ids.iter().enumerate() {
        let cs = mirror
            .col_scales
            .get(idx)
            .ok_or(lp::LpError::UnknownVar(lp::Var::from_slot(
                u32::try_from(idx).unwrap_or(u32::MAX),
            )))?;
        let rc_val = match view.safe_reduced_cost(sid) {
            Ok(Some(rc)) => {
                let d = exact::Rational::from_number(number::Rational::from_value(rc.value()));
                let signed_cs = &sign * cs;
                let ratio = signed_cs
                    .checked_div(sigma)
                    .unwrap_or_else(number::Rational::zero);
                let factor = exact::Rational::from_number(ratio);
                d * factor
            }
            _ => exact::Rational::ZERO,
        };
        reduced_costs.push(rc_val);
    }

    Ok(ExtractedView::Optimal {
        safe_dual,
        duals,
        reduced_costs,
    })
}

fn extract_unbounded_ray_mirror(
    mirror: &MirrorView<'_>,
    view: &simplex_solve::solution::View<'_>,
) -> Option<lp::LpRay> {
    for (scol, _) in view.ray_candidates() {
        if let Some(cand) = view.ray(scol)
            && let Some(ray) = validate_and_unscale_ray_mirror(mirror, &cand)
        {
            return Some(ray);
        }
    }
    for (srow, _) in view.row_ray_candidates() {
        if let Some(cand) = view.row_ray(srow)
            && let Some(ray) = validate_and_unscale_ray_mirror(mirror, &cand)
        {
            return Some(ray);
        }
    }

    None
}

fn validate_and_unscale_ray_mirror(
    mirror: &MirrorView<'_>,
    cand: &milp_simplex::cert::Ray,
) -> Option<lp::LpRay> {
    let mut s_to_slot = BTreeMap::new();
    for (slot, &sid) in mirror.col_ids.iter().enumerate() {
        s_to_slot.insert(sid, slot);
    }
    let mut steps = vec![0_i128; mirror.prime_bounds.len()];
    for &(sid, step) in cand.entries() {
        let slot = *s_to_slot.get(&sid)?;
        if let Some(dst) = steps.get_mut(slot) {
            *dst = step;
        }
    }
    if steps.iter().all(|&s| s == 0) {
        return None;
    }
    for (&step, &(lo, hi)) in steps.iter().zip(mirror.prime_bounds) {
        if step > 0 && hi.is_some() {
            return None;
        }
        if step < 0 && lo.is_some() {
            return None;
        }
    }
    for row in mirror.rows {
        let Some(range) = row.range else {
            continue;
        };
        let mut activity = 0_i128;
        for &(slot, coeff) in &row.terms {
            let s = steps.get(slot).copied().unwrap_or(0);
            activity = activity.checked_add(i128::from(coeff).checked_mul(s)?)?;
        }
        let (lo, hi) = range.bounds();
        if activity < 0 && lo.is_some() {
            return None;
        }
        if activity > 0 && hi.is_some() {
            return None;
        }
    }
    let mut obj_slope = 0_i128;
    for &(slot, coeff) in &mirror.objective.terms {
        let s = steps.get(slot).copied().unwrap_or(0);
        obj_slope = obj_slope.checked_add(i128::from(coeff).checked_mul(s)?)?;
    }
    if obj_slope >= 0 {
        return None;
    }

    let rescale = scale::Rescale::new(
        mirror.col_scales.to_vec(),
        vec![mirror.objective.rescale.clone()],
    );
    let rat_steps: Vec<number::Rational> = steps.into_iter().map(number::Rational::from).collect();
    let integral = rescale.unscale_integral_ray(&rat_steps).ok()?;
    let entries: Vec<(lp::Var, i128)> = integral
        .into_iter()
        .enumerate()
        .filter_map(|(idx, s)| {
            (s != 0)
                .then(|| u32::try_from(idx).ok().map(|v| (lp::Var::from_slot(v), s)))
                .flatten()
        })
        .collect();
    if entries.is_empty() {
        return None;
    }

    Some(lp::LpRay { entries })
}

fn clipped_row_bounds(
    terms: &[(usize, i64)],
    prime_bounds: &[(Option<i64>, Option<i64>)],
    range: domain::Range,
) -> (Option<i128>, Option<i128>) {
    let mut act_lo: Option<i128> = Some(0);
    let mut act_hi: Option<i128> = Some(0);
    for &(c_idx, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(&(col_lo, col_hi)) = prime_bounds.get(c_idx) else {
            act_lo = None;
            act_hi = None;
            break;
        };
        let (min_end, max_end) = if coeff > 0 {
            (col_lo, col_hi)
        } else {
            (col_hi, col_lo)
        };
        act_lo = match (act_lo, min_end) {
            (Some(acc), Some(v)) => i128::from(coeff)
                .checked_mul(i128::from(v))
                .and_then(|t| acc.checked_add(t)),
            _ => None,
        };
        act_hi = match (act_hi, max_end) {
            (Some(acc), Some(v)) => i128::from(coeff)
                .checked_mul(i128::from(v))
                .and_then(|t| acc.checked_add(t)),
            _ => None,
        };
    }

    let (req_lo, req_hi) = range.bounds();
    let eff_lo = match (req_lo.map(i128::from), act_lo) {
        (Some(r), Some(a)) => Some(r.max(a)),
        (Some(r), None) => Some(r),
        (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    let eff_hi = match (req_hi.map(i128::from), act_hi) {
        (Some(r), Some(a)) => Some(r.min(a)),
        (Some(r), None) => Some(r),
        (None, Some(a)) => Some(a),
        (None, None) => None,
    };

    (eff_lo, eff_hi)
}

fn rescale_mirror_rows_for_col(
    rows: &[MirrorRow],
    col_idx: usize,
    mult: &number::Rational,
) -> Result<Vec<MirrorRow>, lp::LpError> {
    let mult_big = mult.to_big_rational();
    let mut out = Vec::with_capacity(rows.len());

    for row in rows {
        if !row.terms.iter().any(|&(c, _)| c == col_idx) {
            out.push(row.clone());
            continue;
        }
        let mut combined: BTreeMap<usize, BigRational> = BTreeMap::new();
        for &(c, coeff) in &row.terms {
            let big = if c == col_idx {
                BigRational::from_integer(BigInt::from(coeff)) / &mult_big
            } else {
                BigRational::from_integer(BigInt::from(coeff))
            };
            combined.insert(c, big);
        }
        let Some(range) = row.range else {
            out.push(row.clone());
            continue;
        };
        let (lo, hi) = range.bounds();
        let rat_iter = combined
            .into_iter()
            .map(|(k, v)| (k, exact::Rational::from_big(v)));
        let (scaled, extra_factor) = exact::scale::scale_rational_row_with_scale(
            rat_iter,
            lo.map(exact::Rational::from_i64),
            hi.map(exact::Rational::from_i64),
        )?;
        let next_range = lp::build::opt_bounds_to_domain_range(scaled.lower, scaled.upper)?;
        out.push(MirrorRow {
            terms: scaled.terms,
            range: Some(next_range),
            scale: &row.scale * &extra_factor,
        });
    }

    Ok(out)
}

fn rescale_mirror_obj_for_col(
    obj: &MirrorObjective,
    col_idx: usize,
    mult: &number::Rational,
) -> Result<MirrorObjective, lp::LpError> {
    if !obj.terms.iter().any(|&(c, _)| c == col_idx) {
        return Ok(obj.clone());
    }
    let mult_big = mult.to_big_rational();
    let mut combined: BTreeMap<usize, BigRational> = BTreeMap::new();
    for &(c, coeff) in &obj.terms {
        let big = if c == col_idx {
            BigRational::from_integer(BigInt::from(coeff)) / &mult_big
        } else {
            BigRational::from_integer(BigInt::from(coeff))
        };
        combined.insert(c, big);
    }

    let common_den = exact_rational::Rational::common_denom(combined.values());
    let scaled_terms: Vec<(usize, BigInt)> = combined
        .into_iter()
        .map(|(k, r)| (k, exact_rational::Rational::scale_to(&r, &common_den)))
        .collect();
    let mut gcd = BigInt::zero();
    for (_, val) in &scaled_terms {
        gcd = integer::gcd_bigint(&gcd, val);
    }
    let (divisor, extra_sigma) = if gcd.is_zero() {
        (BigInt::one(), number::Rational::one())
    } else {
        (
            gcd.clone(),
            number::Rational::from_big(BigRational::new(common_den, gcd)),
        )
    };
    let mut next_terms = Vec::with_capacity(scaled_terms.len());
    for (idx, val) in scaled_terms {
        let coeff = (val / &divisor).to_i64().ok_or(lp::LpError::Overflow)?;
        if !domain::Coefficient::admits(i128::from(coeff)) {
            return Err(lp::LpError::Overflow);
        }
        if coeff != 0 {
            next_terms.push((idx, coeff));
        }
    }
    let next_sigma = obj.rescale.sigma() * &extra_sigma;
    let next_rescale = scale::ObjectiveRescale::new(
        obj.rescale.sense(),
        next_sigma,
        obj.rescale.constant().clone(),
    );

    Ok(MirrorObjective {
        sense: obj.sense,
        terms: next_terms,
        rescale: next_rescale,
    })
}

#[cfg(test)]
mod tests {
    use crate::{exact, lp, model, options, outcome};

    #[test]
    fn incremental_lp_solve_cut_tighten_and_undo() {
        let mut lm = lp::LpModel::new();
        let x = lm.var(0..=2).expect("x");
        let y = lm.nonneg_var().expect("y");
        let cap = lm.constrain((x + y).le(4)).expect("cap");
        lm.maximize(3 * x + 2 * y).expect("obj");

        let mut solver = lm.build().expect("builds");
        let first = solver.solve().expect("solves");
        assert_eq!(first.status(), lp::Status::Optimal);
        assert_eq!(first.objective(), Some(&exact::Rational::from_i64(10)));
        assert_eq!(first[x], exact::Rational::from_i64(2));
        assert_eq!(first[y], exact::Rational::from_i64(2));
        assert!(first.dual(cap).is_some());
        assert_eq!(first.work_units(), solver.work_units());

        // Cut x/2 + y <= 5/2 => optimal shifts to x=2, y=3/2, obj=9
        let _cut = solver
            .add_le(
                [
                    (x, exact::Rational::new(1, 2).expect("1/2")),
                    (y, exact::Rational::ONE),
                ],
                exact::Rational::new(5, 2).expect("5/2"),
            )
            .expect("cut");
        let cut_sol = solver.solve().expect("solves cut");
        assert_eq!(cut_sol.status(), lp::Status::Optimal);
        assert_eq!(cut_sol.objective(), Some(&exact::Rational::from_i64(9)));
        assert_eq!(cut_sol[y], exact::Rational::new(3, 2).expect("3/2"));
        assert!(cut_sol.work_units() >= first.work_units());

        // Tighten y >= 3 => infeasible, then undo back to y >= 0.
        let mk = solver.mark();
        assert_eq!(
            solver.tighten_lower(y, 3).expect("tighten"),
            lp::Tightened::Applied
        );
        let inf = solver.solve().expect("infeasible solve");
        assert_eq!(inf.status(), lp::Status::Infeasible);
        assert!(inf.farkas().is_some());

        solver.undo(mk).expect("undo");
        let restored = solver.solve().expect("restored solve");
        assert_eq!(restored.objective(), Some(&exact::Rational::from_i64(9)));

        // Also test BuiltModel -> to_lp lowering and WorkUnits limit enforcement
        let mut bm = model::Model::new();
        let u = bm.real_var(0..=4).expect("u");
        let v = bm.real_var(0..=4).expect("v");
        bm.constrain((u + v).le(3)).expect("row");
        bm.maximize(u + 2 * v).expect("obj");
        let built = bm.build().expect("built");
        let mut lp2 = built.to_lp().expect("to_lp");
        let s2 = lp2.solve().expect("lp2 solves");
        assert_eq!(s2.status(), lp::Status::Optimal);
        assert_eq!(s2.objective(), Some(&exact::Rational::from_i64(6)));

        let mut lp3 = built.to_lp().expect("to_lp 3");
        let tiny = options::WorkUnits::new(1).expect("1 work unit");
        let capped = lp3
            .solve_with(&lp::LpOptions::new().with_work_limit(tiny))
            .expect("capped solve ok");
        assert!(matches!(
            capped.status(),
            lp::Status::Optimal | lp::Status::Unsolved
        ));
        if capped.status() == lp::Status::Unsolved {
            assert_eq!(capped.stop_reason(), Some(outcome::StopReason::WorkLimit));
        }
    }
}
