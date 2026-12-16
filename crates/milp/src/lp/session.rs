//! Incremental LP solver session wrapping [`milp_simplex::session::Session`], exact rational
//! basis reconstruction, dual/reduced-cost unscaling, trailed bounds, and unbounded ray checks.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use milp_core::{clock, domain, scale};
use milp_exact::{integer, number, rational as exact_rational};
use milp_simplex::{
    bound as simplex_bound, model as simplex_model, policy as simplex_policy,
    session as simplex_session, solve as simplex_solve,
};

use crate::lp::verify_exact as ve;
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

pub(crate) struct MirrorView<'a> {
    pub(crate) prime_bounds: &'a [(Option<i64>, Option<i64>)],
    pub(crate) rows: &'a [MirrorRow],
    pub(crate) objective: &'a MirrorObjective,
    pub(crate) col_scales: &'a [number::Rational],
    pub(crate) col_ids: &'a [simplex_model::column::Id],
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
    /// Solves the active LP with optional pivot limit, deterministic work-unit limit,
    /// objective cutoff, and cancellation token.
    pub fn solve_with(&mut self, opts: &lp::LpOptions) -> Result<lp::LpSolution, lp::LpError> {
        let cancel_atomic = opts.cancel.as_ref().map(|c| c.as_core().as_atomic());
        let simplex_method = match opts.method {
            lp::LpMethod::Dual => simplex_policy::Method::Dual,
            lp::LpMethod::Primal => simplex_policy::Method::Primal,
            lp::LpMethod::Sifting => simplex_policy::Method::Sifting,
            lp::LpMethod::Auto => simplex_policy::Method::Auto,
        };
        self.policy.method = simplex_method;
        self.session.set_method(simplex_method);
        let mut work_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        let clean_for_presolve = opts.presolve == lp::LpPresolve::Auto
            && self.trail.is_empty()
            && self.pivots_offset == 0
            && self.session.counters().pivots == 0
            && opts.cutoff.is_none();
        if clean_for_presolve {
            let input = lp::presolve::PresolveInput {
                model: self.session.model(),
                policy: self.policy,
                prime_bounds: &self.prime_bounds,
                rows: &self.rows,
                objective: &self.objective,
                col_scales: &self.col_scales,
            };
            match lp::presolve::try_solve_presolved(
                &input,
                opts,
                cancel_atomic,
                &mut work_clock,
                self.pivots(),
            )? {
                lp::presolve::PresolvedRun::Done {
                    solution,
                    extra_pivots,
                } => {
                    self.pivots_offset = self.pivots_offset.saturating_add(extra_pivots);
                    self.work_sub_ticks = self
                        .work_sub_ticks
                        .saturating_add(work_clock.spent_sub_ticks());
                    let mut final_sol = *solution;
                    final_sol.work_units = self.work_units();
                    return Ok(final_sol);
                }
                lp::presolve::PresolvedRun::Fallback { extra_pivots } => {
                    self.pivots_offset = self.pivots_offset.saturating_add(extra_pivots);
                }
            }
        }

        let mut call_budget = CallBudget::from_options(opts);
        let Some(budget) = call_budget.remaining_budget() else {
            return Ok(lp::LpSolution::unsolved_with_stop(
                outcome::StopReason::WorkLimit,
                None,
                self.pivots(),
                self.work_units(),
            ));
        };

        let mut req = simplex_solve::Request::new(budget)
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
        if let Some(ref cutoff) = opts.cutoff {
            let scaled = self.objective.rescale.scale(cutoff.as_number());
            let cutoff_i64 = scaled.ceil_bigint().to_i64();
            req = req.with_cutoff(cutoff_i64);
        }

        let pivots_before = self.session.counters().pivots;
        let outcome_raw = self
            .session
            .solve_with_clock(req, cancel_atomic, &mut work_clock)
            .map_err(lp::map_simplex_solve_err)?;
        let solve_sub = work_clock.spent_sub_ticks();
        call_budget.record_work(solve_sub);
        self.work_sub_ticks = self.work_sub_ticks.saturating_add(solve_sub);
        let work_units = clock::DetClock::sub_ticks_to_work_units(self.work_sub_ticks);

        enum PostOptimal {
            Unbounded(lp::LpRay),
            Surrogate(lp::LpRay),
            Finish(Option<exact::Rational>),
        }

        let post = match outcome_raw {
            simplex_solve::Outcome::Optimal(view) => {
                let vertex_confirmation = view.vertex_confirmation();
                let safe_dual_bound = view.safe().ok().flatten().map(|s| {
                    exact::Rational::from_number(
                        self.objective
                            .rescale
                            .unscale(&number::Rational::from_value(s.value())),
                    )
                });
                let has_steered_side = self
                    .prime_bounds
                    .iter()
                    .any(|&(lo, hi)| lo.is_none() || hi.is_none())
                    || view.row_ray_candidates().next().is_some();
                let candidate_ray = if has_steered_side {
                    let mirror = MirrorView {
                        prime_bounds: &self.prime_bounds,
                        rows: &self.rows,
                        objective: &self.objective,
                        col_scales: &self.col_scales,
                        col_ids: &self.col_ids,
                    };
                    // No single edge may carry the ray: the recession LP decides an optimum
                    // resting on outward stand-ins.
                    let mut ray_clock = clock::DetClock::new(
                        clock::WorkerId::MAIN,
                        clock::FamilyWeights::default(),
                    );
                    let ray = extract_unbounded_ray_mirror(&mirror, &view).or_else(|| {
                        call_budget
                            .remaining_budget()
                            .filter(|_| lp::recession::rests_outward(&view))
                            .and_then(|ray_b| {
                                lp::recession::ray(
                                    &mirror,
                                    self.policy,
                                    ray_b,
                                    cancel_atomic,
                                    &mut ray_clock,
                                )
                            })
                    });
                    let ray_sub = ray_clock.spent_sub_ticks();
                    call_budget.record_work(ray_sub);
                    self.work_sub_ticks = self.work_sub_ticks.saturating_add(ray_sub);
                    ray
                } else {
                    None
                };
                let _ = view;
                let solve_pivots = self.session.counters().pivots.saturating_sub(pivots_before);
                call_budget.record_pivots(solve_pivots);
                if let Some(ray) = candidate_ray {
                    let costs_min = self.costs_min_vec();
                    let target = lp::verify::VerifyTarget {
                        prime_bounds: &self.prime_bounds,
                        rows: &self.rows,
                        col_ids: &self.col_ids,
                        row_ids: &self.row_ids,
                        costs_min: &costs_min,
                        need_duals: ve::NeedDuals::ScaledOnly,
                    };
                    let init_snap = self.session.basis(simplex_session::snapshot::Weights::Drop);
                    let confirmed_primal = vertex_confirmation
                        == simplex_solve::solution::VertexConfirmation::Confirmed
                        && lp::verify::reconstruct_basis_exact(
                            &target,
                            &self.session,
                            &init_snap,
                            cancel_atomic,
                        )
                        .is_some();
                    if confirmed_primal {
                        PostOptimal::Unbounded(ray)
                    } else {
                        PostOptimal::Surrogate(ray)
                    }
                } else {
                    PostOptimal::Finish(safe_dual_bound)
                }
            }
            simplex_solve::Outcome::Infeasible(farkas) => {
                return Ok(self.infeasible_solution(farkas, work_units));
            }
            simplex_solve::Outcome::Cutoff(safe) => {
                let bound = exact::Rational::from_number(
                    self.objective
                        .rescale
                        .unscale(&number::Rational::from_value(safe.value())),
                );
                return Ok(lp::LpSolution {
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
                });
            }
            simplex_solve::Outcome::Unsolved(unsolved) => {
                let stop_reason = match unsolved.cause {
                    simplex_solve::Cause::Budget => outcome::StopReason::WorkLimit,
                    simplex_solve::Cause::Cancelled => outcome::StopReason::Cancelled,
                    _ => outcome::StopReason::Aborted,
                };
                if stop_reason == outcome::StopReason::Aborted
                    && self
                        .prime_bounds
                        .iter()
                        .any(|&(lo, hi)| lo.is_none() || hi.is_none())
                    && let Some(ray_b) = call_budget.remaining_budget()
                {
                    let mirror = MirrorView {
                        prime_bounds: &self.prime_bounds,
                        rows: &self.rows,
                        objective: &self.objective,
                        col_scales: &self.col_scales,
                        col_ids: &self.col_ids,
                    };
                    let mut ray_clock = clock::DetClock::new(
                        clock::WorkerId::MAIN,
                        clock::FamilyWeights::default(),
                    );
                    let ray = lp::recession::ray(
                        &mirror,
                        self.policy,
                        ray_b,
                        cancel_atomic,
                        &mut ray_clock,
                    );
                    let ray_sub = ray_clock.spent_sub_ticks();
                    call_budget.record_work(ray_sub);
                    self.work_sub_ticks = self.work_sub_ticks.saturating_add(ray_sub);
                    if let Some(ray) = ray {
                        return self.settle_surrogate_ray(ray, call_budget, cancel_atomic);
                    }
                }
                let bound = unsolved.bound.map(|s| {
                    exact::Rational::from_number(
                        self.objective
                            .rescale
                            .unscale(&number::Rational::from_value(s.value())),
                    )
                });
                return Ok(lp::LpSolution {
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
                });
            }
            _ => {
                return Ok(lp::LpSolution {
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
                });
            }
        };

        match post {
            PostOptimal::Unbounded(ray) => Ok(self.unbounded_solution(ray)),
            PostOptimal::Surrogate(ray) => {
                self.settle_surrogate_ray(ray, call_budget, cancel_atomic)
            }
            PostOptimal::Finish(safe_dual_bound) => {
                self.finish_optimal(call_budget, safe_dual_bound, cancel_atomic)
            }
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

        let snap = self.session.basis(simplex_session::snapshot::Weights::Keep);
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

        let snap = self.session.basis(simplex_session::snapshot::Weights::Keep);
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

    fn costs_min_vec(&self) -> Vec<i64> {
        let mut costs_min = vec![0_i64; self.prime_bounds.len()];
        for &(slot, coeff) in &self.objective.terms {
            if let Some(dst) = costs_min.get_mut(slot) {
                *dst = coeff;
            }
        }
        costs_min
    }

    fn finish_optimal(
        &mut self,
        call_budget: CallBudget,
        fallback_safe_bound: Option<exact::Rational>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<lp::LpSolution, lp::LpError> {
        let mut polish_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let costs_min = self.costs_min_vec();
        let mirror = MirrorView {
            prime_bounds: &self.prime_bounds,
            rows: &self.rows,
            objective: &self.objective,
            col_scales: &self.col_scales,
            col_ids: &self.col_ids,
        };
        let polish_ctx = lp::verify::PolishContext {
            target: lp::verify::VerifyTarget {
                prime_bounds: &self.prime_bounds,
                rows: &self.rows,
                col_ids: &self.col_ids,
                row_ids: &self.row_ids,
                costs_min: &costs_min,
                need_duals: ve::NeedDuals::Yes,
            },
            mirror: Some(&mirror),
            budget: call_budget.remaining_budget(),
        };
        let verified = lp::verify::verify_or_polish_optimal(
            &polish_ctx,
            &mut self.session,
            cancel,
            &mut polish_clock,
        )?;
        self.work_sub_ticks = self
            .work_sub_ticks
            .saturating_add(polish_clock.spent_sub_ticks());

        // `verify_or_polish_optimal` mutates `self.session` directly, so its polish pivots are
        // already counted inside `self.session.counters().pivots`.
        let (reconstructed, basis_snap) = match verified {
            lp::verify::VerifiedBasis::Unbounded { ray } => {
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
            lp::verify::VerifiedBasis::Unsolved { reason } => {
                return Ok(lp::LpSolution::unsolved_with_stop(
                    reason,
                    fallback_safe_bound,
                    self.pivots(),
                    self.work_units(),
                ));
            }
            lp::verify::VerifiedBasis::Optimal {
                reconstructed,
                basis_snap,
                ..
            } => (reconstructed, basis_snap),
        };

        let (scaled_primals, scaled_obj) = match reconstructed.primal {
            ve::PrimalCheck::Exact {
                scaled_primals,
                objective_min,
            } => (scaled_primals, objective_min),
            ve::PrimalCheck::Scaled {
                primal_nums,
                objective_min_num,
                common_den,
            } => {
                let obj = ve::rational_from_owned_big_pair(objective_min_num, &common_den);
                let primals = primal_nums
                    .into_iter()
                    .map(|n| ve::rational_from_owned_big_pair(n, &common_den))
                    .collect();
                (primals, obj)
            }
        };

        let sign = match self.objective.sense {
            model::Sense::Minimize => number::Rational::one(),
            model::Sense::Maximize => number::Rational::from(-1_i128),
        };
        let sigma = self.objective.rescale.sigma();
        let scale_dual_val = |val: number::Rational, scale_factor: &number::Rational| {
            if val.is_zero() {
                return exact::Rational::ZERO;
            }
            let signed_scale = &sign * scale_factor;
            let ratio = signed_scale
                .checked_div(sigma)
                .unwrap_or_else(number::Rational::zero);
            match ratio.as_i128() {
                Some(1) => exact::Rational::from_number(val),
                Some(-1) => exact::Rational::from_number(val.negated()),
                _ => exact::Rational::from_number(val) * exact::Rational::from_number(ratio),
            }
        };
        let duals = if reconstructed.duals_min.is_empty() {
            Vec::new()
        } else {
            reconstructed
                .duals_min
                .into_iter()
                .zip(&self.rows)
                .map(|(y, row)| scale_dual_val(y, &row.scale))
                .collect()
        };
        let reduced_costs = if reconstructed.reduced_costs_min.is_empty() {
            Vec::new()
        } else {
            reconstructed
                .reduced_costs_min
                .into_iter()
                .zip(&self.col_scales)
                .map(|(rc, cs)| scale_dual_val(rc, cs))
                .collect()
        };

        let unscaled_primals: Vec<exact::Rational> = scaled_primals
            .into_iter()
            .zip(&self.col_scales)
            .map(|(x_s, cs)| {
                if cs.as_i128() == Some(1) {
                    exact::Rational::from_number(x_s)
                } else {
                    let ratio = x_s.checked_div(cs).unwrap_or_else(number::Rational::zero);
                    exact::Rational::from_number(ratio)
                }
            })
            .collect();

        let orig_obj = exact::Rational::from_number(self.objective.rescale.unscale(&scaled_obj));
        let safe_dual = Some(orig_obj.clone());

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

    fn unbounded_solution(&self, ray: lp::LpRay) -> lp::LpSolution {
        lp::LpSolution {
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
        }
    }

    fn infeasible_solution(
        &self,
        farkas: milp_simplex::cert::Farkas,
        work_units: u64,
    ) -> lp::LpSolution {
        let (raw_mults, margin) = lp::multiplier_to_rational(farkas);
        let mut unscaled_mults = Vec::with_capacity(raw_mults.len());
        for (srow, mult) in raw_mults {
            if let Some(row_slot) = self.find_user_row(srow)
                && let Ok(row_u32) = u32::try_from(row_slot)
            {
                let rs = self
                    .rows
                    .get(row_slot)
                    .map(|r| exact::Rational::from_number(r.scale.clone()))
                    .unwrap_or(exact::Rational::ONE);
                unscaled_mults.push((lp::Row::from_slot(row_u32), mult * rs));
            }
        }
        lp::LpSolution {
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
        }
    }

    fn settle_surrogate_ray(
        &mut self,
        ray: lp::LpRay,
        mut call_budget: CallBudget,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<lp::LpSolution, lp::LpError> {
        let Some(budget) = call_budget.remaining_budget() else {
            return Ok(lp::LpSolution::unsolved_with_stop(
                outcome::StopReason::WorkLimit,
                None,
                self.pivots(),
                self.work_units(),
            ));
        };
        let zero_obj = MirrorObjective {
            sense: model::Sense::Minimize,
            terms: Vec::new(),
            rescale: scale::ObjectiveRescale::new(
                self.objective.rescale.sense(),
                number::Rational::one(),
                number::Rational::zero(),
            ),
        };
        let (mut feas_sess, feas_col_ids, feas_row_ids) = lp::build::rebuild_simplex_session(
            &self.prime_bounds,
            &self.rows,
            &zero_obj,
            self.policy,
        )?;
        let req = simplex_solve::Request::new(budget)
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
        let mut feas_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let feas_out = feas_sess
            .solve_with_clock(req, cancel, &mut feas_clock)
            .map_err(lp::map_simplex_solve_err)?;
        let spent = feas_clock.spent_sub_ticks();
        call_budget.record_work(spent);
        self.work_sub_ticks = self.work_sub_ticks.saturating_add(spent);

        enum FeasPhase {
            ConfirmedOptimal,
            Infeasible(Box<lp::LpSolution>),
            Stopped(outcome::StopReason),
        }
        let mut phase = match feas_out {
            simplex_solve::Outcome::Infeasible(farkas) => FeasPhase::Infeasible(Box::new(
                self.infeasible_solution(farkas, self.work_units()),
            )),
            simplex_solve::Outcome::Optimal(feas_view) => {
                if feas_view.vertex_confirmation()
                    == simplex_solve::solution::VertexConfirmation::Confirmed
                {
                    FeasPhase::ConfirmedOptimal
                } else {
                    FeasPhase::Stopped(outcome::StopReason::Aborted)
                }
            }
            simplex_solve::Outcome::Unsolved(unsolved) => {
                FeasPhase::Stopped(match unsolved.cause {
                    simplex_solve::Cause::Budget => outcome::StopReason::WorkLimit,
                    simplex_solve::Cause::Cancelled => outcome::StopReason::Cancelled,
                    _ => outcome::StopReason::Aborted,
                })
            }
            _ => FeasPhase::Stopped(outcome::StopReason::Aborted),
        };
        let initial_feas_pivots = feas_sess.counters().pivots;
        call_budget.record_pivots(initial_feas_pivots);
        let mut feas_pivots = initial_feas_pivots;

        if matches!(
            phase,
            FeasPhase::ConfirmedOptimal | FeasPhase::Stopped(outcome::StopReason::Aborted)
        ) {
            let costs_min = vec![0_i64; self.prime_bounds.len()];
            let verify_target = lp::verify::VerifyTarget {
                prime_bounds: &self.prime_bounds,
                rows: &self.rows,
                col_ids: &feas_col_ids,
                row_ids: &feas_row_ids,
                costs_min: &costs_min,
                need_duals: ve::NeedDuals::ScaledOnly,
            };
            let needs_polish = !matches!(phase, FeasPhase::ConfirmedOptimal) || {
                let snap = feas_sess.basis(simplex_session::snapshot::Weights::Drop);
                lp::verify::reconstruct_basis_exact(&verify_target, &feas_sess, &snap, cancel)
                    .is_none()
            };
            if needs_polish {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    phase = FeasPhase::Stopped(outcome::StopReason::Cancelled);
                } else if call_budget.remaining_budget().is_none() {
                    phase = FeasPhase::Stopped(outcome::StopReason::WorkLimit);
                } else {
                    let mut backup = feas_sess.begin_polish();
                    let mut p_clk = clock::DetClock::new(
                        clock::WorkerId::MAIN,
                        clock::FamilyWeights::default(),
                    );
                    let _ = feas_sess.refine_primals_with_clock(&mut p_clk);
                    let refine_spent = p_clk.spent_sub_ticks();
                    call_budget.record_work(refine_spent);
                    self.work_sub_ticks = self.work_sub_ticks.saturating_add(refine_spent);

                    let mut winning_snap: Option<simplex_session::snapshot::Snapshot> = None;
                    let mut terminated = false;
                    for (rung_idx, pass) in simplex_policy::Polish::LADDER.into_iter().enumerate() {
                        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                            phase = FeasPhase::Stopped(outcome::StopReason::Cancelled);
                            terminated = true;
                            break;
                        }
                        let Some(pass_budget) = call_budget.remaining_budget() else {
                            phase = FeasPhase::Stopped(outcome::StopReason::WorkLimit);
                            terminated = true;
                            break;
                        };
                        let source = if rung_idx == 0 {
                            simplex_session::PolishBasisSource::Live
                        } else {
                            simplex_session::PolishBasisSource::RestoreInitial
                        };
                        if feas_sess
                            .apply_polish_step(pass, &mut backup, source)
                            .is_err()
                        {
                            continue;
                        }
                        let before_pivots = feas_sess.counters().pivots;
                        let pass_req = simplex_solve::Request::new(pass_budget)
                            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
                        let mut p_clk = clock::DetClock::new(
                            clock::WorkerId::MAIN,
                            clock::FamilyWeights::default(),
                        );
                        let p_out = feas_sess.solve_with_clock(pass_req, cancel, &mut p_clk);
                        let p_spent = p_clk.spent_sub_ticks();
                        call_budget.record_work(p_spent);
                        self.work_sub_ticks = self.work_sub_ticks.saturating_add(p_spent);
                        let mut done = false;
                        let mut updated_optimal = false;
                        match p_out {
                            Ok(simplex_solve::Outcome::Infeasible(farkas)) => {
                                phase = FeasPhase::Infeasible(Box::new(
                                    self.infeasible_solution(farkas, self.work_units()),
                                ));
                                done = true;
                            }
                            Ok(simplex_solve::Outcome::Optimal(pv)) => {
                                let ok = pv.vertex_confirmation()
                                    == simplex_solve::solution::VertexConfirmation::Confirmed;
                                let _ = pv;
                                if ok {
                                    let p_snap =
                                        feas_sess.basis(simplex_session::snapshot::Weights::Drop);
                                    if lp::verify::reconstruct_basis_exact(
                                        &verify_target,
                                        &feas_sess,
                                        &p_snap,
                                        cancel,
                                    )
                                    .is_some()
                                    {
                                        updated_optimal = true;
                                    }
                                }
                            }
                            Ok(simplex_solve::Outcome::Unsolved(unsolved)) => {
                                match unsolved.cause {
                                    simplex_solve::Cause::Cancelled => {
                                        phase = FeasPhase::Stopped(outcome::StopReason::Cancelled);
                                        done = true;
                                    }
                                    simplex_solve::Cause::Budget => {
                                        phase = FeasPhase::Stopped(outcome::StopReason::WorkLimit);
                                        done = true;
                                    }
                                    _ => {}
                                }
                            }
                            _ => {}
                        }
                        let p_pivots = feas_sess.counters().pivots.saturating_sub(before_pivots);
                        call_budget.record_pivots(p_pivots);
                        feas_pivots = feas_pivots.saturating_add(p_pivots);
                        if updated_optimal {
                            winning_snap =
                                Some(feas_sess.basis(simplex_session::snapshot::Weights::Keep));
                            phase = FeasPhase::ConfirmedOptimal;
                            terminated = true;
                            break;
                        }
                        if done {
                            terminated = true;
                            break;
                        }
                    }
                    if !terminated {
                        phase = FeasPhase::Stopped(outcome::StopReason::Aborted);
                    }
                    let mut f_clk = clock::DetClock::new(
                        clock::WorkerId::MAIN,
                        clock::FamilyWeights::default(),
                    );
                    feas_sess
                        .finish_polish(backup, winning_snap.as_ref(), &mut f_clk)
                        .map_err(lp::map_simplex_snapshot_err)?;
                    let f_spent = f_clk.spent_sub_ticks();
                    call_budget.record_work(f_spent);
                    self.work_sub_ticks = self.work_sub_ticks.saturating_add(f_spent);
                }
            }
        }

        match phase {
            FeasPhase::Infeasible(sol) => {
                self.pivots_offset = self.pivots_offset.saturating_add(feas_pivots);
                Ok(*sol)
            }
            FeasPhase::Stopped(outcome::StopReason::Aborted) => {
                self.pivots_offset = self.pivots_offset.saturating_add(feas_pivots);
                if let Some(shifted) =
                    self.prove_lp_feasibility_along_ray(&ray, &mut call_budget, cancel)?
                {
                    return Ok(shifted);
                }
                Ok(lp::LpSolution::unsolved_with_stop(
                    outcome::StopReason::Aborted,
                    None,
                    self.pivots(),
                    self.work_units(),
                ))
            }
            FeasPhase::Stopped(reason) => {
                self.pivots_offset = self.pivots_offset.saturating_add(feas_pivots);
                Ok(lp::LpSolution::unsolved_with_stop(
                    reason,
                    None,
                    self.pivots(),
                    self.work_units(),
                ))
            }
            FeasPhase::ConfirmedOptimal => {
                self.pivots_offset = self.pivots_offset.saturating_add(feas_pivots);
                Ok(self.unbounded_solution(ray))
            }
        }
    }

    fn prove_lp_feasibility_along_ray(
        &mut self,
        ray: &lp::LpRay,
        call_budget: &mut CallBudget,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Option<lp::LpSolution>, lp::LpError> {
        let Some(budget) = call_budget.remaining_budget() else {
            return Ok(None);
        };
        let n = self.prime_bounds.len();
        let mut ray_scaled = Vec::with_capacity(n);
        for (slot, cs) in self.col_scales.iter().enumerate() {
            let step = u32::try_from(slot)
                .ok()
                .map_or(0_i128, |idx| ray.step(lp::Var::from_slot(idx)));
            let val = number::Rational::from(step).to_big_rational() * cs.to_big_rational();
            ray_scaled.push(val);
        }

        let rel_bounds: Vec<(Option<i64>, Option<i64>)> = self
            .prime_bounds
            .iter()
            .zip(&ray_scaled)
            .map(|(&(lo, hi), dr)| if dr.is_zero() { (lo, hi) } else { (None, None) })
            .collect();
        let mut rel_rows = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            let Some(range) = row.range else {
                rel_rows.push(row.clone());
                continue;
            };
            let mut act_r = BigRational::zero();
            for &(slot, coeff) in &row.terms {
                if coeff == 0 {
                    continue;
                }
                if let Some(dr) = ray_scaled.get(slot) {
                    act_r += dr * BigInt::from(coeff);
                }
            }
            let (r_lo, r_hi) = range.bounds();
            let next_range = if act_r.is_zero() {
                Some(range)
            } else if act_r.is_positive() {
                r_hi.map(domain::Range::AtMost)
            } else {
                r_lo.map(domain::Range::AtLeast)
            };
            rel_rows.push(MirrorRow {
                terms: row.terms.clone(),
                range: next_range,
                scale: row.scale.clone(),
            });
        }

        let zero_obj = MirrorObjective {
            sense: model::Sense::Minimize,
            terms: Vec::new(),
            rescale: scale::ObjectiveRescale::new(
                self.objective.rescale.sense(),
                number::Rational::one(),
                number::Rational::zero(),
            ),
        };
        let (rel_sess, rel_col_ids, rel_row_ids) =
            lp::build::rebuild_simplex_session(&rel_bounds, &rel_rows, &zero_obj, self.policy)?;
        let req = simplex_solve::Request::new(budget)
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
        let mut rel_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut rel_sess = rel_sess;
        let out = rel_sess
            .solve_with_clock(req, cancel, &mut rel_clock)
            .map_err(lp::map_simplex_solve_err)?;
        let spent = rel_clock.spent_sub_ticks();
        call_budget.record_work(spent);
        self.work_sub_ticks = self.work_sub_ticks.saturating_add(spent);

        enum RelOutcome {
            Infeasible(milp_simplex::cert::Farkas),
            ConfirmedOptimal,
            Other,
        }
        let rel_res = match out {
            simplex_solve::Outcome::Infeasible(farkas) => RelOutcome::Infeasible(farkas),
            simplex_solve::Outcome::Optimal(view) => {
                if view.vertex_confirmation()
                    == simplex_solve::solution::VertexConfirmation::Confirmed
                {
                    RelOutcome::ConfirmedOptimal
                } else {
                    RelOutcome::Other
                }
            }
            _ => RelOutcome::Other,
        };
        let rel_pivots = rel_sess.counters().pivots;
        call_budget.record_pivots(rel_pivots);
        self.pivots_offset = self.pivots_offset.saturating_add(rel_pivots);

        match rel_res {
            RelOutcome::Infeasible(farkas) => {
                Ok(Some(self.infeasible_solution(farkas, self.work_units())))
            }
            RelOutcome::ConfirmedOptimal => {
                let costs_min = vec![0_i64; n];
                let target = lp::verify::VerifyTarget {
                    prime_bounds: &rel_bounds,
                    rows: &rel_rows,
                    col_ids: &rel_col_ids,
                    row_ids: &rel_row_ids,
                    costs_min: &costs_min,
                    need_duals: ve::NeedDuals::ScaledOnly,
                };
                let snap = rel_sess.basis(simplex_session::snapshot::Weights::Drop);
                let Some(recon) =
                    lp::verify::reconstruct_basis_exact(&target, &rel_sess, &snap, cancel)
                else {
                    return Ok(None);
                };
                let base_vals: Vec<BigRational> = match recon.primal {
                    ve::PrimalCheck::Exact { scaled_primals, .. } => scaled_primals
                        .into_iter()
                        .map(|r| r.to_big_rational())
                        .collect(),
                    ve::PrimalCheck::Scaled {
                        primal_nums,
                        common_den,
                        ..
                    } => primal_nums
                        .into_iter()
                        .map(|num| BigRational::new(num, common_den.clone()))
                        .collect(),
                };
                if lp_shifted_point_feasible(
                    &self.prime_bounds,
                    &self.rows,
                    &base_vals,
                    &ray_scaled,
                ) {
                    Ok(Some(self.unbounded_solution(ray.clone())))
                } else {
                    Ok(None)
                }
            }
            _ => Ok(None),
        }
    }

    fn find_user_row(&self, rid: simplex_model::row::Id) -> Option<usize> {
        self.row_ids.iter().position(|opt| *opt == Some(rid))
    }
}

pub(crate) fn extract_unbounded_ray_mirror(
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
    validate_steps_mirror(mirror, steps)
}

/// Unscales `steps`, given in the mirror's columns, into an [`lp::LpRay`] if they form an exact
/// improving recession ray of the mirror.
pub(crate) fn validate_steps_mirror(
    mirror: &MirrorView<'_>,
    steps: Vec<i128>,
) -> Option<lp::LpRay> {
    if steps.len() != mirror.prime_bounds.len() || steps.iter().all(|&s| s == 0) {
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

#[derive(Clone, Copy)]
struct CallBudget {
    work_cap_sub: Option<u64>,
    pivot_cap: Option<u64>,
    work_used_sub: u64,
    pivots_used: u64,
}

impl CallBudget {
    fn from_options(opts: &lp::LpOptions) -> Self {
        Self {
            work_cap_sub: opts
                .work_limit
                .map(|wu| clock::DetClock::work_units_to_sub_ticks(wu.get())),
            pivot_cap: opts.pivot_limit.map(u64::from),
            work_used_sub: 0,
            pivots_used: 0,
        }
    }

    fn record_work(&mut self, sub_ticks: u64) {
        self.work_used_sub = self.work_used_sub.saturating_add(sub_ticks);
    }

    fn record_pivots(&mut self, pivots: u64) {
        self.pivots_used = self.pivots_used.saturating_add(pivots);
    }

    fn remaining_budget(&self) -> Option<simplex_solve::Budget> {
        let pivots = match self.pivot_cap {
            Some(cap) => {
                let left = cap.saturating_sub(self.pivots_used);
                if left == 0 {
                    return None;
                }
                u32::try_from(left).unwrap_or(u32::MAX)
            }
            None => u32::MAX,
        };
        let mut budget = simplex_solve::Budget::new(simplex_solve::Pivots::new(pivots));
        if let Some(cap) = self.work_cap_sub {
            let left = cap.saturating_sub(self.work_used_sub);
            if left == 0 {
                return None;
            }
            budget = budget.with_work(clock::QuantizedCap::from_sub_ticks(left));
        }

        Some(budget)
    }
}

fn lp_shifted_point_feasible(
    prime_bounds: &[(Option<i64>, Option<i64>)],
    rows: &[MirrorRow],
    base_vals: &[BigRational],
    ray_scaled: &[BigRational],
) -> bool {
    if base_vals.len() != prime_bounds.len() || ray_scaled.len() != prime_bounds.len() {
        return false;
    }
    let mut min_t = BigRational::zero();
    for ((&(lo_opt, hi_opt), x0), dr) in prime_bounds.iter().zip(base_vals).zip(ray_scaled) {
        if dr.is_positive() {
            if hi_opt.is_some() {
                return false;
            }
            if let Some(lo) = lo_opt {
                let lo_r = BigRational::from_integer(BigInt::from(lo));
                if *x0 < lo_r {
                    let req = (&lo_r - x0) / dr;
                    if req > min_t {
                        min_t = req;
                    }
                }
            }
        } else if dr.is_negative() {
            if lo_opt.is_some() {
                return false;
            }
            if let Some(hi) = hi_opt {
                let hi_r = BigRational::from_integer(BigInt::from(hi));
                if *x0 > hi_r {
                    let req = (x0 - &hi_r) / (-dr);
                    if req > min_t {
                        min_t = req;
                    }
                }
            }
        } else {
            if let Some(lo) = lo_opt
                && *x0 < BigRational::from_integer(BigInt::from(lo))
            {
                return false;
            }
            if let Some(hi) = hi_opt
                && *x0 > BigRational::from_integer(BigInt::from(hi))
            {
                return false;
            }
        }
    }
    for row in rows {
        let Some(range) = row.range else {
            continue;
        };
        let mut act0 = BigRational::zero();
        let mut act_r = BigRational::zero();
        for &(slot, coeff) in &row.terms {
            if coeff == 0 {
                continue;
            }
            let (Some(x0), Some(dr)) = (base_vals.get(slot), ray_scaled.get(slot)) else {
                return false;
            };
            let c_big = BigInt::from(coeff);
            act0 += x0 * &c_big;
            act_r += dr * c_big;
        }
        let (lo_opt, hi_opt) = range.bounds();
        if act_r.is_positive() {
            if hi_opt.is_some() {
                return false;
            }
            if let Some(lo) = lo_opt {
                let lo_r = BigRational::from_integer(BigInt::from(lo));
                if act0 < lo_r {
                    let req = (&lo_r - &act0) / &act_r;
                    if req > min_t {
                        min_t = req;
                    }
                }
            }
        } else if act_r.is_negative() {
            if lo_opt.is_some() {
                return false;
            }
            if let Some(hi) = hi_opt {
                let hi_r = BigRational::from_integer(BigInt::from(hi));
                if act0 > hi_r {
                    let req = (&act0 - &hi_r) / (-&act_r);
                    if req > min_t {
                        min_t = req;
                    }
                }
            }
        } else {
            if let Some(lo) = lo_opt
                && act0 < BigRational::from_integer(BigInt::from(lo))
            {
                return false;
            }
            if let Some(hi) = hi_opt
                && act0 > BigRational::from_integer(BigInt::from(hi))
            {
                return false;
            }
        }
    }
    !min_t.is_negative()
}

#[cfg(test)]
mod tests {
    use milp_simplex::policy as simplex_policy;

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

    #[test]
    fn lp_refactor_policy_continuous_across_4000_row_boundary() {
        let mut prev_pivots_per_row: Option<f64> = None;
        for rows in [2_000_usize, 3_999, 4_001, 6_000] {
            let mut lm = lp::LpModel::new();
            let edge_count = rows * 2;
            let mut vars = Vec::with_capacity(edge_count);
            for _ in 0..edge_count {
                vars.push(lm.real_var(0.0..=10.0).expect("var"));
            }
            let mut obj_terms = Vec::with_capacity(edge_count);
            for (idx, &v) in vars.iter().enumerate() {
                obj_terms.push((v, i64::try_from((idx % 7) + 1).expect("cost")));
            }
            lm.set_objective(model::Sense::Minimize, obj_terms)
                .expect("obj");
            let mut node_terms: Vec<Vec<(lp::Var, i64)>> = vec![Vec::new(); rows];
            for r in 0..rows {
                let next_a = (r + 1) % rows;
                let next_b = (r + 7) % rows;
                let va = vars.get(2 * r).copied().expect("va");
                let vb = vars.get(2 * r + 1).copied().expect("vb");
                node_terms.get_mut(r).expect("tail").push((va, 1));
                node_terms.get_mut(next_a).expect("head a").push((va, -1));
                node_terms.get_mut(r).expect("tail").push((vb, 1));
                node_terms.get_mut(next_b).expect("head b").push((vb, -1));
            }
            for (r, terms) in node_terms.into_iter().enumerate() {
                let demand = if r + 1 < rows && r.is_multiple_of(2) {
                    1
                } else if r.is_multiple_of(2) {
                    0
                } else {
                    -1
                };
                lm.add_eq(terms, demand).expect("node balance");
            }
            let mut solver = lm.build().expect("build");
            assert_eq!(
                solver.session.policy().refactor.trigger,
                simplex_policy::RefactorTrigger::Amortised,
                "rows={rows} must inherit RefactorTrigger::Amortised without a 4000-row wall"
            );
            let sol = solver
                .solve_with(&lp::LpOptions::new().with_presolve(lp::LpPresolve::Off))
                .expect("solve");
            assert_eq!(
                sol.status(),
                lp::Status::Optimal,
                "rows={rows} stop={:?}",
                sol.stop_reason()
            );
            let ratio = sol.pivots() as f64 / rows as f64;
            if let Some(prev) = prev_pivots_per_row {
                assert!(
                    (ratio - prev).abs() <= 0.5,
                    "unexpected discontinuity at rows={rows}: {prev} -> {ratio}"
                );
            }
            prev_pivots_per_row = Some(ratio);
        }
    }
}
