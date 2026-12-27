//! Incremental warm-started exact LP session implementing [`crate::ExactLpRelaxation`].
//!
//! Uses a single caller-threaded [`clock::DetClock`] with nested [`clock::ClockFrame`]s across
//! presolve, main simplex solve, recession-cone analysis, surrogate feasibility checks, and basis
//! polishing. Bound tightenings compatible with the active column scales mutate the underlying
//! simplex session in place and unwind incrementally on [`crate::ExactLpRelaxation::restore`]; full
//! rebuilds happen only when a fractional tightening forces a column-scale change.

mod farkas;
pub(crate) mod model;
pub(crate) mod solve;
mod surrogate;
#[cfg(test)]
mod tests;
mod trail;

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use milp_core::{check, clock, domain, exec, problem, raw, scale as core_scale};
use milp_exact::{integer, number};
use milp_simplex::{policy as simplex_policy, session as simplex_session};

pub use self::model::SessionModel;
use crate::polish;
use crate::scale;

static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);

/// Encapsulated lifecycle state tracking eligibility for clean exact presolve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SessionPhase {
    /// No trail edits, cut appends, objective replacements, or prior pivots have occurred.
    Clean,
    /// Session has been modified or already solved.
    Modified,
}

/// Incremental warm-started exact LP relaxation session.
pub struct ExactLpSession {
    solver_id: u64,
    phase: SessionPhase,
    session: simplex_session::Session,
    policy: simplex_policy::SimplexPolicy,
    execution: exec::Execution,
    model: SessionModel,
    trail: Vec<trail::TrailEntry>,
    next_trail_stamp: u64,
    pivots_offset: u64,
    work_sub_ticks: u64,
}

impl fmt::Debug for ExactLpSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExactLpSession")
            .field("num_vars", &self.num_vars())
            .field("num_rows", &self.num_rows())
            .field("pivots", &self.pivots())
            .field("work_units", &self.work_units())
            .finish()
    }
}

/// Returns the scale of every column of `prob`: its rescale map's for the original columns, and
/// one for the synthetic columns that scaling appends after them.
///
/// Synthetic columns are cost-free and meet [`check::check_synthetic_columns`]. Any other uncovered
/// column would be reported in the wrong units, so it is refused.
fn problem_col_scales(prob: &problem::Problem) -> Result<Vec<number::Rational>, crate::LpError> {
    let num_vars = prob.columns().len();
    let Some(rescale) = prob.rescale() else {
        return Ok(vec![number::Rational::one(); num_vars]);
    };
    let num_original = rescale.num_original_columns();
    if num_original > num_vars {
        return Err(crate::LpError::NotPureLp {
            reason: "rescale map covers more columns than the problem has",
        });
    }
    let is_cost_free = prob
        .objectives()
        .objectives()
        .iter()
        .flat_map(problem::objective::Objective::terms)
        .all(|&(col, _)| col.slot() < num_original);
    if !is_cost_free || check::check_synthetic_columns(prob, num_original).is_err() {
        return Err(crate::LpError::NotPureLp {
            reason: "rescale map leaves out a column that scaling did not add",
        });
    }

    let mut scales = rescale.column_scales().to_vec();
    scales.resize(num_vars, number::Rational::one());

    Ok(scales)
}

/// Unscaled exact rational linear row tuple `(terms, lower, upper)` accepted by
/// [`ExactLpSession::from_rational`].
pub type RationalRowSpec = (
    Vec<(crate::Var, number::Rational)>,
    Option<number::Rational>,
    Option<number::Rational>,
);

impl ExactLpSession {
    /// Constructs a session from pre-scaled mirror components and simplex policy.
    ///
    /// Every final basis is verified exactly here, so the policy's
    /// [`simplex_policy::Sharpness`] is always turned on.
    pub fn from_parts(
        prime_bounds: Vec<(Option<i64>, Option<i64>)>,
        rows: Vec<crate::MirrorRow>,
        objective: crate::MirrorObjective,
        col_scales: Vec<number::Rational>,
        mut policy: simplex_policy::SimplexPolicy,
    ) -> Result<Self, crate::LpError> {
        if col_scales.len() != prime_bounds.len() {
            return Err(crate::LpError::Simplex {
                detail: format!(
                    "column scale count ({}) does not match variable count ({})",
                    col_scales.len(),
                    prime_bounds.len()
                ),
            });
        }
        policy.sharpness = simplex_policy::Sharpness::On;
        let (sess, col_ids, row_ids) =
            model::rebuild_simplex_session(&prime_bounds, &rows, &objective, policy)?;
        let model = SessionModel::new(col_ids, row_ids, prime_bounds, rows, objective, col_scales);

        Ok(Self {
            solver_id: NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed),
            phase: SessionPhase::Clean,
            session: sess,
            policy,
            execution: exec::Execution::Inline,
            model,
            trail: Vec::new(),
            next_trail_stamp: 1,
            pivots_offset: 0,
            work_sub_ticks: 0,
        })
    }

    /// Constructs a session directly from unscaled exact rational variable bounds, linear rows,
    /// and objective specification.
    pub fn from_rational(
        var_bounds: &[(Option<number::Rational>, Option<number::Rational>)],
        rows: &[RationalRowSpec],
        sense: crate::LpSense,
        obj_terms: &[(crate::Var, number::Rational)],
        obj_constant: &number::Rational,
        policy: simplex_policy::SimplexPolicy,
    ) -> Result<Self, crate::LpError> {
        let num_vars = var_bounds.len();
        let mut prime_bounds = Vec::with_capacity(num_vars);
        let mut col_scales = Vec::with_capacity(num_vars);
        for (lo, hi) in var_bounds {
            let (scaled_b, cs) = scale::scale_col_bounds(lo.as_ref(), hi.as_ref())?;
            prime_bounds.push(scaled_b);
            col_scales.push(cs);
        }

        let mut mirror_rows = Vec::with_capacity(rows.len());
        for (terms, lower, upper) in rows {
            let row = model::scale_rational_mirror_row(
                terms,
                lower.as_ref(),
                upper.as_ref(),
                &col_scales,
            )?;
            mirror_rows.push(row);
        }

        let mut mapped_obj = Vec::with_capacity(obj_terms.len());
        for (v, c) in obj_terms {
            if v.index() >= num_vars {
                return Err(crate::LpError::UnknownVar(*v));
            }
            mapped_obj.push((v.index(), c.clone()));
        }
        let mirror_obj = scale::scale_objective(sense, &mapped_obj, obj_constant, &col_scales)?;

        Self::from_parts(prime_bounds, mirror_rows, mirror_obj, col_scales, policy)
    }

    /// Constructs a session directly from a pre-scaled [`core_scale::ScaledSpec`].
    ///
    /// Coordinates remain **scaled** (callers must unscale primals, objectives, dual bounds, and
    /// recession rays via `spec.rescale`), integrality is relaxed to continuous bounds, and
    /// duplicate or out-of-range column indices and infeasible empty rows are rejected.
    pub fn from_scaled_spec(
        spec: &core_scale::ScaledSpec,
        policy: simplex_policy::SimplexPolicy,
    ) -> Result<Self, crate::LpError> {
        if spec.objectives.len() > 1 {
            return Err(crate::LpError::NotPureLp {
                reason: "scaled spec defines multiple objectives",
            });
        }

        let num_vars = spec.columns.len();
        let prime_bounds: Vec<(Option<i64>, Option<i64>)> = spec
            .columns
            .iter()
            .map(|col| (col.lower_side.finite(), col.upper_side.finite()))
            .collect();

        let mut seen = vec![0_u32; num_vars];
        let mut stamp = 0_u32;

        let mut mirror_rows = Vec::with_capacity(spec.rows.len());
        for row in &spec.rows {
            if row.terms.is_empty() {
                let (lo, hi) = row.range.bounds();
                if lo.is_some_and(|v| v > 0) || hi.is_some_and(|v| v < 0) {
                    return Err(crate::LpError::UnreachableRow);
                }
                mirror_rows.push(crate::MirrorRow {
                    terms: Vec::new(),
                    range: None,
                    scale: number::Rational::one(),
                });
                continue;
            }
            let mark = next_stamp(&mut stamp, &mut seen);
            let mut terms = Vec::with_capacity(row.terms.len());
            for &(idx, coeff) in &row.terms {
                let Some(slot) = seen.get_mut(idx) else {
                    return Err(out_of_range_var_err(idx));
                };
                if *slot == mark {
                    return Err(crate::LpError::Simplex {
                        detail: format!("duplicate column index {idx} in row"),
                    });
                }
                *slot = mark;
                terms.push((idx, coeff.get()));
            }
            mirror_rows.push(crate::MirrorRow {
                terms,
                range: Some(row.range),
                scale: number::Rational::one(),
            });
        }

        let (obj_terms, sigma) = match spec.objectives.first() {
            None => (Vec::new(), number::Rational::one()),
            Some(obj) => {
                let mark = next_stamp(&mut stamp, &mut seen);
                let mut g = 0_u64;
                for &(idx, coeff) in &obj.terms {
                    let Some(slot) = seen.get_mut(idx) else {
                        return Err(out_of_range_var_err(idx));
                    };
                    if *slot == mark {
                        return Err(crate::LpError::Simplex {
                            detail: format!("duplicate column index {idx} in objective"),
                        });
                    }
                    *slot = mark;
                    if g != 1 {
                        g = integer::gcd_u64(g, coeff.get().unsigned_abs());
                    }
                }
                if g > 1 {
                    let divisor = i64::try_from(g).map_err(|_| crate::LpError::Overflow)?;
                    let terms = obj
                        .terms
                        .iter()
                        .map(|&(idx, coeff)| (idx, coeff.get() / divisor))
                        .collect();
                    let sigma = number::Rational::new(1, i128::from(g))
                        .map_err(|_| crate::LpError::Overflow)?;
                    (terms, sigma)
                } else {
                    let terms = obj
                        .terms
                        .iter()
                        .map(|&(idx, coeff)| (idx, coeff.get()))
                        .collect();
                    (terms, number::Rational::one())
                }
            }
        };

        let mirror_obj = crate::MirrorObjective {
            sense: crate::LpSense::Minimize,
            terms: obj_terms,
            rescale: core_scale::ObjectiveRescale::new(
                raw::RawSense::Minimize,
                sigma,
                number::Rational::zero(),
            ),
        };
        let col_scales = vec![number::Rational::one(); num_vars];

        Self::from_parts(prime_bounds, mirror_rows, mirror_obj, col_scales, policy)
    }

    /// Lowers a pure single-level continuous [`problem::Problem`] into an [`ExactLpSession`].
    pub fn from_problem(
        prob: &problem::Problem,
        policy: simplex_policy::SimplexPolicy,
    ) -> Result<Self, crate::LpError> {
        let levels: Vec<_> = prob.objectives().levels().collect();
        if levels.len() != 1 {
            return Err(crate::LpError::NotPureLp {
                reason: "problem defines multiple objective levels",
            });
        }
        if !prob.families().is_empty() {
            return Err(crate::LpError::NotPureLp {
                reason: "problem registers lazy constraint families",
            });
        }
        for (_, item) in prob.constraints().iter() {
            if item.as_linear().is_none() {
                return Err(crate::LpError::NotPureLp {
                    reason: "problem contains non-linear constraints",
                });
            }
        }
        for (_, col) in prob.columns().iter() {
            if col.integrality() != problem::column::Integrality::Continuous {
                return Err(crate::LpError::NotPureLp {
                    reason: "problem contains integer variables",
                });
            }
        }

        let num_vars = prob.columns().len();
        let mut prime_bounds = Vec::with_capacity(num_vars);
        for (_, col) in prob.columns().iter() {
            let lo = match col.lower() {
                problem::column::Side::Finite(v) => Some(v),
                problem::column::Side::Free => None,
            };
            let hi = match col.upper() {
                problem::column::Side::Finite(v) => Some(v),
                problem::column::Side::Free => None,
            };
            prime_bounds.push((lo, hi));
        }

        let col_scales = problem_col_scales(prob)?;

        let mut mirror_rows = Vec::with_capacity(prob.constraints().len());
        for (_, item) in prob.constraints().iter() {
            let Some(lin) = item.as_linear() else {
                return Err(crate::LpError::NotPureLp {
                    reason: "non-linear constraint encountered",
                });
            };
            let terms: Vec<(usize, i64)> = lin
                .terms()
                .iter()
                .map(|&(cid, coeff)| (cid.slot(), coeff))
                .collect();
            mirror_rows.push(crate::MirrorRow {
                terms,
                range: Some(lin.range()),
                scale: number::Rational::one(),
            });
        }

        let Some(&(_, lvl0)) = levels.first() else {
            return Err(crate::LpError::NotPureLp {
                reason: "problem has no objective level",
            });
        };
        let core_obj =
            prob.objectives()
                .objective(lvl0.objective())
                .ok_or(crate::LpError::NotPureLp {
                    reason: "missing primary objective terms",
                })?;
        let obj_terms: Vec<(usize, i64)> = core_obj
            .terms()
            .iter()
            .map(|&(cid, c)| (cid.slot(), c))
            .collect();
        let obj_rescale = match prob
            .rescale()
            .and_then(|rs| rs.objectives().get(lvl0.objective().slot()))
        {
            Some(or) => or.clone(),
            None => milp_core::scale::ObjectiveRescale::new(
                milp_core::raw::RawSense::Minimize,
                number::Rational::one(),
                number::Rational::from(lvl0.offset()),
            ),
        };
        let sense = crate::LpSense::from_raw(obj_rescale.sense());

        Self::from_parts(
            prime_bounds,
            mirror_rows,
            crate::MirrorObjective {
                sense,
                terms: obj_terms,
                rescale: obj_rescale,
            },
            col_scales,
            policy,
        )
    }

    /// Number of structural LP variables.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.model.num_vars()
    }

    /// Number of user-declared and appended rows.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.model.num_rows()
    }

    /// Cumulative simplex pivots executed by this session.
    #[must_use]
    pub fn pivots(&self) -> u64 {
        self.pivots_offset
            .saturating_add(self.session.counters().pivots)
    }

    /// Cumulative deterministic work units expended by this session.
    #[must_use]
    pub const fn work_units(&self) -> u64 {
        clock::DetClock::sub_ticks_to_work_units(self.work_sub_ticks)
    }

    /// Returns the active simplex policy.
    #[must_use]
    pub const fn policy(&self) -> &simplex_policy::SimplexPolicy {
        &self.policy
    }

    /// Sets how the two engines racing on a cold solve run: side by side given two or more
    /// workers, otherwise in turn. Solutions, work and pivots are the same either way.
    ///
    /// Every solve asks for a nested executor again, so a session handed to a worker of a running
    /// epoch solves inline there.
    pub fn set_execution(&mut self, execution: exec::Execution) {
        self.execution = execution;
    }

    // The executor a solve starting on this thread may use: one worker for each racing engine.
    fn nested_execution(&self) -> exec::Execution {
        let engines = exec::WorkerCount::new(2).unwrap_or(exec::WorkerCount::ONE);

        self.execution.sub_executor(engines)
    }

    /// Returns a read-only borrow of the underlying simplex session.
    #[must_use]
    pub const fn inner_session(&self) -> &simplex_session::Session {
        &self.session
    }

    /// Returns a read-only borrow of the active scaled mirror model.
    #[must_use]
    pub const fn mirror(&self) -> &SessionModel {
        &self.model
    }

    /// Returns the active unscaled exact bounds of `var`, or `None` if unknown.
    #[must_use]
    pub fn bounds(&self, var: crate::Var) -> Option<scale::EndpointPair<number::Rational>> {
        self.model.unscaled_bounds(var)
    }

    /// Appends a rational constraint `lower <= terms <= upper` in place, keeping the warm basis.
    pub fn add_rational_row(
        &mut self,
        terms: &[(crate::Var, number::Rational)],
        lower: Option<number::Rational>,
        upper: Option<number::Rational>,
    ) -> Result<crate::Row, crate::LpError> {
        self.phase = SessionPhase::Modified;
        model::append_rational_row(
            &mut self.model,
            &mut self.session,
            terms,
            lower.as_ref(),
            upper.as_ref(),
        )
    }

    /// Replaces the active objective in place while retaining the warm basis.
    pub fn replace_objective(
        &mut self,
        sense: crate::LpSense,
        terms: &[(crate::Var, number::Rational)],
        constant: &number::Rational,
    ) -> Result<(), crate::LpError> {
        self.phase = SessionPhase::Modified;
        model::replace_objective(&mut self.model, &mut self.session, sense, terms, constant)
    }
}

impl crate::ExactLpRelaxation for ExactLpSession {
    fn solve(
        &mut self,
        opts: &crate::LpOptions,
        clock: &mut clock::DetClock,
    ) -> Result<crate::LpSolution, crate::LpError> {
        self.solve_inner(opts, clock)
    }

    fn tighten_bound(
        &mut self,
        var: crate::Var,
        side: crate::Side,
        value: &number::Rational,
    ) -> Result<crate::Tightened, crate::LpError> {
        self.phase = SessionPhase::Modified;
        trail::tighten_bound(
            trail::TrailState {
                model: &mut self.model,
                session: &mut self.session,
                policy: self.policy,
                trail: &mut self.trail,
                next_trail_stamp: &mut self.next_trail_stamp,
                pivots_offset: &mut self.pivots_offset,
            },
            var,
            side,
            value,
        )
    }

    fn add_cut_row(
        &mut self,
        terms: &[(crate::Var, number::Rational)],
        range: Option<domain::Range>,
    ) -> Result<crate::Row, crate::LpError> {
        self.phase = SessionPhase::Modified;
        let (lower, upper) = match range {
            Some(r) => {
                let (lo, hi) = r.bounds();
                (
                    lo.map(|v| number::Rational::from(i128::from(v))),
                    hi.map(|v| number::Rational::from(i128::from(v))),
                )
            }
            None => (None, None),
        };
        if range.is_none() {
            let slot =
                u32::try_from(self.model.num_rows()).map_err(|_| crate::LpError::Overflow)?;
            self.model.push_empty_row();
            return Ok(crate::Row::from_slot(slot));
        }
        model::append_rational_row(
            &mut self.model,
            &mut self.session,
            terms,
            lower.as_ref(),
            upper.as_ref(),
        )
    }

    fn mark(&mut self) -> crate::Mark {
        crate::Mark::new(
            self.solver_id,
            self.model.scale_gen(),
            self.trail.len(),
            self.trail.last().map(trail::TrailEntry::stamp),
            self.session.mark(),
        )
    }

    fn restore(&mut self, mark: crate::Mark) -> Result<(), crate::LpError> {
        trail::restore(
            self.solver_id,
            &mut self.model,
            &mut self.session,
            self.policy,
            &mut self.trail,
            &mut self.pivots_offset,
            mark,
        )
    }

    fn estimated_kappa(&self) -> Option<f64> {
        polish::estimated_kappa(
            self.model.rows(),
            self.model.col_ids(),
            self.model.row_ids(),
            &self.session,
        )
    }
}

fn next_stamp(stamp: &mut u32, seen: &mut [u32]) -> u32 {
    let next = stamp.wrapping_add(1);
    if next == 0 {
        seen.fill(0);
        *stamp = 1;
    } else {
        *stamp = next;
    }
    *stamp
}

pub(crate) fn map_simplex_append_err(err: simplex_session::rowset::Error) -> crate::LpError {
    match err {
        simplex_session::rowset::Error::Invariant(fault) => crate::map_simplex_invariant_err(fault),
        other => crate::LpError::Simplex {
            detail: other.to_string(),
        },
    }
}

fn out_of_range_var_err(idx: usize) -> crate::LpError {
    match u32::try_from(idx) {
        Ok(raw_slot) => crate::LpError::UnknownVar(crate::Var::from_slot(raw_slot)),
        Err(_) => crate::LpError::Overflow,
    }
}
