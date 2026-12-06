//! Unified exact candidate evaluation, presolve uncrushing, continuous completion,
//! capability-aware lazy constraint enforcement, and independent verification.
//!
//! Supports both single-level problems and multi-level lexicographic formulations carrying held
//! earlier-level objective constraints. Reduced integral points are lifted via
//! [`milp_presolve::postsolve::Postsolve`], continuous variables are completed exactly via
//! [`milp_lp::completion::Completion`] (Dixon $p$-adic lifting with word-operation-capped
//! Markowitz fallback), registered [`milp_core::space::lazy::LazyFamily`] constraints are
//! checked/completed/separated honoring their declared [`milp_core::space::lazy::Capabilities`]
//! and [`milp_core::space::lazy::LazyFamily::locks`], and every accepted point is independently
//! verified by [`milp_core::check::check_problem`] and optionally [`milp_core::check::check_raw`].
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, Daniel G. Espinoza (2007). Exact solutions
//!   to linear programming problems. Operations Research Letters 35(6):693-699.
//! - John D. Dixon (1982). Exact solution of linear equations using p-adic expansions.
//!   Numerische Mathematik 40(1):137-141.
//! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual
//!   proof analysis in a numerically exact MIP solver. arXiv:2403.13567.

use std::sync::atomic::{AtomicBool, Ordering};

use num_traits::ToPrimitive as _;
use thiserror::Error;

use milp_core::certificate;
use milp_core::model::{column, level, problem, row, value};
use milp_core::space::{hold, lazy, point};
use milp_core::{check, clock, raw, scale};
use milp_exact::{linear, number};
use milp_lp::{completion, solver};
use milp_presolve::postsolve;

/// Candidate point representation submitted to [`CandidateEvaluator`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CandidatePoint {
    /// Integral (or reduced) point in presolved coordinates requiring uncrushing and optional
    /// continuous completion.
    ReducedIntegral(point::Point),
    /// Complete point in presolved coordinates with both integer and continuous `i64` values.
    ReducedComplete(point::Point),
    /// Integral assignment in original [`problem::MipProblem`] coordinates.
    OriginalIntegral(point::Point),
    /// Exact rational vector in original [`problem::MipProblem`] coordinates.
    OriginalRational(Vec<number::Rational>),
}

/// Comparison rule applied against an optional active-level cutoff bound.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CutoffRule {
    /// Accept points with `active_objective <= cutoff`.
    #[default]
    AtMost,
    /// Accept only points strictly improving `active_objective < cutoff`.
    StrictlyBetter,
}

/// Reason a candidate point was rejected by [`CandidateEvaluator`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum RejectionReason {
    /// Uncrushing a reduced point overflowed `i64` or failed length invariants.
    #[error("postsolve uncrushing failed or overflowed")]
    PostsolveFailed,
    /// Continuous completion terminated without an exact feasible assignment.
    #[error("continuous completion ended with status {0:?}")]
    Completion(completion::CompletionStatus),
    /// Independent exact verification against [`problem::MipProblem`] failed.
    #[error("problem check failed: {0}")]
    ProblemViolation(#[from] check::Violation),
    /// Independent exact verification against unscaled [`raw::RawModel`] failed.
    #[error("raw model check failed: {0}")]
    RawViolation(check::Violation),
    /// Unscaling primal values via [`scale::Rescale`] failed.
    #[error("rescaling failed: {0}")]
    Scale(#[from] scale::ScaleError),
    /// A held lexicographic level limit was violated by the completed point.
    #[error("held lexicographic level {level:?} limit violated")]
    HeldLevelViolated {
        /// Violated held level identifier.
        level: level::Id,
    },
    /// Candidate did not satisfy the active objective cutoff rule.
    #[error("candidate does not improve active objective cutoff")]
    Cutoff,
    /// One or more [`lazy::LazyFamily`] constraints rejected the point without valid repair.
    #[error("lazy constraint family rejected candidate")]
    LazyViolated,
    /// Evaluation halted promptly on cooperative cancellation.
    #[error("candidate evaluation cancelled")]
    Cancelled,
}

/// Exact verified primal candidate produced by [`CandidateEvaluator::evaluate`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcceptedCandidate {
    /// Exact rational primal vector in [`problem::MipProblem`] coordinates.
    pub values: Vec<number::Rational>,
    /// Optional unscaled rational primal vector in [`raw::RawModel`] coordinates.
    pub raw_values: Option<Vec<number::Rational>>,
    /// Exact objective values across all lexicographic levels of [`problem::MipProblem`].
    pub level_values: Vec<number::Rational>,
    /// Optional exact objective values evaluated directly on [`raw::RawModel`].
    pub raw_objectives: Option<Vec<number::Rational>>,
    /// Exact objective value at the active lexicographic level.
    pub active_value: number::Rational,
    /// Whether continuous completion certified dual optimality for the integer assignment.
    pub optimality: certificate::Optimality,
}

impl AcceptedCandidate {
    /// Creates an [`AcceptedCandidate`] record.
    #[must_use]
    pub fn new(
        values: Vec<number::Rational>,
        level_values: Vec<number::Rational>,
        active_value: number::Rational,
        optimality: certificate::Optimality,
    ) -> Self {
        Self {
            values,
            raw_values: None,
            level_values,
            raw_objectives: None,
            active_value,
            optimality,
        }
    }
}

/// Result returned by [`CandidateEvaluator::evaluate`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvaluationOutcome {
    /// Candidate was completed (if needed), lazy-checked, and independently verified exact.
    Accepted {
        /// Verified candidate payload.
        candidate: AcceptedCandidate,
        /// Any globally valid lazy rows separated before/during family completion.
        separated_lazy_rows: Vec<(lazy::Id, row::Row)>,
    },
    /// Candidate failed verification or cutoff rules.
    Rejected {
        /// Exact rejection cause.
        reason: RejectionReason,
        /// Any globally valid lazy rows discovered by rejecting families.
        violated_lazy_rows: Vec<(lazy::Id, row::Row)>,
    },
}

/// Read-only problem, lexicographic hold, and verification context for [`CandidateEvaluator`].
#[non_exhaustive]
#[derive(Clone)]
pub struct EvaluationContext<'a> {
    /// Original (unpresolved) canonical [`problem::MipProblem`].
    pub problem: &'a problem::MipProblem,
    /// Bidirectional postsolve map between presolved and `problem` coordinates.
    pub postsolve: &'a postsolve::Postsolve,
    /// Optional unscaled [`raw::RawModel`] for independent raw verification.
    pub raw_model: Option<&'a raw::RawModel>,
    /// Optional [`scale::Rescale`] pairing `problem` with `raw_model`.
    pub rescale: Option<&'a scale::Rescale>,
    /// Active lexicographic level being solved.
    pub active_level: level::Id,
    /// Held limits from completed higher-priority lexicographic levels.
    pub held: &'a [hold::Hold],
    /// Optional exact rational cutoff on `active_level`.
    pub cutoff: Option<number::Rational>,
    /// Rule applied when comparing against `cutoff`.
    pub cutoff_rule: CutoffRule,
    /// Word-operation limit for Markowitz fallback in [`completion::Completion`].
    pub markowitz_limit: linear::Limit,
    /// Optional simplex pivot limit for continuous completion.
    pub pivot_limit: Option<solver::PivotLimit>,
    /// Optional cooperative cancellation signal.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> EvaluationContext<'a> {
    /// Creates an evaluation context for `problem` at `active_level` with no presolve map.
    #[must_use]
    pub fn new(
        problem: &'a problem::MipProblem,
        postsolve: &'a postsolve::Postsolve,
        active_level: level::Id,
    ) -> Self {
        Self {
            problem,
            postsolve,
            raw_model: None,
            rescale: None,
            active_level,
            held: &[],
            cutoff: None,
            cutoff_rule: CutoffRule::AtMost,
            markowitz_limit: linear::Limit::Steps(1_000_000),
            pivot_limit: None,
            cancel: None,
        }
    }

    /// Attaches unscaled `raw_model` and `rescale` for independent raw-model verification.
    #[must_use]
    pub const fn with_raw(
        mut self,
        raw_model: &'a raw::RawModel,
        rescale: &'a scale::Rescale,
    ) -> Self {
        self.raw_model = Some(raw_model);
        self.rescale = Some(rescale);
        self
    }

    /// Attaches held earlier-level limits.
    #[must_use]
    pub const fn with_held(mut self, held: &'a [hold::Hold]) -> Self {
        self.held = held;
        self
    }

    /// Attaches an active-level exact cutoff and comparison rule.
    #[must_use]
    pub fn with_cutoff(mut self, cutoff: number::Rational, rule: CutoffRule) -> Self {
        self.cutoff = Some(cutoff);
        self.cutoff_rule = rule;
        self
    }

    /// Attaches an optional cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// Unified exact candidate evaluator and lazy-constraint dispatcher.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CandidateEvaluator;

impl CandidateEvaluator {
    /// Creates a [`CandidateEvaluator`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Queries aggregated lazy-family column locks on `column`.
    ///
    /// Returns `None` if any registered [`lazy::LazyFamily`] returns `None` (indicating dual
    /// reductions on `column` must be disabled), or the saturating sum of `(down, up)` locks across
    /// all registered families otherwise.
    #[must_use]
    pub fn combined_lazy_locks(
        problem: &problem::MipProblem,
        column: column::Id,
    ) -> Option<lazy::Locks> {
        let mut down_sum = 0_u32;
        let mut up_sum = 0_u32;
        for family in problem.families().iter() {
            let locks = family.locks(column)?;
            down_sum = down_sum.saturating_add(locks.down());
            up_sum = up_sum.saturating_add(locks.up());
        }

        Some(lazy::Locks::new(down_sum, up_sum))
    }

    /// Separates globally valid lazy rows at a floating-point relaxation `relaxed` point,
    /// querying ONLY families whose [`lazy::LazyFamily::capabilities`] is
    /// [`lazy::Capabilities::Fractional`].
    pub fn separate_fractional(
        problem: &problem::MipProblem,
        relaxed: &point::Relaxed,
        clock: &mut clock::WorkClock,
    ) -> Vec<(lazy::Id, row::Row)> {
        let mut separated = Vec::new();
        for family in problem.families().iter() {
            if family.capabilities() != lazy::Capabilities::Fractional {
                continue;
            }
            let mut rows = Vec::new();
            let mut meter = lazy::Meter::default();
            family.separate(relaxed, &mut rows, &mut meter);
            charge_meter(clock, &meter, 1);
            for r in rows {
                separated.push((family.id(), r));
            }
        }

        separated
    }

    /// Evaluates an original-space `candidate` against `problem` at `active_level` without any
    /// presolve coordinate mapping.
    pub fn evaluate_original(
        &self,
        problem: &problem::MipProblem,
        active_level: level::Id,
        candidate: CandidatePoint,
        clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> EvaluationOutcome {
        let identity = postsolve::Postsolve::identity();
        let ctx = EvaluationContext::new(problem, &identity, active_level).with_cancel(cancel);

        self.evaluate(&ctx, candidate, clock)
    }

    /// Evaluates `candidate` against `ctx`, returning [`EvaluationOutcome::Accepted`] with exact
    /// rational primal/objective values or [`EvaluationOutcome::Rejected`] with diagnostics.
    pub fn evaluate(
        &self,
        ctx: &EvaluationContext<'_>,
        candidate: CandidatePoint,
        clock: &mut clock::WorkClock,
    ) -> EvaluationOutcome {
        if is_cancelled(ctx.cancel) {
            return EvaluationOutcome::Rejected {
                reason: RejectionReason::Cancelled,
                violated_lazy_rows: Vec::new(),
            };
        }

        let has_continuous = ctx
            .problem
            .columns()
            .iter()
            .any(|(_, col)| col.integrality() == column::Integrality::Continuous);

        let (mut rational_values, mut optimality) = match candidate {
            CandidatePoint::OriginalRational(vals) => (vals, certificate::Optimality::Unproved),
            CandidatePoint::OriginalIntegral(pt) => {
                if has_continuous {
                    match complete_from_integral(ctx, &pt, clock) {
                        Ok(res) => res,
                        Err(reason) => {
                            return EvaluationOutcome::Rejected {
                                reason,
                                violated_lazy_rows: Vec::new(),
                            };
                        }
                    }
                } else {
                    (
                        pt.values()
                            .iter()
                            .copied()
                            .map(number::Rational::from)
                            .collect(),
                        certificate::Optimality::Proved,
                    )
                }
            }
            CandidatePoint::ReducedComplete(pt) => {
                let Some(lifted) = ctx.postsolve.try_uncrush(&pt) else {
                    return EvaluationOutcome::Rejected {
                        reason: RejectionReason::PostsolveFailed,
                        violated_lazy_rows: Vec::new(),
                    };
                };
                clock.record(
                    clock::CounterFamily::Setup,
                    u64::try_from(lifted.values().len()).unwrap_or(u64::MAX),
                );
                let cand_vals: Vec<number::Rational> = lifted
                    .values()
                    .iter()
                    .copied()
                    .map(number::Rational::from)
                    .collect();
                if check::check_problem(ctx.problem, &cand_vals, check::CheckMode::Integral).is_ok()
                {
                    (cand_vals, certificate::Optimality::Unproved)
                } else if has_continuous {
                    match complete_from_integral(ctx, &lifted, clock) {
                        Ok(res) => res,
                        Err(reason) => {
                            return EvaluationOutcome::Rejected {
                                reason,
                                violated_lazy_rows: Vec::new(),
                            };
                        }
                    }
                } else {
                    (cand_vals, certificate::Optimality::Proved)
                }
            }
            CandidatePoint::ReducedIntegral(pt) => {
                let Some(lifted) = ctx.postsolve.try_uncrush(&pt) else {
                    return EvaluationOutcome::Rejected {
                        reason: RejectionReason::PostsolveFailed,
                        violated_lazy_rows: Vec::new(),
                    };
                };
                clock.record(
                    clock::CounterFamily::Setup,
                    u64::try_from(lifted.values().len()).unwrap_or(u64::MAX),
                );
                if has_continuous {
                    match complete_from_integral(ctx, &lifted, clock) {
                        Ok(res) => res,
                        Err(reason) => {
                            return EvaluationOutcome::Rejected {
                                reason,
                                violated_lazy_rows: Vec::new(),
                            };
                        }
                    }
                } else {
                    (
                        lifted
                            .values()
                            .iter()
                            .copied()
                            .map(number::Rational::from)
                            .collect(),
                        certificate::Optimality::Proved,
                    )
                }
            }
        };

        let mut separated_lazy_rows = Vec::new();
        if !ctx.problem.families().is_empty() {
            match enforce_lazy_families(ctx, &mut rational_values, &mut separated_lazy_rows, clock)
            {
                Ok(completed_by_lazy) => {
                    if completed_by_lazy && has_continuous {
                        optimality = certificate::Optimality::Unproved;
                    }
                }
                Err(reason) => {
                    return EvaluationOutcome::Rejected {
                        reason,
                        violated_lazy_rows: separated_lazy_rows,
                    };
                }
            }
        }

        let level_values =
            match check::check_problem(ctx.problem, &rational_values, check::CheckMode::Integral) {
                Ok(vals) => vals,
                Err(err) => {
                    return EvaluationOutcome::Rejected {
                        reason: RejectionReason::ProblemViolation(err),
                        violated_lazy_rows: separated_lazy_rows,
                    };
                }
            };
        clock.record(
            clock::CounterFamily::Setup,
            u64::try_from(ctx.problem.rows().len().saturating_add(1)).unwrap_or(u64::MAX),
        );

        for hold_limit in ctx.held {
            let Some(val) = level_values.get(hold_limit.level().slot()) else {
                return EvaluationOutcome::Rejected {
                    reason: RejectionReason::HeldLevelViolated {
                        level: hold_limit.level(),
                    },
                    violated_lazy_rows: separated_lazy_rows,
                };
            };
            let limit = value_to_rational(hold_limit.limit());
            if *val > limit {
                return EvaluationOutcome::Rejected {
                    reason: RejectionReason::HeldLevelViolated {
                        level: hold_limit.level(),
                    },
                    violated_lazy_rows: separated_lazy_rows,
                };
            }
        }

        let Some(active_value) = level_values.get(ctx.active_level.slot()).cloned() else {
            return EvaluationOutcome::Rejected {
                reason: RejectionReason::Cutoff,
                violated_lazy_rows: separated_lazy_rows,
            };
        };

        if let Some(cutoff) = &ctx.cutoff {
            let passes = match ctx.cutoff_rule {
                CutoffRule::AtMost => active_value <= *cutoff,
                CutoffRule::StrictlyBetter => active_value < *cutoff,
            };
            if !passes {
                return EvaluationOutcome::Rejected {
                    reason: RejectionReason::Cutoff,
                    violated_lazy_rows: separated_lazy_rows,
                };
            }
        }

        let (raw_values, raw_objectives) = match (ctx.raw_model, ctx.rescale) {
            (Some(raw_model), Some(rescale)) => {
                let unscaled = match rescale.unscale_primal(&rational_values) {
                    Ok(vals) => vals,
                    Err(err) => {
                        return EvaluationOutcome::Rejected {
                            reason: RejectionReason::Scale(err),
                            violated_lazy_rows: separated_lazy_rows,
                        };
                    }
                };
                let raw_objs =
                    match check::check_raw(raw_model, &unscaled, check::CheckMode::Integral) {
                        Ok(objs) => objs,
                        Err(err) => {
                            return EvaluationOutcome::Rejected {
                                reason: RejectionReason::RawViolation(err),
                                violated_lazy_rows: separated_lazy_rows,
                            };
                        }
                    };
                (Some(unscaled), Some(raw_objs))
            }
            _ => (None, None),
        };

        EvaluationOutcome::Accepted {
            candidate: AcceptedCandidate {
                values: rational_values,
                raw_values,
                level_values,
                raw_objectives,
                active_value,
                optimality,
            },
            separated_lazy_rows,
        }
    }
}

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
}

fn value_to_rational(val: value::Value) -> number::Rational {
    number::Rational::new(val.numerator(), val.denominator())
        .unwrap_or_else(|_| number::Rational::from(val.numerator()))
}

fn charge_meter(clock: &mut clock::WorkClock, meter: &lazy::Meter, fallback_ops: u64) {
    let spent = meter.spent().max(meter.reported()).max(fallback_ops);
    clock.record(clock::CounterFamily::Polish, spent);
}

fn complete_from_integral(
    ctx: &EvaluationContext<'_>,
    point: &point::Point,
    clock: &mut clock::WorkClock,
) -> Result<(Vec<number::Rational>, certificate::Optimality), RejectionReason> {
    let mut fixed = Vec::new();
    for (col_id, col_def) in ctx.problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let val = point
            .value(col_id)
            .ok_or(RejectionReason::PostsolveFailed)?;
        fixed.push(completion::FixedVar::new(col_id, val));
    }

    let mut held_constraints = Vec::with_capacity(ctx.held.len());
    for hold_item in ctx.held {
        if let Some(lvl) = ctx.problem.objectives().level(hold_item.level())
            && let Some(obj) = ctx.problem.objectives().objective(lvl.objective())
        {
            let upper = value_to_rational(hold_item.limit()) - number::Rational::from(lvl.offset());
            held_constraints.push(completion::HeldConstraint::at_most(
                obj.terms().to_vec(),
                upper,
            ));
        }
    }

    let (active_costs, offset) = match ctx.problem.objectives().level(ctx.active_level) {
        Some(lvl) => {
            let terms = ctx
                .problem
                .objectives()
                .objective(lvl.objective())
                .map_or(&[][..], |obj| obj.terms());
            (terms, lvl.offset())
        }
        None => (&[][..], 0_i128),
    };

    let mut req = completion::CompletionRequest::single_level(ctx.problem, &fixed, active_costs)
        .with_held_constraints(&held_constraints)
        .with_offset(offset)
        .with_markowitz_limit(ctx.markowitz_limit);
    if let Some(cutoff) = &ctx.cutoff {
        req = req.with_cutoff(cutoff.clone());
    }
    if let Some(pivots) = ctx.pivot_limit {
        req = req.with_pivot_limit(pivots);
    }

    let result = completion::Completion::complete(&req, clock, ctx.cancel);
    match result.status {
        completion::CompletionStatus::Optimal => {
            let vals = result
                .values
                .ok_or(RejectionReason::Completion(result.status))?;
            Ok((vals, certificate::Optimality::Proved))
        }
        completion::CompletionStatus::Feasible => {
            let vals = result
                .values
                .ok_or(RejectionReason::Completion(result.status))?;
            Ok((vals, certificate::Optimality::Unproved))
        }
        completion::CompletionStatus::Aborted => Err(RejectionReason::Cancelled),
        completion::CompletionStatus::Cutoff => Err(RejectionReason::Cutoff),
        status => Err(RejectionReason::Completion(status)),
    }
}

fn enforce_lazy_families(
    ctx: &EvaluationContext<'_>,
    values: &mut Vec<number::Rational>,
    separated_out: &mut Vec<(lazy::Id, row::Row)>,
    clock: &mut clock::WorkClock,
) -> Result<bool, RejectionReason> {
    let mut integral_vec = Vec::with_capacity(values.len());
    let mut all_integral = true;
    for val in values.iter() {
        if let Some(whole) = val.as_i128().and_then(|v| i64::try_from(v).ok()) {
            integral_vec.push(whole);
        } else {
            all_integral = false;
            integral_vec.push(0);
        }
    }

    if !all_integral {
        // Fractional continuous values exist: query Fractional-capable families via `separate`,
        // and check IntegralOnly families only if all their support+owned columns are exact i64.
        let relaxed = point::Relaxed::new(
            values
                .iter()
                .map(|r| {
                    let big = r.to_big_rational();
                    big.numer().to_f64().unwrap_or(0.0) / big.denom().to_f64().unwrap_or(1.0)
                })
                .collect(),
        );
        let mut any_separated = false;
        for family in ctx.problem.families().iter() {
            if family.capabilities() == lazy::Capabilities::Fractional {
                let mut rows = Vec::new();
                let mut meter = lazy::Meter::default();
                family.separate(&relaxed, &mut rows, &mut meter);
                charge_meter(clock, &meter, 1);
                if !rows.is_empty() {
                    any_separated = true;
                    for r in rows {
                        separated_out.push((family.id(), r));
                    }
                }
            }
        }
        if any_separated {
            return Err(RejectionReason::LazyViolated);
        }

        // For families whose support and owned columns are integral, invoke `check`, attempt
        // `complete` on any rejecting families, and re-verify before accepting. Any `IntegralOnly`
        // family whose support/owned columns are non-integral fails closed.
        let mut int_ready = vec![0_i64; values.len()];
        for (slot, val) in values.iter().enumerate() {
            if let Some(whole) = val.as_i128().and_then(|v| i64::try_from(v).ok())
                && let Some(dst) = int_ready.get_mut(slot)
            {
                *dst = whole;
            }
        }
        let mut cur_point = point::Point::new(int_ready);
        let mut integral_families = Vec::new();
        let mut rejecting_indices = Vec::new();
        for family in ctx.problem.families().iter() {
            if is_cancelled(ctx.cancel) {
                return Err(RejectionReason::Cancelled);
            }
            let support_owned_integral =
                family
                    .support()
                    .iter()
                    .chain(family.owned().iter())
                    .all(|col| {
                        values
                            .get(col.slot())
                            .and_then(number::Rational::as_i128)
                            .and_then(|v| i64::try_from(v).ok())
                            .is_some()
                    });
            if !support_owned_integral {
                if family.capabilities() == lazy::Capabilities::IntegralOnly {
                    return Err(RejectionReason::LazyViolated);
                }
                continue;
            }
            let fam_idx = integral_families.len();
            integral_families.push(family);
            let mut meter = lazy::Meter::default();
            let verdict = family.check(&cur_point, &mut meter);
            charge_meter(clock, &meter, 1);
            if let lazy::Verdict::Violated { rows } = verdict {
                for r in rows {
                    separated_out.push((family.id(), r));
                }
                rejecting_indices.push(fam_idx);
            }
        }
        if rejecting_indices.is_empty() {
            return Ok(false);
        }

        for idx in rejecting_indices {
            let Some(family) = integral_families.get(idx) else {
                return Err(RejectionReason::LazyViolated);
            };
            let mut meter = lazy::Meter::default();
            let Some(next_point) = family.complete(&cur_point, &mut meter) else {
                charge_meter(clock, &meter, 1);
                return Err(RejectionReason::LazyViolated);
            };
            charge_meter(clock, &meter, 1);
            cur_point = next_point;
        }
        for family in &integral_families {
            let mut meter = lazy::Meter::default();
            let verdict = family.check(&cur_point, &mut meter);
            charge_meter(clock, &meter, 1);
            if let lazy::Verdict::Violated { rows } = verdict {
                for r in rows {
                    separated_out.push((family.id(), r));
                }
                return Err(RejectionReason::LazyViolated);
            }
        }
        for (_, cut_row) in separated_out.iter() {
            if !row_holds_i64(cut_row, &cur_point) {
                return Err(RejectionReason::LazyViolated);
            }
        }
        for family in &integral_families {
            for &col in family.owned() {
                if let Some(v) = cur_point.value(col)
                    && let Some(dst) = values.get_mut(col.slot())
                {
                    *dst = number::Rational::from(v);
                }
            }
        }

        return Ok(true);
    }

    let mut cur_point = point::Point::new(integral_vec);
    let mut rejecting_indices = Vec::new();
    for (idx, family) in ctx.problem.families().iter().enumerate() {
        if is_cancelled(ctx.cancel) {
            return Err(RejectionReason::Cancelled);
        }
        let mut meter = lazy::Meter::default();
        let verdict = family.check(&cur_point, &mut meter);
        charge_meter(clock, &meter, 1);
        if let lazy::Verdict::Violated { rows } = verdict {
            for r in rows {
                separated_out.push((family.id(), r));
            }
            rejecting_indices.push(idx);
        }
    }

    if rejecting_indices.is_empty() {
        return Ok(false);
    }

    let families: Vec<_> = ctx.problem.families().iter().collect();
    for idx in rejecting_indices {
        let Some(family) = families.get(idx) else {
            return Err(RejectionReason::LazyViolated);
        };
        let mut meter = lazy::Meter::default();
        let Some(next_point) = family.complete(&cur_point, &mut meter) else {
            charge_meter(clock, &meter, 1);
            return Err(RejectionReason::LazyViolated);
        };
        charge_meter(clock, &meter, 1);
        cur_point = next_point;
    }

    // Re-verify all registered lazy families and all previously emitted violated rows.
    for family in &families {
        let mut meter = lazy::Meter::default();
        let verdict = family.check(&cur_point, &mut meter);
        charge_meter(clock, &meter, 1);
        if let lazy::Verdict::Violated { rows } = verdict {
            for r in rows {
                separated_out.push((family.id(), r));
            }
            return Err(RejectionReason::LazyViolated);
        }
    }
    for (_, cut_row) in separated_out.iter() {
        if !row_holds_i64(cut_row, &cur_point) {
            return Err(RejectionReason::LazyViolated);
        }
    }

    *values = cur_point
        .values()
        .iter()
        .copied()
        .map(number::Rational::from)
        .collect();

    Ok(true)
}

fn row_holds_i64(r: &row::Row, pt: &point::Point) -> bool {
    let mut act = 0_i128;
    for &(col, coeff) in r.terms() {
        let Some(v) = pt.value(col) else {
            return false;
        };
        let Some(term) = i128::from(coeff).checked_mul(i128::from(v)) else {
            return false;
        };
        let Some(next) = act.checked_add(term) else {
            return false;
        };
        act = next;
    }

    r.domain_range().contains(act)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::model::{builder, column, level, problem, row, value};
    use milp_core::space::{acceptor, hold, lazy, point};
    use milp_core::{clock, domain, raw, scale};
    use milp_exact::{decimal, number};
    use milp_presolve::{postsolve, primal, settings};

    use crate::node::{self, candidate};

    struct ParityLazy {
        id: lazy::Id,
        support: Vec<column::Id>,
        owned: Vec<column::Id>,
        cap: lazy::Capabilities,
        locks: Option<lazy::Locks>,
    }

    impl lazy::LazyFamily for ParityLazy {
        fn id(&self) -> lazy::Id {
            self.id
        }

        fn capabilities(&self) -> lazy::Capabilities {
            self.cap
        }

        fn support(&self) -> &[column::Id] {
            &self.support
        }

        fn owned(&self) -> &[column::Id] {
            &self.owned
        }

        fn check(&self, pt: &point::Point, meter: &mut lazy::Meter) -> lazy::Verdict {
            meter.report(1);
            let sup = self.support.first().copied().unwrap_or(column::Id::new(0));
            let own = self.owned.first().copied().unwrap_or(column::Id::new(0));
            let x = pt.value(sup).unwrap_or(0);
            let y = pt.value(own).unwrap_or(0);
            if y >= x {
                lazy::Verdict::Holds
            } else {
                lazy::Verdict::Violated {
                    rows: vec![row::Row::at_least(
                        vec![(own, 1), (sup, -1)],
                        0,
                        row::Origin::Model(row::Tag::new(99)),
                    )],
                }
            }
        }

        fn complete(&self, pt: &point::Point, meter: &mut lazy::Meter) -> Option<point::Point> {
            meter.report(1);
            let sup = self.support.first().copied()?;
            let own = self.owned.first().copied()?;
            let x = pt.value(sup).unwrap_or(0);
            let mut vals = pt.values().to_vec();
            if let Some(slot) = vals.get_mut(own.slot()) {
                *slot = x;
            }
            Some(point::Point::new(vals))
        }

        fn separate(&self, pt: &point::Relaxed, out: &mut Vec<row::Row>, meter: &mut lazy::Meter) {
            meter.report(1);
            let sup = self.support.first().copied().unwrap_or(column::Id::new(0));
            let own = self.owned.first().copied().unwrap_or(column::Id::new(0));
            let x = pt.value(sup).unwrap_or(0.0);
            let y = pt.value(own).unwrap_or(0.0);
            if y + node::INTEGRALITY_EPS < x {
                out.push(row::Row::at_least(
                    vec![(own, 1), (sup, -1)],
                    0,
                    row::Origin::Model(row::Tag::new(99)),
                ));
            }
        }

        fn locks(&self, col: column::Id) -> Option<lazy::Locks> {
            if self.owned.first().copied() == Some(col) {
                self.locks
            } else {
                Some(lazy::Locks::new(0, 1))
            }
        }
    }

    #[test]
    fn evaluates_mixed_integer_multi_level_with_presolve_and_raw_check() {
        let raw_model = raw::RawModel::new(
            "lex_mixed",
            vec![
                raw::RawColumn::new(
                    "x",
                    raw::RawVarKind::Integer,
                    raw::RawBounds::new(
                        Some(decimal::Decimal::integer(0)),
                        Some(decimal::Decimal::integer(5)),
                    ),
                ),
                raw::RawColumn::new(
                    "y",
                    raw::RawVarKind::Continuous,
                    raw::RawBounds::new(
                        Some(decimal::Decimal::integer(0)),
                        Some(decimal::Decimal::integer(10)),
                    ),
                ),
            ],
            vec![
                raw::RawRow::new(
                    "r0",
                    vec![
                        (0, decimal::Decimal::integer(1)),
                        (1, decimal::Decimal::integer(2)),
                    ],
                    Some(decimal::Decimal::integer(4)),
                    None,
                )
                .unwrap(),
            ],
            vec![
                raw::RawObjective::new(
                    "o0",
                    raw::RawSense::Minimize,
                    vec![(0, decimal::Decimal::integer(1))],
                    decimal::Decimal::integer(0),
                ),
                raw::RawObjective::new(
                    "o1",
                    raw::RawSense::Minimize,
                    vec![(1, decimal::Decimal::integer(1))],
                    decimal::Decimal::integer(0),
                ),
            ],
        )
        .unwrap();

        let scaled = scale::ExactScaler::default()
            .scale(&raw_model, None)
            .unwrap();
        let prob = problem::MipProblem::from_scaled_spec(&scaled).unwrap();
        let outcome = primal::Presolve::run(
            &prob,
            settings::Settings::off(),
            &primal::NoHold::new(),
            acceptor::Acceptance::Every,
        );
        let _ = outcome;
        let ps = postsolve::Postsolve::identity();
        let held = [hold::Hold::new(level::Id::new(0), value::Value::from(1))];
        let ctx = candidate::EvaluationContext::new(&prob, &ps, level::Id::new(1))
            .with_raw(&raw_model, &scaled.rescale)
            .with_held(&held);
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let ev = candidate::CandidateEvaluator::new();

        // x = 1, y completed to 3/2 = 1.5 (satisfies x + 2y >= 4 and x <= 1).
        let res = ev.evaluate(
            &ctx,
            candidate::CandidatePoint::ReducedIntegral(point::Point::new(vec![1, 0])),
            &mut clk,
        );
        match res {
            candidate::EvaluationOutcome::Accepted { candidate: acc, .. } => {
                assert_eq!(acc.values.first(), Some(&number::Rational::from(1)));
                assert_eq!(
                    acc.values.get(1),
                    Some(&number::Rational::new(3, 2).unwrap())
                );
                assert_eq!(acc.active_value, number::Rational::new(3, 2).unwrap());
                assert!(acc.raw_values.is_some());
                assert!(acc.raw_objectives.is_some());
            }
            other => panic!("expected accepted candidate, got {other:?}"),
        }

        // x = 2 violates held level 0 <= 1 (rejected either during continuous completion or hold check).
        let rej = ev.evaluate(
            &ctx,
            candidate::CandidatePoint::ReducedIntegral(point::Point::new(vec![2, 0])),
            &mut clk,
        );
        assert!(matches!(
            rej,
            candidate::EvaluationOutcome::Rejected {
                reason: candidate::RejectionReason::Completion(_)
                    | candidate::RejectionReason::HeldLevelViolated { .. },
                ..
            }
        ));

        // Direct rational candidate violating held level 0 <= 1 triggers HeldLevelViolated.
        let rej_rat = ev.evaluate(
            &ctx,
            candidate::CandidatePoint::OriginalRational(vec![
                number::Rational::from(2),
                number::Rational::from(1),
            ]),
            &mut clk,
        );
        assert!(matches!(
            rej_rat,
            candidate::EvaluationOutcome::Rejected {
                reason: candidate::RejectionReason::HeldLevelViolated { .. },
                ..
            }
        ));
    }

    #[test]
    fn honors_lazy_family_capabilities_locks_and_completion() {
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::from_domain(
                domain::Bounds::new(0, 4).unwrap(),
                column::Integrality::Integer,
            ))
            .unwrap();
        let y = b
            .add_column(column::Column::from_domain(
                domain::Bounds::new(0, 4).unwrap(),
                column::Integrality::Integer,
            ))
            .unwrap();
        let obj = b.objective(vec![(x, 1), (y, 1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let fam: Arc<dyn lazy::LazyFamily + Send + Sync> = Arc::new(ParityLazy {
            id: lazy::Id::new(0),
            support: vec![x],
            owned: vec![y],
            cap: lazy::Capabilities::Fractional,
            locks: Some(lazy::Locks::new(2, 0)),
        });
        let problem = b
            .build()
            .with_families(lazy::Families::new(vec![fam]))
            .unwrap();

        assert_eq!(
            candidate::CandidateEvaluator::combined_lazy_locks(&problem, y),
            Some(lazy::Locks::new(2, 0))
        );
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let sep = candidate::CandidateEvaluator::separate_fractional(
            &problem,
            &point::Relaxed::new(vec![2.0, 0.5]),
            &mut clk,
        );
        assert_eq!(sep.len(), 1);

        let ps = postsolve::Postsolve::identity();
        let ctx = candidate::EvaluationContext::new(&problem, &ps, level::Id::new(0));
        let ev = candidate::CandidateEvaluator::new();
        let res = ev.evaluate(
            &ctx,
            candidate::CandidatePoint::OriginalIntegral(point::Point::new(vec![2, 0])),
            &mut clk,
        );
        match res {
            candidate::EvaluationOutcome::Accepted {
                candidate: acc,
                separated_lazy_rows,
            } => {
                assert_eq!(acc.values.get(1), Some(&number::Rational::from(2)));
                assert_eq!(separated_lazy_rows.len(), 1);
            }
            other => panic!("expected lazy completion acceptance, got {other:?}"),
        }
    }
}
