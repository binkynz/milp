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

use std::sync::atomic::AtomicBool;

use thiserror::Error;

use milp_core::certificate;
use milp_core::model::{column, level, problem, row};
use milp_core::space::{hold, lazy, point};
use milp_core::{check, clock, raw, scale};
use milp_exact::{linear, number};
use milp_lp::{completion, solver};
use milp_presolve::postsolve;

use crate::node::candidate_lazy;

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
    /// Exact rational assignment in presolved coordinates requiring exact rational uncrushing.
    ReducedRational(Vec<number::Rational>),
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

/// Model and coordinate views passed inside [`EvaluationContext`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct EvaluationModel<'a> {
    /// Original (unpresolved) canonical [`problem::MipProblem`].
    pub problem: &'a problem::MipProblem,
    /// Bidirectional postsolve map between presolved and `problem` coordinates.
    pub postsolve: &'a postsolve::Postsolve,
    /// Optional unscaled [`raw::RawModel`] for independent raw verification.
    pub raw_model: Option<&'a raw::RawModel>,
    /// Optional [`scale::Rescale`] pairing `problem` with `raw_model`.
    pub rescale: Option<&'a scale::Rescale>,
}

/// Active lexicographic level and cutoff bounds inside [`EvaluationContext`].
#[non_exhaustive]
#[derive(Clone)]
pub struct EvaluationLevel<'a> {
    /// Active lexicographic level being solved.
    pub active_level: level::Id,
    /// Held limits from completed higher-priority lexicographic levels.
    pub held: &'a [hold::Hold],
    /// Exact arbitrary-precision held limits (`(level, limit)`), taking precedence over [`Self::held`].
    pub(crate) exact_held: &'a [(level::Id, number::Rational)],
    /// Optional exact rational cutoff on `active_level`.
    pub cutoff: Option<number::Rational>,
    /// Rule applied when comparing against `cutoff`.
    pub cutoff_rule: CutoffRule,
}

/// Deterministic completion limits and cooperative cancellation inside [`EvaluationContext`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct EvaluationLimits<'a> {
    /// Word-operation limit for Markowitz fallback in [`completion::Completion`].
    pub markowitz_limit: linear::Limit,
    /// Optional simplex pivot limit for continuous completion.
    pub pivot_limit: Option<solver::PivotLimit>,
    /// Optional cooperative cancellation signal.
    pub cancel: Option<&'a AtomicBool>,
}

/// Read-only problem, lexicographic hold, and verification context for [`CandidateEvaluator`].
#[non_exhaustive]
#[derive(Clone)]
pub struct EvaluationContext<'a> {
    /// Problem, postsolve, and optional unscaled raw model views.
    pub model: EvaluationModel<'a>,
    /// Active lexicographic level, held objective limits, and cutoff settings.
    pub level: EvaluationLevel<'a>,
    /// Linear completion effort limits and cancellation signal.
    pub limits: EvaluationLimits<'a>,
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
            model: EvaluationModel {
                problem,
                postsolve,
                raw_model: None,
                rescale: None,
            },
            level: EvaluationLevel {
                active_level,
                held: &[],
                exact_held: &[],
                cutoff: None,
                cutoff_rule: CutoffRule::AtMost,
            },
            limits: EvaluationLimits {
                markowitz_limit: linear::Limit::Steps(1_000_000),
                pivot_limit: None,
                cancel: None,
            },
        }
    }

    /// Attaches unscaled `raw_model` and `rescale` for independent raw-model verification.
    #[must_use]
    pub const fn with_raw(
        mut self,
        raw_model: &'a raw::RawModel,
        rescale: &'a scale::Rescale,
    ) -> Self {
        self.model.raw_model = Some(raw_model);
        self.model.rescale = Some(rescale);
        self
    }

    /// Attaches held earlier-level limits.
    #[must_use]
    pub const fn with_held(mut self, held: &'a [hold::Hold]) -> Self {
        self.level.held = held;
        self
    }

    /// Attaches exact arbitrary-precision held earlier-level limits.
    #[must_use]
    pub(crate) const fn with_exact_held(
        mut self,
        exact_held: &'a [(level::Id, number::Rational)],
    ) -> Self {
        self.level.exact_held = exact_held;
        self
    }

    /// Attaches an active-level exact cutoff and comparison rule.
    #[must_use]
    pub fn with_cutoff(mut self, cutoff: number::Rational, rule: CutoffRule) -> Self {
        self.level.cutoff = Some(cutoff);
        self.level.cutoff_rule = rule;
        self
    }

    /// Attaches an optional cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a AtomicBool>) -> Self {
        self.limits.cancel = cancel;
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

    /// Returns `true` when at least one registered [`lazy::LazyFamily`] declares
    /// [`lazy::Capabilities::Fractional`].
    #[must_use]
    pub fn has_fractional_families(problem: &problem::MipProblem) -> bool {
        problem
            .families()
            .iter()
            .any(|family| family.capabilities() == lazy::Capabilities::Fractional)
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
        if clock::CancelToken::flag_cancelled(ctx.limits.cancel) {
            return EvaluationOutcome::Rejected {
                reason: RejectionReason::Cancelled,
                violated_lazy_rows: Vec::new(),
            };
        }

        let has_continuous = ctx
            .model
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
                let Some(lifted) = ctx.model.postsolve.try_uncrush(&pt) else {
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
                if check::check_problem(ctx.model.problem, &cand_vals, check::CheckMode::Integral)
                    .is_ok()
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
            CandidatePoint::ReducedRational(vals) => {
                let Some(lifted) = ctx.model.postsolve.uncrush_rational(&vals) else {
                    return EvaluationOutcome::Rejected {
                        reason: RejectionReason::PostsolveFailed,
                        violated_lazy_rows: Vec::new(),
                    };
                };
                clock.record(
                    clock::CounterFamily::Setup,
                    u64::try_from(lifted.len()).unwrap_or(u64::MAX),
                );
                if check::check_problem(ctx.model.problem, &lifted, check::CheckMode::Integral)
                    .is_ok()
                {
                    let opt = if has_continuous {
                        certificate::Optimality::Unproved
                    } else {
                        certificate::Optimality::Proved
                    };
                    (lifted, opt)
                } else if has_continuous {
                    let Some(lifted_pt) =
                        rational_slice_to_integral_point(ctx.model.problem, &lifted)
                    else {
                        return EvaluationOutcome::Rejected {
                            reason: RejectionReason::PostsolveFailed,
                            violated_lazy_rows: Vec::new(),
                        };
                    };
                    match complete_from_integral(ctx, &lifted_pt, clock) {
                        Ok(res) => res,
                        Err(reason) => {
                            return EvaluationOutcome::Rejected {
                                reason,
                                violated_lazy_rows: Vec::new(),
                            };
                        }
                    }
                } else {
                    (lifted, certificate::Optimality::Proved)
                }
            }
            CandidatePoint::ReducedIntegral(pt) => {
                let Some(lifted) = ctx.model.postsolve.try_uncrush(&pt) else {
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
        if !ctx.model.problem.families().is_empty() {
            match candidate_lazy::enforce_lazy_families(
                ctx,
                &mut rational_values,
                &mut separated_lazy_rows,
                clock,
            ) {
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

        let level_values = match check::check_problem(
            ctx.model.problem,
            &rational_values,
            check::CheckMode::Integral,
        ) {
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
            u64::try_from(ctx.model.problem.rows().len().saturating_add(1)).unwrap_or(u64::MAX),
        );

        if !ctx.level.exact_held.is_empty() {
            for (held_lvl, limit) in ctx.level.exact_held {
                let Some(val) = level_values.get(held_lvl.slot()) else {
                    return EvaluationOutcome::Rejected {
                        reason: RejectionReason::HeldLevelViolated { level: *held_lvl },
                        violated_lazy_rows: separated_lazy_rows,
                    };
                };
                if val > limit {
                    return EvaluationOutcome::Rejected {
                        reason: RejectionReason::HeldLevelViolated { level: *held_lvl },
                        violated_lazy_rows: separated_lazy_rows,
                    };
                }
            }
        } else {
            for hold_limit in ctx.level.held {
                let Some(val) = level_values.get(hold_limit.level().slot()) else {
                    return EvaluationOutcome::Rejected {
                        reason: RejectionReason::HeldLevelViolated {
                            level: hold_limit.level(),
                        },
                        violated_lazy_rows: separated_lazy_rows,
                    };
                };
                let limit = candidate_lazy::value_to_rational(hold_limit.limit());
                if *val > limit {
                    return EvaluationOutcome::Rejected {
                        reason: RejectionReason::HeldLevelViolated {
                            level: hold_limit.level(),
                        },
                        violated_lazy_rows: separated_lazy_rows,
                    };
                }
            }
        }

        let Some(active_value) = level_values.get(ctx.level.active_level.slot()).cloned() else {
            return EvaluationOutcome::Rejected {
                reason: RejectionReason::Cutoff,
                violated_lazy_rows: separated_lazy_rows,
            };
        };

        if let Some(cutoff) = &ctx.level.cutoff {
            let passes = match ctx.level.cutoff_rule {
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

        let (raw_values, raw_objectives) = match (ctx.model.raw_model, ctx.model.rescale) {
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

fn rational_slice_to_integral_point(
    problem: &problem::MipProblem,
    values: &[number::Rational],
) -> Option<point::Point> {
    if values.len() != problem.columns().len() {
        return None;
    }
    let mut ints = Vec::with_capacity(values.len());
    for (col_id, col_def) in problem.columns().iter() {
        let r = values.get(col_id.slot())?;
        if col_def.integrality() == column::Integrality::Integer {
            let v = r.as_i128().and_then(|x| i64::try_from(x).ok())?;
            ints.push(v);
        } else {
            ints.push(0);
        }
    }

    Some(point::Point::new(ints))
}

pub(crate) fn charge_meter(clock: &mut clock::WorkClock, meter: &lazy::Meter, fallback_ops: u64) {
    let spent = meter.spent().max(meter.reported()).max(fallback_ops);
    clock.record(clock::CounterFamily::Polish, spent);
}

fn pre_screen_integral_candidate(
    ctx: &EvaluationContext<'_>,
    point: &point::Point,
) -> Result<(), RejectionReason> {
    let problem = ctx.model.problem;
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let val = point
            .value(col_id)
            .ok_or(RejectionReason::PostsolveFailed)?;
        if col_def.lower().finite().is_some_and(|lo| val < lo)
            || col_def.upper().finite().is_some_and(|hi| val > hi)
        {
            return Err(RejectionReason::Completion(
                completion::CompletionStatus::Infeasible,
            ));
        }
    }

    for (_, r_def) in problem.rows().iter() {
        let mut act_int: Option<i128> = Some(0);
        let mut cont_min: Option<i128> = Some(0);
        let mut cont_max: Option<i128> = Some(0);
        for &(col_id, coeff) in r_def.terms() {
            if coeff == 0 {
                continue;
            }
            let Some(col_def) = problem.columns().get(col_id) else {
                continue;
            };
            let c = i128::from(coeff);
            if col_def.integrality() == column::Integrality::Integer {
                let val = point.value(col_id).unwrap_or(0);
                act_int = act_int.and_then(|acc| {
                    c.checked_mul(i128::from(val))
                        .and_then(|t| acc.checked_add(t))
                });
            } else {
                let lo_ep = col_def.lower().finite().map(i128::from);
                let hi_ep = col_def.upper().finite().map(i128::from);
                let (tlo, thi) = if c >= 0 {
                    (
                        lo_ep.and_then(|v| c.checked_mul(v)),
                        hi_ep.and_then(|v| c.checked_mul(v)),
                    )
                } else {
                    (
                        hi_ep.and_then(|v| c.checked_mul(v)),
                        lo_ep.and_then(|v| c.checked_mul(v)),
                    )
                };
                cont_min = cont_min.and_then(|a| tlo.and_then(|b| a.checked_add(b)));
                cont_max = cont_max.and_then(|a| thi.and_then(|b| a.checked_add(b)));
            }
        }
        let Some(ai) = act_int else {
            continue;
        };
        let (lo, hi) = r_def.bounds();
        if let (Some(l), Some(cmax)) = (lo, cont_max)
            && ai.checked_add(cmax).is_some_and(|ub| ub < i128::from(l))
        {
            return Err(RejectionReason::Completion(
                completion::CompletionStatus::Infeasible,
            ));
        }
        if let (Some(h), Some(cmin)) = (hi, cont_min)
            && ai.checked_add(cmin).is_some_and(|lb| lb > i128::from(h))
        {
            return Err(RejectionReason::Completion(
                completion::CompletionStatus::Infeasible,
            ));
        }
    }

    if let Some(cutoff) = &ctx.level.cutoff
        && let Some(lvl) = problem.objectives().level(ctx.level.active_level)
        && let Some(obj) = problem.objectives().objective(lvl.objective())
    {
        let mut obj_int: Option<i128> = Some(lvl.offset());
        let mut cont_min: Option<i128> = Some(0);
        for &(col_id, coeff) in obj.terms() {
            if coeff == 0 {
                continue;
            }
            let Some(col_def) = problem.columns().get(col_id) else {
                continue;
            };
            let c = i128::from(coeff);
            if col_def.integrality() == column::Integrality::Integer {
                let val = point.value(col_id).unwrap_or(0);
                obj_int = obj_int.and_then(|acc| {
                    c.checked_mul(i128::from(val))
                        .and_then(|t| acc.checked_add(t))
                });
            } else {
                let term_min = if c >= 0 {
                    col_def
                        .lower()
                        .finite()
                        .and_then(|v| c.checked_mul(i128::from(v)))
                } else {
                    col_def
                        .upper()
                        .finite()
                        .and_then(|v| c.checked_mul(i128::from(v)))
                };
                cont_min = cont_min.and_then(|a| term_min.and_then(|b| a.checked_add(b)));
            }
        }
        if let (Some(oi), Some(cmin)) = (obj_int, cont_min)
            && let Some(lb) = oi.checked_add(cmin)
        {
            let lb_rat = number::Rational::from(lb);
            let passes = match ctx.level.cutoff_rule {
                CutoffRule::AtMost => lb_rat <= *cutoff,
                CutoffRule::StrictlyBetter => lb_rat < *cutoff,
            };
            if !passes {
                return Err(RejectionReason::Cutoff);
            }
        }
    }

    Ok(())
}

fn complete_from_integral(
    ctx: &EvaluationContext<'_>,
    point: &point::Point,
    clock: &mut clock::WorkClock,
) -> Result<(Vec<number::Rational>, certificate::Optimality), RejectionReason> {
    pre_screen_integral_candidate(ctx, point)?;
    let mut fixed = Vec::new();
    for (col_id, col_def) in ctx.model.problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let val = point
            .value(col_id)
            .ok_or(RejectionReason::PostsolveFailed)?;
        fixed.push(completion::FixedVar::new(col_id, val));
    }

    let mut held_constraints =
        Vec::with_capacity(ctx.level.exact_held.len().max(ctx.level.held.len()));
    if !ctx.level.exact_held.is_empty() {
        for (held_lvl, limit) in ctx.level.exact_held {
            if let Some(lvl) = ctx.model.problem.objectives().level(*held_lvl)
                && let Some(obj) = ctx.model.problem.objectives().objective(lvl.objective())
            {
                let upper = limit.clone() - number::Rational::from(lvl.offset());
                held_constraints.push(completion::HeldConstraint::at_most(
                    obj.terms().to_vec(),
                    upper,
                ));
            }
        }
    } else {
        for hold_item in ctx.level.held {
            if let Some(lvl) = ctx.model.problem.objectives().level(hold_item.level())
                && let Some(obj) = ctx.model.problem.objectives().objective(lvl.objective())
            {
                let upper = candidate_lazy::value_to_rational(hold_item.limit())
                    - number::Rational::from(lvl.offset());
                held_constraints.push(completion::HeldConstraint::at_most(
                    obj.terms().to_vec(),
                    upper,
                ));
            }
        }
    }

    let (active_costs, offset) = match ctx.model.problem.objectives().level(ctx.level.active_level)
    {
        Some(lvl) => {
            let terms = ctx
                .model
                .problem
                .objectives()
                .objective(lvl.objective())
                .map_or(&[][..], |obj| obj.terms());
            (terms, lvl.offset())
        }
        None => (&[][..], 0_i128),
    };

    let mut req =
        completion::CompletionRequest::single_level(ctx.model.problem, &fixed, active_costs)
            .with_held_constraints(&held_constraints)
            .with_offset(offset)
            .with_markowitz_limit(ctx.limits.markowitz_limit);
    if let Some(cutoff) = &ctx.level.cutoff {
        req = req.with_cutoff(cutoff.clone());
    }
    if let Some(pivots) = ctx.limits.pivot_limit {
        req = req.with_pivot_limit(pivots);
    }

    let result = completion::Completion::complete(&req, clock, ctx.limits.cancel);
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
