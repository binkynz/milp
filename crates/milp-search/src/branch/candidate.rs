//! Exact primal candidate verification in both working and original coordinate spaces,
//! continuous completion via [`milp_model::lp_bridge::completion`], lexicographic hold enforcement,
//! and lazy integral separation.

use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::problem::{self, column, constraint, objective, value};
use milp_core::space::{self, lazy};
use milp_core::{check, clock, invariant};
use milp_exact::number;
use milp_model::lp_bridge::{completion, verify};
use milp_model::policy;
use milp_presolve::postsolve;

use crate::branch::{self, candidate_lazy, state};

/// Candidate representation supplied to [`CandidateEvaluator::evaluate`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CandidatePoint {
    /// Integral assignment in working/reduced column order (continuous columns resolved via exact completion).
    ReducedIntegral(space::Point),
    /// Exact rational vector in working/reduced column order whose continuous columns are already
    /// completed, such as the exact vertex of an LP-integral node basis.
    ReducedRational(Vec<number::Rational>),
    /// Exact rational vector already given in original problem column order.
    OriginalRational(Vec<number::Rational>),
}

/// Objective acceptance discipline relative to the incumbent bound/rank.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CutoffRule {
    /// Accept any feasible candidate whose active objective/rank is `<=` incumbent (`tie`-capable or first solution).
    AtMost,
    /// Require strict improvement `<` active incumbent rank/bound.
    StrictlyLess,
}

/// Exact rejection reason when a primal candidate fails verification or dominance.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RejectionReason {
    /// Continuous completion subproblem proved infeasible or failed within budget.
    Completion(completion::CompletionStatus),
    /// Exact original-problem constraint or integrality violation.
    ProblemViolation(String),
    /// Exact reduced kernel model verification failed.
    VerificationFailed(verify::VerifyError),
    /// Candidate failed to beat active objective cutoff or rank.
    Cutoff,
    /// Candidate violated an already-fixed earlier lexicographic level hold limit.
    HeldLevelViolated {
        /// Zero-based earlier level index violated.
        level: usize,
    },
    /// One or more registered integral lazy families rejected the candidate and emitted cuts.
    LazyViolated {
        /// Total lazy inequalities emitted across refusing families.
        count: usize,
    },
    /// Presolve/postsolve uncrushing failed or exceeded `i64` coordinate representation.
    PostsolveFailed,
    /// Evaluation halted on cooperative cancellation.
    Cancelled,
    /// Structural engine invariant violation raised during continuous completion.
    Invariant(invariant::Error),
}

/// Inputs bundled cleanly for [`CandidateEvaluator::evaluate`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct EvalRequest<'a> {
    /// Active level context and coordinate bundles.
    pub ctx: &'a state::LevelContext,
    /// LP bridge policy governing exact continuous completion solves.
    pub lp_policy: &'a policy::LpBridgePolicy,
    /// Active incumbent rank/objective reference for dominance/tie filtering.
    pub incumbent_bound: Option<&'a number::Rational>,
    /// Active full rank (including tie coordinates) when already established.
    pub incumbent_rank: Option<&'a space::Rank>,
    /// Active exact rational rank (levels + tie coordinates) when available; takes precedence
    /// over `incumbent_rank` to avoid bounded projection loss and overflow.
    pub incumbent_exact_rank: Option<&'a state::ExactRank>,
    /// Held exact upper limits `(level_slot, limit)` enforced by finished earlier levels.
    pub held_limits: &'a [number::Rational],
    /// Objective acceptance discipline.
    pub cutoff_rule: CutoffRule,
    /// Provenance recorded on accepted candidates.
    pub source: lazy::Source,
}

/// Full outcome returned by [`CandidateEvaluator::evaluate`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateCheckResult {
    /// Verified accepted incumbent candidate (`None` when rejected).
    pub incumbent: Option<state::IncumbentState>,
    /// Lazy rows emitted in original problem coordinates when lazy checks fail.
    pub lazy_rows: Vec<(lazy::Id, constraint::LinearConstraint)>,
    /// Rejection diagnosis when `incumbent.is_none()`.
    pub rejection: Option<RejectionReason>,
    /// `true` iff exact continuous completion ran during verification.
    pub completion_used: bool,
    /// Work units reported by lazy callbacks (also charged to the caller's clock).
    pub lazy_spent_units: u64,
}

/// Exact candidate verification pipeline combining continuous completion, reduced kernel check,
/// original problem verification, held-level check, rank calculation, and lazy checks.
pub struct CandidateEvaluator;

impl CandidateEvaluator {
    /// Verifies a reduced-space integral or rational point, or an original-space exact rational
    /// candidate, charging completion, exact verification, postsolve, and lazy checks to `clock`
    /// in proportion to the work each performs.
    ///
    /// Prefer [`Self::try_evaluate`] for [`CandidatePoint::ReducedIntegral`] callers that can
    /// propagate engine invariant faults as [`branch::BranchError`]. This wrapper preserves any
    /// completion invariant fault inside [`RejectionReason::Invariant`] instead of collapsing it
    /// to an undecided completion outcome.
    #[must_use]
    pub fn evaluate(
        req: EvalRequest<'_>,
        cand: CandidatePoint,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> CandidateCheckResult {
        match Self::evaluate_inner(req, cand, cancel, clock) {
            Ok(res) => res,
            Err(err) => rejected(RejectionReason::Invariant(err), Vec::new(), true, 0),
        }
    }

    /// Equivalent to [`Self::evaluate`], but propagates structural engine invariant faults from
    /// exact continuous completion as [`branch::BranchError::Invariant`].
    pub fn try_evaluate(
        req: EvalRequest<'_>,
        cand: CandidatePoint,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<CandidateCheckResult, branch::BranchError> {
        Self::evaluate_inner(req, cand, cancel, clock).map_err(branch::BranchError::Invariant)
    }

    fn evaluate_inner(
        req: EvalRequest<'_>,
        cand: CandidatePoint,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<CandidateCheckResult, invariant::Error> {
        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(rejected(RejectionReason::Cancelled, Vec::new(), false, 0));
        }

        let prob = &req.ctx.problems.problem;
        let orig_prob = &req.ctx.problems.original_problem;
        let km = &req.ctx.problems.kernel_model;
        let lifted = match cand {
            CandidatePoint::ReducedIntegral(pt) => lift_integral(&req, pt, cancel, clock),
            CandidatePoint::ReducedRational(rationals) => lift_rational(&req, rationals, clock),
            CandidatePoint::OriginalRational(original) => Ok(LiftedCandidate {
                point: None,
                rationals: None,
                original,
                completion_used: false,
            }),
        };
        let lifted = match lifted {
            Ok(lifted) => lifted,
            Err(LiftFailure::Rejected {
                reason,
                completion_used,
            }) => return Ok(rejected(reason, Vec::new(), completion_used, 0)),
            Err(LiftFailure::Fault(err)) => return Err(err),
        };
        let completion_used = lifted.completion_used;
        clock.record_scan(
            lifted
                .original
                .len()
                .saturating_add(km.num_cols())
                .saturating_add(km.total_nnz())
                .max(1),
        );

        let (orig_levels, orig_point) =
            match check_original(orig_prob, &lifted.original, req.held_limits) {
                Ok(checked) => checked,
                Err(reason) => return Ok(rejected(reason, Vec::new(), completion_used, 0)),
            };

        // Check registered integral lazy constraints; their reported work is charged to `clock`.
        let lazy_verdict =
            candidate_lazy::LazyEvaluator::check_integral(orig_prob, &orig_point, clock);
        if !lazy_verdict.held {
            let count = lazy_verdict.rows.len();
            return Ok(rejected(
                RejectionReason::LazyViolated { count },
                lazy_verdict.rows,
                completion_used,
                lazy_verdict.spent_units,
            ));
        }

        let active_orig_val = orig_levels
            .get(req.ctx.objective.active_slot)
            .cloned()
            .unwrap_or_else(number::Rational::zero);
        let active_value = lifted
            .rationals
            .as_deref()
            .and_then(|rv| compute_reduced_objective(prob, req.ctx.objective.active_slot, rv))
            .unwrap_or_else(|| active_orig_val.clone());

        let cand_tie = build_exact_tie_sums(orig_prob, &lifted.original);
        let rank = build_original_rank(&orig_levels, &cand_tie);
        let exact_rank = state::ExactRank::new(orig_levels, cand_tie);
        if is_dominated(&req, &exact_rank, &active_value) {
            return Ok(rejected(
                RejectionReason::Cutoff,
                Vec::new(),
                completion_used,
                lazy_verdict.spent_units,
            ));
        }

        let (point, rational_values, original_rational_values) =
            lifted.into_coordinates(&req.ctx.problems.postsolve, &orig_point);

        Ok(CandidateCheckResult {
            incumbent: Some(state::IncumbentState {
                candidate: state::IncumbentCandidate {
                    point,
                    original_point: orig_point,
                    rational_values,
                    original_rational_values,
                    active_value,
                    rank,
                    exact_rank,
                    source: req.source,
                },
                exact_proven: true,
            }),
            lazy_rows: Vec::new(),
            rejection: None,
            completion_used,
            lazy_spent_units: lazy_verdict.spent_units,
        })
    }
}

/// A candidate in original coordinates, with the reduced ones it was lifted from, if any.
struct LiftedCandidate {
    point: Option<space::Point>,
    rationals: Option<Vec<number::Rational>>,
    original: Vec<number::Rational>,
    completion_used: bool,
}

impl LiftedCandidate {
    /// Returns the reduced point, reduced rationals, and original rationals, crushing
    /// `orig_point` when the candidate never had reduced coordinates.
    fn into_coordinates(
        self,
        postsolve: &postsolve::Postsolve,
        orig_point: &space::Point,
    ) -> (space::Point, Vec<number::Rational>, Vec<number::Rational>) {
        let point = self.point.unwrap_or_else(|| {
            postsolve
                .crush(orig_point)
                .unwrap_or_else(|_| orig_point.clone())
        });
        let rationals = self.rationals.unwrap_or_else(|| {
            if postsolve.is_identity() {
                self.original.clone()
            } else {
                integral_rationals(&point)
            }
        });

        (point, rationals, self.original)
    }
}

/// Why a reduced candidate has no original-space counterpart to check.
enum LiftFailure {
    Rejected {
        reason: RejectionReason,
        completion_used: bool,
    },
    Fault(invariant::Error),
}

fn integral_rationals(point: &space::Point) -> Vec<number::Rational> {
    point
        .values()
        .iter()
        .map(|&v| number::Rational::from(i128::from(v)))
        .collect()
}

/// Completes the continuous columns of a reduced integral point, verifies it, and uncrushes it.
fn lift_integral(
    req: &EvalRequest<'_>,
    pt: space::Point,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<LiftedCandidate, LiftFailure> {
    let prob = &req.ctx.problems.problem;
    let km = &req.ctx.problems.kernel_model;
    if pt.values().len() != prob.columns().len() {
        return Err(LiftFailure::Rejected {
            reason: RejectionReason::PostsolveFailed,
            completion_used: false,
        });
    }
    let completion_used = prob
        .columns()
        .iter()
        .any(|(_, c)| c.integrality() == column::Integrality::Continuous);
    let reject = |reason| LiftFailure::Rejected {
        reason,
        completion_used,
    };

    let rationals = if completion_used {
        let fixed: Vec<(column::Id, i64)> = prob
            .columns()
            .iter()
            .filter(|(_, c)| c.integrality() == column::Integrality::Integer)
            .filter_map(|(id, _)| pt.value(id).map(|v| (id, v)))
            .collect();
        let comp_req = completion::CompletionRequest::new(km, &fixed, req.lp_policy)
            .with_objective(req.ctx.objective.active_slot);
        let budget = completion::CompletionBudget {
            work_cap: req.lp_policy.node_work_cap.as_cap(),
            pivot_cap: req.lp_policy.max_node_pivots.get(),
        };
        match completion::try_solve_exact_completion_resumable(
            &comp_req, budget, None, cancel, clock,
        )
        .map_err(LiftFailure::Fault)?
        .status
        {
            completion::CompletionStatus::OptimalExact { values } => values,
            other => return Err(reject(RejectionReason::Completion(other))),
        }
    } else {
        integral_rationals(&pt)
    };

    verify::verify_exact_rational_candidate(km, &rationals, clock)
        .map_err(|err| reject(RejectionReason::VerificationFailed(err)))?;
    let original = req
        .ctx
        .problems
        .postsolve
        .uncrush_rational(&rationals)
        .map_err(|_| reject(RejectionReason::PostsolveFailed))?;

    Ok(LiftedCandidate {
        point: Some(pt),
        rationals: Some(rationals),
        original,
        completion_used,
    })
}

/// Verifies and uncrushes a reduced rational vector whose continuous columns are complete.
fn lift_rational(
    req: &EvalRequest<'_>,
    rationals: Vec<number::Rational>,
    clock: &mut clock::DetClock,
) -> Result<LiftedCandidate, LiftFailure> {
    let prob = &req.ctx.problems.problem;
    let reject = |reason| LiftFailure::Rejected {
        reason,
        completion_used: false,
    };
    if rationals.len() != prob.columns().len() {
        return Err(reject(RejectionReason::PostsolveFailed));
    }
    verify::verify_exact_rational_candidate(&req.ctx.problems.kernel_model, &rationals, clock)
        .map_err(|err| reject(RejectionReason::VerificationFailed(err)))?;
    let point = rationals_to_point(prob, &rationals)
        .ok_or_else(|| reject(RejectionReason::PostsolveFailed))?;
    let original = req
        .ctx
        .problems
        .postsolve
        .uncrush_rational(&rationals)
        .map_err(|_| reject(RejectionReason::PostsolveFailed))?;

    Ok(LiftedCandidate {
        point: Some(point),
        rationals: Some(rationals),
        original,
        completion_used: false,
    })
}

/// Checks the original problem and held levels exactly, returning the level values and point.
fn check_original(
    orig_prob: &problem::Problem,
    orig_rationals: &[number::Rational],
    held_limits: &[number::Rational],
) -> Result<(Vec<number::Rational>, space::Point), RejectionReason> {
    let orig_levels =
        check::check_problem(orig_prob, orig_rationals, check::CheckMode::Integral)
            .map_err(|violation| RejectionReason::ProblemViolation(violation.to_string()))?;
    for (level, held_max) in held_limits.iter().enumerate() {
        if orig_levels.get(level).is_none_or(|val| val > held_max) {
            return Err(RejectionReason::HeldLevelViolated { level });
        }
    }
    let orig_point =
        rationals_to_point(orig_prob, orig_rationals).ok_or(RejectionReason::PostsolveFailed)?;

    Ok((orig_levels, orig_point))
}

/// Whether the incumbent rules the candidate out under the request's cutoff rule, comparing
/// the most exact reference available.
fn is_dominated(
    req: &EvalRequest<'_>,
    exact_rank: &state::ExactRank,
    active_value: &number::Rational,
) -> bool {
    let ord = if let Some(inc_exact) = req.incumbent_exact_rank {
        exact_rank.cmp_rank(inc_exact)
    } else if let Some(inc_rank) = req.incumbent_rank {
        compare_exact_rank(exact_rank, inc_rank)
    } else if let Some(inc_bound) = req.incumbent_bound {
        active_value.cmp(inc_bound)
    } else {
        return false;
    };

    match req.cutoff_rule {
        CutoffRule::AtMost => ord == std::cmp::Ordering::Greater,
        CutoffRule::StrictlyLess => ord != std::cmp::Ordering::Less,
    }
}

fn rejected(
    reason: RejectionReason,
    lazy_rows: Vec<(lazy::Id, constraint::LinearConstraint)>,
    completion_used: bool,
    lazy_spent_units: u64,
) -> CandidateCheckResult {
    CandidateCheckResult {
        incumbent: None,
        lazy_rows,
        rejection: Some(reason),
        completion_used,
        lazy_spent_units,
    }
}

fn compute_reduced_objective(
    prob: &problem::Problem,
    slot: usize,
    red_rationals: &[number::Rational],
) -> Option<number::Rational> {
    let level_id = objective::LevelId::new(u32::try_from(slot).ok()?);
    let obj_id = prob
        .objectives()
        .level(level_id)
        .map(objective::Level::objective)
        .unwrap_or_else(|| objective::ObjectiveId::new(u32::try_from(slot).unwrap_or(0)));
    let obj = prob.objectives().objective(obj_id)?;
    let offset = prob
        .objectives()
        .level(level_id)
        .map_or(0_i128, objective::Level::offset);

    let mut sum = number::Rational::from(offset);
    for &(col, coeff) in obj.terms() {
        let q = red_rationals.get(col.slot())?;
        let prod = q.clone() * number::Rational::from(i128::from(coeff));
        sum += prod;
    }

    Some(sum)
}

fn rationals_to_point(
    prob: &problem::Problem,
    rationals: &[number::Rational],
) -> Option<space::Point> {
    let mut vals = Vec::with_capacity(prob.columns().len());
    for ((_, col_def), q) in prob.columns().iter().zip(rationals.iter()) {
        if col_def.integrality() == column::Integrality::Integer {
            if !q.is_integer() {
                return None;
            }
            let v128 = q.as_i128()?;
            let v64 = i64::try_from(v128).ok()?;
            vals.push(v64);
        } else if let Some(v64) = q.as_i128().and_then(|v| i64::try_from(v).ok()) {
            vals.push(v64);
        } else {
            let rounded = q
                .to_big_rational()
                .round()
                .to_integer()
                .to_i64()
                .unwrap_or(0);
            vals.push(rounded);
        }
    }

    Some(space::Point::new(vals))
}

fn build_exact_tie_sums(
    prob: &problem::Problem,
    orig_rationals: &[number::Rational],
) -> Vec<number::Rational> {
    let max_coord = prob
        .tie()
        .entries()
        .iter()
        .map(|e| e.coordinate().get())
        .max();
    let num_tie = max_coord.map_or(0, |m| usize::try_from(m).unwrap_or(0).saturating_add(1));
    let mut tie_sums = vec![num_rational::BigRational::zero(); num_tie];
    for entry in prob.tie().entries() {
        let Ok(coord_idx) = usize::try_from(entry.coordinate().get()) else {
            continue;
        };
        let Some(q) = orig_rationals.get(entry.column().slot()) else {
            continue;
        };
        let term = q.to_big_rational() * num_bigint::BigInt::from(entry.scale());
        if let Some(cell) = tie_sums.get_mut(coord_idx) {
            *cell += term;
        }
    }

    tie_sums
        .into_iter()
        .map(number::Rational::from_big)
        .collect()
}

fn compare_exact_rank(cand_exact: &state::ExactRank, inc_rank: &space::Rank) -> std::cmp::Ordering {
    let inc_levels = inc_rank.levels();
    let common_lvls = cand_exact.levels.len().min(inc_levels.len());
    for idx in 0..common_lvls {
        if let (Some(cl), Some(il)) = (cand_exact.levels.get(idx), inc_levels.get(idx)) {
            let il_rat = number::Rational::new(il.numerator(), il.denominator())
                .unwrap_or_else(|_| number::Rational::zero());
            let ord = cl.cmp(&il_rat);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
    }
    let len_ord = cand_exact.levels.len().cmp(&inc_levels.len());
    if len_ord != std::cmp::Ordering::Equal {
        return len_ord;
    }

    let max_tie = cand_exact.tie.len().max(inc_rank.tie().len());
    let zero = number::Rational::zero();
    for idx in 0..max_tie {
        let c_val = cand_exact.tie.get(idx).unwrap_or(&zero);
        let i_val = inc_rank
            .tie()
            .get(idx)
            .map_or_else(number::Rational::zero, |&v| {
                number::Rational::from(i128::from(v))
            });
        // Higher tie coordinates are better (`Rank::cmp` orders `other.tie.cmp(&self.tie)`).
        let ord = i_val.cmp(c_val);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }

    std::cmp::Ordering::Equal
}

fn build_original_rank(
    orig_levels: &[number::Rational],
    tie_sums: &[number::Rational],
) -> Option<space::Rank> {
    // Round incumbent ranks pessimistically when projecting onto the bounded `space::Rank`
    // representation (levels up for minimization, ties down for maximization). Return `None`
    // whenever a positive level exceeds `i128::MAX` (or `Value::ratio` fails) or a negative tie
    // falls below `i64::MIN`, so callers never store an optimistically clamped rank.
    let mut level_vals = Vec::with_capacity(orig_levels.len());
    for lvl in orig_levels {
        level_vals.push(rational_to_value_ceil(lvl)?);
    }

    let mut tie = Vec::with_capacity(tie_sums.len());
    for v in tie_sums {
        let floored = v.to_big_rational().floor().to_integer();
        if let Some(t) = floored.to_i64() {
            tie.push(t);
        } else if floored.is_negative() {
            return None;
        } else {
            tie.push(i64::MAX);
        }
    }

    Some(space::Rank::new(level_vals, tie))
}

fn rational_to_value(q: &number::Rational) -> Option<value::Value> {
    let (n, d) = q.as_ratio_i128()?;

    value::Value::ratio(n, d)
}

fn rational_to_value_ceil(q: &number::Rational) -> Option<value::Value> {
    if let Some(v) = rational_to_value(q) {
        return Some(v);
    }
    let br = q.to_big_rational();
    let numer = br.numer();
    let denom = br.denom();
    let max_bits = numer.bits().max(denom.bits());
    let shift = max_bits.saturating_sub(126);
    let shifted_d = (denom >> shift).to_i128().unwrap_or(1).max(1);
    let scaled =
        num_rational::BigRational::new(numer * num_bigint::BigInt::from(shifted_d), denom.clone());
    let ceil_n = scaled.ceil().to_integer();
    if let Some(n_i128) = ceil_n.to_i128()
        && let Some(val) = value::Value::ratio(n_i128, shifted_d)
    {
        return Some(val);
    }

    let min_safe = num_rational::BigRational::from_integer(num_bigint::BigInt::from(i128::MIN + 1));
    if numer.is_negative() && br <= min_safe {
        return value::Value::ratio(i128::MIN + 1, 1);
    }

    None
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{builder, column, constraint, metadata, objective};
    use milp_core::space::{self, lazy};
    use milp_core::{clock, domain};
    use milp_model::policy;

    use crate::branch::{candidate, state};

    struct CapacityRejector {
        x: column::Id,
        support: [column::Id; 1],
    }

    impl lazy::LazyFamily for CapacityRejector {
        fn id(&self) -> lazy::Id {
            lazy::Id::new(1)
        }

        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::IntegralOnly
        }

        fn support(&self) -> &[column::Id] {
            &self.support
        }

        fn owned(&self) -> &[column::Id] {
            &[]
        }

        fn check(&self, pt: &space::Point, meter: &mut lazy::Meter) -> lazy::Verdict {
            meter.charge(12);
            if pt.value(self.x).unwrap_or(0) < 2 {
                lazy::Verdict::Violated {
                    rows: vec![constraint::LinearConstraint::new(
                        vec![(self.x, 1)],
                        domain::Range::AtLeast(2),
                    )],
                }
            } else {
                lazy::Verdict::Holds
            }
        }

        fn complete(&self, pt: &space::Point, _meter: &mut lazy::Meter) -> Option<space::Point> {
            Some(pt.clone())
        }

        fn separate(
            &self,
            _point: &space::Relaxed,
            _out: &mut Vec<constraint::LinearConstraint>,
            _meter: &mut lazy::Meter,
        ) {
        }

        fn locks(&self, _column: column::Id) -> Option<lazy::Locks> {
            None
        }
    }

    #[test]
    fn exact_candidate_verification_enforces_completion_and_lazy_rejection_and_charges_work() {
        let mut mb = builder::Builder::new();
        let x_int = mb.add_integer(1, 5).unwrap();
        let y_cont = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x_int, 1), (y_cont, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x_int, 2), (y_cont, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let base = mb.build().unwrap();
        let fam = Arc::new(CapacityRejector {
            x: x_int,
            support: [x_int],
        });
        let prob = Arc::new(base.with_families(lazy::Families::new(vec![fam])).unwrap());

        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        let eval_at = |x_val: i64, clk: &mut clock::DetClock| {
            candidate::CandidateEvaluator::evaluate(
                candidate::EvalRequest {
                    ctx: &ctx,
                    lp_policy: &lp_pol,
                    incumbent_bound: None,
                    incumbent_rank: None,
                    incumbent_exact_rank: None,
                    held_limits: &[],
                    cutoff_rule: candidate::CutoffRule::AtMost,
                    source: lazy::Source::Node,
                },
                candidate::CandidatePoint::ReducedIntegral(space::Point::new(vec![x_val, 0])),
                None,
                clk,
            )
        };

        // x_int = 1 violates lazy cut x >= 2 while continuous completion finds y = 1.
        let res_bad = eval_at(1, &mut clk);
        assert!(res_bad.incumbent.is_none());
        assert_eq!(res_bad.lazy_rows.len(), 1);
        assert_eq!(
            res_bad.rejection,
            Some(candidate::RejectionReason::LazyViolated { count: 1 })
        );
        assert!(res_bad.completion_used);
        let after_bad = clk.spent_sub_ticks();
        assert!(after_bad > 0);
        // The lazy family's 12 reported units are charged as propagation work.
        assert!(clk.family_count(clock::CounterFamily::Propagation) >= 12);

        // x_int = 2 completes with y = 1/2 (objective 9/2) and satisfies everything!
        let res_ok = eval_at(2, &mut clk);
        let inc = res_ok.incumbent.unwrap();
        assert!(inc.exact_proven);
        assert!(clk.spent_sub_ticks() > after_bad);
    }

    #[test]
    fn try_evaluate_returns_ok_for_non_fatal_completion_outcomes() {
        let mut mb = builder::Builder::new();
        let x_int = mb.add_integer(1, 5).unwrap();
        let y_cont = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x_int, 1), (y_cont, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x_int, 2), (y_cont, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let req = candidate::EvalRequest {
            ctx: &ctx,
            lp_policy: &lp_pol,
            incumbent_bound: None,
            incumbent_rank: None,
            incumbent_exact_rank: None,
            held_limits: &[],
            cutoff_rule: candidate::CutoffRule::AtMost,
            source: lazy::Source::Node,
        };
        let pt = candidate::CandidatePoint::ReducedIntegral(space::Point::new(vec![2, 0]));

        // Normal feasible completion returns Ok(Some(incumbent)).
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let ok = candidate::CandidateEvaluator::try_evaluate(req, pt.clone(), None, &mut clk)
            .expect("feasible try_evaluate");
        assert!(ok.incumbent.is_some());
        assert!(ok.completion_used);

        // Cancelled evaluation returns Ok with RejectionReason::Cancelled.
        let cancel = clock::CancelToken::new();
        cancel.cancel();
        let cancelled =
            candidate::CandidateEvaluator::try_evaluate(req, pt.clone(), Some(&cancel), &mut clk)
                .expect("cancelled try_evaluate");
        assert_eq!(
            cancelled.rejection,
            Some(candidate::RejectionReason::Cancelled)
        );

        // Expired frame stops cold completion as Ok(RejectionReason::Completion(Undecided)).
        let mut exp_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut frame = exp_clk.push_frame_sub_ticks(1);
        frame.record(clock::CounterFamily::Scan, 1_024);
        assert!(frame.is_expired());
        let expired = candidate::CandidateEvaluator::try_evaluate(req, pt, None, frame.clock_mut())
            .expect("expired try_evaluate");
        assert_eq!(
            expired.rejection,
            Some(candidate::RejectionReason::Completion(
                milp_model::lp_bridge::completion::CompletionStatus::Undecided
            ))
        );
        let _ = frame.finish();
    }

    #[test]
    fn large_denominator_rational_incumbent_is_accepted_without_i128_overflow_rejection() {
        use milp_core::problem::value;
        use milp_exact::number;

        let mut mb = builder::Builder::new();
        let x = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        // Denominator exceeds i128::MAX (2^130 + 1), while x = 1 + 1/(2^130 + 1) >= 1 is feasible.
        let big_den: num_bigint::BigInt =
            (num_bigint::BigInt::from(1_u8) << 130) + num_bigint::BigInt::from(1_u8);
        let big_num = big_den.clone() + num_bigint::BigInt::from(1_u8);
        let x_val = number::Rational::from_big(num_rational::BigRational::new(big_num, big_den));
        assert!(x_val.as_ratio_i128().is_none());

        let inc_rank = space::Rank::new(vec![value::Value::ratio(2, 1).unwrap()], vec![]);
        let inc_bound = number::Rational::from(2_i128);
        let res = candidate::CandidateEvaluator::evaluate(
            candidate::EvalRequest {
                ctx: &ctx,
                lp_policy: &lp_pol,
                incumbent_bound: Some(&inc_bound),
                incumbent_rank: Some(&inc_rank),
                incumbent_exact_rank: None,
                held_limits: &[],
                cutoff_rule: candidate::CutoffRule::StrictlyLess,
                source: lazy::Source::Node,
            },
            candidate::CandidatePoint::OriginalRational(vec![x_val.clone()]),
            None,
            &mut clk,
        );

        let inc = res
            .incumbent
            .expect("verified rational candidate with >i128 denominator must be accepted");
        assert_eq!(inc.candidate.active_value, x_val);
        assert_eq!(res.rejection, None);
    }

    #[test]
    fn pessimistic_rank_rounding_never_rejects_strictly_better_candidate() {
        use milp_exact::number;

        // 1. Tie sum 2/3 floors to 0 (never rounds up to 1), so strictly better 5/6 wins.
        let lvl_zero = vec![number::Rational::from(0_i128)];
        let tie_two_thirds = vec![number::Rational::new(2, 3).unwrap()];
        let inc_rank_tie = super::build_original_rank(&lvl_zero, &tie_two_thirds).unwrap();
        assert_eq!(inc_rank_tie.tie(), &[0]);
        let tie_five_sixths = vec![number::Rational::new(5, 6).unwrap()];
        let cand_five_sixths = state::ExactRank::new(lvl_zero.clone(), tie_five_sixths);
        assert_eq!(
            super::compare_exact_rank(&cand_five_sixths, &inc_rank_tie),
            std::cmp::Ordering::Less
        );

        // Negative tie sum -1/3 floors to -1 (<= -1/3).
        let tie_neg = vec![number::Rational::new(-1, 3).unwrap()];
        let inc_rank_neg_tie = super::build_original_rank(&lvl_zero, &tie_neg).unwrap();
        assert_eq!(inc_rank_neg_tie.tie(), &[-1]);

        // Positive tie overflow (2^63) clamps down to i64::MAX (< 2^63, pessimistic).
        let two_63: num_bigint::BigInt = num_bigint::BigInt::from(1_u8) << 63;
        let tie_pos_ovf = vec![number::Rational::from_big(
            num_rational::BigRational::from_integer(two_63.clone()),
        )];
        let inc_rank_pos_ovf = super::build_original_rank(&lvl_zero, &tie_pos_ovf).unwrap();
        assert_eq!(inc_rank_pos_ovf.tie(), &[i64::MAX]);

        // Negative tie overflow -(2^63 + 1) and -(2^63) - 1/2 cannot be floored into i64
        // pessimistically, so `build_original_rank` returns `None` instead of clamping up to i64::MIN.
        let tie_neg_ovf = vec![number::Rational::from_big(
            num_rational::BigRational::from_integer(-(two_63.clone() + 1_u8)),
        )];
        assert_eq!(super::build_original_rank(&lvl_zero, &tie_neg_ovf), None);
        let tie_neg_ovf_half = vec![number::Rational::from_big(num_rational::BigRational::new(
            -(two_63.clone() * 2_u8 + 1_u8),
            2.into(),
        ))];
        assert_eq!(
            super::build_original_rank(&lvl_zero, &tie_neg_ovf_half),
            None
        );
        // Exact i64::MIN still fits losslessly.
        let tie_i64_min = vec![number::Rational::from(i128::from(i64::MIN))];
        let inc_rank_i64_min = super::build_original_rank(&lvl_zero, &tie_i64_min).unwrap();
        assert_eq!(inc_rank_i64_min.tie(), &[i64::MIN]);

        // 2. >126-bit level (2^127 + 1)/2^127 rounds UP, so strictly better 1 + 2^-128 wins.
        let two_127: num_bigint::BigInt = num_bigint::BigInt::from(1_u8) << 127;
        let two_128: num_bigint::BigInt = num_bigint::BigInt::from(1_u8) << 128;
        let inc_lvl = number::Rational::from_big(num_rational::BigRational::new(
            two_127.clone() + num_bigint::BigInt::from(1_u8),
            two_127.clone(),
        ));
        let better_lvl = number::Rational::from_big(num_rational::BigRational::new(
            two_128.clone() + num_bigint::BigInt::from(1_u8),
            two_128.clone(),
        ));
        let inc_rank_lvl = super::build_original_rank(std::slice::from_ref(&inc_lvl), &[]).unwrap();
        let cand_better_lvl = state::ExactRank::new(vec![better_lvl], vec![]);
        assert_eq!(
            super::compare_exact_rank(&cand_better_lvl, &inc_rank_lvl),
            std::cmp::Ordering::Less
        );

        // Negative >126-bit level -(2^127 + 1)/2^127 rounds UP to -1 >= exact value.
        let neg_lvl = number::Rational::from_big(num_rational::BigRational::new(
            -(two_127.clone() + num_bigint::BigInt::from(1_u8)),
            two_127.clone(),
        ));
        let inc_rank_neg = super::build_original_rank(std::slice::from_ref(&neg_lvl), &[]).unwrap();
        let cand_neg_lvl = state::ExactRank::new(vec![neg_lvl], vec![]);
        assert_eq!(
            super::compare_exact_rank(&cand_neg_lvl, &inc_rank_neg),
            std::cmp::Ordering::Less
        );

        // Negative magnitude overflow (-2^128) clamps UP to i128::MIN + 1 (pessimistic).
        let neg_ovf_lvl =
            number::Rational::from_big(num_rational::BigRational::from_integer(-two_128.clone()));
        let inc_rank_neg_ovf =
            super::build_original_rank(std::slice::from_ref(&neg_ovf_lvl), &[]).unwrap();
        let cand_neg_ovf = state::ExactRank::new(vec![neg_ovf_lvl], vec![]);
        assert_eq!(
            super::compare_exact_rank(&cand_neg_ovf, &inc_rank_neg_ovf),
            std::cmp::Ordering::Less
        );

        // Positive level overflow (2^127 and 2^127 + 1/2) must return `None` instead of
        // clamping down to `i128::MAX`.
        let pos_ovf_lvl =
            number::Rational::from_big(num_rational::BigRational::from_integer(two_127.clone()));
        assert_eq!(super::build_original_rank(&[pos_ovf_lvl], &[]), None);
        let pos_ovf_half = number::Rational::from_big(num_rational::BigRational::new(
            two_128 + num_bigint::BigInt::from(1_u8),
            2.into(),
        ));
        assert_eq!(super::build_original_rank(&[pos_ovf_half], &[]), None);
        // Exact i128::MAX still fits losslessly.
        let i128_max_lvl = number::Rational::from(i128::MAX);
        let inc_rank_max =
            super::build_original_rank(std::slice::from_ref(&i128_max_lvl), &[]).unwrap();
        assert_eq!(
            inc_rank_max.levels().first().map(|v| v.numerator()),
            Some(i128::MAX)
        );
    }

    #[test]
    fn exact_rank_comparison_handles_overflows_and_rejects_non_improving_fractional_ties() {
        use milp_exact::number;

        // End-to-end `CandidateEvaluator::evaluate` test for negative tie overflow (< i64::MIN):
        // bounded integer x in [-2^53, 0] with tie scale 2048 produces tie sum -2^64 at x = -2^53.
        let lo = -(1_i64 << 53);
        let mut mb = builder::Builder::new();
        let x = mb.add_integer(lo, 0).unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 0)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        mb.tie(metadata::TieEntry::new(
            metadata::TieCoordinate::new(0),
            x,
            2048,
        ))
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        let init_res = candidate::CandidateEvaluator::evaluate(
            candidate::EvalRequest {
                ctx: &ctx,
                lp_policy: &lp_pol,
                incumbent_bound: None,
                incumbent_rank: None,
                incumbent_exact_rank: None,
                held_limits: &[],
                cutoff_rule: candidate::CutoffRule::AtMost,
                source: lazy::Source::Node,
            },
            candidate::CandidatePoint::OriginalRational(vec![number::Rational::from(i128::from(
                lo,
            ))]),
            None,
            &mut clk,
        );
        let inc = init_res.incumbent.unwrap();
        // Negative tie overflow must NOT clamp optimistically to i64::MIN.
        assert_eq!(inc.candidate.rank, None);
        assert_eq!(
            inc.candidate.exact_rank.tie,
            vec![number::Rational::from(i128::from(lo) * 2048_i128)]
        );

        // Re-evaluating the identical point under StrictlyLess must be Cutoff via exact_rank.
        let same_res = candidate::CandidateEvaluator::evaluate(
            candidate::EvalRequest {
                ctx: &ctx,
                lp_policy: &lp_pol,
                incumbent_bound: None,
                incumbent_rank: inc.candidate.rank.as_ref(),
                incumbent_exact_rank: Some(&inc.candidate.exact_rank),
                held_limits: &[],
                cutoff_rule: candidate::CutoffRule::StrictlyLess,
                source: lazy::Source::Node,
            },
            candidate::CandidatePoint::OriginalRational(vec![number::Rational::from(i128::from(
                lo,
            ))]),
            None,
            &mut clk,
        );
        assert_eq!(same_res.rejection, Some(candidate::RejectionReason::Cutoff));

        // Strictly better point x = lo + 1 (tie sum -2^64 + 2048 > -2^64) must be accepted.
        let better_res = candidate::CandidateEvaluator::evaluate(
            candidate::EvalRequest {
                ctx: &ctx,
                lp_policy: &lp_pol,
                incumbent_bound: None,
                incumbent_rank: inc.candidate.rank.as_ref(),
                incumbent_exact_rank: Some(&inc.candidate.exact_rank),
                held_limits: &[],
                cutoff_rule: candidate::CutoffRule::StrictlyLess,
                source: lazy::Source::Node,
            },
            candidate::CandidatePoint::OriginalRational(vec![number::Rational::from(
                i128::from(lo) + 1,
            )]),
            None,
            &mut clk,
        );
        assert!(better_res.incumbent.is_some());

        // Direct ExactRank comparison for fractional ties avoids false-improvement re-acceptance.
        let inc_frac = state::ExactRank::new(
            vec![number::Rational::zero()],
            vec![number::Rational::new(2, 3).unwrap()],
        );
        let same_frac = inc_frac.clone();
        let worse_frac = state::ExactRank::new(
            vec![number::Rational::zero()],
            vec![number::Rational::new(1, 3).unwrap()],
        );
        let better_frac = state::ExactRank::new(
            vec![number::Rational::zero()],
            vec![number::Rational::new(5, 6).unwrap()],
        );
        assert_eq!(same_frac.cmp_rank(&inc_frac), std::cmp::Ordering::Equal);
        assert_eq!(worse_frac.cmp_rank(&inc_frac), std::cmp::Ordering::Greater);
        assert_eq!(better_frac.cmp_rank(&inc_frac), std::cmp::Ordering::Less);

        // Direct ExactRank ordering on positive level overflow (2^127 + 1/2) and negative tie
        // overflow (-(2^63 + 1)) has no rounding or clamping error.
        let two_127: num_bigint::BigInt = num_bigint::BigInt::from(1_u8) << 127;
        let two_128: num_bigint::BigInt = num_bigint::BigInt::from(1_u8) << 128;
        let inc_pos_ovf = state::ExactRank::new(
            vec![number::Rational::from_big(num_rational::BigRational::new(
                two_128 + 1_u8,
                2.into(),
            ))],
            vec![],
        );
        let cand_two_127 = state::ExactRank::new(
            vec![number::Rational::from_big(
                num_rational::BigRational::from_integer(two_127),
            )],
            vec![],
        );
        assert_eq!(
            cand_two_127.cmp_rank(&inc_pos_ovf),
            std::cmp::Ordering::Less
        );

        let two_63: num_bigint::BigInt = num_bigint::BigInt::from(1_u8) << 63;
        let inc_neg_tie_ovf = state::ExactRank::new(
            vec![number::Rational::zero()],
            vec![number::Rational::from_big(
                num_rational::BigRational::from_integer(-(two_63.clone() + 1_u8)),
            )],
        );
        let cand_better_neg_tie = state::ExactRank::new(
            vec![number::Rational::zero()],
            vec![number::Rational::from_big(num_rational::BigRational::new(
                -(two_63 * 2_u8 + 1_u8),
                2.into(),
            ))],
        );
        assert_eq!(
            cand_better_neg_tie.cmp_rank(&inc_neg_tie_ovf),
            std::cmp::Ordering::Less
        );
    }
}
