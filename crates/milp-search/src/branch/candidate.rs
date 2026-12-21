//! Exact primal candidate verification in both working and original coordinate spaces,
//! continuous completion via [`milp_model::lp_bridge::completion`], lexicographic hold enforcement,
//! and lazy integral separation.

use std::sync::atomic::{AtomicBool, Ordering};

use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::problem::{self, column, constraint, objective, value};
use milp_core::space::{self, lazy};
use milp_core::{check, clock};
use milp_exact::number;
use milp_model::lp_bridge::{completion, verify};
use milp_model::policy;

use crate::branch::{candidate_lazy, state};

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
    #[must_use]
    pub fn evaluate(
        req: EvalRequest<'_>,
        cand: CandidatePoint,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> CandidateCheckResult {
        if is_atomic_cancelled(cancel) {
            return rejected(RejectionReason::Cancelled, Vec::new(), false, 0);
        }

        let prob = &req.ctx.problems.problem;
        let orig_prob = &req.ctx.problems.original_problem;
        let km = &req.ctx.problems.kernel_model;
        let mut completion_used = false;

        let (red_point, red_rationals, orig_rationals) = match cand {
            CandidatePoint::ReducedIntegral(pt) => {
                if pt.values().len() != prob.columns().len() {
                    return rejected(RejectionReason::PostsolveFailed, Vec::new(), false, 0);
                }
                let has_continuous = prob
                    .columns()
                    .iter()
                    .any(|(_, c)| c.integrality() == column::Integrality::Continuous);

                let rationals = if has_continuous {
                    completion_used = true;
                    let fixed: Vec<(column::Id, i64)> = prob
                        .columns()
                        .iter()
                        .filter(|(_, c)| c.integrality() == column::Integrality::Integer)
                        .filter_map(|(id, _)| pt.value(id).map(|v| (id, v)))
                        .collect();
                    let comp_req = completion::CompletionRequest::new(km, &fixed, req.lp_policy)
                        .with_objective(req.ctx.objective.active_slot);
                    match completion::solve_exact_completion(&comp_req, cancel, clock) {
                        completion::CompletionStatus::OptimalExact { values } => values,
                        other => {
                            return rejected(
                                RejectionReason::Completion(other),
                                Vec::new(),
                                true,
                                0,
                            );
                        }
                    }
                } else {
                    pt.values()
                        .iter()
                        .map(|&v| number::Rational::from(i128::from(v)))
                        .collect()
                };

                if let Err(err) = verify::verify_exact_rational_candidate(km, &rationals, clock) {
                    return rejected(
                        RejectionReason::VerificationFailed(err),
                        Vec::new(),
                        completion_used,
                        0,
                    );
                }

                let Ok(orig_rats) = req.ctx.problems.postsolve.uncrush_rational(&rationals) else {
                    return rejected(
                        RejectionReason::PostsolveFailed,
                        Vec::new(),
                        completion_used,
                        0,
                    );
                };

                (Some(pt), Some(rationals), orig_rats)
            }
            CandidatePoint::ReducedRational(rationals) => {
                if rationals.len() != prob.columns().len() {
                    return rejected(RejectionReason::PostsolveFailed, Vec::new(), false, 0);
                }
                if let Err(err) = verify::verify_exact_rational_candidate(km, &rationals, clock) {
                    return rejected(
                        RejectionReason::VerificationFailed(err),
                        Vec::new(),
                        false,
                        0,
                    );
                }
                let Some(red_pt) = rationals_to_point(prob, &rationals) else {
                    return rejected(RejectionReason::PostsolveFailed, Vec::new(), false, 0);
                };
                let Ok(orig_rats) = req.ctx.problems.postsolve.uncrush_rational(&rationals) else {
                    return rejected(RejectionReason::PostsolveFailed, Vec::new(), false, 0);
                };

                (Some(red_pt), Some(rationals), orig_rats)
            }
            CandidatePoint::OriginalRational(orig_rats) => (None, None, orig_rats),
        };
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(
                orig_rationals
                    .len()
                    .saturating_add(km.num_cols())
                    .saturating_add(km.total_nnz())
                    .max(1),
            )
            .unwrap_or(u64::MAX),
        );

        let orig_levels =
            match check::check_problem(orig_prob, &orig_rationals, check::CheckMode::Integral) {
                Ok(lvls) => lvls,
                Err(violation) => {
                    return rejected(
                        RejectionReason::ProblemViolation(violation.to_string()),
                        Vec::new(),
                        completion_used,
                        0,
                    );
                }
            };

        for (lvl_idx, held_max) in req.held_limits.iter().enumerate() {
            let Some(val) = orig_levels.get(lvl_idx) else {
                return rejected(
                    RejectionReason::HeldLevelViolated { level: lvl_idx },
                    Vec::new(),
                    completion_used,
                    0,
                );
            };
            if val > held_max {
                return rejected(
                    RejectionReason::HeldLevelViolated { level: lvl_idx },
                    Vec::new(),
                    completion_used,
                    0,
                );
            }
        }

        let Some(orig_point) = rationals_to_point(orig_prob, &orig_rationals) else {
            return rejected(
                RejectionReason::PostsolveFailed,
                Vec::new(),
                completion_used,
                0,
            );
        };

        // Check registered integral lazy constraints; their reported work is charged to `clock`.
        let lazy_verdict =
            candidate_lazy::LazyEvaluator::check_integral(orig_prob, &orig_point, clock);
        if !lazy_verdict.held {
            let count = lazy_verdict.rows.len();
            return rejected(
                RejectionReason::LazyViolated { count },
                lazy_verdict.rows,
                completion_used,
                lazy_verdict.spent_units,
            );
        }

        let active_orig_val = orig_levels
            .get(req.ctx.objective.active_slot)
            .cloned()
            .unwrap_or_else(number::Rational::zero);
        let active_red_val = red_rationals
            .as_deref()
            .and_then(|rv| compute_reduced_objective(prob, req.ctx.objective.active_slot, rv))
            .unwrap_or_else(|| active_orig_val.clone());

        let cand_tie = build_exact_tie_sums(orig_prob, &orig_rationals);
        let cand_rank = build_original_rank(&orig_levels, &cand_tie);

        let dominated = if let Some(inc_rank) = req.incumbent_rank {
            let ord = compare_exact_rank(&orig_levels, &cand_tie, inc_rank);
            match req.cutoff_rule {
                CutoffRule::AtMost => ord == std::cmp::Ordering::Greater,
                CutoffRule::StrictlyLess => ord != std::cmp::Ordering::Less,
            }
        } else if let Some(inc_bound) = req.incumbent_bound {
            match req.cutoff_rule {
                CutoffRule::AtMost => &active_red_val > inc_bound,
                CutoffRule::StrictlyLess => &active_red_val >= inc_bound,
            }
        } else {
            false
        };
        if dominated {
            return rejected(
                RejectionReason::Cutoff,
                Vec::new(),
                completion_used,
                lazy_verdict.spent_units,
            );
        }

        let red_pt = red_point.unwrap_or_else(|| {
            req.ctx
                .problems
                .postsolve
                .crush(&orig_point)
                .unwrap_or_else(|_| orig_point.clone())
        });
        let red_vals = red_rationals.unwrap_or_else(|| {
            if req.ctx.problems.postsolve.is_identity() {
                orig_rationals.clone()
            } else {
                red_pt
                    .values()
                    .iter()
                    .map(|&v| number::Rational::from(i128::from(v)))
                    .collect()
            }
        });

        let inc_cand = state::IncumbentCandidate {
            point: red_pt,
            original_point: orig_point,
            rational_values: red_vals,
            original_rational_values: orig_rationals,
            active_value: active_red_val,
            rank: cand_rank,
            source: req.source,
        };

        CandidateCheckResult {
            incumbent: Some(state::IncumbentState {
                candidate: inc_cand,
                exact_proven: true,
            }),
            lazy_rows: Vec::new(),
            rejection: None,
            completion_used,
            lazy_spent_units: lazy_verdict.spent_units,
        }
    }
}

fn is_atomic_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|c| c.load(Ordering::Acquire))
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
) -> Vec<num_rational::BigRational> {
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
}

fn compare_exact_rank(
    cand_levels: &[number::Rational],
    cand_tie: &[num_rational::BigRational],
    inc_rank: &space::Rank,
) -> std::cmp::Ordering {
    let inc_levels = inc_rank.levels();
    let common_lvls = cand_levels.len().min(inc_levels.len());
    for idx in 0..common_lvls {
        if let (Some(cl), Some(il)) = (cand_levels.get(idx), inc_levels.get(idx)) {
            let il_rat = number::Rational::new(il.numerator(), il.denominator())
                .unwrap_or_else(|_| number::Rational::zero());
            let ord = cl.cmp(&il_rat);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
    }
    let len_ord = cand_levels.len().cmp(&inc_levels.len());
    if len_ord != std::cmp::Ordering::Equal {
        return len_ord;
    }

    let max_tie = cand_tie.len().max(inc_rank.tie().len());
    for idx in 0..max_tie {
        let c_val = cand_tie
            .get(idx)
            .cloned()
            .unwrap_or_else(num_rational::BigRational::zero);
        let i_val = inc_rank
            .tie()
            .get(idx)
            .map_or_else(num_rational::BigRational::zero, |&v| {
                num_rational::BigRational::from_integer(num_bigint::BigInt::from(v))
            });
        // Higher tie coordinates are better (`Rank::cmp` orders `other.tie.cmp(&self.tie)`).
        let ord = i_val.cmp(&c_val);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }

    std::cmp::Ordering::Equal
}

fn build_original_rank(
    orig_levels: &[number::Rational],
    tie_sums: &[num_rational::BigRational],
) -> space::Rank {
    let level_vals: Vec<value::Value> = orig_levels.iter().map(rational_to_value_lossy).collect();
    let tie: Vec<i64> = tie_sums
        .iter()
        .map(|v| {
            v.round()
                .to_integer()
                .to_i64()
                .unwrap_or_else(|| if v.is_negative() { i64::MIN } else { i64::MAX })
        })
        .collect();

    space::Rank::new(level_vals, tie)
}

fn rational_to_value(q: &number::Rational) -> Option<value::Value> {
    let (n, d) = q.as_ratio_i128()?;

    value::Value::ratio(n, d)
}

fn rational_to_value_lossy(q: &number::Rational) -> value::Value {
    if let Some(v) = rational_to_value(q) {
        return v;
    }
    let br = q.to_big_rational();
    let numer = br.numer();
    let denom = br.denom();
    let max_bits = numer.bits().max(denom.bits());
    let shift = max_bits.saturating_sub(126);
    let shifted_n = (numer >> shift).to_i128().unwrap_or_else(|| {
        if numer.is_negative() {
            i128::MIN + 1
        } else {
            i128::MAX
        }
    });
    let shifted_d = (denom >> shift).to_i128().unwrap_or(1).max(1);

    value::Value::ratio(shifted_n, shifted_d).unwrap_or_else(|| {
        let fallback = if numer.is_negative() {
            i128::MIN + 1
        } else {
            i128::MAX
        };
        value::Value::ratio(fallback, 1).unwrap_or(value::Value::ZERO)
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{builder, column, constraint, objective};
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
        let ctx = state::LevelContext::new(bundle, 0, None);
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        let eval_at = |x_val: i64, clk: &mut clock::DetClock| {
            candidate::CandidateEvaluator::evaluate(
                candidate::EvalRequest {
                    ctx: &ctx,
                    lp_policy: &lp_pol,
                    incumbent_bound: None,
                    incumbent_rank: None,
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
        let ctx = state::LevelContext::new(bundle, 0, None);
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
}
