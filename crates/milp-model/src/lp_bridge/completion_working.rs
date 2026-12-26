//! Working-LP vertex certification, warm fixed-integer completion, basis rational
//! reconstruction, and non-dropping auxiliary settlement synchronization over [`session::LpSession`].

use milp_core::{clock, domain, problem};
use milp_exact::{linear, number};
use milp_simplex::{policy as simplex_policy, session as simplex_session, solve};

use crate::kernel::model;
use crate::lp_bridge::{basis, completion, fault, session, verify};
use crate::policy;

pub(super) mod reconstruct;

/// Certifies the continuous basis vertex of an already-solved working LP `lp` against `km`,
/// reconstructing exact rational values directly from the tight basis rows when possible.
///
/// This is the acceptance path for an LP-integral search node: the node LP's own basis is
/// optimal for the continuous subproblem with the integer columns held at their vertex values,
/// so its exact vertex is the completion and no second LP is built or solved. The vertex is
/// reconstructed exactly from the basis by solving its tight rows, checked
/// for exact integrality, and then verified against every bound, linear row, indicator, and
/// cardinality of `km`. Every step is charged to `clock` in proportion to the columns, rows,
/// and nonzeros it touches; the exact solve is bounded by the policy `node_work_cap`.
///
/// Returns [`completion::CompletionStatus::Undecided`] when the basis vertex is not exactly
/// integral or does not verify (for example when float rounding placed an integer column a hair
/// off its value), leaving the caller free to fall back to a fixed-integer re-solve.
#[must_use]
pub fn certify_lp_vertex(
    lp: &session::LpSession,
    km: &model::Model,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> completion::CompletionStatus {
    certify_lp_vertex_within(lp, km, lp.policy().node_work_cap, cancel, clock)
}

/// [`certify_lp_vertex`] with the exact solve bounded by `work` instead of the policy
/// `node_work_cap`, for callers whose LP is the whole solve rather than one node.
pub fn certify_lp_vertex_within(
    lp: &session::LpSession,
    km: &model::Model,
    work: policy::DetBudget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> completion::CompletionStatus {
    let factor_rate = u64::from(clock.weights().rate(clock::CounterFamily::Factorisation)).max(1);
    let factor_limit = linear::Limit::Steps((work.sub_ticks() / factor_rate).max(1));
    let Some(values) = lp.exact_primal_vertex(km, factor_limit, cancel, clock) else {
        return completion::CompletionStatus::Undecided;
    };
    let integral = km.columns().iter().zip(values.iter()).all(|(spec, q)| {
        spec.integrality != problem::column::Integrality::Integer || q.is_integer()
    });
    if !integral {
        return completion::CompletionStatus::Undecided;
    }
    match verify::verify_exact_rational_candidate(km, &values, clock) {
        Ok(()) if completion::verify_indicators_and_cardinalities_exact(km, &values, clock) => {
            completion::CompletionStatus::OptimalExact { values }
        }
        Ok(()) | Err(_) => completion::CompletionStatus::Undecided,
    }
}

/// Optional cutoff target passed to [`complete_on_working_lp_with_cutoff`] so fixed-integer
/// completion exits early when dual bounds prove no better solution exists in the subproblem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompletionCutoff<'a> {
    /// Conservative integer cutoff on the un-offset active objective (`LpRequest::cutoff`).
    pub lp_cutoff: Option<i64>,
    /// Canonical objective upper bound (`incumbent_bound` with problem offset already applied).
    pub canonical_bound: &'a number::Rational,
    /// Constant problem objective offset added to raw LP safe bounds before comparison.
    pub offset: i128,
    /// True when exact ties at `canonical_bound` also dominate (last level with empty tie list).
    pub ties_prune: bool,
}

impl CompletionCutoff<'_> {
    #[must_use]
    pub(crate) fn dominates_raw_lp_bound(&self, raw_lp_bound: &number::Rational) -> bool {
        let shifted = raw_lp_bound.clone() + number::Rational::from(self.offset);
        if shifted > *self.canonical_bound {
            return true;
        }
        self.ties_prune && shifted == *self.canonical_bound
    }
}

/// Configuration options for [`complete_on_working_lp_with_cutoff`].
#[derive(Clone, Copy)]
pub struct WorkingCompletionOptions<'a> {
    /// Deterministic work cap for the restore-bounded completion frame.
    pub work: policy::DetBudget,
    /// Optional saved basis from an earlier budget-stopped completion attempt.
    pub warm: Option<&'a basis::BasisState>,
    /// Optional objective cutoff enabling early dominance pruning before vertex certification.
    pub cutoff: Option<&'a CompletionCutoff<'a>>,
}

/// Result of a fixed-integer completion run on the working LP by
/// [`complete_on_working_lp`] or [`complete_on_working_lp_with_cutoff`].
#[derive(Clone, Debug, PartialEq)]
pub struct WorkingCompletion {
    /// Exact completion verdict.
    pub status: completion::CompletionStatus,
    /// Basis reached when the fixed-integer LP stopped on its work or pivot budget, so a later
    /// attempt resumes from it instead of restarting from the node basis.
    pub resume_basis: Option<basis::BasisState>,
    /// True when the fixed-integer LP hit a safe objective cutoff or extracted a safe dual
    /// lower bound already dominated by the caller's cutoff target before vertex certification.
    pub cutoff_dominated: bool,
}

impl WorkingCompletion {
    const fn undecided() -> Self {
        Self {
            status: completion::CompletionStatus::Undecided,
            resume_basis: None,
            cutoff_dominated: false,
        }
    }
}

/// Completes the continuous columns for the integer assignment `fixed` on the existing working
/// LP `lp`, warm-started from its current basis (or from `warm` when an earlier attempt left a
/// resumable completion basis).
pub fn complete_on_working_lp(
    lp: &mut session::LpSession,
    km: &model::Model,
    fixed: &[(problem::column::Id, i64)],
    work: policy::DetBudget,
    warm: Option<&basis::BasisState>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<WorkingCompletion, session::SessionError> {
    complete_on_working_lp_with_cutoff(
        lp,
        km,
        fixed,
        WorkingCompletionOptions {
            work,
            warm,
            cutoff: None,
        },
        cancel,
        clock,
    )
}

/// Variant of [`complete_on_working_lp`] that accepts an optional [`CompletionCutoff`], exiting
/// early with [`WorkingCompletion::cutoff_dominated`] before vertex certification when dual
/// bounds prove the fixed-integer subproblem cannot beat the incumbent.
pub fn complete_on_working_lp_with_cutoff(
    lp: &mut session::LpSession,
    km: &model::Model,
    fixed: &[(problem::column::Id, i64)],
    options: WorkingCompletionOptions<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<WorkingCompletion, session::SessionError> {
    if clock::CancelToken::any_cancelled(cancel) {
        return Ok(WorkingCompletion::undecided());
    }
    let mut frame = clock.push_frame(options.work.as_cap());
    let clk = frame.clock_mut();
    let hold = lp.hold();
    let restore_sub = lp.restore_charge_sub_ticks(clk.weights());
    let mark = lp.mark();
    let saved_reduced_costs = lp.take_reduced_costs();
    // Capture a basis fallback only if the first polish rung would rescale or rebuild.
    let needs_fallback = simplex_policy::Polish::LADDER.first().is_some_and(|rung| {
        let base = lp.simplex.policy();
        rung.start() == simplex_policy::PolishStart::Cold
            || rung.apply(base).scaling.mode != base.scaling.mode
    });
    let fallback_basis = needs_fallback.then(|| lp.capture_basis(basis::CaptureWeights::Include));
    let attempt = fix_and_resolve(
        lp,
        km,
        fixed,
        FixResolveOptions {
            warm: options.warm,
            cutoff: options.cutoff,
            restore_sub,
        },
        cancel,
        clk,
    );

    let undo_res = lp.undo(mark);
    let resume_res = if undo_res.is_ok() {
        match lp.resume(&hold) {
            Ok(()) => Ok(()),
            Err(session::SessionError::Hold {
                error: simplex_session::hold::Error::Stale,
            }) => match fallback_basis.as_ref() {
                Some(fallback) => lp.load_basis_or_adapt(fallback),
                None => Err(session::SessionError::Hold {
                    error: simplex_session::hold::Error::Stale,
                }),
            },
            Err(err) => Err(err),
        }
    } else {
        Ok(())
    };
    if undo_res.is_ok() && resume_res.is_ok() {
        lp.restore_reduced_costs(saved_reduced_costs);
    }
    lp.settle_owed(clk);
    let _ = frame.finish();

    undo_res?;
    resume_res?;
    attempt
}

struct FixResolveOptions<'a> {
    warm: Option<&'a basis::BasisState>,
    cutoff: Option<&'a CompletionCutoff<'a>>,
    restore_sub: u64,
}

fn fix_and_resolve(
    lp: &mut session::LpSession,
    km: &model::Model,
    fixed: &[(problem::column::Id, i64)],
    options: FixResolveOptions<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<WorkingCompletion, session::SessionError> {
    if let Some(state) = options.warm {
        // A stale or incompatible saved basis only costs warmth: the current basis stays loaded.
        let _ = fault::loaded(lp.load_basis_or_adapt(state))?;
    }
    clock.record_scan(fixed.len().saturating_mul(2).max(1));
    for &(col, value) in fixed {
        let Some(live) = lp.column_bounds(col) else {
            return Ok(WorkingCompletion::undecided());
        };
        if value < live.lower() || value > live.upper() {
            return Ok(WorkingCompletion {
                status: completion::CompletionStatus::Infeasible,
                resume_basis: None,
                cutoff_dominated: false,
            });
        }
        if live.lower() < value {
            let _ = lp.tighten_column(col, domain::Side::Lower, value)?;
        }
        if live.upper() > value {
            let _ = lp.tighten_column(col, domain::Side::Upper, value)?;
        }
    }
    // The hold and load copies are owed now; the re-solve gets what the frame has left after
    // them and the priced restore.
    lp.settle_owed(clock);
    let solve_sub = clock
        .frame_budget_remaining_sub_ticks()
        .unwrap_or(u64::MAX)
        .saturating_sub(options.restore_sub);
    let lp_policy = lp.policy();
    let (bound_mode, lp_cutoff) = match options.cutoff {
        Some(cutoff) => (policy::BoundEvalMode::Direct, cutoff.lp_cutoff),
        None => (policy::BoundEvalMode::SteeringOnly, None),
    };
    let request = session::LpRequest::from_policy(&lp_policy)
        .with_budget(
            lp_policy.max_node_pivots,
            policy::DetBudget::from_sub_ticks(solve_sub),
        )
        .with_bound_mode(bound_mode)
        .with_cutoff(lp_cutoff)
        .with_capture_primal(policy::Switch::Off);
    let outcome = {
        let mut solve_frame = clock.push_frame_sub_ticks(solve_sub);
        lp.solve(request, cancel, solve_frame.clock_mut())?
    };
    let (primary, try_strict) =
        evaluate_working_solve_outcome(lp, km, options.cutoff, &outcome, cancel, clock);
    if !try_strict || clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(primary);
    }

    let strict_sub = clock
        .frame_budget_remaining_sub_ticks()
        .unwrap_or(u64::MAX)
        .saturating_sub(options.restore_sub);
    if strict_sub == 0 {
        return Ok(primary);
    }
    let Some(&strict_rung) = simplex_policy::Polish::LADDER.first() else {
        return Ok(primary);
    };

    let mut backup = lp.simplex.begin_polish();
    let strict_applied = fault::took(lp.simplex.apply_polish_step(
        strict_rung,
        &mut backup,
        simplex_session::PolishBasisSource::Live,
    ));
    let strict_res = if strict_applied == Ok(true) {
        let strict_req = request.with_budget(
            lp_policy.max_node_pivots,
            policy::DetBudget::from_sub_ticks(strict_sub),
        );
        let strict_out = {
            let mut solve_frame = clock.push_frame_sub_ticks(strict_sub);
            lp.solve(strict_req, cancel, solve_frame.clock_mut())
        };
        match strict_out {
            Ok(ref out) => {
                Ok(evaluate_working_solve_outcome(lp, km, options.cutoff, out, cancel, clock).0)
            }
            Err(err) => Err(err),
        }
    } else {
        strict_applied.map(|_| primary).map_err(Into::into)
    };
    let restored = lp.finish_polish_with_cache_reset(backup, None, clock);
    let completion = strict_res?;
    restored?;
    Ok(completion)
}

fn evaluate_working_solve_outcome(
    lp: &mut session::LpSession,
    km: &model::Model,
    cutoff: Option<&CompletionCutoff<'_>>,
    outcome: &session::LpOutcome,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> (WorkingCompletion, bool) {
    match outcome {
        session::LpOutcome::Cutoff { .. } => (
            WorkingCompletion {
                status: completion::CompletionStatus::Undecided,
                resume_basis: None,
                cutoff_dominated: true,
            },
            false,
        ),
        session::LpOutcome::Optimal { safe_bound, .. } => {
            if let (Some(c), Some(sb)) = (cutoff, safe_bound)
                && c.dominates_raw_lp_bound(&number::Rational::from_value(sb.value()))
            {
                return (
                    WorkingCompletion {
                        status: completion::CompletionStatus::Undecided,
                        resume_basis: None,
                        cutoff_dominated: true,
                    },
                    false,
                );
            }
            let status = certify_lp_vertex(lp, km, cancel, clock);
            let try_strict = matches!(status, completion::CompletionStatus::Undecided);
            (
                WorkingCompletion {
                    status,
                    resume_basis: None,
                    cutoff_dominated: false,
                },
                try_strict,
            )
        }
        session::LpOutcome::Infeasible { verified: true, .. } => (
            WorkingCompletion {
                status: completion::CompletionStatus::Infeasible,
                resume_basis: None,
                cutoff_dominated: false,
            },
            false,
        ),
        session::LpOutcome::Infeasible {
            verified: false, ..
        } => (WorkingCompletion::undecided(), true),
        out @ session::LpOutcome::Unsolved { .. } if out.is_budget_pause() => (
            WorkingCompletion {
                status: completion::CompletionStatus::Undecided,
                resume_basis: Some(lp.capture_basis(basis::CaptureWeights::Include)),
                cutoff_dominated: false,
            },
            false,
        ),
        session::LpOutcome::Unsolved { cause, .. } => (
            WorkingCompletion::undecided(),
            matches!(cause, solve::Cause::Numerical(_)),
        ),
    }
}

/// Outcome of synchronizing a settled auxiliary LP onto the primary [`session::LpSession`].
#[derive(Clone, Debug, PartialEq)]
pub enum SettleDecision {
    /// Primary LP reached a proven optimum.
    PrimaryOptimal {
        /// Floating-point objective value.
        objective_approx: f64,
        /// Exact safe dual bound if reconstructed.
        safe_bound: Option<milp_simplex::bound::Safe>,
        /// Primary basis snapshot.
        basis: basis::BasisState,
    },
    /// Primary LP proved dual infeasibility.
    PrimaryInfeasible {
        /// Exact Farkas proof check verdict.
        verified: bool,
    },
    /// Primary LP proved an exact objective cutoff exceedence.
    PrimaryCutoff {
        /// Safe lower bound witnessing cutoff.
        safe_bound: milp_simplex::bound::Safe,
    },
    /// Primary settle exhausted partial pivots/work without finishing, so the
    /// settled [`basis::AuxSettlement`] was preserved without dropping optimality.
    AdoptedAux(basis::AuxSettlement),
    /// Neither primary settle nor any valid auxiliary settlement closed cleanly.
    Unsolved(solve::Cause),
}

/// Synchronizes a settled auxiliary LP result onto `primary`, preserving the
/// proven auxiliary outcome cleanly whenever primary settle exhausts its budget
/// (`Unsolved`) rather than dropping settled work.
pub fn settle_primary_or_adopt_aux(
    primary: &mut session::LpSession,
    settle_pivots: policy::PositiveCount,
    settle_work: policy::DetBudget,
    aux: Option<basis::AuxSettlement>,
    adopt_policy: policy::Switch,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<SettleDecision, session::SessionError> {
    if let Some(ref settled) = aux {
        // A refused basis only costs warmth.
        let _ = fault::loaded(primary.load_basis(&settled.basis))?;
    }

    let req = session::LpRequest::from_policy(&primary.policy())
        .with_budget(settle_pivots, settle_work)
        .with_bound_mode(policy::BoundEvalMode::Direct);
    let outcome = primary.solve(req, cancel, clock)?;

    match outcome {
        session::LpOutcome::Optimal {
            objective_approx,
            safe_bound,
            ..
        } => {
            let b = primary.capture_basis(basis::CaptureWeights::Include);
            Ok(SettleDecision::PrimaryOptimal {
                objective_approx,
                safe_bound,
                basis: b,
            })
        }
        session::LpOutcome::Infeasible { verified, .. } => {
            Ok(SettleDecision::PrimaryInfeasible { verified })
        }
        session::LpOutcome::Cutoff { safe_bound } => {
            Ok(SettleDecision::PrimaryCutoff { safe_bound })
        }
        session::LpOutcome::Unsolved { cause, .. } => {
            if let Some(settled) = aux
                && adopt_policy.is_on()
                && !matches!(cause, solve::Cause::Cancelled)
            {
                return Ok(SettleDecision::AdoptedAux(settled));
            }

            Ok(SettleDecision::Unsolved(cause))
        }
    }
}
