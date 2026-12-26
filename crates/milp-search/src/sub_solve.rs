//! Sequential inline [`submip::SubSolveRunner`] implementation backed by `search::coordinator`.
//!
//! Runs strictly on the calling thread (`exec::Execution::Inline`, zero thread-pool dispatch),
//! enforces a `submip_depth == 0` recursion guard so auxiliary sub-MIPs can never nest, disables
//! nested sub-MIP heuristics inside the sub-solve, and isolates certification from any parent
//! proof log.

use milp_core::{clock, exec, problem, util};
use milp_exact::number;
use milp_heur::{self as heur, submip};
use milp_model::kernel::{metrics, model};
use milp_model::{ablation, policy};
use milp_presolve::record as presolve_record;
use milp_sym as symmetry;

use crate::branch;
use crate::{self as search, coordinator, holds, sub_presolve, warm};

#[cfg(test)]
mod tests;

/// Top-level sequential inline runner shared across live search-to-heuristic call sites.
pub(crate) const SUB_SOLVER: SearchSubSolveRunner = SearchSubSolveRunner::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SubMipCaps {
    budget_sub_ticks: u64,
    stop_sub_ticks: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StopPolicy {
    Full,
    StopOnFirstSafe,
}

/// One exact check, at most an eighth of the budget.
const VERIFY_RESERVE: clock::ReservePolicy = clock::ReservePolicy::NEED.at_most_one_in(8);

/// Work held back from the sub-solve so an incumbent found before the budget ran out can still be
/// lifted and verified inside the call's own frame.
fn verify_reserve_sub_ticks(km: &model::Model, budget_sub_ticks: u64) -> u64 {
    let size = util::sat_u64(km.total_nnz().saturating_add(km.num_cols()));
    let need = clock::DetClock::work_units_to_sub_ticks(size.saturating_mul(4));

    VERIFY_RESERVE.reserve_for_verify(budget_sub_ticks, need)
}

/// Lifts and certifies `point` in projected coordinates, also once `frame` has spent its budget.
///
/// A budget-expired frame still buys the zero-LP exact check: a pure-integer model is certified on
/// an isolated lane whose work is charged back to `frame`, because the integer row scan gives up
/// on an expired one. A mixed model keeps the expired frame, which refuses any completion LP.
fn certify_found_point(
    proj: &submip::ProjectedSubModel,
    req: &submip::SubSolveRequest<'_>,
    point: &[number::Rational],
    cancel: Option<&clock::CancelToken>,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let expired = frame.is_expired();
    if expired && clock::CancelToken::any_cancelled(cancel) {
        return Ok(None);
    }
    if !expired || req.km.has_continuous_columns() {
        return proj.verify_projected_point(req.km, point, req.spec, req.lp_policy, cancel, frame);
    }

    let mut lane = frame.enter_dummy();
    let mut lane_frame = lane.clock_mut().push_frame_sub_ticks(u64::MAX);
    let verified = proj.verify_projected_point(
        req.km,
        point,
        req.spec,
        req.lp_policy,
        cancel,
        &mut lane_frame,
    );
    let _ = lane_frame.finish();
    let spent = lane.finish();
    frame.charge_sub_ticks(spent);

    verified
}

/// Strictly sequential inline runner executing bounded auxiliary sub-MIPs via
/// `coordinator::solve_single_level`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchSubSolveRunner {
    submip_depth: u8,
}

impl SearchSubSolveRunner {
    /// Creates a top-level runner (`submip_depth == 0`).
    #[must_use]
    pub const fn new() -> Self {
        Self { submip_depth: 0 }
    }

    /// Creates a runner tagged with `submip_depth` (any non-zero depth short-circuits immediately).
    #[must_use]
    pub const fn at_depth(submip_depth: u8) -> Self {
        Self { submip_depth }
    }

    /// Returns the nesting depth recorded on this runner.
    #[must_use]
    pub const fn submip_depth(&self) -> u8 {
        self.submip_depth
    }

    /// Wraps this runner with parent [`ablation::AblationOverrides`] forwarded into sub-MIPs.
    #[must_use]
    pub(crate) const fn with_ablation<'a>(
        self,
        ablation: &'a ablation::AblationOverrides,
    ) -> AblationSubSolveRunner<'a> {
        AblationSubSolveRunner {
            inner: self,
            ablation,
        }
    }

    fn build_sub_policy(
        spec: &submip::SubMipSpec,
        extras: &submip::SubMipExtraInput<'_>,
        heur_policy: &policy::HeurPolicy,
        lp_policy: &policy::LpBridgePolicy,
        caps: SubMipCaps,
        stop_policy: StopPolicy,
    ) -> policy::MipPolicy {
        let mut sub_pol = policy::MipPolicy::default();
        sub_pol.heur = *heur_policy;
        // Disable nested sub-MIPs inside the sub-solve and keep proof recording isolated from
        // any parent VIPR proof DAG.
        sub_pol.heur.submip.enabled = policy::Switch::Off;
        sub_pol.lp_bridge = *lp_policy;
        sub_pol.cert.mode = policy::CertifiedMode::Off;
        sub_pol.cert.farkas_conflict_proofs = policy::Switch::Off;
        // The projection is already presolved.
        sub_pol.presolve.enabled = policy::Switch::Off;
        sub_pol.search.budgets.level_work_limit =
            Some(policy::DetBudget::from_sub_ticks(caps.budget_sub_ticks));
        sub_pol.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(caps.stop_sub_ticks));
        sub_pol.search.budgets.node_limit = Some(policy::PositiveU64::const_new(u64::from(
            heur_policy.submip.submip_node_limit.get(),
        )));
        if spec.stop_mode == submip::SubMipStopMode::StopOnFirst
            && stop_policy == StopPolicy::StopOnFirstSafe
        {
            sub_pol.search.budgets.solution_limit = Some(policy::PositiveCount::const_new(1));
        }
        if extras.search_mode == submip::SubMipSearchMode::FeasibilityFirst {
            sub_pol.branch.node_selection.mode = policy::NodeSelectionMode::HybridPlungeEstimate;
            sub_pol.branch.node_selection.pre_incumbent_plunge_limit =
                policy::PositiveCount::const_new(128);
        }
        sub_pol
    }

    fn empty_problem_feasible(prob: &problem::Problem) -> bool {
        prob.constraints().iter().all(|(_, c)| match c.kind() {
            problem::constraint::ConstraintKind::Linear(lin) => lin.range().contains(0),
            problem::constraint::ConstraintKind::Cardinality(card) => match card.sense() {
                problem::constraint::CardinalitySense::AtMost => true,
                problem::constraint::CardinalitySense::AtLeast
                | problem::constraint::CardinalitySense::Equal => card.rhs() == 0,
            },
            _ => true,
        })
    }

    /// The error a heuristic must pass on, or `None` when the sub-solve only came to nothing.
    fn fatal_search_error(err: search::SearchError) -> Option<heur::HeurError> {
        if !err.is_fatal() {
            return None;
        }
        Some(match err {
            search::SearchError::Invariant { detail }
            | search::SearchError::Presolve {
                error: presolve_record::PresolveError::Invariant(detail),
            }
            | search::SearchError::Branch {
                error: branch::BranchError::Invariant(detail),
            } => heur::HeurError::Invariant(detail),
            search::SearchError::InvalidPolicy { error }
            | search::SearchError::Branch {
                error: branch::BranchError::InvalidPolicy(error),
            } => heur::HeurError::InvalidPolicy(error),
            search::SearchError::Heur { error } => error,
            other => heur::HeurError::SubSolve(Box::new(other)),
        })
    }
}

impl submip::SubSolveRunner for SearchSubSolveRunner {
    fn solve_submip(
        &self,
        req: submip::SubSolveRequest<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<submip::SubMipOutcome, heur::HeurError> {
        self.solve_submip_with_ablation(req, &ablation::AblationOverrides::default(), cancel, clock)
    }
}

/// Borrowed runner wrapper forwarding parent [`ablation::AblationOverrides`] into sub-MIPs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AblationSubSolveRunner<'a> {
    inner: SearchSubSolveRunner,
    ablation: &'a ablation::AblationOverrides,
}

impl submip::SubSolveRunner for AblationSubSolveRunner<'_> {
    fn solve_submip(
        &self,
        req: submip::SubSolveRequest<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<submip::SubMipOutcome, heur::HeurError> {
        self.inner
            .solve_submip_with_ablation(req, self.ablation, cancel, clock)
    }
}

impl SearchSubSolveRunner {
    fn solve_submip_with_ablation(
        self,
        req: submip::SubSolveRequest<'_>,
        ablation: &ablation::AblationOverrides,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<submip::SubMipOutcome, heur::HeurError> {
        if self.submip_depth != 0
            || clock.is_frame_expired()
            || clock::CancelToken::any_cancelled(cancel)
            || req.heur_policy.submip.enabled == policy::Switch::Off
        {
            return Ok(submip::SubMipOutcome::default());
        }

        let total_cap_sub_ticks = req.heur_policy.submip.submip_work_cap.sub_ticks();
        let mut frame = clock.push_frame_sub_ticks(total_cap_sub_ticks);
        let call = SubSolveCall {
            req,
            ablation,
            cancel,
            total_cap_sub_ticks,
        };
        let outcome = call.run(&mut frame);
        let _ = frame.finish();

        outcome
    }
}

/// Outcome of a call that ended at `reach` with nothing found.
fn nothing_found(reach: submip::SubMipReach) -> submip::SubMipOutcome {
    submip::SubMipOutcome {
        reach,
        ..submip::SubMipOutcome::default()
    }
}

/// Outcome of a call whose restriction was proven empty before the root LP.
fn proven_infeasible() -> submip::SubMipOutcome {
    submip::SubMipOutcome {
        presolve_infeasible: true,
        ..submip::SubMipOutcome::default()
    }
}

/// Reach of a call that failed before the root LP finished.
const fn failed_reach(expired: bool) -> submip::SubMipReach {
    if expired {
        submip::SubMipReach::ExpiredBeforeRoot
    } else {
        submip::SubMipReach::NotRun
    }
}

/// Work the call's frame leaves to the sub-solve, measured just before it starts.
struct SolveWindow {
    caps: SubMipCaps,
    frame_remaining: u64,
    solve_start: u64,
}

/// One sub-MIP call running inside its own clock frame.
struct SubSolveCall<'a> {
    req: submip::SubSolveRequest<'a>,
    ablation: &'a ablation::AblationOverrides,
    cancel: Option<&'a clock::CancelToken>,
    total_cap_sub_ticks: u64,
}

impl SubSolveCall<'_> {
    /// Projects, presolves and solves the sub-MIP.
    fn run(
        &self,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<submip::SubMipOutcome, heur::HeurError> {
        let submip::SubSolveRequest {
            km, spec, extras, ..
        } = self.req;
        let Some(proj) = submip::ProjectedSubModel::build(km, spec, extras.extra_cols, frame)?
        else {
            let expired = frame.is_expired();
            return Ok(submip::SubMipOutcome {
                presolve_infeasible: !expired,
                ..nothing_found(failed_reach(expired))
            });
        };
        if frame.is_expired() {
            return Ok(nothing_found(submip::SubMipReach::ExpiredBeforeRoot));
        }

        let reduced = sub_presolve::reduce(
            proj.sub_prob(),
            extras.sub_presolver,
            self.ablation,
            proj.presolve_cap_sub_ticks(self.total_cap_sub_ticks),
            self.cancel,
            frame.clock_mut(),
        )
        .map_err(heur::HeurError::Invariant)?;
        let (solved_prob, lift) = match reduced {
            sub_presolve::Reduced::Infeasible => return Ok(proven_infeasible()),
            sub_presolve::Reduced::Ready { problem, lift } => (*problem, lift),
        };
        if frame.is_expired() {
            return Ok(nothing_found(submip::SubMipReach::ExpiredBeforeRoot));
        }
        if solved_prob.columns().is_empty() {
            return self.solve_empty(&proj, &solved_prob, lift, frame);
        }

        self.solve_reduced(&proj, solved_prob, lift, frame)
    }

    /// Settles a sub-problem whose columns presolve fixed.
    fn solve_empty(
        &self,
        proj: &submip::ProjectedSubModel,
        solved_prob: &problem::Problem,
        lift: sub_presolve::Lift,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<submip::SubMipOutcome, heur::HeurError> {
        if !SearchSubSolveRunner::empty_problem_feasible(solved_prob) {
            return Ok(proven_infeasible());
        }
        let candidate = match lift.uncrush(Vec::new()) {
            Some(rats) => proj.verify_projected_point(
                self.req.km,
                &rats,
                self.req.spec,
                self.req.lp_policy,
                self.cancel,
                frame,
            )?,
            None => None,
        };

        Ok(submip::SubMipOutcome {
            candidate,
            ..submip::SubMipOutcome::default()
        })
    }

    /// Solves the presolved sub-problem and lifts what it found back onto the original model.
    fn solve_reduced(
        &self,
        proj: &submip::ProjectedSubModel,
        solved_prob: problem::Problem,
        lift: sub_presolve::Lift,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<submip::SubMipOutcome, heur::HeurError> {
        let submip::SubSolveRequest {
            km, spec, extras, ..
        } = self.req;
        let projected_basis = match extras.warm_basis {
            Some(hint) => {
                match warm::project(&hint, km, spec, proj.sub_prob(), frame.clock_mut())? {
                    Some(carried) => lift.crush(&carried, frame.clock_mut())?,
                    None => None,
                }
            }
            None => None,
        };

        let window = self.solve_window(frame);
        if window.caps.budget_sub_ticks == 0 || window.caps.stop_sub_ticks == 0 {
            return Ok(nothing_found(submip::SubMipReach::ExpiredBeforeRoot));
        }
        let sub_policy = self.sub_policy(proj, window.caps);
        let res = coordinator::solve_single_level(
            coordinator::SingleLevelInput {
                clone_state: holds::LexWorkingClone::new(solved_prob, &sub_policy),
                projected_basis,
                active_level: problem::objective::LevelId::new(0),
                held_limits: Vec::new(),
                exact_held: Vec::new(),
                warm_start_points: Vec::new(),
                historical_sub_ticks: 0,
                historical_stats: clock::UnweightedStats::new([0; clock::CounterFamily::COUNT]),
                ablation: self.ablation.clone(),
            },
            &sub_policy,
            &exec::Execution::Inline,
            self.cancel,
            &mut search::NullObserver,
        );

        match res {
            Ok(solved) => self.lift_solution(proj, lift, solved, &window, frame),
            Err(err) => match SearchSubSolveRunner::fatal_search_error(err) {
                Some(fatal) => Err(fatal),
                None => Ok(nothing_found(failed_reach(frame.is_expired()))),
            },
        }
    }

    fn solve_window(&self, frame: &clock::ClockFrame<'_>) -> SolveWindow {
        let frame_remaining = frame
            .budget_remaining_sub_ticks()
            .unwrap_or(self.total_cap_sub_ticks);
        let reserve = verify_reserve_sub_ticks(self.req.km, frame_remaining);
        SolveWindow {
            caps: SubMipCaps {
                budget_sub_ticks: frame_remaining.saturating_sub(reserve),
                stop_sub_ticks: frame.stop_remaining_sub_ticks(),
            },
            frame_remaining,
            solve_start: frame.elapsed_sub_ticks(),
        }
    }

    fn sub_policy(&self, proj: &submip::ProjectedSubModel, caps: SubMipCaps) -> policy::MipPolicy {
        let submip::SubSolveRequest {
            km,
            spec,
            ref extras,
            heur_policy,
            lp_policy,
        } = self.req;
        let stop_policy = if spec.override_objective.is_some()
            || spec.cutoff_objective_upper.is_none()
            || proj.is_cutoff_exact_strict(km, spec)
        {
            StopPolicy::StopOnFirstSafe
        } else {
            StopPolicy::Full
        };
        let mut sub_policy = SearchSubSolveRunner::build_sub_policy(
            spec,
            extras,
            heur_policy,
            lp_policy,
            caps,
            stop_policy,
        );
        sub_policy.symmetry = symmetry::apply_ablation_policy(sub_policy.symmetry, self.ablation);

        sub_policy
    }

    /// Charges the sub-solve to `frame` and certifies its incumbent on the original model.
    fn lift_solution(
        &self,
        proj: &submip::ProjectedSubModel,
        lift: sub_presolve::Lift,
        solved: coordinator::SingleLevelResult,
        window: &SolveWindow,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<submip::SubMipOutcome, heur::HeurError> {
        let stop_remaining = window.caps.stop_sub_ticks;
        // `cumulative_sub_ticks` is already weighted; charge directly to avoid double-weighting.
        frame
            .clock_mut()
            .charge_sub_ticks(solved.telemetry.cumulative_sub_ticks);
        let hit_outer_stop = stop_remaining < window.caps.budget_sub_ticks
            && matches!(
                solved.outcome.status,
                search::SolveStatus::FeasibleStopped {
                    reason: clock::StopReason::WorkLimit,
                } | search::SolveStatus::UnsettledStopped {
                    reason: clock::StopReason::WorkLimit,
                }
            );
        if hit_outer_stop && !frame.is_expired() {
            let pad = frame.stop_remaining_sub_ticks();
            frame.clock_mut().charge_sub_ticks(pad);
        }
        // A point found past an outer stop lies beyond the work limit, so it is never certified.
        let past_outer_stop = stop_remaining < window.frame_remaining
            && frame.elapsed_sub_ticks().saturating_sub(window.solve_start) >= stop_remaining;
        let root_sub_ticks = [
            metrics::Phase::Presolve,
            metrics::Phase::RootLp,
            metrics::Phase::RootCuts,
            metrics::Phase::RootHeuristics,
        ]
        .into_iter()
        .fold(0_u64, |acc, phase| {
            acc.saturating_add(solved.telemetry.metrics.phase_sub_ticks(phase))
        });

        let presolve_infeasible =
            solved.incumbent.is_none() && solved.outcome.status == search::SolveStatus::Infeasible;
        let (candidate, to_first_leaf_sub_ticks) = match solved.incumbent {
            Some(inc) if !past_outer_stop => {
                let verified = match lift.uncrush(inc.point.values) {
                    Some(rats) => certify_found_point(proj, &self.req, &rats, self.cancel, frame)?,
                    None => None,
                };
                let leaf_ticks = verified
                    .as_ref()
                    .map(|_| inc.found_work_sub_ticks.saturating_sub(root_sub_ticks));
                (verified, leaf_ticks)
            }
            _ => (None, None),
        };

        Ok(submip::SubMipOutcome {
            candidate,
            lp_solves: solved.telemetry.metrics.lp_solves(),
            presolve_infeasible,
            reach: submip::SubMipReach::RootSolved {
                after_root_sub_ticks: solved
                    .telemetry
                    .cumulative_sub_ticks
                    .saturating_sub(root_sub_ticks),
                to_first_leaf_sub_ticks,
                expired: frame.is_expired(),
            },
        })
    }
}
