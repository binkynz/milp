//! Sequential inline [`submip::SubSolveRunner`] implementation backed by `search::coordinator`.
//!
//! Runs strictly on the calling thread (`exec::Execution::Inline`, zero thread-pool dispatch),
//! enforces a `submip_depth == 0` recursion guard so auxiliary sub-MIPs can never nest, disables
//! nested sub-MIP heuristics inside the sub-solve, and isolates certification from any parent
//! proof log.

use milp_core::{clock, exec, problem};
use milp_exact::number;
use milp_heur::{self as heur, sub_presolve, submip};
use milp_model::kernel::metrics;
use milp_model::{ablation, policy};
use milp_presolve::record as presolve_record;

use crate::branch;
use crate::{self as search, coordinator, holds};

#[cfg(test)]
mod tests;

/// Top-level sequential inline runner shared across live search-to-heuristic call sites.
pub(crate) const SUB_SOLVER: SearchSubSolveRunner = SearchSubSolveRunner::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InnerPresolve {
    Enabled,
    Disabled,
}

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

enum ProjectedPresolve {
    Infeasible,
    Ready {
        problem: Box<problem::Problem>,
        postsolve: Option<Box<dyn sub_presolve::SubPostsolve>>,
        inner_presolve: InnerPresolve,
    },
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

    fn build_sub_policy(
        spec: &submip::SubMipSpec,
        extras: &submip::SubMipExtraInput<'_>,
        heur_policy: &policy::HeurPolicy,
        lp_policy: &policy::LpBridgePolicy,
        caps: SubMipCaps,
        inner_presolve: InnerPresolve,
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
        sub_pol.presolve.budget.rounds = policy::PositiveCount::const_new(2);
        sub_pol.presolve.budget.effort_factor = policy::PositiveCount::const_new(4);
        sub_pol.presolve.structure = policy::Switch::Off;
        sub_pol.presolve.trivial_block_solve = policy::Switch::On;
        if inner_presolve == InnerPresolve::Disabled {
            sub_pol.presolve.enabled = policy::Switch::Off;
        }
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

    fn presolve_projected(
        sub_prob: &problem::Problem,
        presolver: Option<&dyn sub_presolve::SubPresolver>,
        presolve_cap: u64,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<ProjectedPresolve, heur::HeurError> {
        let Some(sp) = presolver else {
            return Ok(ProjectedPresolve::Ready {
                problem: Box::new(sub_prob.clone()),
                postsolve: None,
                inner_presolve: InnerPresolve::Enabled,
            });
        };
        let mut ps_pol = policy::PresolvePolicy::default();
        ps_pol.enabled = policy::Switch::On;
        ps_pol.budget.rounds = policy::PositiveCount::const_new(2);
        ps_pol.budget.effort_factor = policy::PositiveCount::const_new(4);
        ps_pol.strengthen = policy::Switch::On;
        ps_pol.structure = policy::Switch::Off;
        ps_pol.trivial_block_solve = policy::Switch::On;

        let mut pframe = clock.push_frame_sub_ticks(presolve_cap);
        let outcome = sp.reduce_sub_model(sub_prob, ps_pol, cancel, pframe.clock_mut());
        let _ = pframe.finish();

        match outcome.map_err(heur::HeurError::Invariant)? {
            sub_presolve::SubPresolveOutcome::Infeasible => Ok(ProjectedPresolve::Infeasible),
            sub_presolve::SubPresolveOutcome::Reduced {
                problem, postsolve, ..
            } => Ok(ProjectedPresolve::Ready {
                problem: Box::new(problem),
                postsolve: Some(postsolve),
                inner_presolve: InnerPresolve::Disabled,
            }),
            sub_presolve::SubPresolveOutcome::Stopped {
                problem, postsolve, ..
            } => Ok(ProjectedPresolve::Ready {
                problem: Box::new(problem),
                postsolve: Some(postsolve),
                inner_presolve: InnerPresolve::Disabled,
            }),
            sub_presolve::SubPresolveOutcome::Unchanged { postsolve, .. } => {
                Ok(ProjectedPresolve::Ready {
                    problem: Box::new(sub_prob.clone()),
                    postsolve: Some(postsolve),
                    inner_presolve: InnerPresolve::Disabled,
                })
            }
            // External presolve hit a non-invariant limitation; skip inner presolve too so
            // `solve_single_level` proceeds directly on `sub_prob` instead of retrying the same
            // failing reduction pass.
            sub_presolve::SubPresolveOutcome::Skipped | _ => Ok(ProjectedPresolve::Ready {
                problem: Box::new(sub_prob.clone()),
                postsolve: None,
                inner_presolve: InnerPresolve::Disabled,
            }),
        }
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

    fn fatal_search_error(err: search::SearchError) -> Option<heur::HeurError> {
        match err {
            search::SearchError::Invariant { detail }
            | search::SearchError::Presolve {
                error: presolve_record::PresolveError::Invariant(detail),
            }
            | search::SearchError::Branch {
                error: branch::BranchError::Invariant(detail),
            }
            | search::SearchError::Heur {
                error: heur::HeurError::Invariant(detail),
            } => Some(heur::HeurError::Invariant(detail)),
            search::SearchError::InvalidPolicy { error }
            | search::SearchError::Branch {
                error: branch::BranchError::InvalidPolicy(error),
            }
            | search::SearchError::Heur {
                error: heur::HeurError::InvalidPolicy(error),
            } => Some(heur::HeurError::InvalidPolicy(error)),
            _ => None,
        }
    }
}

impl submip::SubSolveRunner for SearchSubSolveRunner {
    fn solve_submip(
        &self,
        req: submip::SubSolveRequest<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<submip::SubMipOutcome, heur::HeurError> {
        let submip::SubSolveRequest {
            km,
            spec,
            extras,
            heur_policy,
            lp_policy,
        } = req;
        if self.submip_depth != 0
            || clock.is_frame_expired()
            || clock::CancelToken::any_cancelled(cancel)
            || heur_policy.submip.enabled == policy::Switch::Off
        {
            return Ok(submip::SubMipOutcome::default());
        }

        let total_cap_sub_ticks = heur_policy.submip.submip_work_cap.sub_ticks();
        let mut frame = clock.push_frame_sub_ticks(total_cap_sub_ticks);

        let Some(proj) = submip::ProjectedSubModel::build(km, spec, extras.extra_cols, &mut frame)?
        else {
            let expired = frame.is_expired();
            let _ = frame.finish();
            return Ok(submip::SubMipOutcome {
                presolve_infeasible: !expired,
                reach: if expired {
                    submip::SubMipReach::ExpiredBeforeRoot
                } else {
                    submip::SubMipReach::NotRun
                },
                ..submip::SubMipOutcome::default()
            });
        };

        if frame.is_expired() {
            let _ = frame.finish();
            return Ok(submip::SubMipOutcome {
                reach: submip::SubMipReach::ExpiredBeforeRoot,
                ..submip::SubMipOutcome::default()
            });
        }

        let ps_cap = proj.presolve_cap_sub_ticks(total_cap_sub_ticks);
        let (solved_prob, postsolve_opt, inner_presolve) = match Self::presolve_projected(
            proj.sub_prob(),
            extras.sub_presolver,
            ps_cap,
            cancel,
            frame.clock_mut(),
        )? {
            ProjectedPresolve::Infeasible => {
                let _ = frame.finish();
                return Ok(submip::SubMipOutcome {
                    presolve_infeasible: true,
                    ..submip::SubMipOutcome::default()
                });
            }
            ProjectedPresolve::Ready {
                problem,
                postsolve,
                inner_presolve,
            } => (*problem, postsolve, inner_presolve),
        };

        if frame.is_expired() {
            let _ = frame.finish();
            return Ok(submip::SubMipOutcome {
                reach: submip::SubMipReach::ExpiredBeforeRoot,
                ..submip::SubMipOutcome::default()
            });
        }

        if solved_prob.columns().is_empty() {
            if !Self::empty_problem_feasible(&solved_prob) {
                let _ = frame.finish();
                return Ok(submip::SubMipOutcome {
                    presolve_infeasible: true,
                    ..submip::SubMipOutcome::default()
                });
            }
            let proj_rats = match postsolve_opt {
                Some(ps) => ps.uncrush_rational(&[]),
                None => Some(Vec::new()),
            };
            let cand = match proj_rats {
                Some(rats) => {
                    proj.verify_projected_point(km, &rats, spec, lp_policy, cancel, &mut frame)?
                }
                None => None,
            };
            let _ = frame.finish();
            return Ok(submip::SubMipOutcome {
                candidate: cand,
                ..submip::SubMipOutcome::default()
            });
        }

        let budget_remaining = frame
            .budget_remaining_sub_ticks()
            .unwrap_or(total_cap_sub_ticks);
        let stop_remaining = frame.stop_remaining_sub_ticks();
        if budget_remaining == 0 || stop_remaining == 0 {
            let _ = frame.finish();
            return Ok(submip::SubMipOutcome {
                reach: submip::SubMipReach::ExpiredBeforeRoot,
                ..submip::SubMipOutcome::default()
            });
        }

        let stop_policy = if spec.override_objective.is_some()
            || spec.cutoff_objective_upper.is_none()
            || proj.is_cutoff_exact_strict(km, spec)
        {
            StopPolicy::StopOnFirstSafe
        } else {
            StopPolicy::Full
        };
        let sub_policy = Self::build_sub_policy(
            spec,
            &extras,
            heur_policy,
            lp_policy,
            SubMipCaps {
                budget_sub_ticks: budget_remaining,
                stop_sub_ticks: stop_remaining,
            },
            inner_presolve,
            stop_policy,
        );
        // `extras.warm_basis` lives in parent-model coordinates (and may reference `parent_lowered`),
        // whereas `solved_prob` is projected and optionally presolved. Leave `carried_basis` unset
        // rather than aliasing slot spaces.
        let sub_clone = holds::LexWorkingClone::new(solved_prob, &sub_policy);
        let execution = exec::Execution::Inline;
        let res = coordinator::solve_single_level(
            coordinator::SingleLevelInput {
                clone_state: sub_clone,
                active_level: problem::objective::LevelId::new(0),
                held_limits: Vec::new(),
                exact_held: Vec::new(),
                warm_start_points: Vec::new(),
                historical_sub_ticks: 0,
                historical_stats: clock::UnweightedStats::new([0; clock::CounterFamily::COUNT]),
                ablation: ablation::AblationOverrides::default(),
            },
            &sub_policy,
            &execution,
            cancel,
            &mut search::NullObserver,
        );

        let solved = match res {
            Ok(s) => s,
            Err(err) => {
                if let Some(fatal) = Self::fatal_search_error(err) {
                    let _ = frame.finish();
                    return Err(fatal);
                }
                let expired = frame.is_expired();
                let _ = frame.finish();
                return Ok(submip::SubMipOutcome {
                    reach: if expired {
                        submip::SubMipReach::ExpiredBeforeRoot
                    } else {
                        submip::SubMipReach::NotRun
                    },
                    ..submip::SubMipOutcome::default()
                });
            }
        };

        // `cumulative_sub_ticks` is already weighted; charge directly to avoid double-weighting.
        frame
            .clock_mut()
            .charge_sub_ticks(solved.telemetry.cumulative_sub_ticks);
        let hit_outer_stop = stop_remaining < budget_remaining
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
        let lp_solves = solved.telemetry.metrics.lp_solves();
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
        let after_root_sub_ticks = solved
            .telemetry
            .cumulative_sub_ticks
            .saturating_sub(root_sub_ticks);

        let (candidate, to_first_leaf_sub_ticks, presolve_infeasible) =
            match (solved.incumbent, solved.outcome.status) {
                (Some(inc), _) if !frame.is_expired() => {
                    let proj_rats: Option<Vec<number::Rational>> = match postsolve_opt {
                        Some(ps) => ps.uncrush_rational(&inc.point.values),
                        None => Some(inc.point.values),
                    };
                    let verified = match proj_rats {
                        Some(rats) => proj.verify_projected_point(
                            km, &rats, spec, lp_policy, cancel, &mut frame,
                        )?,
                        None => None,
                    };
                    let leaf_ticks = verified
                        .as_ref()
                        .map(|_| inc.found_work_sub_ticks.saturating_sub(root_sub_ticks));
                    (verified, leaf_ticks, false)
                }
                (Some(_), _) => (None, None, false),
                (None, search::SolveStatus::Infeasible) => (None, None, true),
                (None, _) => (None, None, false),
            };

        let expired = frame.is_expired();
        let _ = frame.finish();

        Ok(submip::SubMipOutcome {
            candidate,
            lp_solves,
            presolve_infeasible,
            reach: submip::SubMipReach::RootSolved {
                after_root_sub_ticks,
                to_first_leaf_sub_ticks,
                expired,
            },
        })
    }
}
