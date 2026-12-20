//! Sequential inline [`submip::SubSolveRunner`] implementation backed by `search::coordinator`.
//!
//! Runs strictly on the calling thread (`workers = 1`, zero thread-pool dispatch), enforces a
//! `submip_depth == 0` recursion guard so auxiliary sub-MIPs can never nest, disables nested
//! sub-MIP heuristics inside the sub-solve, and isolates certification from any parent proof log.

use milp_core::{clock, exec, problem};
use milp_exact::number;
use milp_heur::heur::{self, sub_presolve, submip};
use milp_model::policy;

use crate::search::{self, coordinator, holds};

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
        remaining_sub_ticks: u64,
    ) -> policy::MipPolicy {
        let mut sub_pol = policy::MipPolicy::default();
        sub_pol.heur = *heur_policy;
        // Disable nested sub-MIPs inside the sub-solve and keep proof recording isolated from
        // any parent VIPR proof DAG.
        sub_pol.heur.submip.enabled = policy::Switch::Off;
        sub_pol.lp_bridge = *lp_policy;
        sub_pol.cert.mode = policy::CertifiedMode::Off;
        sub_pol.cert.farkas_conflict_proofs = policy::Switch::Off;
        sub_pol.search.budgets.level_work_limit =
            Some(policy::DetBudget::from_sub_ticks(remaining_sub_ticks));
        if spec.stop_mode == submip::SubMipStopMode::StopOnFirst {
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
    ) -> Result<
        (
            problem::Problem,
            Option<Box<dyn sub_presolve::SubPostsolve>>,
        ),
        heur::HeurError,
    > {
        let Some(sp) = presolver else {
            return Ok((sub_prob.clone(), None));
        };
        let mut ps_pol = policy::PresolvePolicy::default();
        ps_pol.enabled = policy::Switch::On;
        ps_pol.rounds = policy::PositiveCount::const_new(2);
        ps_pol.effort_factor = policy::PositiveCount::const_new(4);
        ps_pol.strengthen = policy::Switch::On;
        ps_pol.structure = policy::Switch::Off;
        ps_pol.trivial_block_solve = policy::Switch::On;

        let mut pframe = clock.push_frame_sub_ticks(presolve_cap);
        let outcome = sp.reduce_sub_model(sub_prob, ps_pol, cancel, pframe.clock_mut());
        let _ = pframe.finish();

        match outcome.map_err(heur::HeurError::Invariant)? {
            sub_presolve::SubPresolveOutcome::Infeasible => Err(heur::HeurError::Stopped {
                reason: clock::StopReason::Fault,
            }),
            sub_presolve::SubPresolveOutcome::Reduced {
                problem, postsolve, ..
            }
            | sub_presolve::SubPresolveOutcome::Stopped {
                problem, postsolve, ..
            } => Ok((problem, Some(postsolve))),
            sub_presolve::SubPresolveOutcome::Unchanged { postsolve, .. } => {
                Ok((sub_prob.clone(), Some(postsolve)))
            }
            sub_presolve::SubPresolveOutcome::Skipped | _ => Ok((sub_prob.clone(), None)),
        }
    }

    fn map_search_error(err: search::SearchError) -> heur::HeurError {
        match err {
            search::SearchError::Invariant { detail } => heur::HeurError::Invariant(detail),
            search::SearchError::InvalidPolicy { error } => heur::HeurError::InvalidPolicy(error),
            search::SearchError::Heur { error } => error,
            search::SearchError::Model { .. } => heur::HeurError::Invariant(
                milp_core::invariant::Error::new(&"search::sub_solve model error"),
            ),
            search::SearchError::Verify { .. } => heur::HeurError::Invariant(
                milp_core::invariant::Error::new(&"search::sub_solve verification error"),
            ),
            search::SearchError::Lp { .. } => heur::HeurError::Invariant(
                milp_core::invariant::Error::new(&"search::sub_solve lp error"),
            ),
            _ => heur::HeurError::Stopped {
                reason: clock::StopReason::Fault,
            },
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
        let (solved_prob, postsolve_opt) = match Self::presolve_projected(
            proj.sub_prob(),
            extras.sub_presolver,
            ps_cap,
            cancel,
            frame.clock_mut(),
        ) {
            Ok(pair) => pair,
            Err(heur::HeurError::Stopped {
                reason: clock::StopReason::Fault,
            }) => {
                let _ = frame.finish();
                return Ok(submip::SubMipOutcome {
                    presolve_infeasible: true,
                    ..submip::SubMipOutcome::default()
                });
            }
            Err(err) => {
                let _ = frame.finish();
                return Err(err);
            }
        };

        if frame.is_expired() {
            let _ = frame.finish();
            return Ok(submip::SubMipOutcome {
                reach: submip::SubMipReach::ExpiredBeforeRoot,
                ..submip::SubMipOutcome::default()
            });
        }

        let remaining_sub_ticks = frame
            .clock_mut()
            .frame_budget_remaining_sub_ticks()
            .unwrap_or(total_cap_sub_ticks);
        let sub_policy =
            Self::build_sub_policy(spec, &extras, heur_policy, lp_policy, remaining_sub_ticks);
        // `extras.warm_basis` lives in parent-model coordinates (and may reference `parent_lowered`),
        // whereas `solved_prob` is projected and optionally presolved. `solve_single_level` has no
        // projected-basis adapter yet, so leave `carried_basis` unset rather than aliasing slots.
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
            },
            &sub_policy,
            &execution,
            cancel,
            &mut search::NullObserver,
        );

        let solved = match res {
            Ok(s) => s,
            Err(err) => {
                let _ = frame.finish();
                return Err(Self::map_search_error(err));
            }
        };

        // `cumulative_sub_ticks` is already weighted; charge directly to avoid double-weighting.
        frame
            .clock_mut()
            .charge_sub_ticks(solved.cumulative_sub_ticks);
        let lp_solves = solved.metrics.lp_solves();
        let root_sub_ticks = [
            milp_model::kernel::metrics::Phase::Presolve,
            milp_model::kernel::metrics::Phase::RootLp,
            milp_model::kernel::metrics::Phase::RootCuts,
            milp_model::kernel::metrics::Phase::RootHeuristics,
        ]
        .into_iter()
        .fold(0_u64, |acc, phase| {
            acc.saturating_add(solved.metrics.phase_sub_ticks(phase))
        });
        let after_root_sub_ticks = solved.cumulative_sub_ticks.saturating_sub(root_sub_ticks);

        let (candidate, to_first_leaf_sub_ticks, presolve_infeasible) =
            match (solved.incumbent, solved.outcome.status) {
                (Some(inc), _) => {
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
                    let leaf_ticks = verified.as_ref().map(|_| inc.found_work_sub_ticks);
                    (verified, leaf_ticks, false)
                }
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
