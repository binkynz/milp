//! Per-rule [`heur::PrimalHeuristic`] execution adapters and mixed-integer
//! completion-budget utilities shared across heuristic portfolio stages.
//!
//! Dispatches any [`heur::RuleFamily`] against cached kernel structural graphs,
//! shared lowered models, warm LP bases, and optional live simplex sessions
//! while charging deterministic work cleanly via [`milp_core::clock::DetClock`].
//!
//! # References
//!
//! - Timo Berthold (2006). Primal Heuristics for Mixed Integer Programs.
//!   Diploma thesis, Technische Universitat Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis,
//!   Technische Universitat Berlin.

pub(crate) mod context;

use std::sync::Arc;

use milp_core::{clock, domain};
use milp_model::kernel::{regime, structure};
use milp_model::policy;

pub use self::context::{SIBLING_COMPLETION_MIN_WU, sibling_completion_cap_for_policy};
use crate as heur;
use crate::{
    dep_graph, dive, interval_sweep, lock_fixing, neighborhood, polish, pool, pump, rapid_clique,
    rounding, set_cover, shift, submip, verify, walk_sat,
};

/// Per-rule [`heur::PrimalHeuristic`] adapter dispatching any [`heur::RuleFamily`].
#[derive(Clone, Debug)]
pub struct RuleAdapter {
    rule: heur::RuleFamily,
    lp_policy: policy::LpBridgePolicy,
}

impl RuleAdapter {
    /// Creates an adapter for `rule` configured with `lp_policy`.
    #[must_use]
    pub const fn new(rule: heur::RuleFamily, lp_policy: policy::LpBridgePolicy) -> Self {
        Self { rule, lp_policy }
    }

    fn run_with_shared(
        &self,
        st: &structure::Structure,
        pool: &pool::CandidatePool,
        input: heur::HeurRunInput<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<heur::HeurOutcome, heur::HeurError> {
        self.run_with_basis_outcome(
            st,
            pool,
            input,
            context::SharedLpArtifacts::empty(if input.incumbent.is_some() {
                regime::IncumbentState::Present
            } else {
                regime::IncumbentState::Absent
            }),
            context::RunControl {
                cancel,
                sub_presolver: None,
                sub_solver: None,
            },
            clock,
        )
        .map(|res| res.outcome)
    }

    fn run_with_basis_outcome(
        &self,
        st: &structure::Structure,
        pool: &pool::CandidatePool,
        input: heur::HeurRunInput<'_>,
        artifacts: context::SharedLpArtifacts<'_>,
        ctrl: context::RunControl<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<heur::HeurExecResult, heur::HeurError> {
        let cancel = ctrl.cancel;
        let mut frame = clock.push_frame(input.budget.as_cap());
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            let _ = frame.finish();
            return Ok(heur::HeurExecResult::from_outcome(
                heur::HeurOutcome::NoCandidate,
            ));
        }

        let inc_f64: Option<Vec<f64>> = input.incumbent.map(|vals| {
            vals.iter()
                .map(|r| verify::rational_to_f64(r).unwrap_or(0.0))
                .collect()
        });
        if let Some(inc) = &inc_f64 {
            frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(inc.len().max(1)).unwrap_or(u64::MAX),
            );
        }
        let warm_hint = artifacts.lp.warm_basis.map(|b| submip::WarmBasisHint {
            basis: b,
            parent_lowered: artifacts.lp.lowered.map(Arc::as_ref),
        });
        let sub_heur_policy = if self.rule.lns_class() == heur::LnsClass::Lns {
            context::cap_submip_policy(*input.policy, input.budget.sub_ticks())
        } else {
            *input.policy
        };
        let sub_ctx = neighborhood::SubMipContext {
            shared_model: artifacts.lp.shared_model,
            root_prop: artifacts.lp.root_prop,
            structure: Some(st),
            warm_basis: warm_hint,
            local_boxes: artifacts.hints.local_boxes,
            heur_policy: &sub_heur_policy,
            lp_policy: &self.lp_policy,
            active_slot: artifacts.active_slot,
            incumbent_state: artifacts.incumbent_state,
            sub_presolver: ctrl.sub_presolver,
            sub_solver: ctrl.sub_solver,
        };
        let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();
        let mut lock_fixing_partial: Option<context::LockFixingPartialFixing> = None;
        let mut submip_reach = submip::SubMipReach::NotRun;

        let frame_budget = Some(input.budget.as_cap().sub_ticks());
        let cand = match self.rule {
            heur::RuleFamily::Rounding => {
                match rounding::run_rounding_in_suite(
                    input.model,
                    Some(st),
                    input.relaxation,
                    &self.lp_policy,
                    rounding::RoundingSuiteOpts {
                        shared_model: artifacts.lp.shared_model,
                        root_prop: artifacts.lp.root_prop,
                        stage: input.stage,
                        local_boxes: artifacts.hints.local_boxes,
                        frame_budget_sub_ticks: frame_budget,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                    },
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::completion_stage::RuleOutcome::Candidate(c) => Some(c),
                    verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::completion_stage::RuleOutcome::None => None,
                }
            }
            heur::RuleFamily::LockFixing => {
                let lf = lock_fixing::run_lock_fixing_in_suite(
                    input.model,
                    Some(st),
                    &self.lp_policy,
                    lock_fixing::LockFixingSuiteOpts {
                        shared_model: artifacts.lp.shared_model,
                        root_prop: artifacts.lp.root_prop,
                        local_boxes: artifacts.hints.local_boxes,
                        frame_budget_sub_ticks: frame_budget,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                    },
                    cancel,
                    frame.clock_mut(),
                )?;
                if lf.candidate.is_none() && !lf.skeletons.is_empty() {
                    skeletons = lf.skeletons;
                }
                if lf.candidate.is_none()
                    && (lf.partial.is_some()
                        || (lf.free_integers > 0
                            && lf.fixed.len().saturating_mul(2) >= lf.free_integers))
                {
                    lock_fixing_partial = Some(context::LockFixingPartialFixing {
                        seed: lf.partial,
                        fixed: lf.fixed,
                        free_integers: lf.free_integers,
                    });
                }
                lf.candidate
            }
            heur::RuleFamily::Shift => {
                match shift::run_shift_in_suite(
                    input.model,
                    Some(st),
                    input.relaxation,
                    &self.lp_policy,
                    shift::ShiftSuiteOpts {
                        cfg: shift::ShiftConfig::default().with_frame_budget(frame_budget),
                        shared_model: artifacts.lp.shared_model,
                        root_prop: artifacts.lp.root_prop,
                        local_boxes: artifacts.hints.local_boxes,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                    },
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::completion_stage::RuleOutcome::Candidate(c) => Some(c),
                    verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::completion_stage::RuleOutcome::None => None,
                }
            }
            heur::RuleFamily::DepGraph => {
                match dep_graph::run_dep_graph_in_suite(
                    input.model,
                    Some(st),
                    &self.lp_policy,
                    dep_graph::DepGraphSuiteOpts {
                        shared_model: artifacts.lp.shared_model,
                        root_prop: artifacts.lp.root_prop,
                        local_boxes: artifacts.hints.local_boxes,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                    },
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::completion_stage::RuleOutcome::Candidate(c) => Some(c),
                    verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::completion_stage::RuleOutcome::None => None,
                }
            }
            heur::RuleFamily::RapidClique => {
                match rapid_clique::run_rapid_clique_in_suite(
                    input.model,
                    Some(st),
                    &self.lp_policy,
                    rapid_clique::RapidCliqueSuiteOpts {
                        shared_model: artifacts.lp.shared_model,
                        root_prop: artifacts.lp.root_prop,
                        local_boxes: artifacts.hints.local_boxes,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                    },
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::completion_stage::RuleOutcome::Candidate(c) => Some(c),
                    verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::completion_stage::RuleOutcome::None => None,
                }
            }
            heur::RuleFamily::IntervalSweep => interval_sweep::run_interval_sweep_in_suite(
                input.model,
                Some(st),
                input.relaxation,
                &self.lp_policy,
                interval_sweep::IntervalSweepSuiteOpts {
                    shared_model: artifacts.lp.shared_model,
                    root_prop: artifacts.lp.root_prop,
                    active_slot: artifacts.active_slot,
                },
                cancel,
                frame.clock_mut(),
            )?,
            heur::RuleFamily::SetCover => {
                match set_cover::run_set_cover_in_suite(
                    input.model,
                    Some(st),
                    input.relaxation,
                    &self.lp_policy,
                    set_cover::SetCoverSuiteOpts {
                        shared_model: artifacts.lp.shared_model,
                        local_boxes: artifacts.hints.local_boxes,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                        row_duals: artifacts.lp.root_row_duals,
                    },
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::completion_stage::RuleOutcome::Candidate(c) => Some(c),
                    verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::completion_stage::RuleOutcome::None => None,
                }
            }
            heur::RuleFamily::FeasibilityJump => {
                let relaxed_reserve =
                    if input.stage == heur::ExecutionStage::Root && input.incumbent.is_none() {
                        walk_sat::RelaxedPassReserve::ReserveLpFree
                    } else {
                        walk_sat::RelaxedPassReserve::Full
                    };
                let jump_opts = walk_sat::WalkSatSuiteOpts {
                    cfg: walk_sat::WalkSatConfig::default()
                        .with_frame_budget(frame_budget)
                        .with_lp_cost_hint(artifacts.hints.lp_cost_hint_sub_ticks)
                        .with_relaxed_reserve(relaxed_reserve),
                    local_boxes: artifacts.hints.local_boxes,
                    defer_completion: artifacts.defer_completion,
                    active_slot: artifacts.active_slot,
                    pre_lp_seed: artifacts.hints.pre_lp_seed,
                };
                let outcome = if input.relaxation.is_none()
                    && let Some(seed) = artifacts.hints.pre_lp_seed
                {
                    walk_sat::run_walk_sat_from_seed_in_suite(
                        input.model,
                        Some(st),
                        seed.to_vec(),
                        &self.lp_policy,
                        jump_opts,
                        cancel,
                        frame.clock_mut(),
                    )?
                } else {
                    walk_sat::run_walk_sat_in_suite(
                        input.model,
                        Some(st),
                        input.relaxation,
                        &self.lp_policy,
                        jump_opts,
                        cancel,
                        frame.clock_mut(),
                    )?
                };
                match outcome {
                    verify::completion_stage::RuleOutcome::Candidate(c) => Some(c),
                    verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::completion_stage::RuleOutcome::None => None,
                }
            }
            heur::RuleFamily::CutoffJump => {
                let active_level = input.model.levels().get(artifacts.active_slot);
                let offset_f = active_level.map_or(0.0, |l| l.offset as f64);
                let step = if active_level.is_some_and(|l| l.grid.is_some()) {
                    1.0
                } else {
                    1e-4
                };
                let target = input
                    .incumbent
                    .map(|inc| {
                        verify::evaluate_level_objective_exact(
                            input.model,
                            artifacts.active_slot,
                            inc,
                        )
                    })
                    .and_then(|r| verify::rational_to_f64(&r))
                    .map_or(0_i64, |v| {
                        verify::round_f64_in_box(
                            domain::Endpoint::Finite(i64::MIN / 4),
                            domain::Endpoint::Finite(i64::MAX / 4),
                            (v - offset_f - step).floor(),
                        )
                    });
                match walk_sat::run_walk_sat_in_suite(
                    input.model,
                    Some(st),
                    input.relaxation,
                    &self.lp_policy,
                    walk_sat::WalkSatSuiteOpts {
                        cfg: walk_sat::WalkSatConfig {
                            mode: walk_sat::WalkSatMode::Cutoff {
                                target_objective: target,
                            },
                            ..Default::default()
                        }
                        .with_frame_budget(frame_budget)
                        .with_lp_cost_hint(artifacts.hints.lp_cost_hint_sub_ticks),
                        local_boxes: artifacts.hints.local_boxes,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                        pre_lp_seed: None,
                    },
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::completion_stage::RuleOutcome::Candidate(c) => Some(c),
                    verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::completion_stage::RuleOutcome::None => None,
                }
            }
            heur::RuleFamily::FeasibilityPump => match pump::run_feasibility_pump_with_live_lp(
                input.model,
                Some(st),
                pump::PumpRequest {
                    relaxation: input.relaxation,
                    heur_policy: input.policy,
                    lp_policy: &self.lp_policy,
                    warm_basis: artifacts.lp.warm_basis,
                    lowered: artifacts.lp.lowered,
                    cfg: pump::PumpConfig::default()
                        .with_frame_budget(frame_budget)
                        .with_lp_cost_hint(artifacts.hints.lp_cost_hint_sub_ticks),
                },
                pump::PumpSuiteOpts {
                    shared_model: artifacts.lp.shared_model,
                    root_prop: artifacts.lp.root_prop,
                    local_boxes: artifacts.hints.local_boxes,
                    defer_completion: artifacts.defer_completion,
                    active_slot: artifacts.active_slot,
                },
                artifacts.live_lp,
                cancel,
                frame.clock_mut(),
            )? {
                verify::completion_stage::RuleOutcome::Candidate(c) => Some(c),
                verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                    skeletons = list;
                    None
                }
                verify::completion_stage::RuleOutcome::None => None,
            },
            heur::RuleFamily::Dive(arm) => {
                match dive::run_dive_with_live_lp(
                    input.model,
                    Some(st),
                    dive::DiveRequest {
                        arm,
                        relaxation: input.relaxation,
                        incumbent_f64: inc_f64.as_deref(),
                        heur_policy: input.policy,
                        lp_policy: &self.lp_policy,
                        warm_basis: artifacts.lp.warm_basis,
                        lowered: artifacts.lp.lowered,
                        cfg: dive::DiveConfig::default()
                            .with_frame_budget(frame_budget)
                            .with_lp_cost_hint(artifacts.hints.lp_cost_hint_sub_ticks),
                    },
                    dive::DiveSuiteOpts {
                        shared_model: artifacts.lp.shared_model,
                        root_prop: artifacts.lp.root_prop,
                        hints: dive::DiveHints::new()
                            .with_root_point(artifacts.lp.root_point)
                            .with_pseudocosts(artifacts.lp.pseudocosts),
                        local_boxes: artifacts.hints.local_boxes,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                    },
                    artifacts.live_lp,
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::completion_stage::RuleOutcome::Candidate(c) => Some(c),
                    verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::completion_stage::RuleOutcome::None => None,
                }
            }
            heur::RuleFamily::Rens => match input.relaxation {
                Some(rel) => neighborhood::rens::run_rens_with_context(
                    input.model,
                    rel,
                    sub_ctx,
                    cancel,
                    frame.clock_mut(),
                )?
                .into_parts(&mut submip_reach),
                None => None,
            },
            heur::RuleFamily::Rins => match (input.relaxation, input.incumbent) {
                (Some(rel), Some(inc)) => neighborhood::incumbent::run_rins_with_context(
                    input.model,
                    rel,
                    inc,
                    sub_ctx,
                    cancel,
                    frame.clock_mut(),
                )?
                .into_parts(&mut submip_reach),
                _ => None,
            },
            heur::RuleFamily::Crossover => {
                match (input.incumbent, pool.diverse_partner(input.model)) {
                    (Some(inc), Some(partner)) => {
                        neighborhood::incumbent::run_crossover_with_context(
                            input.model,
                            inc,
                            partner.candidate.values.as_slice(),
                            sub_ctx,
                            cancel,
                            frame.clock_mut(),
                        )?
                        .into_parts(&mut submip_reach)
                    }
                    _ => None,
                }
            }
            heur::RuleFamily::Dins => match input.relaxation {
                Some(rel) => neighborhood::incumbent::sphere::run_dins_with_context(
                    input.model,
                    rel,
                    pool,
                    sub_ctx,
                    cancel,
                    frame.clock_mut(),
                )?
                .into_parts(&mut submip_reach),
                None => None,
            },
            heur::RuleFamily::LocalBranching => match input.incumbent {
                Some(inc) => neighborhood::incumbent::sphere::run_local_branching_with_context(
                    input.model,
                    inc,
                    neighborhood::incumbent::sphere::LocalBranchingRadius::PolicyAuto(
                        input.relaxation,
                    ),
                    sub_ctx,
                    cancel,
                    frame.clock_mut(),
                )?
                .into_parts(&mut submip_reach),
                None => None,
            },
            heur::RuleFamily::Proximity => match input.incumbent {
                Some(inc) => neighborhood::incumbent::sphere::run_proximity_with_context(
                    input.model,
                    inc,
                    sub_ctx,
                    cancel,
                    frame.clock_mut(),
                )?
                .into_parts(&mut submip_reach),
                None => None,
            },
            heur::RuleFamily::Polish => {
                let (polish_cand, _) = polish::run_polish_detailed(
                    input.model,
                    polish::PolishRequest {
                        pool,
                        incumbent: input.incumbent,
                        heur_policy: &sub_heur_policy,
                        lp_policy: &self.lp_policy,
                        cfg: polish::PolishConfig {
                            active_slot: artifacts.active_slot,
                            ..polish::PolishConfig::default()
                        },
                        sub_presolver: ctrl.sub_presolver,
                        sub_solver: ctrl.sub_solver,
                    },
                    cancel,
                    frame.clock_mut(),
                )?;
                polish_cand
            }
        };

        let _ = frame.finish();

        let outcome = match cand {
            Some(c) => heur::HeurOutcome::Candidate(c),
            None => heur::HeurOutcome::NoCandidate,
        };
        Ok(heur::HeurExecResult {
            outcome,
            skeletons,
            lock_fixing_partial,
            submip_reach,
        })
    }
}

impl heur::PrimalHeuristic for RuleAdapter {
    fn rule(&self) -> Option<heur::RuleFamily> {
        Some(self.rule)
    }

    fn source(&self) -> heur::CandidateSource {
        self.rule.source()
    }

    fn run(
        &mut self,
        input: heur::HeurRunInput<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<heur::HeurOutcome, heur::HeurError> {
        let mut frame = clock.push_frame(input.budget.as_cap());
        let st = structure::Structure::extract_from_model(input.model, frame.clock_mut());
        if frame.is_expired() {
            let _ = frame.finish();
            return Ok(heur::HeurOutcome::NoCandidate);
        }
        let pool = pool::CandidatePool::new(4);
        let outcome = self.run_with_shared(&st, &pool, input, None, frame.clock_mut())?;
        let _ = frame.finish();

        Ok(outcome)
    }

    fn execute(
        &mut self,
        ctx: &mut heur::HeurContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<heur::HeurExecResult, heur::HeurError> {
        self.run_with_basis_outcome(
            ctx.structure,
            ctx.pool,
            ctx.input,
            ctx.artifacts.reborrow(),
            ctx.ctrl,
            clock,
        )
    }
}
