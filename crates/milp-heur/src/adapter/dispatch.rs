//! Per-rule execution dispatch helpers backing [`super::RuleAdapter`].

use milp_core::{clock, domain};
use milp_model::kernel::structure;
use milp_model::policy;

use super::context;
use crate as heur;
use crate::{
    dep_graph, dive, interval_sweep, lock_fixing, neighborhood, polish, pool, pump, rapid_clique,
    rounding, set_cover, shift, submip, verify, walk_sat,
};

pub(super) struct DispatchArgs<'a, 'b> {
    pub(super) rule: heur::RuleFamily,
    pub(super) lp_policy: &'a policy::LpBridgePolicy,
    pub(super) st: &'a structure::Structure,
    pub(super) pool: &'a pool::CandidatePool,
    pub(super) input: &'b heur::HeurRunInput<'a>,
    pub(super) artifacts: context::SharedLpArtifacts<'a>,
    pub(super) sub_ctx: neighborhood::SubMipContext<'b>,
    pub(super) inc_f64: Option<&'b [f64]>,
    pub(super) ctrl: context::RunControl<'a>,
    pub(super) frame_budget: Option<u64>,
}

pub(super) struct DispatchOutput {
    pub(super) candidate: Option<heur::PrimalCandidate>,
    pub(super) skeletons: Vec<verify::PendingSkeleton>,
    pub(super) lock_fixing_partial: Option<context::LockFixingPartialFixing>,
    pub(super) submip_reach: submip::SubMipReach,
}

/// Share of a discovery `Rens` budget that first dives on the warm relaxation LP: a sub-MIP pays
/// for a cold root LP before it can find a point, the dive only for warm re-solves.
const PLUNGE_PER_MILLE: u64 = 750;
/// Arm of that dive: columns with few locks and most room to their bounds first, each rounded to
/// its lock-safe side. The root schedule dives `Coefficient` from the same relaxation, so the
/// plunge takes another path.
const PLUNGE_ARM: milp_model::kernel::dive::DiveArm = milp_model::kernel::dive::DiveArm::BasisRoom;

struct DiveRuleSpec<'a> {
    arm: milp_model::kernel::dive::DiveArm,
    st: &'a structure::Structure,
    lp_policy: &'a policy::LpBridgePolicy,
    incumbent_f64: Option<&'a [f64]>,
    frame_budget: Option<u64>,
    cancel: Option<&'a clock::CancelToken>,
}

fn run_dive_rule(
    input: &heur::HeurRunInput<'_>,
    spec: DiveRuleSpec<'_>,
    artifacts: context::SharedLpArtifacts<'_>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    dive::run_dive_with_live_lp(
        input.model,
        Some(spec.st),
        dive::DiveRequest {
            arm: spec.arm,
            relaxation: input.relaxation,
            incumbent_f64: spec.incumbent_f64,
            heur_policy: input.policy,
            lp_policy: spec.lp_policy,
            warm_basis: artifacts.lp.warm_basis,
            lowered: artifacts.lp.lowered,
            cfg: dive::DiveConfig::default()
                .with_frame_budget(spec.frame_budget)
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
        spec.cancel,
        clock,
    )
}

/// Unpacks a rule run that may have been cut short, keeping whatever it found by then: each
/// candidate is verified and each skeleton completes under its own budget.
fn unpack_budgeted_outcome(
    outcome: clock::Budgeted<verify::completion_stage::RuleOutcome>,
    skeletons: &mut Vec<verify::PendingSkeleton>,
) -> Option<heur::PrimalCandidate> {
    outcome
        .into_partial()
        .and_then(|found| unpack_rule_outcome(found, skeletons))
}

fn unpack_rule_outcome(
    outcome: verify::completion_stage::RuleOutcome,
    skeletons: &mut Vec<verify::PendingSkeleton>,
) -> Option<heur::PrimalCandidate> {
    match outcome {
        verify::completion_stage::RuleOutcome::Candidate(c) => Some(c),
        verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
            *skeletons = list;
            None
        }
        verify::completion_stage::RuleOutcome::None => None,
    }
}

pub(super) fn dispatch_rule(
    args: DispatchArgs<'_, '_>,
    clock: &mut clock::DetClock,
) -> Result<DispatchOutput, heur::HeurError> {
    let DispatchArgs {
        rule,
        lp_policy,
        st,
        pool,
        input,
        artifacts,
        sub_ctx,
        inc_f64,
        ctrl,
        frame_budget,
    } = args;
    let cancel = ctrl.cancel;
    let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();
    let mut lock_fixing_partial: Option<context::LockFixingPartialFixing> = None;
    let mut submip_reach = submip::SubMipReach::NotRun;

    let candidate = match rule {
        heur::RuleFamily::Rounding => unpack_rule_outcome(
            rounding::run_rounding_in_suite(
                input.model,
                Some(st),
                input.relaxation,
                lp_policy,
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
                clock,
            )?,
            &mut skeletons,
        ),
        heur::RuleFamily::LockFixing => {
            let lf = lock_fixing::run_lock_fixing_in_suite(
                input.model,
                Some(st),
                lp_policy,
                lock_fixing::LockFixingSuiteOpts {
                    shared_model: artifacts.lp.shared_model,
                    root_prop: artifacts.lp.root_prop,
                    local_boxes: artifacts.hints.local_boxes,
                    frame_budget_sub_ticks: frame_budget,
                    defer_completion: artifacts.defer_completion,
                    active_slot: artifacts.active_slot,
                },
                cancel,
                clock,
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
        heur::RuleFamily::Shift => unpack_budgeted_outcome(
            shift::run_shift_in_suite(
                input.model,
                Some(st),
                input.relaxation,
                lp_policy,
                shift::ShiftSuiteOpts {
                    cfg: shift::ShiftConfig::default().with_frame_budget(frame_budget),
                    shared_model: artifacts.lp.shared_model,
                    root_prop: artifacts.lp.root_prop,
                    local_boxes: artifacts.hints.local_boxes,
                    defer_completion: artifacts.defer_completion,
                    active_slot: artifacts.active_slot,
                },
                cancel,
                clock,
            )?,
            &mut skeletons,
        ),
        heur::RuleFamily::DepGraph => unpack_budgeted_outcome(
            dep_graph::run_dep_graph_in_suite(
                input.model,
                Some(st),
                lp_policy,
                dep_graph::DepGraphSuiteOpts {
                    shared_model: artifacts.lp.shared_model,
                    root_prop: artifacts.lp.root_prop,
                    local_boxes: artifacts.hints.local_boxes,
                    defer_completion: artifacts.defer_completion,
                    active_slot: artifacts.active_slot,
                },
                cancel,
                clock,
            )?,
            &mut skeletons,
        ),
        heur::RuleFamily::RapidClique => unpack_rule_outcome(
            rapid_clique::run_rapid_clique_in_suite(
                input.model,
                Some(st),
                lp_policy,
                rapid_clique::RapidCliqueSuiteOpts {
                    shared_model: artifacts.lp.shared_model,
                    root_prop: artifacts.lp.root_prop,
                    local_boxes: artifacts.hints.local_boxes,
                    defer_completion: artifacts.defer_completion,
                    active_slot: artifacts.active_slot,
                },
                cancel,
                clock,
            )?,
            &mut skeletons,
        ),
        heur::RuleFamily::IntervalSweep => interval_sweep::run_interval_sweep_in_suite(
            input.model,
            Some(st),
            input.relaxation,
            lp_policy,
            interval_sweep::IntervalSweepSuiteOpts {
                shared_model: artifacts.lp.shared_model,
                root_prop: artifacts.lp.root_prop,
                active_slot: artifacts.active_slot,
            },
            cancel,
            clock,
        )?,
        heur::RuleFamily::SetCover => unpack_rule_outcome(
            set_cover::run_set_cover_in_suite(
                input.model,
                Some(st),
                input.relaxation,
                lp_policy,
                set_cover::SetCoverSuiteOpts {
                    shared_model: artifacts.lp.shared_model,
                    local_boxes: artifacts.hints.local_boxes,
                    defer_completion: artifacts.defer_completion,
                    active_slot: artifacts.active_slot,
                    row_duals: artifacts.lp.root_row_duals,
                },
                cancel,
                clock,
            )?,
            &mut skeletons,
        ),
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
                    lp_policy,
                    jump_opts,
                    cancel,
                    clock,
                )?
            } else {
                walk_sat::run_walk_sat_in_suite(
                    input.model,
                    Some(st),
                    input.relaxation,
                    lp_policy,
                    jump_opts,
                    cancel,
                    clock,
                )?
            };
            unpack_rule_outcome(outcome, &mut skeletons)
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
                    verify::evaluate_level_objective_exact(input.model, artifacts.active_slot, inc)
                })
                .and_then(|r| verify::rational_to_f64(&r))
                .map_or(0_i64, |v| {
                    verify::round_f64_in_box(
                        domain::Endpoint::Finite(i64::MIN / 4),
                        domain::Endpoint::Finite(i64::MAX / 4),
                        (v - offset_f - step).floor(),
                    )
                });
            unpack_rule_outcome(
                walk_sat::run_walk_sat_in_suite(
                    input.model,
                    Some(st),
                    input.relaxation,
                    lp_policy,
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
                    clock,
                )?,
                &mut skeletons,
            )
        }
        heur::RuleFamily::FeasibilityPump => unpack_budgeted_outcome(
            pump::run_feasibility_pump_with_live_lp(
                input.model,
                Some(st),
                pump::PumpRequest {
                    relaxation: input.relaxation,
                    heur_policy: input.policy,
                    lp_policy,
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
                clock,
            )?,
            &mut skeletons,
        ),
        heur::RuleFamily::Dive(arm) => unpack_rule_outcome(
            run_dive_rule(
                input,
                DiveRuleSpec {
                    arm,
                    st,
                    lp_policy,
                    incumbent_f64: inc_f64,
                    frame_budget,
                    cancel,
                },
                artifacts,
                clock,
            )?,
            &mut skeletons,
        ),
        heur::RuleFamily::Rens => match input.relaxation {
            Some(rel) => {
                let plunge_cap = frame_budget
                    .filter(|_| artifacts.incumbent_state.is_absent())
                    .map_or(0, |b| b.saturating_mul(PLUNGE_PER_MILLE) / 1_000);
                if plunge_cap > 0 {
                    let mut plunge = clock.push_frame_sub_ticks(plunge_cap);
                    let outcome = run_dive_rule(
                        input,
                        DiveRuleSpec {
                            arm: PLUNGE_ARM,
                            st,
                            lp_policy,
                            incumbent_f64: None,
                            frame_budget: Some(plunge_cap),
                            cancel,
                        },
                        context::SharedLpArtifacts {
                            live_lp: None,
                            ..artifacts
                        },
                        plunge.clock_mut(),
                    )?;
                    let _ = plunge.finish();
                    // If the plunge dive already found a candidate or deferred integer skeletons,
                    // hand them directly to the caller instead of launching a cold RENS sub-MIP.
                    // `submip_reach` stays `NotRun` because no sub-MIP was launched.
                    let found = unpack_rule_outcome(outcome, &mut skeletons);
                    if found.is_some() || !skeletons.is_empty() {
                        return Ok(DispatchOutput {
                            candidate: found,
                            skeletons,
                            lock_fixing_partial,
                            submip_reach,
                        });
                    }
                }
                neighborhood::rens::run_rens_with_context(input.model, rel, sub_ctx, cancel, clock)?
                    .into_parts(&mut submip_reach)
            }
            None => None,
        },
        heur::RuleFamily::Rins => match (input.relaxation, input.incumbent) {
            (Some(rel), Some(inc)) => neighborhood::incumbent::run_rins_with_context(
                input.model,
                rel,
                inc,
                sub_ctx,
                cancel,
                clock,
            )?
            .into_parts(&mut submip_reach),
            _ => None,
        },
        heur::RuleFamily::Crossover => match (input.incumbent, pool.diverse_partner(input.model)) {
            (Some(inc), Some(partner)) => neighborhood::incumbent::run_crossover_with_context(
                input.model,
                inc,
                partner.candidate.values.as_slice(),
                sub_ctx,
                cancel,
                clock,
            )?
            .into_parts(&mut submip_reach),
            _ => None,
        },
        heur::RuleFamily::Dins => match input.relaxation {
            Some(rel) => neighborhood::incumbent::sphere::run_dins_with_context(
                input.model,
                rel,
                pool,
                sub_ctx,
                cancel,
                clock,
            )?
            .into_parts(&mut submip_reach),
            None => None,
        },
        heur::RuleFamily::LocalBranching => match input.incumbent {
            Some(inc) => neighborhood::incumbent::sphere::run_local_branching_with_context(
                input.model,
                inc,
                neighborhood::incumbent::sphere::LocalBranchingRadius::PolicyAuto(input.relaxation),
                sub_ctx,
                cancel,
                clock,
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
                clock,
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
                    heur_policy: sub_ctx.heur_policy,
                    lp_policy,
                    cfg: polish::PolishConfig {
                        active_slot: artifacts.active_slot,
                        ..polish::PolishConfig::default()
                    },
                    sub_presolver: ctrl.sub_presolver,
                    sub_solver: ctrl.sub_solver,
                },
                cancel,
                clock,
            )?;
            polish_cand
        }
    };

    Ok(DispatchOutput {
        candidate,
        skeletons,
        lock_fixing_partial,
        submip_reach,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use milp_core::{clock, problem, space};
    use milp_model::kernel::{model, regime, structure};
    use milp_model::policy;

    use crate::{self as heur, adapter::context, neighborhood, pool, submip};

    struct CountingSubRunner {
        calls: AtomicUsize,
    }

    impl submip::SubSolveRunner for CountingSubRunner {
        fn solve_submip(
            &self,
            _req: submip::SubSolveRequest<'_>,
            _cancel: Option<&clock::CancelToken>,
            _clock: &mut clock::DetClock,
        ) -> Result<submip::SubMipOutcome, heur::HeurError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(submip::SubMipOutcome::default())
        }
    }

    #[test]
    fn discovery_rens_returns_deferred_dive_skeletons_without_launching_submip() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (z, -1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 2_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let rel = space::Relaxed::new(vec![0.5, 0.5, 0.0]);
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let cand_pool = pool::CandidatePool::new(4);
        let runner = CountingSubRunner {
            calls: AtomicUsize::new(0),
        };
        let budget_sub = clock::DetClock::work_units_to_sub_ticks(2_000_000);
        let budget = policy::DetBudget::from_sub_ticks(budget_sub);
        let input = heur::HeurRunInput::new(
            heur::ExecutionStage::Root,
            &km,
            Some(&rel),
            None,
            &heur_pol,
            budget,
        );
        let mut artifacts = context::SharedLpArtifacts::empty(regime::IncumbentState::Absent);
        artifacts.defer_completion = true;
        let sub_ctx = neighborhood::SubMipContext {
            shared_model: None,
            root_prop: None,
            structure: Some(&st),
            warm_basis: None,
            local_boxes: None,
            active_slot: 0,
            heur_policy: &heur_pol,
            lp_policy: &lp_pol,
            incumbent_state: regime::IncumbentState::Absent,
            sub_presolver: None,
            sub_solver: Some(&runner),
        };

        let out = super::dispatch_rule(
            super::DispatchArgs {
                rule: heur::RuleFamily::Rens,
                lp_policy: &lp_pol,
                st: &st,
                pool: &cand_pool,
                input: &input,
                artifacts,
                sub_ctx,
                inc_f64: None,
                ctrl: context::RunControl {
                    cancel: None,
                    sub_presolver: None,
                    sub_solver: Some(&runner),
                },
                frame_budget: Some(budget_sub),
            },
            &mut clk,
        )
        .expect("dispatch ok");

        assert!(out.candidate.is_none());
        assert!(!out.skeletons.is_empty());
        assert_eq!(out.submip_reach, submip::SubMipReach::NotRun);
        assert_eq!(runner.calls.load(Ordering::Relaxed), 0);
    }
}
