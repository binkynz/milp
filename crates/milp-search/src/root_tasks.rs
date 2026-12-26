//! Metered parallel root tasks (`CutLoop`, `DiveWorker`, `AuxLp`) without shape blacklists.

use std::sync::Arc;

use milp_core::{clock, problem, space};
use milp_heur::{self as heur, scheduler, suite};
use milp_model::kernel::cut;
use milp_model::kernel::{metrics, regime};
use milp_model::lp_bridge::{basis, direct, session, verify};
use milp_model::policy;

use crate::branch::{reduced_costs, state};
use crate::{self as search, worker_budget};

/// LP outcome, basis, primal iterate, reduced costs, and optional session from a root task.
#[derive(Default)]
pub(crate) struct RootLpResult {
    pub(crate) lp_outcome: Option<session::LpOutcome>,
    pub(crate) aux_settlement: Option<basis::AuxSettlement>,
    pub(crate) primals: Option<Vec<f64>>,
    pub(crate) basis: Option<basis::BasisState>,
    pub(crate) reduced_costs: Option<verify::RawReducedCostBundle>,
    pub(crate) lp_session: Option<Box<session::LpSession>>,
}

/// Primal candidates, separated cuts, fixings, and heuristic delta emitted by a root task.
#[derive(Default)]
pub(crate) struct RootTaskArtifacts {
    pub(crate) candidates: Vec<heur::PrimalCandidate>,
    pub(crate) separated_cuts: Vec<cut::Cut>,
    pub(crate) fixings: Vec<reduced_costs::GlobalFixing>,
    pub(crate) heur_delta: scheduler::SchedulerDelta,
}

/// Output returned by a single parallel root task execution ordered canonically by `worker_id`.
pub(crate) struct RootTaskOutput {
    pub(crate) worker_id: clock::WorkerId,
    pub(crate) role: search::RootTaskRole,
    pub(crate) lp: RootLpResult,
    pub(crate) artifacts: RootTaskArtifacts,
    pub(crate) metrics_delta: metrics::MetricsDelta,
    pub(crate) clock_delta: clock::ClockDelta,
    pub(crate) stopped_by_stop_frame: bool,
}

/// Shared read-only environment passed to all parallel root workers (`Send + Sync`).
pub(crate) struct ParRootEnv {
    pub(crate) ctx: Arc<state::LevelContext>,
    pub(crate) mip_policy: policy::MipPolicy,
    pub(crate) lowered: Arc<direct::LoweredModel>,
    pub(crate) initial_basis: Option<basis::BasisState>,
    /// Latest root LP iterate, shared by every dive worker of the round.
    pub(crate) relaxation: Option<space::Relaxed>,
    /// Best verified incumbent when the round was dispatched.
    pub(crate) incumbent: Option<Arc<search::IncumbentRecord>>,
    pub(crate) round_index: u32,
    pub(crate) worker_stage_budget_sub_ticks: u64,
    pub(crate) root_lp_sub_ticks: u64,
    /// Setup work of one dive rule, granted on top of its search share.
    pub(crate) dive_setup_sub_ticks: u64,
    pub(crate) heur_scheduler: Box<scheduler::HeurScheduler>,
    /// Settled root propagation the dive rules copy instead of building their own.
    pub(crate) root_prop: Option<Arc<heur::RootPropagationSnapshot>>,
}

impl ParRootEnv {
    pub(crate) fn cap_spec(&self) -> worker_budget::ParRootCapSpec {
        worker_budget::ParRootCapSpec {
            worker_stage_budget_sub_ticks: self.worker_stage_budget_sub_ticks,
            root_lp_sub_ticks: self.root_lp_sub_ticks,
            nnz: self.ctx.problems.kernel_model.total_nnz(),
            round_index: self.round_index,
            dive_share: self.mip_policy.search.root_roles.dive_fractional,
            has_incumbent: self.incumbent.is_some(),
            dive_setup_sub_ticks: self.dive_setup_sub_ticks,
            root_stage_cap: self.mip_policy.search.budgets.root_stage_cap,
        }
    }
}

/// Executes the assigned [`search::RootTaskRole`] for `worker_id`, metering setup and solve cleanly.
///
/// `stop_cap` ends the task's frame without entering its planning budget.
pub(crate) fn run_root_worker_task(
    worker_id: clock::WorkerId,
    role: search::RootTaskRole,
    env: &ParRootEnv,
    stop_cap: Option<u64>,
    cancel: Option<&clock::CancelToken>,
) -> Result<RootTaskOutput, search::SearchError> {
    let mut clk = clock::DetClock::new(worker_id, env.mip_policy.execution.family_weights());
    let mut delta = metrics::MetricsDelta::new();
    let prob = &env.ctx.problems.problem;
    let active_level = env.ctx.objective.active_level;

    match role {
        search::RootTaskRole::CutLoop => {
            let frame_cap = worker_budget::par_root_worker_planned_cap(role, env.cap_spec());
            if stop_cap == Some(0) {
                return Ok(RootTaskOutput {
                    worker_id,
                    role,
                    lp: RootLpResult::default(),
                    artifacts: RootTaskArtifacts::default(),
                    metrics_delta: delta,
                    clock_delta: clk.take_delta(),
                    stopped_by_stop_frame: true,
                });
            }
            let mut lp = session::LpSession::from_lowered(
                Arc::clone(&env.lowered),
                env.mip_policy.lp_bridge,
            );
            if active_level.slot() > 0 {
                lp.activate_objective(active_level.slot())?;
            }
            if let Some(ref bas) = env.initial_basis {
                let _ = crate::load_basis_or_cold(&mut lp, bas)?;
            }

            let t_lp = clk.spent_sub_ticks();
            let mut frame = clk.push_bounded_frame_sub_ticks(frame_cap, stop_cap);
            let req = crate::root_cuts::purge::root_lp_request(
                &env.mip_policy,
                prob.constraints().len(),
                Some(frame_cap),
            );
            let out = lp.solve(req, cancel, frame.clock_mut())?;
            let frame_expired = frame.is_expired();
            let _ = frame.finish();
            let stopped_by_stop_frame = worker_budget::frame_stopped_by_stop_cap(
                frame_cap,
                stop_cap,
                frame_expired,
                worker_budget::lp_outcome_may_be_stop_affected(&out),
            );
            delta.lp_solves = delta.lp_solves.saturating_add(1);
            delta.simplex_pivots = delta.simplex_pivots.saturating_add(lp.last_solve_pivots());
            let lp_delta = clk.spent_sub_ticks().saturating_sub(t_lp);
            delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
            delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(lp_delta);

            let rc_bundle = lp.take_reduced_costs();
            let bas = Some(lp.capture_basis(basis::CaptureWeights::from(
                env.mip_policy.search.lex_hold.carry_warm_basis,
            )));
            let mut primals = lp.primal_iterate();
            let separated_cuts = Vec::new();
            let fixings = Vec::new();

            if let session::LpOutcome::Optimal {
                primal: ref opt_p, ..
            } = out
            {
                primals = Some(opt_p.clone());
            }

            let clk_delta = clk.take_delta();
            Ok(RootTaskOutput {
                worker_id,
                role,
                lp: RootLpResult {
                    lp_outcome: Some(out),
                    aux_settlement: None,
                    primals,
                    basis: bas,
                    reduced_costs: rc_bundle,
                    lp_session: Some(Box::new(lp)),
                },
                artifacts: RootTaskArtifacts {
                    separated_cuts,
                    fixings,
                    ..RootTaskArtifacts::default()
                },
                metrics_delta: delta,
                clock_delta: clk_delta,
                stopped_by_stop_frame,
            })
        }
        search::RootTaskRole::AuxLp => {
            // Meter auxiliary LP creation and solve strictly with DetClock frames without dimension blacklists.
            let frame_cap = worker_budget::par_root_worker_planned_cap(role, env.cap_spec());
            if stop_cap == Some(0) {
                return Ok(RootTaskOutput {
                    worker_id,
                    role,
                    lp: RootLpResult::default(),
                    artifacts: RootTaskArtifacts::default(),
                    metrics_delta: delta,
                    clock_delta: clk.take_delta(),
                    stopped_by_stop_frame: true,
                });
            }
            let t_setup = clk.spent_sub_ticks();
            let mut frame = clk.push_bounded_frame_sub_ticks(frame_cap, stop_cap);
            let mut aux = session::LpSession::from_lowered(
                Arc::clone(&env.lowered),
                alternate_aux_lp_policy(env.mip_policy.lp_bridge, env.round_index),
            );
            if active_level.slot() > 0 {
                aux.activate_objective(active_level.slot())?;
            }
            let mut req = session::LpRequest::from_policy(&env.mip_policy.lp_bridge)
                .with_reduced_costs(policy::Switch::On);
            let cap = clock::QuantizedCap::from_sub_ticks(frame_cap);
            req.work = policy::DetBudget::from_sub_ticks(cap.sub_ticks().max(1));
            let out = aux.solve(req, cancel, frame.clock_mut())?;
            let frame_expired = frame.is_expired();
            let _ = frame.finish();
            let stopped_by_stop_frame = worker_budget::frame_stopped_by_stop_cap(
                frame_cap,
                stop_cap,
                frame_expired,
                worker_budget::lp_outcome_may_be_stop_affected(&out),
            );
            delta.lp_solves = delta.lp_solves.saturating_add(1);
            delta.simplex_pivots = delta.simplex_pivots.saturating_add(aux.last_solve_pivots());
            let total_spent = clk.spent_sub_ticks();
            let aux_rc = aux.take_reduced_costs();
            let settlement = aux.build_aux_settlement(&out, total_spent);
            let lp_delta = clk.spent_sub_ticks().saturating_sub(t_setup);
            delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
            delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(lp_delta);
            let primals = if let session::LpOutcome::Optimal { primal: ref p, .. } = out {
                Some(p.clone())
            } else {
                None
            };
            let bas = Some(aux.capture_basis(basis::CaptureWeights::from(
                env.mip_policy.search.lex_hold.carry_warm_basis,
            )));

            let clk_delta = clk.take_delta();
            Ok(RootTaskOutput {
                worker_id,
                role,
                lp: RootLpResult {
                    lp_outcome: Some(out),
                    aux_settlement: settlement,
                    primals,
                    basis: bas,
                    reduced_costs: aux_rc,
                    lp_session: None,
                },
                artifacts: RootTaskArtifacts::default(),
                metrics_delta: delta,
                clock_delta: clk_delta,
                stopped_by_stop_frame,
            })
        }
        search::RootTaskRole::DiveWorker => {
            run_dive_worker_task((worker_id, stop_cap), env, cancel, clk, delta)
        }
    }
}

#[inline(never)]
fn run_dive_worker_task(
    (worker_id, stop_cap): (clock::WorkerId, Option<u64>),
    env: &ParRootEnv,
    cancel: Option<&clock::CancelToken>,
    mut clk: clock::DetClock,
    mut delta: metrics::MetricsDelta,
) -> Result<RootTaskOutput, search::SearchError> {
    let t_heur = clk.spent_sub_ticks();
    let stage_cap = worker_budget::par_root_worker_planned_cap(
        search::RootTaskRole::DiveWorker,
        env.cap_spec(),
    );
    if stage_cap == 0 {
        return Ok(RootTaskOutput {
            worker_id,
            role: search::RootTaskRole::DiveWorker,
            lp: RootLpResult::default(),
            artifacts: RootTaskArtifacts::default(),
            metrics_delta: delta,
            clock_delta: clk.take_delta(),
            stopped_by_stop_frame: false,
        });
    }
    if stop_cap == Some(0) {
        return Ok(RootTaskOutput {
            worker_id,
            role: search::RootTaskRole::DiveWorker,
            lp: RootLpResult::default(),
            artifacts: RootTaskArtifacts::default(),
            metrics_delta: delta,
            clock_delta: clk.take_delta(),
            stopped_by_stop_frame: true,
        });
    }
    let mut frame = clk.push_bounded_frame_sub_ticks(stage_cap, stop_cap);
    // Shared with the serial root so workers see the carried incumbent through the pool.
    let mut suite_driver = search::root::heur_init::init_root_heur_suite(
        &env.ctx,
        &env.mip_policy,
        &env.heur_scheduler,
        search::root::heur_init::RootHeurSeed {
            lowered: &env.lowered,
            root_basis: env.initial_basis.as_ref(),
            root_point: None,
            best_incumbent: env.incumbent.as_deref(),
            root_prop: env.root_prop.clone(),
        },
    );
    let explicit_rules = root_worker_rules(
        worker_id,
        env.round_index,
        WorkerRuleState {
            incumbent: if env.incumbent.is_some() {
                IncumbentPresence::Present
            } else {
                IncumbentPresence::Absent
            },
            lp: if env.relaxation.is_some() {
                LpPresence::Available
            } else {
                LpPresence::Unavailable
            },
        },
        &env.heur_scheduler,
    );
    let mut m_snap = metrics::Metrics::new();
    m_snap.record_phase(metrics::Phase::RootLp, env.root_lp_sub_ticks);
    let reg = regime::SearchRegime::from_bounds_and_metrics(
        env.incumbent.as_ref().map(|inc| &inc.point.objective),
        None,
        None,
        &m_snap,
        env.heur_scheduler.global_consecutive_misses(),
        regime::RegimeConfig::default(),
    );
    let sub_solver =
        crate::sub_solve::SUB_SOLVER.with_ablation(env.heur_scheduler.ablation_overrides());
    let stage_req = suite::SuiteStageRequest {
        stage: heur::ExecutionStage::Root,
        model: &env.ctx.problems.kernel_model,
        relaxation: env.relaxation.as_ref(),
        structure: Some(&env.ctx.problems.structure),
        regime: reg,
        metrics: &m_snap,
        stage_budget_sub_ticks: Some(stage_cap),
        cancel,
        selected_rules: Some(explicit_rules.as_slice()),
        active_slot: env.ctx.objective.active_slot,
        sub_presolver: None,
        sub_solver: Some(&sub_solver),
    };
    let candidates = suite_driver.run_stage(stage_req, frame.clock_mut())?;
    let frame_expired = frame.is_expired();
    let _ = frame.finish();
    let stopped_by_stop_frame =
        worker_budget::frame_stopped_by_stop_cap(stage_cap, stop_cap, frame_expired, true);
    let spent = clk.spent_sub_ticks().saturating_sub(t_heur);
    let sw = suite_driver.last_stage_work();
    let sub_mip_ticks = sw.sub_mip_sub_ticks.min(spent);
    let root_heur_ticks = spent.saturating_sub(sub_mip_ticks);
    delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, root_heur_ticks);
    if sub_mip_ticks > 0 {
        delta.add_phase_sub_ticks(metrics::Phase::SubMip, sub_mip_ticks);
    }
    delta.heur_lp_sub_ticks = delta.heur_lp_sub_ticks.saturating_add(sw.heur_lp_sub_ticks);
    let heur_delta = suite_driver.take_last_delta();

    let clk_delta = clk.take_delta();
    Ok(RootTaskOutput {
        worker_id,
        role: search::RootTaskRole::DiveWorker,
        lp: RootLpResult::default(),
        artifacts: RootTaskArtifacts {
            candidates,
            heur_delta,
            ..RootTaskArtifacts::default()
        },
        metrics_delta: delta,
        clock_delta: clk_delta,
        stopped_by_stop_frame,
    })
}

/// Checks the non-binary coefficient dynamism cut guard (`nonbin_cut_guard`, `nonbin_cut_max_shift`).
/// Exact crushed lazy constraints are exempt so all workers share them consistently.
pub(crate) fn accept_nonbin_cut(
    problem: &problem::Problem,
    candidate_cut: &cut::Cut,
    par_root: &policy::ParRootPolicy,
) -> bool {
    if par_root.nonbin_cut_guard.is_off()
        || crate::branch::candidate_lazy::is_exact_lazy_cut(candidate_cut)
    {
        return true;
    }
    let has_nonbin = candidate_cut
        .terms()
        .iter()
        .any(|&(col, _)| problem.columns().get(col).is_some_and(|c| !c.is_binary()));
    if !has_nonbin {
        return true;
    }

    let max_ratio = 1_u128 << u32::from(par_root.nonbin_cut_max_shift.get().min(60));
    match candidate_cut.dynamism() {
        Some(dyn_ratio) => dyn_ratio <= max_ratio,
        None => true,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IncumbentPresence {
    Absent,
    Present,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LpPresence {
    Unavailable,
    Available,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkerRuleState {
    incumbent: IncumbentPresence,
    lp: LpPresence,
}

fn root_worker_rules(
    worker_id: clock::WorkerId,
    round_index: u32,
    state: WorkerRuleState,
    heur_scheduler: &scheduler::HeurScheduler,
) -> Vec<heur::RuleFamily> {
    let has_incumbent = state.incumbent == IncumbentPresence::Present;
    let has_lp = state.lp == LpPresence::Available;
    if round_index.is_multiple_of(2) || !has_lp {
        let idx_adj = worker_id.index().saturating_sub(1);
        let constructive_slot = idx_adj.saturating_add(round_index as usize) % 3;
        return match constructive_slot {
            0 => {
                if has_lp {
                    vec![
                        heur::RuleFamily::Rounding,
                        heur::RuleFamily::SetCover,
                        heur::RuleFamily::LockFixing,
                        heur::RuleFamily::Shift,
                    ]
                } else {
                    vec![
                        heur::RuleFamily::SetCover,
                        heur::RuleFamily::LockFixing,
                        heur::RuleFamily::Shift,
                    ]
                }
            }
            1 => {
                if has_incumbent {
                    vec![
                        heur::RuleFamily::CutoffJump,
                        heur::RuleFamily::Rins,
                        heur::RuleFamily::Dins,
                    ]
                } else {
                    vec![heur::RuleFamily::FeasibilityJump]
                }
            }
            _ => {
                if has_incumbent {
                    vec![
                        heur::RuleFamily::FeasibilityPump,
                        heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional),
                    ]
                } else if has_lp {
                    vec![
                        heur::RuleFamily::DepGraph,
                        heur::RuleFamily::RapidClique,
                        heur::RuleFamily::FeasibilityPump,
                        heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Coefficient),
                    ]
                } else {
                    vec![
                        heur::RuleFamily::DepGraph,
                        heur::RuleFamily::RapidClique,
                        heur::RuleFamily::FeasibilityPump,
                        heur::RuleFamily::IntervalSweep,
                    ]
                }
            }
        };
    }

    let ranked = heur_scheduler.rank_dive_arms(false);
    let arm_idx = (worker_id
        .index()
        .saturating_add(usize::try_from(round_index).unwrap_or(usize::MAX)))
        % ranked.len();
    let arm = ranked
        .get(arm_idx)
        .copied()
        .unwrap_or(milp_model::kernel::dive::DiveArm::Fractional);
    vec![heur::RuleFamily::Dive(arm)]
}

fn alternate_aux_lp_policy(
    mut base: policy::LpBridgePolicy,
    round_index: u32,
) -> policy::LpBridgePolicy {
    base.scaling = match round_index % 2 {
        0 => policy::ScalingMode::Equilibrated,
        _ => policy::ScalingMode::BoxRow,
    };
    base.crash = match round_index % 3 {
        0 => policy::CrashMode::Auto,
        1 => policy::CrashMode::Triangular,
        _ => policy::CrashMode::Off,
    };

    base
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain, space};
    use milp_exact::number;
    use milp_heur::{self as heur, scheduler};
    use milp_model::kernel::metrics;
    use milp_model::lp_bridge::direct;
    use milp_model::policy;

    use crate as search;
    use crate::branch::state;
    use crate::par_root::tests::fixtures;

    /// Odd-cycle vertex cover whose LP optimum is `0.5` everywhere, plus its all-ones cover.
    fn odd_cycle_cover(n: u32) -> (Arc<state::LevelContext>, search::IncumbentRecord) {
        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..n).map(|_| mb.add_binary().expect("x")).collect();
        for (i, &a) in vars.iter().enumerate() {
            let b = *vars.get((i + 1) % vars.len()).expect("next");
            mb.add_linear_domain(
                vec![(a, 1), (b, 1)],
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("edge");
        }
        mb.add_level(
            objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1_i64)).collect::<Vec<_>>(),
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(prob).expect("bundle");
        let obj = number::Rational::from(i64::from(n));
        let point = heur::PrimalCandidate {
            values: vec![number::Rational::from(1_i64); vars.len()],
            objective: obj.clone(),
            source: heur::CandidateSource::Rounding,
            rule: None,
        };
        let record = search::IncumbentRecord::new(
            point,
            0,
            0,
            vec![obj],
            space::lazy::Source::Heuristic,
            search::Discovery::new(heur::ExecutionStage::PreLp, metrics::Phase::Presolve, 0),
        );
        (
            Arc::new(state::LevelContext::new(bundle, 0, None).unwrap()),
            record,
        )
    }

    fn run_dive_worker(
        ctx: &Arc<state::LevelContext>,
        incumbent: Option<search::IncumbentRecord>,
        worker: u16,
        root_prop: Option<Arc<heur::RootPropagationSnapshot>>,
    ) -> super::RootTaskOutput {
        let mip_policy = policy::MipPolicy::default();
        let km = &ctx.problems.kernel_model;
        let env = super::ParRootEnv {
            ctx: Arc::clone(ctx),
            mip_policy,
            lowered: Arc::new(direct::lower_kernel_model(km).expect("lowered")),
            initial_basis: None,
            relaxation: Some(space::Relaxed::new(vec![0.5; km.columns().len()])),
            incumbent: incumbent.map(Arc::new),
            round_index: 0,
            worker_stage_budget_sub_ticks: policy::DetBudget::from_ticks(4_096).sub_ticks(),
            root_lp_sub_ticks: policy::DetBudget::from_ticks(16).sub_ticks(),
            dive_setup_sub_ticks: search::root::schedule::lp_role_setup_sub_ticks(
                &mip_policy.execution.family_weights(),
                km,
            ),
            heur_scheduler: Box::new(scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur)),
            root_prop,
        };
        super::run_root_worker_task(
            clock::WorkerId::new(worker),
            search::RootTaskRole::DiveWorker,
            &env,
            None,
            None,
        )
        .expect("dive worker")
    }

    fn rules_run(out: &super::RootTaskOutput) -> Vec<heur::RuleFamily> {
        out.artifacts
            .heur_delta
            .events
            .iter()
            .filter_map(|event| match event.lane {
                scheduler::RuleLane::Rule { rule, .. } => rule,
                _ => None,
            })
            .collect()
    }

    #[test]
    fn dive_workers_run_improvement_rules_from_the_carried_incumbent() {
        let (ctx, record) = odd_cycle_cover(21);
        let carried_obj = record.point.objective.clone();

        let out = run_dive_worker(&ctx, Some(record), 2, None);
        let (improving, candidates) = (rules_run(&out), out.artifacts.candidates);
        for rule in [
            heur::RuleFamily::CutoffJump,
            heur::RuleFamily::Rins,
            heur::RuleFamily::Dins,
        ] {
            assert!(improving.contains(&rule), "{rule:?} missing: {improving:?}");
        }
        // Without the pool incumbent, CutoffJump falls back to target 0 (infeasible on C_21);
        // finding a strictly better vertex cover proves it received the carried objective (21).
        assert!(
            candidates.iter().any(|cand| {
                cand.rule == Some(heur::RuleFamily::CutoffJump) && cand.objective < carried_obj
            }),
            "CutoffJump did not improve carried incumbent {carried_obj}: {candidates:?}"
        );

        let discovering = rules_run(&run_dive_worker(&ctx, None, 2, None));
        assert!(discovering.contains(&heur::RuleFamily::FeasibilityJump));
        assert!(!discovering.contains(&heur::RuleFamily::Rins));
    }

    #[test]
    fn dive_workers_copy_the_settled_root_and_find_the_same_points_for_less_work() {
        let (ctx, _) = odd_cycle_cover(301);
        let settled = fixtures::settled_root(&ctx);
        let fresh = run_dive_worker(&ctx, None, 1, None);
        let shared = run_dive_worker(&ctx, None, 1, Some(settled));
        assert_eq!(rules_run(&shared), rules_run(&fresh));
        assert!(!fresh.artifacts.candidates.is_empty());
        assert_eq!(shared.artifacts.candidates, fresh.artifacts.candidates);
        assert!(shared.clock_delta.sub_ticks() < fresh.clock_delta.sub_ticks());
    }
}
