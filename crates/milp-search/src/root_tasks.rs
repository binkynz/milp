//! Metered parallel root tasks (`CutLoop`, `DiveWorker`, `AuxLp`) without shape blacklists.

use std::sync::Arc;

use milp_core::{clock, problem, space};
use milp_exact::number;
use milp_heur::{self as heur, scheduler, suite};
use milp_model::kernel::cut;
use milp_model::kernel::{metrics, regime};
use milp_model::lp_bridge::{basis, direct, session, verify};
use milp_model::policy;

use crate as search;
use crate::branch::{reduced_costs, state};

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
}

/// Shared read-only environment passed to all parallel root workers (`Send + Sync`).
pub(crate) struct ParRootEnv {
    pub(crate) ctx: Arc<state::LevelContext>,
    pub(crate) mip_policy: policy::MipPolicy,
    pub(crate) lowered: Arc<direct::LoweredModel>,
    pub(crate) initial_basis: Option<basis::BasisState>,
    pub(crate) root_primals: Option<Vec<f64>>,
    pub(crate) incumbent_bound: Option<number::Rational>,
    pub(crate) round_index: u32,
    pub(crate) worker_stage_budget_sub_ticks: u64,
    pub(crate) worker_stop_sub_ticks: Option<u64>,
    pub(crate) root_lp_sub_ticks: u64,
    pub(crate) heur_scheduler: Box<scheduler::HeurScheduler>,
}

impl ParRootEnv {
    /// Per-worker outer stop cap derived from remaining global work: ends each task's frame
    /// cleanly so the merged round sum stays within global remaining work, without entering
    /// the budget the task plans against.
    fn stop_cap(&self) -> Option<u64> {
        self.worker_stop_sub_ticks.map(|rem| rem.max(1))
    }
}

/// Executes the assigned [`search::RootTaskRole`] for `worker_id`, metering setup and solve cleanly.
pub(crate) fn run_root_worker_task(
    worker_id: clock::WorkerId,
    role: search::RootTaskRole,
    env: &ParRootEnv,
    cancel: Option<&clock::CancelToken>,
) -> Result<RootTaskOutput, search::SearchError> {
    let mut clk = clock::DetClock::new(worker_id, env.mip_policy.execution.family_weights());
    let mut delta = metrics::MetricsDelta::new();
    let prob = &env.ctx.problems.problem;
    let active_level = env.ctx.objective.active_level;

    match role {
        search::RootTaskRole::CutLoop => {
            let mut lp = session::LpSession::from_lowered(
                Arc::clone(&env.lowered),
                env.mip_policy.lp_bridge,
            );
            if active_level.slot() > 0 {
                lp.activate_objective(active_level.slot())?;
            }
            if let Some(ref bas) = env.initial_basis {
                let _ = lp.load_basis_or_adapt(bas);
            }

            let t_lp = clk.spent_sub_ticks();
            let frame_cap = env.worker_stage_budget_sub_ticks.max(1);
            let mut frame = clk.push_bounded_frame_sub_ticks(frame_cap, env.stop_cap());
            let req = crate::root_cuts::purge::root_lp_request(
                &env.mip_policy,
                prob.constraints().len(),
                Some(frame_cap),
            );
            let out = lp.solve(req, cancel, frame.clock_mut())?;
            let _ = frame.finish();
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
            })
        }
        search::RootTaskRole::AuxLp => {
            // Meter auxiliary LP creation and solve strictly with DetClock frames without dimension blacklists.
            let t_setup = clk.spent_sub_ticks();
            let aux_cap = aux_lp_budget_for_env(env);
            let frame_cap = aux_cap.min(env.worker_stage_budget_sub_ticks).max(1);
            let mut frame = clk.push_bounded_frame_sub_ticks(frame_cap, env.stop_cap());
            let mut aux = session::LpSession::from_lowered(
                Arc::clone(&env.lowered),
                alternate_aux_lp_policy(env.mip_policy.lp_bridge, env.round_index),
            );
            if active_level.slot() > 0 {
                aux.activate_objective(active_level.slot())?;
            }
            let mut req = session::LpRequest::from_policy(&env.mip_policy.lp_bridge)
                .with_reduced_costs(policy::Switch::On);
            let cap = clock::QuantizedCap::from_sub_ticks(aux_cap);
            req.work = policy::DetBudget::from_sub_ticks(cap.sub_ticks().max(1));
            let out = aux.solve(req, cancel, frame.clock_mut())?;
            let _ = frame.finish();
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
            })
        }
        search::RootTaskRole::DiveWorker => {
            run_dive_worker_task(worker_id, env, cancel, clk, delta)
        }
    }
}

#[inline(never)]
fn run_dive_worker_task(
    worker_id: clock::WorkerId,
    env: &ParRootEnv,
    cancel: Option<&clock::CancelToken>,
    mut clk: clock::DetClock,
    mut delta: metrics::MetricsDelta,
) -> Result<RootTaskOutput, search::SearchError> {
    let t_heur = clk.spent_sub_ticks();
    let setup_sub = search::root::schedule::lp_role_setup_sub_ticks(
        &env.mip_policy.execution.family_weights(),
        &env.ctx.problems.kernel_model,
    );
    let dive_budget = dive_worker_budget_for_env(env, setup_sub);
    if dive_budget == 0 {
        return Ok(RootTaskOutput {
            worker_id,
            role: search::RootTaskRole::DiveWorker,
            lp: RootLpResult::default(),
            artifacts: RootTaskArtifacts::default(),
            metrics_delta: delta,
            clock_delta: clk.take_delta(),
        });
    }
    let stage_cap =
        dive_worker_stage_cap(dive_budget, env.mip_policy.search.budgets.root_stage_cap);
    let mut frame = clk.push_bounded_frame_sub_ticks(stage_cap, env.stop_cap());
    let mut suite_driver = Box::new(suite::HeurSuite::new(
        env.mip_policy.heur,
        env.mip_policy.lp_bridge,
    ));
    suite_driver.set_ablation_overrides(env.heur_scheduler.ablation_overrides().clone());
    suite_driver.set_shared_model(Some(Arc::clone(&env.ctx.problems.kernel_model)));
    suite_driver.set_lowered_model(Some(Arc::clone(&env.lowered)));
    suite_driver.set_warm_basis(env.initial_basis.clone());
    let relaxed = env
        .root_primals
        .as_ref()
        .map(|vals| space::Relaxed::new(vals.clone()));
    let explicit_rules = root_worker_rules(
        worker_id,
        env.round_index,
        WorkerRuleState {
            incumbent: if env.incumbent_bound.is_some() {
                IncumbentPresence::Present
            } else {
                IncumbentPresence::Absent
            },
            lp: if relaxed.is_some() {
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
        env.incumbent_bound.as_ref(),
        None,
        None,
        &m_snap,
        env.heur_scheduler.global_consecutive_misses(),
        regime::RegimeConfig::default(),
    );
    let stage_req = suite::SuiteStageRequest {
        stage: heur::ExecutionStage::Root,
        model: &env.ctx.problems.kernel_model,
        relaxation: relaxed.as_ref(),
        structure: Some(&env.ctx.problems.structure),
        regime: reg,
        metrics: &m_snap,
        stage_budget_sub_ticks: Some(stage_cap),
        cancel,
        selected_rules: Some(explicit_rules.as_slice()),
        active_slot: env.ctx.objective.active_slot,
        sub_presolver: Some(&crate::sub_presolve::PresolveAdapter),
        sub_solver: Some(&crate::sub_solve::SUB_SOLVER),
    };
    let candidates = suite_driver.run_stage(stage_req, frame.clock_mut())?;
    let _ = frame.finish();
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

fn aux_lp_budget_sub_ticks(
    worker_stage_budget_sub_ticks: u64,
    root_lp_sub_ticks: u64,
    nnz: usize,
) -> u64 {
    let nnz_seed = clock::DetClock::work_units_to_sub_ticks(
        u64::try_from(nnz.max(1)).unwrap_or(1).saturating_mul(64),
    );
    let scaled_cap = root_lp_sub_ticks.max(nnz_seed).max(1);
    worker_stage_budget_sub_ticks.min(scaled_cap).max(1)
}

fn aux_lp_budget_for_env(env: &ParRootEnv) -> u64 {
    aux_lp_budget_sub_ticks(
        env.worker_stage_budget_sub_ticks,
        env.root_lp_sub_ticks,
        env.ctx.problems.kernel_model.total_nnz(),
    )
}

fn dive_worker_budget_sub_ticks(
    anchor_sub_ticks: u64,
    round_index: u32,
    dive_share: policy::RootRoleShare,
    has_incumbent: bool,
    setup_sub: u64,
) -> u64 {
    let role_cap = if has_incumbent {
        dive_share.cap_with_incumbent.sub_ticks()
    } else {
        dive_share.cap_without_incumbent.sub_ticks()
    };
    if dive_share.weight_per_mille.get() == 0 || role_cap == 0 {
        return 0;
    }
    let shift = if round_index > 2 { 2 } else { round_index };
    let role_share = dive_share.share_sub_ticks(anchor_sub_ticks, has_incumbent);
    let base = (role_share >> shift).max(1);
    base.saturating_add(setup_sub)
}

const fn dive_worker_stage_cap(dive_budget: u64, root_stage_cap: Option<policy::DetBudget>) -> u64 {
    let capped = match root_stage_cap {
        Some(cap) => {
            let c = cap.sub_ticks();
            let c_nz = if c == 0 { 1 } else { c };
            if dive_budget < c_nz {
                dive_budget
            } else {
                c_nz
            }
        }
        None => dive_budget,
    };
    if capped == 0 { 1 } else { capped }
}

fn dive_worker_budget_for_env(env: &ParRootEnv, setup_sub: u64) -> u64 {
    let anchor = env.root_lp_sub_ticks.max(env.worker_stage_budget_sub_ticks);
    dive_worker_budget_sub_ticks(
        anchor,
        env.round_index,
        env.mip_policy.search.root_roles.dive_fractional,
        env.incumbent_bound.is_some(),
        setup_sub,
    )
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_model::policy;

    #[test]
    fn dive_worker_budget_scales_with_root_roles_and_respects_zero_weight() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let roles = policy::RootRolePolicy::default();
        let large_anchor = wu(20_000);
        let r0 =
            super::dive_worker_budget_sub_ticks(large_anchor, 0, roles.dive_fractional, false, 0);
        let r1 =
            super::dive_worker_budget_sub_ticks(large_anchor, 1, roles.dive_fractional, false, 0);
        let r2 =
            super::dive_worker_budget_sub_ticks(large_anchor, 2, roles.dive_fractional, false, 0);
        assert_eq!(r0, wu(20_000 * 180 / 1_000));
        assert_eq!(r1, r0 >> 1);
        assert_eq!(r2, r0 >> 2);

        let zero_share = policy::RootRoleShare::new(0, 1_000, 1_000);
        assert_eq!(
            super::dive_worker_budget_sub_ticks(large_anchor, 0, zero_share, false, wu(100)),
            0
        );

        let zero_cap_share = policy::RootRoleShare::new(180, 0, 0);
        assert_eq!(
            super::dive_worker_budget_sub_ticks(large_anchor, 0, zero_cap_share, false, wu(100)),
            0
        );

        let huge_anchor = policy::DetBudget::from_ticks(100_000).sub_ticks();
        let cap = roles.dive_fractional.cap_without_incumbent.sub_ticks();
        for round in 0..=4_u32 {
            let shift = round.min(2);
            assert_eq!(
                super::dive_worker_budget_sub_ticks(
                    huge_anchor,
                    round,
                    roles.dive_fractional,
                    false,
                    0
                ),
                cap >> shift
            );
        }

        // Round-0 DiveWorker preserves full role share + O(nnz) setup above the 512-tick LP round
        // cap while honoring explicit `root_stage_cap` limits.
        let setup_sub = wu(300_000);
        let r0_with_setup = super::dive_worker_budget_sub_ticks(
            huge_anchor,
            0,
            roles.dive_fractional,
            false,
            setup_sub,
        );
        assert!(r0_with_setup > policy::DetBudget::from_ticks(512).sub_ticks());
        assert_eq!(
            super::dive_worker_stage_cap(r0_with_setup, None),
            r0_with_setup
        );
        let explicit_cap = policy::DetBudget::from_ticks(640);
        assert_eq!(
            super::dive_worker_stage_cap(r0_with_setup, Some(explicit_cap)),
            explicit_cap.sub_ticks()
        );
    }

    #[test]
    fn aux_lp_budget_scales_with_root_lp_and_model_nnz_without_fixed_wall() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        assert_eq!(
            super::aux_lp_budget_sub_ticks(wu(10_000), wu(4_000), 10),
            wu(4_000)
        );
        assert_eq!(
            super::aux_lp_budget_sub_ticks(wu(64), wu(4_000), 10),
            wu(64)
        );
        assert_eq!(
            super::aux_lp_budget_sub_ticks(wu(50_000), 0, 100),
            wu(6_400)
        );
    }
}
