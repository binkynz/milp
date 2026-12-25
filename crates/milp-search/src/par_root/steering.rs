//! Pass-2 presolve-warm resume, single-thread LP-pause steering heuristics, role planning, and
//! parallel-root metrics accumulation helpers.

use std::sync::Arc;

use milp_core::{clock, problem, proof, space, util};
use milp_exact::{number, value};
use milp_heur::{self as heur, adapter, scheduler, suite};
use milp_model::kernel::{dive, metrics, model, regime};
use milp_model::lp_bridge::{direct, session};
use milp_model::policy;

use crate::branch::state;
use crate::{self as search, clock_merge, commit, node_tasks, pure_lp};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pass2ResumeOutcome {
    Standard,
    ResumedActive,
    ResumedBudget(Option<value::Value>),
    ResumedExpired,
}

pub(super) struct Pass2Solve {
    pub(super) outcome: session::LpOutcome,
    pub(super) mode: Pass2ResumeOutcome,
    pub(super) steering_primals: Option<Vec<f64>>,
}

pub(super) fn solve_pass2_with_optional_presolve_resume(
    primary_lp: &mut session::LpSession,
    req2: session::LpRequest,
    rem_after: Option<u64>,
    cancel: Option<&clock::CancelToken>,
    det_clock: &mut clock::DetClock,
    delta: &mut metrics::MetricsDelta,
) -> Result<Pass2Solve, search::SearchError> {
    let mut mode = Pass2ResumeOutcome::Standard;
    let mut resumed_primals: Option<Vec<f64>> = None;
    let out = search::with_optional_stop_frame(
        det_clock,
        rem_after,
        |active_clk| -> Result<session::LpOutcome, session::SessionError> {
            if primary_lp.has_pending_presolve_warm() {
                let t_res = active_clk.spent_sub_ticks();
                let total_sub = req2.work.sub_ticks().max(1);
                let reserve =
                    (total_sub / 16).min(policy::DetBudget::from_ticks(2_048).sub_ticks());
                let red_budget =
                    policy::DetBudget::from_sub_ticks(total_sub.saturating_sub(reserve).max(1));
                let res_out =
                    primary_lp.resume_presolve_warm(req2.pivots, red_budget, cancel, active_clk)?;
                delta.simplex_pivots = delta.simplex_pivots.saturating_add(res_out.red_pivots);
                if clock::CancelToken::any_cancelled(cancel) {
                    primary_lp.discard_pending_presolve_warm();
                    mode = Pass2ResumeOutcome::ResumedExpired;
                    return Ok(session::LpOutcome::Unsolved {
                        cause: milp_simplex::solve::Cause::Cancelled,
                        bound: None,
                    });
                }
                if active_clk.is_frame_expired() {
                    let held = primary_lp.held_pending_presolve_bound();
                    if res_out.status == session::PresolveWarmStatus::BudgetPaused {
                        resumed_primals = primary_lp.primal_iterate();
                    }
                    primary_lp.discard_pending_presolve_warm();
                    mode = if held.is_some() {
                        Pass2ResumeOutcome::ResumedBudget(held)
                    } else {
                        Pass2ResumeOutcome::ResumedExpired
                    };
                    return Ok(session::LpOutcome::Unsolved {
                        cause: milp_simplex::solve::Cause::Budget,
                        bound: None,
                    });
                }
                if res_out.status == session::PresolveWarmStatus::BudgetPaused {
                    let lifted_bound =
                        primary_lp.certify_pending_presolve_bound(cancel, active_clk)?;
                    resumed_primals = primary_lp.primal_iterate();
                    primary_lp.discard_pending_presolve_warm();
                    mode = Pass2ResumeOutcome::ResumedBudget(lifted_bound);
                    return Ok(session::LpOutcome::Unsolved {
                        cause: milp_simplex::solve::Cause::Budget,
                        bound: None,
                    });
                }
                mode = Pass2ResumeOutcome::ResumedActive;
                let res_spent = active_clk.spent_sub_ticks().saturating_sub(t_res);
                let polish_sub = req2.work.sub_ticks().saturating_sub(res_spent).max(1);
                let polish_req2 = session::LpRequest {
                    work: policy::DetBudget::from_sub_ticks(polish_sub),
                    ..req2
                };
                let out = primary_lp.solve(polish_req2, cancel, active_clk)?;
                delta.lp_solves = delta.lp_solves.saturating_add(1);
                delta.simplex_pivots = delta
                    .simplex_pivots
                    .saturating_add(primary_lp.last_solve_pivots());
                Ok(out)
            } else {
                let out = primary_lp.solve(req2, cancel, active_clk)?;
                delta.lp_solves = delta.lp_solves.saturating_add(1);
                delta.simplex_pivots = delta
                    .simplex_pivots
                    .saturating_add(primary_lp.last_solve_pivots());
                Ok(out)
            }
        },
    )?;
    Ok(Pass2Solve {
        outcome: out,
        mode,
        steering_primals: resumed_primals,
    })
}

pub(super) fn outcome_safe_bound(out: &session::LpOutcome) -> Option<milp_simplex::bound::Safe> {
    match out {
        session::LpOutcome::Optimal { safe_bound, .. } => *safe_bound,
        session::LpOutcome::Cutoff { safe_bound } => Some(*safe_bound),
        session::LpOutcome::Unsolved { bound, .. } => *bound,
        session::LpOutcome::Infeasible { .. } => None,
    }
}

/// Deterministic `DetClock` LP work threshold (in ticks) gating parallel root rounds.
pub(super) const ROOT_PARALLEL_THRESHOLD_TICKS: u64 = 2_048;
/// Base deterministic `DetClock` per-round LP work budget (in ticks), scaled across rounds `0..=3`.
pub(super) const ROOT_ROUND_LP_BASE_TICKS: u64 = 512;
/// Deterministic `DetClock` initial single-thread LP burst (in ticks) before steering heuristics.
pub(super) const SINGLE_THREAD_LP_BURST_TICKS: u64 = 4_096;
/// Reference work scale for sizing single-thread LP-pause steering passes (in ticks).
const STEERING_PHASE_REF_TICKS: u64 = 49_152;
/// Per-pass steering caps (in ticks) when single-thread initial root LP hits the burst without an
/// incumbent, allowing LP-free and LP-steered discovery to run before committing a full root LP.
pub(super) const STEERING_CLIQUE_CAP_TICKS: u64 = 5_120;
pub(super) const STEERING_JUMP_CAP_TICKS: u64 = 7_680;
const STEERING_BEFORE_SEED_JUMP_CAP_TICKS: u64 = 9_216;
pub(super) const STEERING_CONSTRUCTIVE_CAP_TICKS: u64 = 512;
pub(super) const STEERING_DIVE_CAP_TICKS: u64 = 384;
const STEERING_LOCK_SEED_CAP_TICKS: u64 = 3_072;
const STEERING_SEEDED_JUMP_CAP_TICKS: u64 = 8_192;
/// Most work one single-thread LP-pause steering episode may use, however long the LP ran (in
/// ticks). [`steering_allowance_sub_ticks`] sets the usual limit.
pub(super) const STEERING_TOTAL_CAP_TICKS: u64 = 32_768;
/// Steering work allowed even when the opening LP stopped almost at once (in ticks).
pub(super) const STEERING_WARMUP_TICKS: u64 = ROOT_ROUND_LP_BASE_TICKS;
/// Steering work allowed per unit of opening LP work.
pub(super) const STEERING_PER_LP_WORK: u64 = 2;
/// Most of one steering episode's allowance that each pass may use, in per mille and in schedule
/// order: clique, LP-steered jump, jumps from the pre-LP and lock seeds with the lock pass between
/// them, constructive rules, and dive. The LP-steered jump loses its work when cut short, so it
/// gets the most. What a pass leaves over goes back to the paused LP.
const STEERING_PASS_SHARES: [u64; 7] = [125, 625, 75, 50, 75, 25, 25];
/// Shared continuous sibling-completion headroom ceiling across one steering episode (in ticks).
pub(super) const STEERING_COMP_CAP_TICKS: u64 = 4_096;

pub(super) const fn par_root_round_lp_cap_sub_ticks(
    round_idx: u32,
    root_stage_cap: Option<policy::DetBudget>,
) -> u64 {
    let shift = if round_idx > 3 { 3 } else { round_idx };
    let round_lp_cap = policy::DetBudget::from_ticks(ROOT_ROUND_LP_BASE_TICKS << shift).sub_ticks();
    match root_stage_cap {
        Some(cap) if cap.sub_ticks() < round_lp_cap => {
            if cap.sub_ticks() == 0 {
                1
            } else {
                cap.sub_ticks()
            }
        }
        _ => round_lp_cap,
    }
}

/// Work (in sub-ticks) one steering episode may use after `lp_spent` sub-ticks of root LP work.
///
/// Tying the episode to the LP leaves the paused LP room to resume when steering finds nothing.
/// It reads only work already done, so every work limit that reaches it gets the same allowance.
pub(super) fn steering_allowance_sub_ticks(lp_spent: u64) -> u64 {
    let sub_ticks = |ticks| policy::DetBudget::from_ticks(ticks).sub_ticks();
    lp_spent
        .saturating_mul(STEERING_PER_LP_WORK)
        .max(sub_ticks(STEERING_WARMUP_TICKS))
        .min(sub_ticks(STEERING_TOTAL_CAP_TICKS))
}

/// Work (in sub-ticks) a pass with `per_mille` of the episode's `allowance` may use.
///
/// A pass that is enabled keeps at least one sub-tick, and a disabled one (`cap == 0`) stays off.
fn steering_pass_share_sub_ticks(cap: u64, allowance: u64, per_mille: u64) -> u64 {
    let share = (u128::from(allowance) * u128::from(per_mille)) / 1_000;
    let share = u64::try_from(share).unwrap_or(u64::MAX);
    cap.min(share.max(1))
}

/// Work (in sub-ticks) one propagating rule pays before its first step: a copy of the settled root
/// snapshot when that applies and is cheaper, otherwise a fresh propagator and trail.
fn rule_setup_sub_ticks(
    weights: &clock::FamilyWeights,
    km: &model::Model,
    active_slot: usize,
    root_prop: Option<&Arc<heur::RootPropagationSnapshot>>,
) -> u64 {
    let fresh = search::root::schedule::lp_role_setup_sub_ticks(weights, km);
    root_prop
        .filter(|snapshot| snapshot.matches(km, active_slot))
        .map_or(fresh, |snapshot| {
            weights
                .charge_for(clock::CounterFamily::Scan, snapshot.clone_ops())
                .min(fresh)
        })
}

fn single_thread_steering_pass_cap(
    share: policy::RootRoleShare,
    has_incumbent: bool,
    max_ticks: u64,
) -> u64 {
    let role_cap = if has_incumbent {
        share.cap_with_incumbent.sub_ticks()
    } else {
        share.cap_without_incumbent.sub_ticks()
    };
    if share.weight_per_mille.get() == 0 || role_cap == 0 {
        return 0;
    }
    let phase_ref = policy::DetBudget::from_ticks(STEERING_PHASE_REF_TICKS).sub_ticks();
    let cap = policy::DetBudget::from_ticks(max_ticks).sub_ticks();
    let scaled = phase_ref.saturating_mul(u64::from(share.weight_per_mille.get())) / 1_000;
    let shared = if has_incumbent {
        scaled.min(role_cap)
    } else {
        scaled
    };
    let bounded = if shared < cap { shared } else { cap };
    if bounded == 0 { 1 } else { bounded }
}

pub(super) fn single_thread_steering_passes(
    roles: &policy::RootRolePolicy,
    has_incumbent: bool,
) -> [(u64, &'static [heur::RuleFamily]); 4] {
    [
        (
            single_thread_steering_pass_cap(
                roles.constructive,
                has_incumbent,
                STEERING_CLIQUE_CAP_TICKS,
            ),
            &[heur::RuleFamily::RapidClique],
        ),
        (
            single_thread_steering_pass_cap(roles.jump, has_incumbent, STEERING_JUMP_CAP_TICKS),
            &[heur::RuleFamily::FeasibilityJump],
        ),
        (
            single_thread_steering_pass_cap(
                roles.constructive,
                has_incumbent,
                STEERING_CONSTRUCTIVE_CAP_TICKS,
            ),
            &[
                heur::RuleFamily::Shift,
                heur::RuleFamily::SetCover,
                heur::RuleFamily::LockFixing,
            ],
        ),
        (
            single_thread_steering_pass_cap(
                roles.dive_secondary,
                has_incumbent,
                STEERING_DIVE_CAP_TICKS,
            ),
            &[heur::RuleFamily::Dive(dive::DiveArm::Linesearch)],
        ),
    ]
}

pub(super) fn can_short_circuit_to_cuts(
    prob: &problem::Problem,
    safe_bound: Option<&number::Rational>,
    incumbent: Option<&search::IncumbentRecord>,
) -> bool {
    let has_frac_lazy = prob
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);
    !has_frac_lazy
        && matches!((safe_bound, incumbent), (Some(lb), Some(inc)) if *lb >= inc.point.objective)
}

pub(super) struct SteeringRequest<'a> {
    pub(super) ctx: &'a Arc<state::LevelContext>,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) steering_primals: Option<&'a [f64]>,
    pub(super) pre_lp_seed: Option<&'a [i64]>,
    pub(super) best_incumbent: Option<search::IncumbentRecord>,
    pub(super) exact_held: &'a [number::Rational],
    pub(super) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

pub(super) fn run_single_thread_steering_heuristics(
    req: SteeringRequest<'_>,
    targets: (
        &mut clock::DetClock,
        &mut clock::GlobalClock,
        &mut metrics::MetricsDelta,
        &mut scheduler::HeurScheduler,
        &mut scheduler::SchedulerDelta,
        &mut dyn search::SearchObserver,
    ),
) -> Result<Option<search::IncumbentRecord>, search::SearchError> {
    let SteeringRequest {
        ctx,
        mip_policy,
        steering_primals,
        pre_lp_seed,
        mut best_incumbent,
        exact_held,
        root_prop,
        cancel,
    } = req;
    let (det_clock, global_clock, delta, heur_scheduler, heur_delta, observer) = targets;
    if mip_policy.heur.enabled.is_off() || best_incumbent.is_some() {
        return Ok(best_incumbent);
    }
    let (km, st) = (&ctx.problems.kernel_model, &ctx.problems.structure);
    let relaxed = steering_primals.map(|p| space::Relaxed::new(p.to_vec()));
    let mut suite_driver = suite::HeurSuite::new_boxed(mip_policy.heur, mip_policy.lp_bridge);
    suite_driver.set_ablation_overrides(heur_scheduler.ablation_overrides().clone());
    suite_driver.set_shared_model(Some(Arc::clone(&ctx.problems.kernel_model)));
    suite_driver.set_root_propagation(root_prop.map(Arc::clone));
    let before_lp_seed = pre_lp_seed.map(<[i64]>::to_vec);
    let mut par_lock_seed: Option<Vec<i64>> = None;

    let roles = &mip_policy.search.root_roles;
    let has_incumbent = best_incumbent.is_some();
    let root_lp_spent = delta
        .phase_sub_ticks
        .get(metrics::Phase::RootLp.index())
        .copied()
        .unwrap_or(0);
    let passes = single_thread_steering_passes(roles, has_incumbent);

    let mut m_snap = metrics::Metrics::new();
    m_snap.record_phase(metrics::Phase::RootLp, root_lp_spent);

    let setup_sub = rule_setup_sub_ticks(
        &mip_policy.execution.family_weights(),
        km,
        ctx.objective.active_slot,
        root_prop,
    );
    #[derive(Clone, Copy)]
    enum SeedSource {
        None,
        BeforeLp,
        ParLockFixing,
    }
    let before_seed_jump_cap = if before_lp_seed.is_some() {
        single_thread_steering_pass_cap(
            roles.jump,
            has_incumbent,
            STEERING_BEFORE_SEED_JUMP_CAP_TICKS,
        )
    } else {
        0
    };
    let lock_seed_cap = single_thread_steering_pass_cap(
        roles.constructive,
        has_incumbent,
        STEERING_LOCK_SEED_CAP_TICKS,
    );
    let seeded_jump_cap =
        single_thread_steering_pass_cap(roles.jump, has_incumbent, STEERING_SEEDED_JUMP_CAP_TICKS);
    // Run RapidClique, LP-steered FeasibilityJump, any preserved pre-LP partial seed, then
    // refresh LockFixing and retry FeasibilityJump with the LP-guided lock seed.
    let [p_clique, p_jump, p_cons, p_dive] = passes;
    let lock_rules: &[heur::RuleFamily] = &[heur::RuleFamily::LockFixing];
    let jump_rules: &[heur::RuleFamily] = &[heur::RuleFamily::FeasibilityJump];
    let schedule: [_; 7] = [
        (p_clique.0, p_clique.1, true, SeedSource::None),
        (p_jump.0, p_jump.1, true, SeedSource::None),
        (
            before_seed_jump_cap,
            jump_rules,
            false,
            SeedSource::BeforeLp,
        ),
        (lock_seed_cap, lock_rules, true, SeedSource::None),
        (
            seeded_jump_cap,
            jump_rules,
            false,
            SeedSource::ParLockFixing,
        ),
        (p_cons.0, p_cons.1, true, SeedSource::None),
        (p_dive.0, p_dive.1, true, SeedSource::None),
    ];
    let allowance = steering_allowance_sub_ticks(root_lp_spent);
    let mut steering_rem = allowance;
    let mut comp_rem = if km.has_continuous_columns() {
        adapter::sibling_completion_cap_for_policy(km, &m_snap, &mip_policy.lp_bridge, None)
            .min(policy::DetBudget::from_ticks(STEERING_COMP_CAP_TICKS).sub_ticks())
    } else {
        0
    };
    for ((full_cap, rules, use_relaxation, seed_source), per_mille) in
        schedule.into_iter().zip(STEERING_PASS_SHARES)
    {
        let search_cap = steering_pass_share_sub_ticks(full_cap, allowance, per_mille);
        if search_cap == 0 || steering_rem == 0 || best_incumbent.is_some() {
            continue;
        }
        match seed_source {
            SeedSource::None => {
                let _ = suite_driver.take_pre_lp_seed();
            }
            SeedSource::BeforeLp => {
                let Some(ref seed) = before_lp_seed else {
                    continue;
                };
                suite_driver.set_pre_lp_seed(Some(seed.clone()));
            }
            SeedSource::ParLockFixing => {
                if par_lock_seed.is_none() {
                    par_lock_seed = suite_driver.take_pre_lp_seed();
                }
                let Some(ref seed) = par_lock_seed else {
                    continue;
                };
                if before_lp_seed.as_ref().is_some_and(|b| b == seed) {
                    continue;
                }
                suite_driver.set_pre_lp_seed(Some(seed.clone()));
            }
        }
        let pass_relaxation = if use_relaxation {
            relaxed.as_ref()
        } else {
            None
        };
        let setup_rules = rules
            .iter()
            .filter(|rule| **rule != heur::RuleFamily::FeasibilityJump)
            .count();
        let base_cap = search_cap
            .saturating_add(setup_sub.saturating_mul(util::sat_u64(setup_rules)))
            .min(steering_rem);
        let rem_opt = search::remaining_work_sub_ticks(mip_policy, global_clock);
        if rem_opt == Some(0) {
            break;
        }
        let t_h = det_clock.spent_sub_ticks();
        let frame_cap = base_cap
            .saturating_add(comp_rem.min(steering_rem.saturating_sub(base_cap)))
            .max(1);
        let mut h_frame = det_clock.push_bounded_frame_sub_ticks(frame_cap, rem_opt);
        let sub_solver =
            crate::sub_solve::SUB_SOLVER.with_ablation(heur_scheduler.ablation_overrides());
        let req = suite::SuiteStageRequest {
            stage: heur::ExecutionStage::Root,
            model: km,
            relaxation: pass_relaxation,
            structure: Some(st),
            regime: regime::SearchRegime::default(),
            metrics: &m_snap,
            stage_budget_sub_ticks: Some(base_cap),
            cancel,
            selected_rules: Some(rules),
            active_slot: ctx.objective.active_slot,
            sub_presolver: None,
            sub_solver: Some(&sub_solver),
        };
        let cands = suite_driver.run_stage(req, h_frame.clock_mut())?;
        let _ = h_frame.finish();
        let stage_delta = suite_driver.take_last_delta();
        heur_scheduler.merge_delta(&stage_delta);
        heur_delta.merge(&stage_delta);
        let spent_h = det_clock.spent_sub_ticks().saturating_sub(t_h);
        if rules == lock_rules && par_lock_seed.is_none() {
            par_lock_seed = suite_driver.take_pre_lp_seed();
        }
        let sw = suite_driver.last_stage_work();
        steering_rem = steering_rem.saturating_sub(spent_h);
        comp_rem =
            comp_rem.saturating_sub(sw.heur_lp_sub_ticks.max(spent_h.saturating_sub(base_cap)));
        delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, spent_h);
        delta.heur_lp_sub_ticks = delta.heur_lp_sub_ticks.saturating_add(sw.heur_lp_sub_ticks);
        global_clock.absorb(det_clock);
        for cand in cands {
            let cand_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
            if cand_rem == Some(0) || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            let evaluated = search::with_optional_stop_frame(det_clock, cand_rem, |active_clk| {
                node_tasks::incumbent_from_heur_candidate(
                    node_tasks::HeurEvalInput {
                        ctx,
                        mip_policy,
                        incumbent_bound: best_incumbent.as_ref().map(|b| &b.point.objective),
                        held_limits: exact_held,
                        found_at_node: 0,
                        found_work_sub_ticks: global_clock.level_sub_ticks(),
                        discovery: search::Discovery::new(
                            heur::ExecutionStage::Root,
                            metrics::Phase::RootHeuristics,
                            global_clock.cumulative_sub_ticks(),
                        ),
                        cancel,
                    },
                    cand,
                    active_clk,
                )
            });
            clock_merge::charge_phase(
                det_clock,
                global_clock,
                delta,
                metrics::Phase::RootHeuristics,
            );
            if matches!(
                search::check_budget(mip_policy, global_clock, cancel),
                clock::CheckOutcome::Stop(_)
            ) {
                break;
            }
            if let Some(rec) = evaluated
                && best_incumbent
                    .as_ref()
                    .is_none_or(|old| rec.point.objective < old.point.objective)
            {
                commit::announce_incumbent(
                    observer,
                    ctx.objective.active_level,
                    &rec,
                    global_clock.cumulative_sub_ticks(),
                );
                search::adopt_incumbent(&mut best_incumbent, rec);
            }
        }
        if matches!(
            search::check_budget(mip_policy, global_clock, cancel),
            clock::CheckOutcome::Stop(_)
        ) {
            break;
        }
    }

    Ok(best_incumbent)
}

pub(super) const fn is_outcome_settled(out: &session::LpOutcome) -> bool {
    matches!(
        out,
        session::LpOutcome::Optimal { .. }
            | session::LpOutcome::Infeasible { verified: true, .. }
            | session::LpOutcome::Cutoff { .. }
    )
}

pub(super) fn build_role_plan(
    workers: usize,
    par_pol: &policy::ParRootPolicy,
    allow_aux: bool,
) -> Vec<search::RootTaskRole> {
    let mut roles = Vec::with_capacity(workers);
    let mut dive_assigned = 0_u16;
    let max_dives = par_pol.dive_max_workers.get();

    for idx in 0..workers {
        if idx == 0 {
            roles.push(search::RootTaskRole::CutLoop);
        } else if idx == 1 && allow_aux {
            roles.push(search::RootTaskRole::AuxLp);
        } else if dive_assigned < max_dives {
            dive_assigned = dive_assigned.saturating_add(1);
            roles.push(search::RootTaskRole::DiveWorker);
        } else {
            roles.push(search::RootTaskRole::CutLoop);
        }
    }

    roles
}

pub(super) fn add_metrics_delta(dst: &mut metrics::MetricsDelta, src: &metrics::MetricsDelta) {
    for (d, &s) in dst
        .phase_sub_ticks
        .iter_mut()
        .zip(src.phase_sub_ticks.iter())
    {
        *d = d.saturating_add(s);
    }
    dst.heur_lp_sub_ticks = dst.heur_lp_sub_ticks.saturating_add(src.heur_lp_sub_ticks);
    dst.node_lp_sub_ticks = dst.node_lp_sub_ticks.saturating_add(src.node_lp_sub_ticks);
    dst.nodes_processed = dst.nodes_processed.saturating_add(src.nodes_processed);
    dst.lp_solves = dst.lp_solves.saturating_add(src.lp_solves);
    dst.simplex_pivots = dst.simplex_pivots.saturating_add(src.simplex_pivots);
    dst.cuts_applied = dst.cuts_applied.saturating_add(src.cuts_applied);
    dst.clauses_learned = dst.clauses_learned.saturating_add(src.clauses_learned);
    dst.tightenings = dst.tightenings.saturating_add(src.tightenings);
    dst.restarts = dst.restarts.saturating_add(src.restarts);
}

pub(super) fn detect_ray_budgeted(
    ctx: &state::LevelContext,
    held_levels: proof::HeldLevels<'_>,
    lowered: &Arc<direct::LoweredModel>,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    acct: (
        &mut clock::GlobalClock,
        &mut clock::DetClock,
        &mut metrics::MetricsDelta,
    ),
) -> Result<Option<proof::Ray>, search::SearchError> {
    let (global_clock, det_clock, delta) = acct;
    let ray_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
    if ray_rem == Some(0) {
        return Ok(None);
    }
    let res = search::with_optional_stop_frame(det_clock, ray_rem, |active_clk| {
        pure_lp::ray::detect_unbounded_ray_with_held_levels(
            &ctx.problems.problem,
            ctx.objective.active_level,
            held_levels,
            lowered,
            mip_policy,
            cancel,
            active_clk,
        )
    });
    clock_merge::charge_phase(det_clock, global_clock, delta, metrics::Phase::RootLp);
    res
}

#[cfg(test)]
mod tests;
