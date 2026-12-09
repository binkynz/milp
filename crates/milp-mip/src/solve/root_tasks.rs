//! Worker-slot root heuristic execution tasks (sprint, pump, dive, RENS, and rounding).
//!
//! # References
//!
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.
//! - Matteo Fischetti, Fred Glover, Andrea Lodi (2005). The feasibility pump. Mathematical
//!   Programming 104(1):91-104.

use milp_core::{clock, domain};
use milp_exact::number;
use milp_lp::basis;

use crate::config::types;
use crate::metrics;
use crate::node::{candidate, state};
use crate::primal::{self, dive, neighborhood, pump, rounding, sprint, submip};
use crate::schedule::{self, heuristics};
use crate::solve::{self, barrier, tree_heur, walk_tasks};

pub(crate) struct RootHeuristicExec<'a> {
    pub input: &'a barrier::EpochInput,
    pub bounds: &'a [domain::Bounds],
    pub parent_basis: &'a basis::BasisSnapshot,
    pub relaxed: &'a [f64],
    pub cutoff: Option<i64>,
    pub single_rem: Option<u64>,
    pub phase_budget: Option<u64>,
    pub lock_scan: schedule::LockScanPolicy,
}

pub(crate) const fn cap_with_phase(budget: u64, phase_budget: Option<u64>) -> u64 {
    match phase_budget {
        Some(cap) if cap < budget => cap,
        _ => budget,
    }
}

pub(crate) fn single_role_cap(w_ref: u64, grain_raw: u64) -> u64 {
    (w_ref / 2).max(grain_raw.saturating_mul(4))
}

pub(crate) fn root_role_budget(input: &barrier::EpochInput, id: heuristics::HeuristicId) -> u64 {
    root_role_budget_with_first_arm(input, id, false)
}

pub(crate) fn root_role_budget_with_first_arm(
    input: &barrier::EpochInput,
    id: heuristics::HeuristicId,
    force_first_call: bool,
) -> u64 {
    let lp_raw = input.snapshot.state.metrics.node_lp_raw().max(
        input
            .snapshot
            .state
            .metrics
            .phase_raw(metrics::Phase::RootLp),
    );
    let grain = input.env.cfg.control.work.slice.grain.get();
    let nnz = schedule::problem_nnz(&input.env.ctx.problems.problem);
    let w_ref = schedule::reference_work_anchor(lp_raw, nnz);
    let role_cap = single_role_cap(w_ref, grain);
    let mgr = &input.snapshot.policy.heur_mgr;
    if force_first_call || mgr.ledger(id).counts.calls == 0 {
        return mgr
            .anchored_role_cap(id, w_ref, grain, &input.env.cfg.search.heur)
            .min(role_cap);
    }
    let inc_presence = if input.snapshot.state.incumbent_bound.is_some() {
        heuristics::IncumbentPresence::Present
    } else {
        heuristics::IncumbentPresence::Absent
    };
    if !mgr.has_amortized_allowance_in_stage(
        id,
        heuristics::ExecutionStage::Root,
        &input.snapshot.state.metrics,
        inc_presence,
        &input.env.cfg.search.heur,
    ) {
        return 0;
    }

    mgr.budget_cap_in_stage(
        id,
        heuristics::ExecutionStage::Root,
        &input.snapshot.state.metrics,
        grain,
        &input.env.cfg.search.heur,
    )
    .min(role_cap)
}

pub(crate) fn run_root_heuristic_task(
    slot: &mut barrier::WorkerSlot,
    input: &barrier::EpochInput,
    role: schedule::RootHeurRole,
    context: schedule::RootHeurContext,
) -> Result<barrier::WorkerEpochResult, solve::SolveError> {
    let bounds = primal::active_bounds_vec(&input.env.ctx.problems.problem, &[]);
    let single_rem = if input.plan.tasks.len() == 1 {
        input.env.runtime.single_work_remaining
    } else {
        None
    };
    let exec_ctx = RootHeuristicExec {
        input,
        bounds: &bounds,
        parent_basis: &context.parent_basis,
        relaxed: &context.relaxed,
        cutoff: context.cutoff,
        single_rem,
        phase_budget: context.phase_budget,
        lock_scan: context.lock_scan,
    };

    let mut dive_outcomes = Vec::new();
    let found_incumbent = match role {
        schedule::RootHeurRole::Sprint => run_root_sprint_role(slot, &exec_ctx),
        schedule::RootHeurRole::Pump => run_root_pump_role(slot, &exec_ctx),
        schedule::RootHeurRole::Dive(strategy) => {
            run_root_dive_role(slot, &exec_ctx, strategy, &mut dive_outcomes)
        }
        schedule::RootHeurRole::LpFreeWalk => {
            walk_tasks::run_root_lp_free_walk_role(slot, &exec_ctx)
        }
        schedule::RootHeurRole::Rens => run_root_rens_role(slot, &exec_ctx),
        schedule::RootHeurRole::Rounding => run_root_rounding_role(slot, &exec_ctx),
    };

    let mut out = slot.state.flush_epoch_output();
    out.incumbent = found_incumbent;
    let mut res = barrier::WorkerEpochResult::empty(out, slot.heur_delta);
    res.heuristics.dive_outcomes = dive_outcomes;

    Ok(res)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CandidateEmission {
    None,
    Produced,
}

pub(crate) const fn heur_outcome(
    found_incumbent: Option<&state::IncumbentState>,
    emission: CandidateEmission,
) -> heuristics::HeuristicOutcome {
    if found_incumbent.is_some() {
        heuristics::HeuristicOutcome::FoundIncumbent
    } else if matches!(emission, CandidateEmission::Produced) {
        heuristics::HeuristicOutcome::ProducedCandidate
    } else {
        heuristics::HeuristicOutcome::NoProgress
    }
}

pub(crate) fn strict_heur_outcome(
    found_incumbent: Option<&state::IncumbentState>,
    prev_bound: Option<&number::Rational>,
    emission: CandidateEmission,
) -> heuristics::HeuristicOutcome {
    let strictly_better = found_incumbent
        .is_some_and(|inc| prev_bound.is_none_or(|b| inc.candidate.active_value < *b));
    if strictly_better {
        heuristics::HeuristicOutcome::FoundIncumbent
    } else if matches!(emission, CandidateEmission::Produced) {
        heuristics::HeuristicOutcome::ProducedCandidate
    } else {
        heuristics::HeuristicOutcome::NoProgress
    }
}

pub(crate) fn record_slot_heur_delta(
    delta: &mut heuristics::HeuristicDelta,
    hid: heuristics::HeuristicId,
    elapsed_raw: u64,
    lp_raw: u64,
    outcome: heuristics::HeuristicOutcome,
) {
    if let Some(dst) = delta.ledgers.get_mut(hid.index()) {
        dst.record_in_stage(
            heuristics::ExecutionStage::Root,
            elapsed_raw,
            lp_raw,
            outcome,
        );
    }
}

pub(crate) fn record_tree_slot_heur_delta(
    delta: &mut heuristics::HeuristicDelta,
    hid: heuristics::HeuristicId,
    elapsed_raw: u64,
    lp_raw: u64,
    outcome: heuristics::HeuristicOutcome,
) {
    if let Some(dst) = delta.ledgers.get_mut(hid.index()) {
        dst.record_in_stage(
            heuristics::ExecutionStage::Tree,
            elapsed_raw,
            lp_raw,
            outcome,
        );
    }
}

fn run_root_sprint_role(
    slot: &mut barrier::WorkerSlot,
    ctx: &RootHeuristicExec<'_>,
) -> Option<state::IncumbentState> {
    let input = ctx.input;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    let sreq = sprint::RootSprintRequest::new(
        &input.env.ctx.problems.problem,
        &input.env.ctx.problems.structure,
        input.env.ctx.objective.active_level,
        &input.env.cfg,
        lp_raw,
    )
    .with_cancel(cancel_atomic);

    let sprint_budget = cap_with_phase(
        root_role_budget(input, heuristics::HeuristicId::RootSprint),
        ctx.phase_budget,
    );
    if sprint_budget == 0 {
        return None;
    }

    struct SprintPassEvent {
        hid: heuristics::HeuristicId,
        spent: u64,
        outcome: heuristics::HeuristicOutcome,
    }
    let clock_mark = metrics::HeurClockMark::start(&slot.state.runtime.clock);
    let mut pass_events: Vec<SprintPassEvent> = Vec::new();
    let sprint_out = {
        let mut limit_frame = slot
            .state
            .runtime
            .clock
            .push_frame(ctx.single_rem.unwrap_or(u64::MAX / 2));
        let mut wl_frame = limit_frame.push_frame(sprint_budget);
        let out = sprint::RootSprint::new().run_with_recorder(
            &sreq,
            &mut slot.state.relaxation.node_lp,
            wl_frame.clock_mut(),
            &mut slot.state.runtime.rng,
            |pass, pass_spent, pass_outcome| {
                let hid = match pass {
                    sprint::RootSprintPass::ShiftPropagate => {
                        heuristics::HeuristicId::ShiftPropagate
                    }
                    sprint::RootSprintPass::Diving => heuristics::HeuristicId::Diving,
                    sprint::RootSprintPass::FeasibilityJump => {
                        heuristics::HeuristicId::FeasibilityJump
                    }
                };
                let outcome = match pass_outcome {
                    sprint::PassOutcome::Candidate => {
                        heuristics::HeuristicOutcome::ProducedCandidate
                    }
                    sprint::PassOutcome::NoCandidate => heuristics::HeuristicOutcome::NoProgress,
                };
                pass_events.push(SprintPassEvent {
                    hid,
                    spent: pass_spent,
                    outcome,
                });
            },
        );
        let _ = wl_frame.finish();
        let _ = limit_frame.finish();
        out
    };
    let (spent, lp_spent) = clock_mark.finish(&slot.state.runtime.clock);
    slot.state
        .pending
        .metrics
        .record_heur_split(metrics::Phase::RootHeuristics, spent, lp_spent);
    for ev in pass_events {
        record_slot_heur_delta(&mut slot.heur_delta, ev.hid, ev.spent, lp_raw, ev.outcome);
    }

    let produced = if matches!(sprint_out, dive::DiveOutcome::Candidate(_)) {
        CandidateEmission::Produced
    } else {
        CandidateEmission::None
    };
    let mut found = None;
    let mut eval_spent = 0_u64;
    if let dive::DiveOutcome::Candidate(cand) = sprint_out {
        let (inc, ev) = tree_heur::evaluate_heuristic_candidate(
            &mut slot.state,
            input,
            metrics::Phase::RootHeuristics,
            cand,
            cancel_atomic,
        );
        found = inc;
        eval_spent = ev;
    }
    record_slot_heur_delta(
        &mut slot.heur_delta,
        heuristics::HeuristicId::RootSprint,
        spent.saturating_add(eval_spent),
        lp_raw,
        heur_outcome(found.as_ref(), produced),
    );

    found
}

fn run_root_pump_role(
    slot: &mut barrier::WorkerSlot,
    ctx: &RootHeuristicExec<'_>,
) -> Option<state::IncumbentState> {
    let input = ctx.input;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    let mut dive_cfg = input.env.cfg.search.dive;
    if dive_cfg.pump.mode == types::PumpMode::Off {
        dive_cfg.pump.mode = types::PumpMode::Feasibility;
    }
    let preq = pump::PumpRequest::new(
        &input.env.ctx.problems.problem,
        &input.env.ctx.problems.structure,
        input.env.ctx.objective.active_level,
        &dive_cfg,
    )
    .with_seed(Some(ctx.relaxed))
    .with_cancel(cancel_atomic);

    let budget = cap_with_phase(
        root_role_budget(input, heuristics::HeuristicId::FeasibilityPump),
        ctx.phase_budget,
    );
    if budget == 0 {
        return None;
    }
    let clock_mark = metrics::HeurClockMark::start(&slot.state.runtime.clock);
    let mut limit_frame = slot
        .state
        .runtime
        .clock
        .push_frame(ctx.single_rem.unwrap_or(u64::MAX / 2));
    let mut frame = limit_frame.push_frame(budget);
    let pump_out = pump::FeasibilityPump::new().run(&preq, &mut slot.state.runtime.rng, &mut frame);
    let _ = frame.finish();
    let _ = limit_frame.finish();
    let (spent, lp_spent) = clock_mark.finish(&slot.state.runtime.clock);
    slot.state
        .pending
        .metrics
        .record_heur_split(metrics::Phase::RootHeuristics, spent, lp_spent);

    let produced = if matches!(pump_out, dive::DiveOutcome::Candidate(_)) {
        CandidateEmission::Produced
    } else {
        CandidateEmission::None
    };
    let mut found = None;
    let mut eval_spent = 0_u64;
    if let dive::DiveOutcome::Candidate(cand) = pump_out {
        let (inc, ev) = tree_heur::evaluate_heuristic_candidate(
            &mut slot.state,
            input,
            metrics::Phase::RootHeuristics,
            cand,
            cancel_atomic,
        );
        found = inc;
        eval_spent = ev;
    }
    record_slot_heur_delta(
        &mut slot.heur_delta,
        heuristics::HeuristicId::FeasibilityPump,
        spent.saturating_add(eval_spent),
        lp_raw,
        heur_outcome(found.as_ref(), produced),
    );

    found
}

fn run_root_dive_role(
    slot: &mut barrier::WorkerSlot,
    ctx: &RootHeuristicExec<'_>,
    strategy: dive::DiveStrategy,
    dive_outcomes: &mut Vec<barrier::DiveOutcomeRecord>,
) -> Option<state::IncumbentState> {
    let input = ctx.input;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    let dreq = dive::DiveRequest::new(
        &input.env.ctx.problems.problem,
        &input.env.ctx.problems.structure,
        input.env.ctx.objective.active_level,
        strategy,
        ctx.bounds,
        &input.env.cfg.search.dive,
    )
    .with_guidance(
        Some(ctx.relaxed),
        input
            .snapshot
            .state
            .incumbent_values
            .as_deref()
            .map(Vec::as_slice),
        Some(&input.snapshot.tables.pseudocosts),
    )
    .with_cutoff_and_cancel(ctx.cutoff, cancel_atomic);

    let pass_cap = input
        .env
        .cfg
        .search
        .dive
        .pass
        .budget
        .get()
        .saturating_mul(input.env.cfg.search.dive.pass.grains.get());
    if pass_cap == 0 {
        return None;
    }
    let explore_no_inc = input.snapshot.state.metrics.nodes_processed() == 0
        && input.snapshot.state.incumbent_bound.is_none();
    let mgr_budget =
        root_role_budget_with_first_arm(input, heuristics::HeuristicId::Diving, explore_no_inc);
    let budget = cap_with_phase(
        mgr_budget.min(schedule::ROOT_WALK_WORK_CAP),
        ctx.phase_budget,
    );
    if budget == 0 {
        return None;
    }
    let clock_mark = metrics::HeurClockMark::start(&slot.state.runtime.clock);
    let mut limit_frame = slot
        .state
        .runtime
        .clock
        .push_frame(ctx.single_rem.unwrap_or(u64::MAX / 2));
    let mut frame = limit_frame.push_frame(budget);
    let dive_out = dive::DivingDriver::new().run(
        &dreq,
        &mut slot.state.relaxation.node_lp,
        Some(ctx.parent_basis),
        &mut frame,
    );
    let _ = frame.finish();
    let _ = limit_frame.finish();
    let (spent, lp_spent) = clock_mark.finish(&slot.state.runtime.clock);
    slot.state
        .pending
        .metrics
        .record_heur_split(metrics::Phase::RootHeuristics, spent, lp_spent);

    let produced = if matches!(dive_out, dive::DiveOutcome::Candidate(_)) {
        CandidateEmission::Produced
    } else {
        CandidateEmission::None
    };
    let mut found = None;
    let mut eval_spent = 0_u64;
    if let dive::DiveOutcome::Candidate(cand) = dive_out {
        let (inc, ev) = tree_heur::evaluate_heuristic_candidate(
            &mut slot.state,
            input,
            metrics::Phase::RootHeuristics,
            cand,
            cancel_atomic,
        );
        found = inc;
        eval_spent = ev;
    }
    let outcome_status = if found.is_some() {
        heuristics::DiveOutcomeStatus::Improved
    } else {
        heuristics::DiveOutcomeStatus::NoIncumbent
    };
    let total_spent = spent.saturating_add(eval_spent);
    record_slot_heur_delta(
        &mut slot.heur_delta,
        heuristics::HeuristicId::Diving,
        total_spent,
        lp_raw,
        heur_outcome(found.as_ref(), produced),
    );
    dive_outcomes.push(barrier::DiveOutcomeRecord::new(
        strategy,
        total_spent,
        outcome_status,
    ));

    found
}

fn run_root_rens_role(
    slot: &mut barrier::WorkerSlot,
    ctx: &RootHeuristicExec<'_>,
) -> Option<state::IncumbentState> {
    let input = ctx.input;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    let rens_budget = cap_with_phase(
        root_role_budget(input, heuristics::HeuristicId::Rens).min(schedule::ROOT_WALK_WORK_CAP),
        ctx.phase_budget,
    );
    if rens_budget == 0 {
        return None;
    }
    let nspec = neighborhood::NeighborhoodSpec::new(
        &input.env.ctx.problems.problem,
        input.env.ctx.objective.active_level,
        ctx.bounds,
        submip::SubMipKind::Rens,
    )
    .with_references(
        Some(ctx.relaxed),
        input
            .snapshot
            .state
            .incumbent_values
            .as_deref()
            .map(Vec::as_slice),
    )
    .with_params(
        input.env.cfg.search.heur.submip.rins.floor_per_mille,
        input
            .env
            .cfg
            .search
            .heur
            .submip
            .neighborhood
            .local_branching_radius
            .get(),
        ctx.cutoff,
    );
    let clock_mark = metrics::HeurClockMark::start(&slot.state.runtime.clock);
    let mut limit_frame = slot
        .state
        .runtime
        .clock
        .push_frame(ctx.single_rem.unwrap_or(u64::MAX / 2));
    let step_out = submip::SubMipRunner::new().run_inline(
        &nspec,
        &input.env.cfg,
        rens_budget,
        limit_frame.clock_mut(),
        cancel_atomic,
    );
    let _ = limit_frame.finish();
    let spent = match step_out {
        submip::SubMipStepOutcome::Found { spent_raw, .. }
        | submip::SubMipStepOutcome::Infeasible { spent_raw }
        | submip::SubMipStepOutcome::Exhausted { spent_raw }
        | submip::SubMipStepOutcome::Cancelled { spent_raw }
        | submip::SubMipStepOutcome::Yielded { spent_raw } => spent_raw,
    };
    let (_, lp_spent) = clock_mark.finish(&slot.state.runtime.clock);
    slot.state
        .pending
        .metrics
        .record_heur_split(metrics::Phase::SubMip, spent, lp_spent);
    let mut found = None;
    let mut eval_spent = 0_u64;
    if let submip::SubMipStepOutcome::Found { values, .. } = step_out {
        let (inc, ev) = tree_heur::evaluate_heuristic_candidate(
            &mut slot.state,
            input,
            metrics::Phase::RootHeuristics,
            candidate::CandidatePoint::ReducedRational(values),
            cancel_atomic,
        );
        found = inc;
        eval_spent = ev;
    }
    record_slot_heur_delta(
        &mut slot.heur_delta,
        heuristics::HeuristicId::Rens,
        spent.saturating_add(eval_spent),
        lp_raw,
        heur_outcome(found.as_ref(), CandidateEmission::None),
    );

    found
}

pub(crate) fn run_root_rounding_with_eval(
    slot: &mut barrier::WorkerSlot,
    eval_view: &barrier::EvalHeuristicView<'_>,
    heur_mgr: &heuristics::HeuristicManager,
    metrics_snap: &metrics::SearchMetrics,
    bounds: &[domain::Bounds],
    relaxed: &[f64],
    cancel_atomic: Option<&std::sync::atomic::AtomicBool>,
) -> Option<state::IncumbentState> {
    let lp_raw = metrics_snap.node_lp_raw();
    let rreq = rounding::RoundingRequest::new(
        &eval_view.ctx.problems.problem,
        &eval_view.ctx.problems.structure,
        eval_view.ctx.objective.active_level,
        bounds,
        relaxed,
    )
    .with_cancel(cancel_atomic);
    let grain = eval_view.cfg.control.work.slice.grain.get();
    let budget = if heur_mgr
        .ledger(heuristics::HeuristicId::Rounding)
        .counts
        .calls
        == 0
    {
        let lp_floor_ref = lp_raw.max(metrics_snap.phase_raw(metrics::Phase::RootLp));
        let nnz = schedule::problem_nnz(&eval_view.ctx.problems.problem);
        let w_ref = schedule::reference_work_anchor(lp_floor_ref, nnz);
        heur_mgr
            .anchored_role_cap(
                heuristics::HeuristicId::Rounding,
                w_ref,
                grain,
                &eval_view.cfg.search.heur,
            )
            .min(single_role_cap(w_ref, grain))
            .min(schedule::TREE_ROUND_BUDGET_CAP)
    } else {
        heur_mgr
            .budget_cap_in_stage(
                heuristics::HeuristicId::Rounding,
                heuristics::ExecutionStage::Root,
                metrics_snap,
                grain,
                &eval_view.cfg.search.heur,
            )
            .min(schedule::TREE_ROUND_BUDGET_CAP)
    };
    if budget == 0 {
        return None;
    }
    let mut frame = slot.state.runtime.clock.push_frame(budget);
    let out = rounding::Rounding::new().run(&rreq, &mut frame);
    let spent = frame.finish();
    slot.state
        .pending
        .metrics
        .record_phase(metrics::Phase::RootHeuristics, spent);

    let produced = if matches!(out, primal::LpFreeOutcome::Candidate(_)) {
        CandidateEmission::Produced
    } else {
        CandidateEmission::None
    };
    let mut found = None;
    let mut eval_spent = 0_u64;
    if let primal::LpFreeOutcome::Candidate(cand) = out {
        let (inc, ev) = tree_heur::evaluate_heuristic_with_view(
            &mut slot.state,
            eval_view,
            metrics::Phase::RootHeuristics,
            cand,
            cancel_atomic,
        );
        found = inc;
        eval_spent = ev;
    }
    record_slot_heur_delta(
        &mut slot.heur_delta,
        heuristics::HeuristicId::Rounding,
        spent.saturating_add(eval_spent),
        lp_raw,
        heur_outcome(found.as_ref(), produced),
    );

    found
}

fn run_root_rounding_role(
    slot: &mut barrier::WorkerSlot,
    ctx: &RootHeuristicExec<'_>,
) -> Option<state::IncumbentState> {
    let input = ctx.input;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let single_rem = ctx
        .single_rem
        .map(|r| r.saturating_sub(slot.state.runtime.clock.unflushed_raw()));
    let eval_view = barrier::EvalHeuristicView {
        ctx: &input.env.ctx,
        cfg: &input.env.cfg,
        incumbent_bound: input.snapshot.state.incumbent_bound.as_ref(),
        node_lp_raw: input.snapshot.state.metrics.node_lp_raw(),
        single_rem,
    };

    run_root_rounding_with_eval(
        slot,
        &eval_view,
        &input.snapshot.policy.heur_mgr,
        &input.snapshot.state.metrics,
        ctx.bounds,
        ctx.relaxed,
        cancel_atomic,
    )
}

pub(crate) const fn submip_kind_to_heur_id(kind: submip::SubMipKind) -> heuristics::HeuristicId {
    match kind {
        submip::SubMipKind::Rins => heuristics::HeuristicId::Rins,
        submip::SubMipKind::Rens | submip::SubMipKind::Fixing => heuristics::HeuristicId::Rens,
        submip::SubMipKind::LocalBranching => heuristics::HeuristicId::LocalBranching,
        submip::SubMipKind::Proximity => heuristics::HeuristicId::Proximity,
    }
}
