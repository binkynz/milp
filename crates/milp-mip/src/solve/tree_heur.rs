//! Candidate verification adapters and tree-node heuristic dispatch inside epochs.
//!
//! # References
//!
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.
//! - Emilie Danna, Edward Rothberg, Claude Le Pape (2005). Exploring relaxation induced
//!   neighborhoods to improve MIP solutions. Mathematical Programming 102(1):71-90.
//! - Gregor Hendel (2022). Adaptive large neighborhood search for mixed integer programming.
//!   Mathematical Programming Computation 14(2):185-221.

use std::sync::atomic::AtomicBool;

use milp_core::clock;
use milp_core::model::level;
use milp_lp::{basis, solver as lp_solver};

use crate::metrics;
use crate::node::{candidate, eval, spawn, state, worker};
use crate::primal::{self, dive, jump, neighborhood, rounding, set_cover, shift, submip};
use crate::schedule::{self, epoch, heuristics};
use crate::solve::{self, barrier, root_tasks};

pub(crate) fn evaluate_heuristic_candidate(
    worker: &mut worker::WorkerState,
    input: &barrier::EpochInput,
    phase: metrics::Phase,
    cand: candidate::CandidatePoint,
    cancel_atomic: Option<&AtomicBool>,
) -> (Option<state::IncumbentState>, u64) {
    let single_rem = if input.plan.tasks.len() == 1 {
        input
            .env
            .runtime
            .single_work_remaining
            .map(|r| r.saturating_sub(worker.runtime.clock.unflushed_raw()))
    } else {
        None
    };
    let eval_view = barrier::EvalHeuristicView {
        ctx: &input.env.ctx,
        cfg: &input.env.cfg,
        incumbent_bound: input.snapshot.state.incumbent_bound.as_ref(),
        node_lp_raw: input.snapshot.state.metrics.node_lp_raw(),
        single_rem,
    };

    evaluate_heuristic_with_view(worker, &eval_view, phase, cand, cancel_atomic)
}

pub(crate) fn evaluate_heuristic_with_view(
    worker: &mut worker::WorkerState,
    view: &barrier::EvalHeuristicView<'_>,
    phase: metrics::Phase,
    cand: candidate::CandidatePoint,
    cancel_atomic: Option<&AtomicBool>,
) -> (Option<state::IncumbentState>, u64) {
    let eval_cap = view
        .node_lp_raw
        .saturating_mul(4)
        .clamp(schedule::HEUR_EVAL_CAP_FLOOR, schedule::HEUR_EVAL_CAP_MAX);
    let piv_lim = lp_solver::PivotLimit::new(
        view.cfg
            .relaxation
            .lp
            .pivots
            .max_node_pivots
            .get()
            .min(schedule::HEUR_EVAL_MAX_PIVOTS),
    );
    let clock_mark = metrics::HeurClockMark::start(&worker.runtime.clock);
    let mut limit_frame = worker
        .runtime
        .clock
        .push_frame(view.single_rem.unwrap_or(u64::MAX / 2));
    let mut frame = limit_frame.push_frame(eval_cap);
    let cutoff_rule = match view.ctx.objective.cutoff_config.position {
        level::Position::Earlier => candidate::CutoffRule::AtMost,
        level::Position::Last => candidate::CutoffRule::StrictlyBetter,
    };
    let eval_res = eval::evaluate_candidate_with_rule(
        view.ctx,
        view.incumbent_bound,
        cutoff_rule,
        cand,
        Some(piv_lim),
        frame.clock_mut(),
        cancel_atomic,
    );
    let _ = frame.finish();
    let _ = limit_frame.finish();
    let (eval_spent, eval_lp) = clock_mark.finish(&worker.runtime.clock);
    worker
        .pending
        .metrics
        .record_heur_split(phase, eval_spent, eval_lp);

    (eval_res.incumbent, eval_spent)
}

pub(crate) struct TreeHeuristicExec<'a> {
    pub view: &'a barrier::NodeEpochView<'a>,
    pub relaxed: &'a [f64],
    pub parent_basis: &'a basis::BasisSnapshot,
    pub cutoff: Option<i64>,
}

fn finish_lp_free_tree_heuristic(
    worker: &mut worker::WorkerState,
    heur_delta: &mut heuristics::HeuristicDelta,
    view: &barrier::NodeEpochView<'_>,
    hid: heuristics::HeuristicId,
    (out, spent, lp_raw): (primal::LpFreeOutcome, u64, u64),
    cancel_atomic: Option<&AtomicBool>,
) -> Option<state::IncumbentState> {
    worker
        .pending
        .metrics
        .record_phase(metrics::Phase::TreeHeuristics, spent);
    let mut eval_spent = 0_u64;
    let mut found = None;
    if let primal::LpFreeOutcome::Candidate(cand) = out {
        let single_rem = if matches!(view.env.concurrency, barrier::EpochConcurrency::Inline) {
            view.env
                .single_work_remaining
                .map(|r| r.saturating_sub(worker.runtime.clock.unflushed_raw()))
        } else {
            None
        };
        let eval_view = view.eval_ctx(single_rem);
        let (inc, ev) = evaluate_heuristic_with_view(
            worker,
            &eval_view,
            metrics::Phase::TreeHeuristics,
            cand,
            cancel_atomic,
        );
        found = inc;
        eval_spent = ev;
    }
    root_tasks::record_tree_slot_heur_delta(
        heur_delta,
        hid,
        spent.saturating_add(eval_spent),
        lp_raw,
        root_tasks::strict_heur_outcome(
            found.as_ref(),
            view.snapshot.incumbent_bound,
            root_tasks::CandidateEmission::None,
        ),
    );

    found
}

pub(crate) fn run_tree_heuristic(
    worker: &mut worker::WorkerState,
    heur_delta: &mut heuristics::HeuristicDelta,
    hid: heuristics::HeuristicId,
    ctx: &TreeHeuristicExec<'_>,
    dive_outcomes: &mut Vec<barrier::DiveOutcomeRecord>,
) -> Option<state::IncumbentState> {
    let view = ctx.view;
    let cancel_atomic = view.env.cancel.map(clock::CancelToken::as_atomic);
    let bounds = worker.relaxation.trail.all_bounds().to_vec();
    let lp_raw = view.snapshot.metrics.node_lp_raw();
    let budget = view.policy.heur_mgr.budget_cap(
        hid,
        view.snapshot.metrics,
        view.env.cfg.control.work.slice.grain.get(),
        &view.env.cfg.search.heur,
    );

    match hid {
        heuristics::HeuristicId::Rounding => {
            let rreq = rounding::RoundingRequest::new(
                &view.env.ctx.problems.problem,
                &view.env.ctx.problems.structure,
                view.env.ctx.objective.active_level,
                &bounds,
                ctx.relaxed,
            )
            .with_cancel(cancel_atomic);
            let mut frame = worker.runtime.clock.push_frame(budget);
            let out = rounding::Rounding::new().run(&rreq, &mut frame);
            let spent = frame.finish();
            finish_lp_free_tree_heuristic(
                worker,
                heur_delta,
                view,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            )
        }
        heuristics::HeuristicId::ShiftPropagate => {
            let sreq = shift::ShiftRequest::new(
                &view.env.ctx.problems.problem,
                &view.env.ctx.problems.structure,
                view.env.ctx.objective.active_level,
                &bounds,
                ctx.relaxed,
                view.env.cfg.search.dive.lp_free.rapid_starts,
            )
            .with_cancel(cancel_atomic);
            let mut frame = worker
                .runtime
                .clock
                .push_frame(budget.min(schedule::TREE_SHIFT_BUDGET_CAP));
            let out = shift::ShiftPropagate::new().run(&sreq, &mut frame);
            let spent = frame.finish();
            finish_lp_free_tree_heuristic(
                worker,
                heur_delta,
                view,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            )
        }
        heuristics::HeuristicId::Diving => {
            let strategy = view.policy.dive_strategy;
            let dreq = dive::DiveRequest::new(
                &view.env.ctx.problems.problem,
                &view.env.ctx.problems.structure,
                view.env.ctx.objective.active_level,
                strategy,
                &bounds,
                &view.env.cfg.search.dive,
            )
            .with_guidance(
                view.snapshot.root_primals,
                view.snapshot.incumbent_values,
                Some(view.snapshot.pseudocosts),
            )
            .with_cutoff_and_cancel(ctx.cutoff, cancel_atomic);
            if budget == 0 {
                return None;
            }
            let dive_budget = budget.min(view.env.cfg.search.heur.roi.tree_dive_cap.get());
            let clock_mark = metrics::HeurClockMark::start(&worker.runtime.clock);
            let mut frame = worker.runtime.clock.push_frame(dive_budget);
            let out = dive::DivingDriver::new().run(
                &dreq,
                &mut worker.relaxation.node_lp,
                Some(ctx.parent_basis),
                &mut frame,
            );
            let _ = frame.finish();
            let (spent, lp_spent) = clock_mark.finish(&worker.runtime.clock);
            worker.pending.metrics.record_heur_split(
                metrics::Phase::TreeHeuristics,
                spent,
                lp_spent,
            );
            let mut found = None;
            let mut eval_spent = 0_u64;
            if let dive::DiveOutcome::Candidate(cand) = out {
                let single_rem =
                    if matches!(view.env.concurrency, barrier::EpochConcurrency::Inline) {
                        view.env
                            .single_work_remaining
                            .map(|r| r.saturating_sub(worker.runtime.clock.unflushed_raw()))
                    } else {
                        None
                    };
                let eval_view = view.eval_ctx(single_rem);
                let (inc, ev) = evaluate_heuristic_with_view(
                    worker,
                    &eval_view,
                    metrics::Phase::TreeHeuristics,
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
            root_tasks::record_tree_slot_heur_delta(
                heur_delta,
                hid,
                total_spent,
                lp_raw,
                root_tasks::strict_heur_outcome(
                    found.as_ref(),
                    view.snapshot.incumbent_bound,
                    root_tasks::CandidateEmission::None,
                ),
            );
            dive_outcomes.push(barrier::DiveOutcomeRecord::new(
                strategy,
                total_spent,
                outcome_status,
            ));
            found
        }
        heuristics::HeuristicId::CutoffJump => {
            let inc_vals = view.snapshot.incumbent_values?;
            let seed: Vec<i64> = bounds
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    inc_vals
                        .get(i)
                        .copied()
                        .unwrap_or(b.lower())
                        .clamp(b.lower(), b.upper())
                })
                .collect();
            let jcfg = jump::JumpConfig::default();
            let mut jreq = jump::JumpRequest::new(
                &view.env.ctx.problems.problem,
                view.env.ctx.objective.active_level,
                &bounds,
                &seed,
                jcfg,
            )
            .with_cancel(cancel_atomic);
            if let Some(c) = ctx.cutoff {
                jreq = jreq.with_cutoff(i128::from(c));
            }
            let mut frame = worker.runtime.clock.push_frame(budget);
            let out = jump::CutoffJump::new().run(&jreq, &mut worker.runtime.rng, &mut frame);
            let spent = frame.finish();
            finish_lp_free_tree_heuristic(
                worker,
                heur_delta,
                view,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            )
        }
        heuristics::HeuristicId::FeasibilityJump => {
            let seed: Vec<i64> = bounds
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let rv = ctx.relaxed.get(i).copied().unwrap_or(0.0);
                    spawn::round_clamped_i64(rv).clamp(b.lower(), b.upper())
                })
                .collect();
            let nnz: u64 = view
                .env
                .ctx
                .problems
                .problem
                .rows()
                .iter()
                .map(|(_, row)| u64::try_from(row.terms().len()).unwrap_or(0))
                .sum::<u64>()
                .max(1);
            let jcfg = jump::JumpConfig {
                idle_limit: nnz
                    .saturating_mul(32)
                    .clamp(schedule::TREE_WALK_IDLE_MIN, schedule::TREE_WALK_IDLE_MAX),
                sample: 25,
                ..jump::JumpConfig::default()
            };
            let jreq = jump::JumpRequest::new(
                &view.env.ctx.problems.problem,
                view.env.ctx.objective.active_level,
                &bounds,
                &seed,
                jcfg,
            )
            .with_cancel(cancel_atomic);
            let jump_cap = budget
                .min(view.env.cfg.search.heur.roi.tree_jump_cap.get())
                .min(schedule::JUMP_BUDGET_CAP);
            let mut frame = worker.runtime.clock.push_frame(jump_cap);
            let out = jump::FeasibilityJump::new().run(&jreq, &mut worker.runtime.rng, &mut frame);
            let spent = frame.finish();
            finish_lp_free_tree_heuristic(
                worker,
                heur_delta,
                view,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            )
        }
        heuristics::HeuristicId::Breakout => {
            let seed: Vec<i64> = bounds
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let rv = ctx.relaxed.get(i).copied().unwrap_or(0.0);
                    spawn::round_clamped_i64(rv).clamp(b.lower(), b.upper())
                })
                .collect();
            let breq = jump::BreakoutRequest::new(
                &view.env.ctx.problems.problem,
                view.env.ctx.objective.active_level,
                &bounds,
                &seed,
            )
            .with_cancel(cancel_atomic);
            let mut frame = worker.runtime.clock.push_frame(budget);
            let out = jump::Breakout::new().run(&breq, &mut worker.runtime.rng, &mut frame);
            let spent = frame.finish();
            finish_lp_free_tree_heuristic(
                worker,
                heur_delta,
                view,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            )
        }
        heuristics::HeuristicId::SetCover => {
            let duals: Option<Vec<f64>> = worker.relaxation.node_lp.tableau().map(|tab| {
                view.env
                    .ctx
                    .problems
                    .problem
                    .rows()
                    .iter()
                    .map(|(rid, _)| tab.row_dual(rid).unwrap_or(0.0))
                    .collect()
            });
            let sc_req = set_cover::SetCoverRequest::new(
                &view.env.ctx.problems.problem,
                &view.env.ctx.problems.structure,
                view.env.ctx.objective.active_level,
                &bounds,
            )
            .with_guidance(Some(ctx.relaxed), duals.as_deref())
            .with_cancel(cancel_atomic);
            let mut frame = worker.runtime.clock.push_frame(budget);
            let out = set_cover::SetCover::new().run(&sc_req, &mut worker.runtime.rng, &mut frame);
            let spent = frame.finish();
            finish_lp_free_tree_heuristic(
                worker,
                heur_delta,
                view,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            )
        }
        _ => None,
    }
}

pub(crate) fn run_submip_chunk_task(
    slot: &mut barrier::WorkerSlot,
    input: &barrier::EpochInput,
    spec: schedule::SubMipTaskSpec,
    cutoff: Option<i64>,
) -> Result<barrier::WorkerEpochResult, solve::SolveError> {
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let bounds = primal::active_bounds_vec(&input.env.ctx.problems.problem, &[]);
    let single_rem = if input.plan.tasks.len() == 1 {
        input
            .env
            .runtime
            .single_work_remaining
            .map(|r| r.saturating_sub(slot.state.runtime.clock.unflushed_raw()))
    } else {
        None
    };
    if slot.submip_session.is_none() && single_rem != Some(0) {
        let nspec = neighborhood::NeighborhoodSpec::new(
            &input.env.ctx.problems.problem,
            input.env.ctx.objective.active_level,
            &bounds,
            spec.kind,
        )
        .with_references(spec.relaxed.as_deref(), spec.incumbent.as_deref())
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
            cutoff,
        );
        let total_budget = spec
            .budget_raw
            .max(input.env.cfg.control.work.slice.grain.get());
        slot.submip_session = submip::SubMipRunner::new().start_session_with_cancel(
            &nspec,
            &input.env.cfg,
            total_budget,
            cancel_atomic,
        );
    }

    let mut found_incumbent = None;
    let mut paused_submip = epoch::PausedSubMipState::None;
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    if let Some(mut session) = slot.submip_session.take() {
        let clock_mark = metrics::HeurClockMark::start(&slot.state.runtime.clock);
        let step_out = {
            let mut limit_frame = slot
                .state
                .runtime
                .clock
                .push_frame(single_rem.unwrap_or(u64::MAX / 2));
            let out = session.step(limit_frame.clock_mut(), cancel_atomic);
            let _ = limit_frame.finish();
            out
        };
        let (clock_total, lp_spent) = clock_mark.finish(&slot.state.runtime.clock);
        let hid = root_tasks::submip_kind_to_heur_id(session.kind());
        match step_out {
            submip::SubMipStepOutcome::Yielded { spent_raw } => {
                slot.state.pending.metrics.record_heur_split(
                    metrics::Phase::SubMip,
                    spent_raw.max(clock_total),
                    lp_spent,
                );
                slot.submip_session = Some(session);
                paused_submip = epoch::PausedSubMipState::Paused;
            }
            submip::SubMipStepOutcome::Found { values, spent_raw } => {
                slot.state.pending.metrics.record_heur_split(
                    metrics::Phase::SubMip,
                    spent_raw.max(clock_total),
                    lp_spent,
                );
                let (inc, ev) = evaluate_heuristic_candidate(
                    &mut slot.state,
                    input,
                    metrics::Phase::SubMip,
                    candidate::CandidatePoint::ReducedRational(values),
                    cancel_atomic,
                );
                found_incumbent = inc;
                root_tasks::record_tree_slot_heur_delta(
                    &mut slot.heur_delta,
                    hid,
                    session.total_spent_raw().saturating_add(ev),
                    lp_raw,
                    root_tasks::strict_heur_outcome(
                        found_incumbent.as_ref(),
                        input.snapshot.state.incumbent_bound.as_ref(),
                        root_tasks::CandidateEmission::None,
                    ),
                );
            }
            submip::SubMipStepOutcome::Infeasible { spent_raw }
            | submip::SubMipStepOutcome::Exhausted { spent_raw } => {
                slot.state.pending.metrics.record_heur_split(
                    metrics::Phase::SubMip,
                    spent_raw.max(clock_total),
                    lp_spent,
                );
                root_tasks::record_tree_slot_heur_delta(
                    &mut slot.heur_delta,
                    hid,
                    session.total_spent_raw(),
                    lp_raw,
                    heuristics::HeuristicOutcome::NoProgress,
                );
            }
            submip::SubMipStepOutcome::Cancelled { spent_raw } => {
                slot.state.pending.metrics.record_heur_split(
                    metrics::Phase::SubMip,
                    spent_raw.max(clock_total),
                    lp_spent,
                );
                slot.submip_session = Some(session);
                paused_submip = epoch::PausedSubMipState::Paused;
            }
        }
    } else {
        let hid = root_tasks::submip_kind_to_heur_id(spec.kind);
        let fail_cost = input
            .env
            .cfg
            .control
            .work
            .slice
            .grain
            .get()
            .max(schedule::HEUR_BUDGET_FLOOR_CAP);
        slot.state
            .runtime
            .clock
            .record(clock::CounterFamily::Scan, fail_cost);
        slot.state
            .pending
            .metrics
            .record_phase(metrics::Phase::SubMip, fail_cost);
        root_tasks::record_tree_slot_heur_delta(
            &mut slot.heur_delta,
            hid,
            fail_cost,
            lp_raw,
            heuristics::HeuristicOutcome::NoProgress,
        );
    }

    let mut out = slot.state.flush_epoch_output();
    out.incumbent = found_incumbent;
    let mut res = barrier::WorkerEpochResult::empty(out, slot.heur_delta);
    res.side.paused_submip = paused_submip;

    Ok(res)
}
