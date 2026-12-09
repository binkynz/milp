//! Worker-slot LP-free primal walk and iterative repair heuristic tasks.

use std::sync::atomic::Ordering;

use num_traits::ToPrimitive as _;

use milp_core::clock;
use milp_core::model::column;

use crate::metrics;
use crate::node::{spawn, state};
use crate::primal::{self, jump, lock_fixing, set_cover, shift};
use crate::schedule::{self, heuristics};
use crate::solve::{barrier, root_tasks, tree_heur};

const WALK_SHIFT_GRAIN_MULT: u64 = 4;
const WALK_CUTOFF_GRAIN_MULT: u64 = 16;
const WALK_LOCK_NNZ_MULT: u64 = 4;
const WALK_JUMP_IDLE_NNZ_MULT: u64 = 64;
const WALK_JUMP_SAMPLE: u32 = 25;
const WALK_DEEP_NNZ_MULT: u64 = 64;
const WALK_UNWIDENED_IDLE_NNZ_MULT: u64 = 512;
const WALK_DEEP_SAMPLE: u32 = 35;
const WALK_PURE_IDLE_NNZ_MULT: u64 = 128;
const WALK_BREAKOUT_GRAIN_MULT: u64 = 4;

fn remaining_single_limit(slot: &barrier::WorkerSlot, single_rem: Option<u64>) -> u64 {
    single_rem
        .map(|cap| cap.saturating_sub(slot.state.runtime.clock.unflushed_raw()))
        .unwrap_or(u64::MAX / 2)
}

pub(crate) fn run_root_lp_free_walk_role(
    slot: &mut barrier::WorkerSlot,
    ctx: &root_tasks::RootHeuristicExec<'_>,
) -> Option<state::IncumbentState> {
    let input = ctx.input;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let lp_raw = input.snapshot.state.metrics.node_lp_raw().max(
        input
            .snapshot
            .state
            .metrics
            .phase_raw(metrics::Phase::RootLp),
    );
    let grain = input.env.cfg.control.work.slice.grain.get();
    let nnz = schedule::problem_nnz(&input.env.ctx.problems.problem).max(1);
    let w_ref = schedule::reference_work_anchor(lp_raw, nnz);
    let role_cap = root_tasks::single_role_cap(w_ref, grain);
    let walk_start = slot.state.runtime.clock.spent_raw();
    let walk_cap = root_tasks::cap_with_phase(
        role_cap.min(schedule::ROOT_WALK_PHASE_MAX),
        ctx.phase_budget,
    );
    if walk_cap == 0 || remaining_single_limit(slot, ctx.single_rem) == 0 {
        return None;
    }

    let mut shift_produced = root_tasks::CandidateEmission::None;
    let mut found = None;
    let mut eval_s = 0_u64;
    let mut spent_s = 0_u64;
    let shift_cap = (walk_cap / 4).max(grain.saturating_mul(2)).min(walk_cap);
    let shift_budget =
        root_tasks::root_role_budget(input, heuristics::HeuristicId::ShiftPropagate).min(shift_cap);
    if input.env.cfg.search.dive.lp_free.rapid.is_on()
        && shift_budget >= grain.min(grain.saturating_mul(WALK_SHIFT_GRAIN_MULT))
        && shift_budget > 0
    {
        let sreq = shift::ShiftRequest::new(
            &input.env.ctx.problems.problem,
            &input.env.ctx.problems.structure,
            input.env.ctx.objective.active_level,
            ctx.bounds,
            ctx.relaxed,
            input.env.cfg.search.dive.lp_free.rapid_starts,
        )
        .with_cancel(cancel_atomic);
        let mut limit_frame = slot
            .state
            .runtime
            .clock
            .push_frame(remaining_single_limit(slot, ctx.single_rem));
        let mut frame_s = limit_frame.push_frame(shift_budget);
        let shift_out = shift::ShiftPropagate::new().run(&sreq, &mut frame_s);
        spent_s = frame_s.finish();
        let _ = limit_frame.finish();
        slot.state
            .pending
            .metrics
            .record_phase(metrics::Phase::RootHeuristics, spent_s);

        shift_produced = if matches!(shift_out, primal::LpFreeOutcome::Candidate(_)) {
            root_tasks::CandidateEmission::Produced
        } else {
            root_tasks::CandidateEmission::None
        };
        if let primal::LpFreeOutcome::Candidate(cand) = shift_out {
            let (inc, ev) = tree_heur::evaluate_heuristic_candidate(
                &mut slot.state,
                input,
                metrics::Phase::RootHeuristics,
                cand,
                cancel_atomic,
            );
            found = inc;
            eval_s = ev;
        }
        root_tasks::record_slot_heur_delta(
            &mut slot.heur_delta,
            heuristics::HeuristicId::ShiftPropagate,
            spent_s.saturating_add(eval_s),
            lp_raw,
            root_tasks::heur_outcome(found.as_ref(), shift_produced),
        );
    }
    let _ = (spent_s, eval_s, shift_produced);

    if found.is_none()
        && input.env.cfg.search.dive.lp_free.lp_jump.is_on()
        && remaining_single_limit(slot, ctx.single_rem) > 0
    {
        found = run_root_walk_repair_sequence(slot, ctx, walk_start, walk_cap);
    }

    let walk_spent_tail = slot
        .state
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(walk_start);
    let rem_tail = walk_cap.saturating_sub(walk_spent_tail);
    if let Some(ref cur_inc) = found
        && input.env.cfg.search.dive.lp_free.lp_jump.is_on()
        && rem_tail > 0
        && remaining_single_limit(slot, ctx.single_rem) > 0
        && let Some(new_cutoff) = input
            .env
            .ctx
            .objective
            .cutoff_config
            .safe_lp_cutoff(&cur_inc.candidate.active_value)
        && !cancel_atomic.is_some_and(|c| c.load(Ordering::Acquire))
    {
        let seed_ints: Vec<i64> = ctx
            .bounds
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let rv = cur_inc
                    .candidate
                    .values
                    .get(i)
                    .map_or(0.0, |r| r.to_big_rational().to_f64().unwrap_or(0.0));
                spawn::round_clamped_i64(rv).clamp(b.lower(), b.upper())
            })
            .collect();
        let cj_cfg = jump::JumpConfig {
            idle_limit: schedule::TREE_JUMP_IDLE_LIMIT,
            ..jump::JumpConfig::default()
        };
        let cj_req = jump::JumpRequest::new(
            &input.env.ctx.problems.problem,
            input.env.ctx.objective.active_level,
            ctx.bounds,
            &seed_ints,
            cj_cfg,
        )
        .with_cutoff(i128::from(new_cutoff))
        .with_cancel(cancel_atomic);
        let cj_budget = grain
            .saturating_mul(WALK_CUTOFF_GRAIN_MULT)
            .min(schedule::TREE_JUMP_IDLE_LIMIT)
            .min(rem_tail);
        let mut limit_frame = slot
            .state
            .runtime
            .clock
            .push_frame(remaining_single_limit(slot, ctx.single_rem));
        let mut frame_c = limit_frame.push_frame(cj_budget);
        let cj_out =
            jump::CutoffJump::new().run(&cj_req, &mut slot.state.runtime.rng, &mut frame_c);
        let spent_c = frame_c.finish();
        let _ = limit_frame.finish();
        slot.state
            .pending
            .metrics
            .record_phase(metrics::Phase::RootHeuristics, spent_c);
        if let primal::LpFreeOutcome::Candidate(cand) = cj_out {
            let (inc, _) = tree_heur::evaluate_heuristic_candidate(
                &mut slot.state,
                input,
                metrics::Phase::RootHeuristics,
                cand,
                cancel_atomic,
            );
            if let Some(better) = inc {
                found = Some(better);
            }
        }
    }

    found
}

fn run_root_walk_repair_sequence(
    slot: &mut barrier::WorkerSlot,
    ctx: &root_tasks::RootHeuristicExec<'_>,
    walk_start: u64,
    walk_cap: u64,
) -> Option<state::IncumbentState> {
    let input = ctx.input;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    let nnz: u64 = input
        .env
        .ctx
        .problems
        .problem
        .rows()
        .iter()
        .map(|(_, row)| u64::try_from(row.terms().len()).unwrap_or(0))
        .sum::<u64>()
        .max(1);

    let grain = input.env.cfg.control.work.slice.grain.get();
    let mut found = None;
    let mut seed_override = None;
    if ctx.lock_scan == schedule::LockScanPolicy::ScanStatic {
        let rem_for_lock = walk_cap.saturating_sub(
            slot.state
                .runtime
                .clock
                .spent_raw()
                .saturating_sub(walk_start),
        );
        let fix_budget = nnz
            .saturating_mul(WALK_LOCK_NNZ_MULT)
            .clamp(grain.saturating_mul(2), schedule::ROOT_WALK_FIXING_CAP)
            .min(rem_for_lock);
        if fix_budget > 0 && remaining_single_limit(slot, ctx.single_rem) > 0 {
            let mut limit_frame = slot
                .state
                .runtime
                .clock
                .push_frame(remaining_single_limit(slot, ctx.single_rem));
            let mut fix_frame = limit_frame.push_frame(fix_budget);
            let fix_out = lock_fixing::lock_fixing_detailed(
                &input.env.ctx.problems.problem,
                &input.env.ctx.problems.structure,
                input.env.ctx.objective.active_level,
                ctx.bounds,
                &mut fix_frame,
                cancel_atomic,
            );
            let fix_spent = fix_frame.finish();
            let _ = limit_frame.finish();
            slot.state
                .pending
                .metrics
                .record_phase(metrics::Phase::RootHeuristics, fix_spent);

            match fix_out {
                lock_fixing::LockFixingOutcome::Candidate(cand) => {
                    let (inc, _) = tree_heur::evaluate_heuristic_candidate(
                        &mut slot.state,
                        input,
                        metrics::Phase::RootHeuristics,
                        cand,
                        cancel_atomic,
                    );
                    found = inc;
                }
                lock_fixing::LockFixingOutcome::Partial { seed, .. } => {
                    seed_override = Some(seed);
                }
            }
            if found.is_some() {
                return found;
            }
        }
    }

    let lp_seed: Vec<i64> = ctx
        .bounds
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let rv = ctx.relaxed.get(i).copied().unwrap_or(0.0);
            spawn::round_clamped_i64(rv).clamp(b.lower(), b.upper())
        })
        .collect();
    let seed_ints = match seed_override {
        Some(lock_seed) => {
            let lp_sc =
                primal::projected_violation_score(&input.env.ctx.problems.problem, &lp_seed);
            let lk_sc =
                primal::projected_violation_score(&input.env.ctx.problems.problem, &lock_seed);
            if lk_sc < lp_sc { lock_seed } else { lp_seed }
        }
        None => lp_seed,
    };

    let jump_cfg = jump::JumpConfig {
        idle_limit: nnz.saturating_mul(WALK_JUMP_IDLE_NNZ_MULT).clamp(
            schedule::ROOT_WALK_JUMP_IDLE_MIN,
            schedule::ROOT_WALK_WORK_CAP,
        ),
        sample: WALK_JUMP_SAMPLE,
        ..jump::JumpConfig::default()
    };
    let freq = jump::JumpRequest::new(
        &input.env.ctx.problems.problem,
        input.env.ctx.objective.active_level,
        ctx.bounds,
        &seed_ints,
        jump_cfg,
    )
    .with_cancel(cancel_atomic);
    let rem_walk0 = walk_cap.saturating_sub(
        slot.state
            .runtime
            .clock
            .spent_raw()
            .saturating_sub(walk_start),
    );
    let jump_role = root_tasks::root_role_budget(input, heuristics::HeuristicId::FeasibilityJump);
    let jump_budget = if jump_role == 0 {
        0
    } else {
        jump_role
            .max(nnz.saturating_mul(16))
            .min(schedule::ROOT_WALK_WORK_CAP)
            .min(rem_walk0)
    };
    if jump_budget > 0 && remaining_single_limit(slot, ctx.single_rem) > 0 {
        let mut limit_frame = slot
            .state
            .runtime
            .clock
            .push_frame(remaining_single_limit(slot, ctx.single_rem));
        let mut frame_f = limit_frame.push_frame(jump_budget);
        let jump_out =
            jump::FeasibilityJump::new().run(&freq, &mut slot.state.runtime.rng, &mut frame_f);
        let spent_f = frame_f.finish();
        let _ = limit_frame.finish();
        slot.state
            .pending
            .metrics
            .record_phase(metrics::Phase::RootHeuristics, spent_f);

        let jump_produced = if matches!(jump_out, primal::LpFreeOutcome::Candidate(_)) {
            root_tasks::CandidateEmission::Produced
        } else {
            root_tasks::CandidateEmission::None
        };
        let mut eval_f = 0_u64;
        if let primal::LpFreeOutcome::Candidate(cand) = jump_out {
            let (inc, ev) = tree_heur::evaluate_heuristic_candidate(
                &mut slot.state,
                input,
                metrics::Phase::RootHeuristics,
                cand,
                cancel_atomic,
            );
            found = inc;
            eval_f = ev;
        }
        root_tasks::record_slot_heur_delta(
            &mut slot.heur_delta,
            heuristics::HeuristicId::FeasibilityJump,
            spent_f.saturating_add(eval_f),
            lp_raw,
            root_tasks::heur_outcome(found.as_ref(), jump_produced),
        );
    }

    let walk_spent = slot
        .state
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(walk_start);
    let limit_hit_1 = ctx
        .single_rem
        .is_some_and(|cap| slot.state.runtime.clock.unflushed_raw() >= cap);
    if found.is_none()
        && input.snapshot.state.incumbent_values.is_none()
        && walk_spent < walk_cap
        && !limit_hit_1
    {
        let rem_walk = walk_cap.saturating_sub(walk_spent);
        if rem_walk > 0 {
            let deep_budget = nnz
                .saturating_mul(WALK_DEEP_NNZ_MULT)
                .clamp(grain.saturating_mul(2), schedule::PUMP_WORK_CAP)
                .min(rem_walk);
            let zero_seed: Vec<i64> = ctx
                .bounds
                .iter()
                .map(|b| 0_i64.clamp(b.lower(), b.upper()))
                .collect();
            let uw_cfg = jump::JumpConfig {
                idle_limit: nnz
                    .saturating_mul(WALK_UNWIDENED_IDLE_NNZ_MULT)
                    .clamp(schedule::SHIFT_PROP_EXT_FLOOR, schedule::PUMP_WORK_CAP),
                sample: WALK_DEEP_SAMPLE,
                row_mode: primal::JumpRowMode::UnwidenedAllColumns,
                ..jump::JumpConfig::default()
            };
            let uw_req = jump::JumpRequest::new(
                &input.env.ctx.problems.problem,
                input.env.ctx.objective.active_level,
                ctx.bounds,
                &zero_seed,
                uw_cfg,
            )
            .with_cancel(cancel_atomic);
            let mut limit_frame = slot
                .state
                .runtime
                .clock
                .push_frame(remaining_single_limit(slot, ctx.single_rem));
            let mut frame_uw = limit_frame.push_frame(deep_budget);
            let uw_out = jump::FeasibilityJump::new().run(
                &uw_req,
                &mut slot.state.runtime.rng,
                &mut frame_uw,
            );
            let spent_uw = frame_uw.finish();
            let _ = limit_frame.finish();
            slot.state
                .pending
                .metrics
                .record_phase(metrics::Phase::RootHeuristics, spent_uw);
            if let primal::LpFreeOutcome::Candidate(cand) = uw_out {
                let (inc, _) = tree_heur::evaluate_heuristic_candidate(
                    &mut slot.state,
                    input,
                    metrics::Phase::RootHeuristics,
                    cand,
                    cancel_atomic,
                );
                found = inc;
            }
        }
    }

    let walk_spent2 = slot
        .state
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(walk_start);
    let limit_hit_2 = ctx
        .single_rem
        .is_some_and(|cap| slot.state.runtime.clock.unflushed_raw() >= cap);
    if found.is_none()
        && input.snapshot.state.incumbent_values.is_none()
        && walk_spent2 < walk_cap
        && !limit_hit_2
        && input
            .env
            .ctx
            .problems
            .problem
            .columns()
            .iter()
            .any(|(_, c)| c.integrality() == column::Integrality::Continuous)
    {
        let rem_pure = walk_cap.saturating_sub(walk_spent2);
        if rem_pure > 0 {
            let pure_budget = nnz
                .saturating_mul(WALK_DEEP_NNZ_MULT)
                .clamp(grain.saturating_mul(2), schedule::ROOT_WALK_WORK_CAP)
                .min(rem_pure);
            let pure_cfg = jump::JumpConfig {
                idle_limit: nnz.saturating_mul(WALK_PURE_IDLE_NNZ_MULT).clamp(
                    schedule::SHIFT_PROP_WIDE_IDLE_MIN,
                    schedule::SHIFT_PROP_WIDE_IDLE_MAX,
                ),
                sample: WALK_DEEP_SAMPLE,
                row_mode: primal::JumpRowMode::PureIntegerRows,
                ..jump::JumpConfig::default()
            };
            let pure_req = jump::JumpRequest::new(
                &input.env.ctx.problems.problem,
                input.env.ctx.objective.active_level,
                ctx.bounds,
                &seed_ints,
                pure_cfg,
            )
            .with_cancel(cancel_atomic);
            let mut limit_frame = slot
                .state
                .runtime
                .clock
                .push_frame(remaining_single_limit(slot, ctx.single_rem));
            let mut frame_p = limit_frame.push_frame(pure_budget);
            let p_out = jump::FeasibilityJump::new().run(
                &pure_req,
                &mut slot.state.runtime.rng,
                &mut frame_p,
            );
            let spent_p = frame_p.finish();
            let _ = limit_frame.finish();
            slot.state
                .pending
                .metrics
                .record_phase(metrics::Phase::RootHeuristics, spent_p);
            if let primal::LpFreeOutcome::Candidate(cand) = p_out {
                let (inc, _) = tree_heur::evaluate_heuristic_candidate(
                    &mut slot.state,
                    input,
                    metrics::Phase::RootHeuristics,
                    cand,
                    cancel_atomic,
                );
                found = inc;
            }
        }
    }

    let walk_spent3 = slot
        .state
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(walk_start);
    let breakout_budget = root_tasks::root_role_budget(input, heuristics::HeuristicId::Breakout)
        .min(grain.saturating_mul(WALK_BREAKOUT_GRAIN_MULT))
        .min(schedule::TREE_HEUR_ROUND_CAP);
    if found.is_none()
        && walk_spent3 < walk_cap
        && breakout_budget > 0
        && remaining_single_limit(slot, ctx.single_rem) > 0
        && input.env.cfg.search.heur.pace.breakout_enabled.is_on()
    {
        let rem_b = walk_cap.saturating_sub(walk_spent3);
        let breq = jump::BreakoutRequest::new(
            &input.env.ctx.problems.problem,
            input.env.ctx.objective.active_level,
            ctx.bounds,
            &seed_ints,
        )
        .with_cancel(cancel_atomic);
        let breakout_cap = breakout_budget.min(rem_b);
        let mut limit_frame = slot
            .state
            .runtime
            .clock
            .push_frame(remaining_single_limit(slot, ctx.single_rem));
        let mut frame_b = limit_frame.push_frame(breakout_cap);
        let bout = jump::Breakout::new().run(&breq, &mut slot.state.runtime.rng, &mut frame_b);
        let spent_b = frame_b.finish();
        let _ = limit_frame.finish();
        slot.state
            .pending
            .metrics
            .record_phase(metrics::Phase::RootHeuristics, spent_b);
        let b_prod = if matches!(bout, primal::LpFreeOutcome::Candidate(_)) {
            root_tasks::CandidateEmission::Produced
        } else {
            root_tasks::CandidateEmission::None
        };
        let mut eval_b = 0_u64;
        if let primal::LpFreeOutcome::Candidate(cand) = bout {
            let (inc, ev) = tree_heur::evaluate_heuristic_candidate(
                &mut slot.state,
                input,
                metrics::Phase::RootHeuristics,
                cand,
                cancel_atomic,
            );
            found = inc;
            eval_b = ev;
        }
        root_tasks::record_slot_heur_delta(
            &mut slot.heur_delta,
            heuristics::HeuristicId::Breakout,
            spent_b.saturating_add(eval_b),
            lp_raw,
            root_tasks::heur_outcome(found.as_ref(), b_prod),
        );
    }

    // Run structural set-cover repair only as a fallback when general-integer
    // walk stages find no candidate so partial covers do not preempt deeper repair.
    let walk_spent_after_breakout = slot
        .state
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(walk_start);
    let rem_walk_sc = walk_cap.saturating_sub(walk_spent_after_breakout);
    let sc_budget =
        root_tasks::root_role_budget(input, heuristics::HeuristicId::SetCover).min(rem_walk_sc / 4);
    if found.is_none()
        && sc_budget > 0
        && remaining_single_limit(slot, ctx.single_rem) > 0
        && !cancel_atomic.is_some_and(|c| c.load(Ordering::Acquire))
    {
        let duals: Option<Vec<f64>> = slot.state.relaxation.node_lp.tableau().map(|tab| {
            input
                .env
                .ctx
                .problems
                .problem
                .rows()
                .iter()
                .map(|(rid, _)| tab.row_dual(rid).unwrap_or(0.0))
                .collect()
        });
        let sc_req = set_cover::SetCoverRequest::new(
            &input.env.ctx.problems.problem,
            &input.env.ctx.problems.structure,
            input.env.ctx.objective.active_level,
            ctx.bounds,
        )
        .with_guidance(Some(ctx.relaxed), duals.as_deref())
        .with_cancel(cancel_atomic);
        let mut sc_rng = clock::DeterministicRng::new(0x5E7C_07E2, 0, 0, slot.heur_delta.worker);
        let mut limit_frame = slot
            .state
            .runtime
            .clock
            .push_frame(remaining_single_limit(slot, ctx.single_rem));
        let mut frame_sc = limit_frame.push_frame(sc_budget);
        let sc_out = set_cover::SetCover::new().run_candidates(&sc_req, &mut sc_rng, &mut frame_sc);
        let spent_sc = frame_sc.finish();
        let _ = limit_frame.finish();
        slot.state
            .pending
            .metrics
            .record_phase(metrics::Phase::RootHeuristics, spent_sc);
        let sc_applicable = !matches!(sc_out, set_cover::SetCoverOutcome::NotApplicable);
        let sc_produced = if matches!(sc_out, set_cover::SetCoverOutcome::Candidates(_)) {
            root_tasks::CandidateEmission::Produced
        } else {
            root_tasks::CandidateEmission::None
        };
        let mut eval_sc = 0_u64;
        if let set_cover::SetCoverOutcome::Candidates(cands) = sc_out
            && let Some(cand) = cands.into_iter().next()
            && remaining_single_limit(slot, ctx.single_rem) > 0
        {
            let (inc, ev) = tree_heur::evaluate_heuristic_candidate(
                &mut slot.state,
                input,
                metrics::Phase::RootHeuristics,
                cand,
                cancel_atomic,
            );
            found = inc;
            eval_sc = ev;
        }
        if sc_applicable {
            root_tasks::record_slot_heur_delta(
                &mut slot.heur_delta,
                heuristics::HeuristicId::SetCover,
                spent_sc.saturating_add(eval_sc),
                lp_raw,
                root_tasks::heur_outcome(found.as_ref(), sc_produced),
            );
        }
    }

    found
}
