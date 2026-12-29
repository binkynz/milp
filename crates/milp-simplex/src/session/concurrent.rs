//! Deterministic multi-worker LP race over [`milp_core::exec::Execution`] and
//! [`Session::fork`], sharing immutable `Arc<SharedLpCore>` with zero matrix cloning.
//!
//! Roster: `W >= 3` executes `(Dual, Primal, Barrier)`; `W == 2` executes `(Dual, Barrier)` on
//! large/wide or large/dense structural profiles and `(Dual, Primal)` otherwise.
//! Workers share an `Arc<AtomicU64>` ceiling
//! lowered by every certified terminal outcome. After the synchronous epoch drains, the
//! certified winner with minimum `(finish_work, WorkerId)` is selected, worker [`ClockDelta`]s
//! are merged in ascending [`WorkerId`] order with losing work clamped at the winning mark,
//! and the winner's [`EngineState`] and edge weights are installed back into the parent session.

use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use milp_core::clock::{
    CancelToken, ClockDelta, CounterFamily, Deadline, DetClock, FamilyWeights, GlobalClock, Ops,
    UnweightedStats, Work, WorkMark,
};
use milp_core::coord::WorkerId;
use milp_core::exec::{Execution, WorkerCount};

use super::barrier_run::solve_with_barrier;
use super::dispatch::{EngineChoice, LpProfile, SimplexEngine};
use super::{LpOutcome, Session};
use crate::simplex::{EdgeWeightEngine, EngineState};
use crate::types::{Col, Error, Position, RunControl, RunLimits, Stage, StopKind, Tallies};

/// Worker state snapshot returned to the parent session so warm basis and edge weights persist.
pub(super) struct WorkerWarmState {
    state: EngineState,
    dual_weights: EdgeWeightEngine<Position>,
    primal_weights: EdgeWeightEngine<Col>,
}

struct RaceConfig<'a> {
    weights: FamilyWeights,
    limits: RunLimits,
    ceiling: &'a AtomicU64,
    cancel: Option<&'a milp_core::clock::CancelToken>,
}

pub(super) struct WorkerReport {
    pub(super) worker: WorkerId,
    pub(super) finish_work: u64,
    pub(super) delta: ClockDelta,
    pub(super) tallies: Tallies,
    pub(super) result: Result<LpOutcome, Error>,
    pub(super) warm: Option<WorkerWarmState>,
}

/// Returns the deterministic, profile-aware concurrent engine roster for `workers`.
#[must_use]
pub(super) fn worker_roster(workers: WorkerCount, profile: LpProfile) -> Vec<EngineChoice> {
    if workers.get() >= 3 {
        vec![
            EngineChoice::Dual,
            EngineChoice::Primal,
            EngineChoice::Barrier,
        ]
    } else if workers.get() >= 2 {
        if profile.prefers_barrier_pair() {
            vec![EngineChoice::Dual, EngineChoice::Barrier]
        } else {
            vec![EngineChoice::Dual, EngineChoice::Primal]
        }
    } else {
        vec![EngineChoice::Dual]
    }
}

fn relative_limits(control: &RunControl<'_>) -> Result<RunLimits, Error> {
    let now = control.clock().now();
    let parent = control.limits();
    let mut limits = RunLimits::unbounded();
    if let Some(iter_limit) = parent.iter_limit() {
        limits = limits.with_iter_limit(iter_limit.saturating_sub(control.tallies().iterations));
    }
    let mut rem_budget = parent.budget_deadline().remaining(now);
    if let Some(frame_budget) = control.clock().stack().current_budget_remaining() {
        rem_budget = Some(rem_budget.map_or(frame_budget, |cur| cur.min(frame_budget)));
    }
    if let Some(rem) = rem_budget {
        limits = limits.with_budget_deadline(Deadline::at(WorkMark::ZERO.saturating_add(rem)));
    }
    let mut rem_stop = parent.stop_deadline().remaining(now);
    if let Some(frame_stop) = control.clock().stack().current_stop_deadline() {
        let frame_rem = frame_stop.saturating_since(now);
        rem_stop = Some(rem_stop.map_or(frame_rem, |cur| cur.min(frame_rem)));
    }
    if let Some(rem) = rem_stop {
        limits = limits.with_stop_deadline(Deadline::at(WorkMark::ZERO.saturating_add(rem)));
    }
    if let Some(cutoff) = parent.cutoff() {
        limits = limits.with_cutoff(cutoff.get())?;
    }
    Ok(limits)
}

fn combined_cancel_token(control: &RunControl<'_>) -> Option<CancelToken> {
    match (control.clock().cancel_token(), control.cancel_token()) {
        (Some(a), Some(b)) => {
            let (a, b) = (a.clone(), b.clone());
            Some(CancelToken::with_hook(move || {
                a.is_cancelled() || b.is_cancelled()
            }))
        }
        (Some(a), None) => Some(a.clone()),
        (None, Some(b)) => Some(b.clone()),
        (None, None) => None,
    }
}

/// Executes a deterministic concurrent race, installing the winning warm
/// basis, iterate, and edge weights directly back into `session`.
/// # Errors
/// Returns [`Error`] if epoch execution fails or an unrecoverable/invariant error occurs.
pub(super) fn solve_concurrent(
    session: &mut Session,
    exec: &Execution,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    if let Some(stop) = control.check_stop() {
        return Ok(LpOutcome::Stopped {
            kind: stop,
            dual_bound: None,
            primal: None,
        });
    }
    let roster = worker_roster(exec.workers(), session.profile());
    if roster.len() <= 1 {
        let Some(&choice) = roster.first() else {
            return Err(Error::DimensionMismatch);
        };
        return run_choice(session, choice, control);
    }

    let roster_u16 = u16::try_from(roster.len()).map_err(|_| Error::DimensionMismatch)?;
    let capped = WorkerCount::new(roster_u16).map_err(|_| Error::DimensionMismatch)?;
    let sub_exec = exec.sub_executor(capped);
    let solve_id = sub_exec.next_solve_id();
    let ceiling = Arc::new(AtomicU64::new(u64::MAX));
    let weights = control.clock().weights();
    let limits = relative_limits(control)?;
    let cancel = combined_cancel_token(control);
    let roster = Arc::new(roster);
    let template = Arc::new(session.fork());

    let reports = match sub_exec.execute_epoch(solve_id, cancel.as_ref(), {
        let ceiling = Arc::clone(&ceiling);
        let roster = Arc::clone(&roster);
        let template = Arc::clone(&template);
        let cancel = cancel.clone();
        move |worker| {
            let cfg = RaceConfig {
                weights,
                limits,
                ceiling: &ceiling,
                cancel: cancel.as_ref(),
            };
            let Some(&engine) = roster.get(worker.index()) else {
                return WorkerReport {
                    worker,
                    finish_work: 0,
                    delta: ClockDelta::zero(worker),
                    tallies: Tallies::default(),
                    result: Err(Error::DimensionMismatch),
                    warm: None,
                };
            };
            run_worker(worker, engine, &template, &cfg)
        }
    }) {
        Ok(reports) => reports,
        Err(milp_core::exec::Error::Cancelled { .. }) => {
            return Ok(LpOutcome::Stopped {
                kind: StopKind::Cancelled,
                dual_bound: None,
                primal: None,
            });
        }
        Err(_) => {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
    };

    reduce_reports(session, reports, weights, control)
}

fn run_choice(
    session: &mut Session,
    choice: EngineChoice,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    match choice {
        EngineChoice::Dual => session.solve_single(SimplexEngine::Dual, control),
        EngineChoice::Primal => session.solve_single(SimplexEngine::Primal, control),
        EngineChoice::Barrier => solve_with_barrier(session, control),
    }
}

fn run_worker(
    worker: WorkerId,
    choice: EngineChoice,
    template: &Session,
    cfg: &RaceConfig<'_>,
) -> WorkerReport {
    let mut clock = match cfg.cancel {
        Some(tok) => DetClock::with_cancel(worker, cfg.weights, tok.clone()),
        None => DetClock::new(worker, cfg.weights),
    };
    let mut control = RunControl::new(&mut clock, cfg.limits).with_ceiling(cfg.ceiling);
    let mut forked = template.fork();
    let result = run_choice(&mut forked, choice, &mut control);
    let finish_work = control.clock().now().get();
    if matches!(&result, Ok(outcome) if outcome.is_certified_terminal()) {
        // Store finish_work + 1 because RunControl stops on `now >= cap`; using `finish_work`
        // would race with a sibling worker tying at exactly `finish_work`.
        let _ = cfg
            .ceiling
            .fetch_min(finish_work.saturating_add(1), Ordering::Release);
    }
    let tallies = control.into_tallies();
    let delta = clock.take_delta();
    let warm = Some(WorkerWarmState {
        state: forked.state,
        dual_weights: forked.dual_weights,
        primal_weights: forked.primal_weights,
    });
    WorkerReport {
        worker,
        finish_work,
        delta,
        tallies,
        result,
        warm,
    }
}

fn install_warm(session: &mut Session, warm: WorkerWarmState) {
    session.state = warm.state;
    session.dual_weights = warm.dual_weights;
    session.primal_weights = warm.primal_weights;
}

fn charge_merged_work(control: &mut RunControl<'_>, merged_work: Work, merged_tallies: &Tallies) {
    let base_tallies = *control.tallies();
    let rate = u64::from(control.clock().weights().rate(CounterFamily::Engine));
    if !merged_work.is_zero() {
        let ops = if rate == 0 {
            merged_work.get()
        } else {
            merged_work.get().div_ceil(rate)
        };
        let _ = control.record(CounterFamily::Engine, Ops::new(ops));
    }
    let mut combined = base_tallies;
    combined.merge(merged_tallies);
    *control.tallies_mut() = combined;
}

pub(super) fn reduce_reports(
    session: &mut Session,
    mut reports: Vec<WorkerReport>,
    weights: FamilyWeights,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    reports.sort_by_key(|r| r.worker);

    let winner_idx = reports
        .iter()
        .enumerate()
        .filter(|(_, r)| matches!(&r.result, Ok(outcome) if outcome.is_certified_terminal()))
        .min_by_key(|(_, r)| (r.finish_work, r.worker))
        .map(|(idx, _)| idx);

    let win_work = winner_idx
        .and_then(|idx| reports.get(idx))
        .map(|r| r.finish_work);

    let mut global = GlobalClock::new(weights);
    let deltas = reports.iter().map(|r| match win_work {
        Some(cap) => {
            let hit_ceiling = matches!(
                r.result,
                Ok(LpOutcome::Stopped {
                    kind: StopKind::RaceCeiling,
                    ..
                }) | Err(Error::LimitReached)
            );
            let capped = if hit_ceiling {
                Work::new(cap)
            } else {
                Work::new(r.delta.work().get().min(cap))
            };
            let stats = if !hit_ceiling && r.delta.work().get() <= cap {
                *r.delta.stats()
            } else {
                UnweightedStats::ZERO
            };
            ClockDelta::new(r.worker, stats, capped)
        }
        None => r.delta,
    });
    global.merge_deltas(deltas);

    // Internal invariant violations must never be masked by a sibling worker unless
    // they occur strictly after a certified winner has already completed.
    if let Some(inv_idx) = reports.iter().position(|r| {
        matches!(r.result, Err(Error::Invariant(_)))
            && win_work.is_none_or(|cap| r.finish_work <= cap)
    }) {
        let mut merged = if win_work.is_some() {
            reports.get(inv_idx).map(|r| r.tallies).unwrap_or_default()
        } else {
            let mut acc = Tallies::default();
            for report in &reports {
                acc.merge(&report.tallies);
            }
            acc
        };
        merged.work = global.level_work();
        charge_merged_work(control, global.level_work(), &merged);
        let failed = reports
            .into_iter()
            .nth(inv_idx)
            .ok_or(Error::NumericalFailure {
                stage: Stage::Solve,
            })?;
        return failed.result;
    }

    if let Some(idx) = winner_idx {
        let winner = reports
            .into_iter()
            .nth(idx)
            .ok_or(Error::NumericalFailure {
                stage: Stage::Solve,
            })?;
        let mut merged = winner.tallies;
        merged.work = global.level_work();
        charge_merged_work(control, global.level_work(), &merged);
        if let Some(warm) = winner.warm {
            install_warm(session, warm);
        }
        return winner.result;
    }

    let mut merged = Tallies::default();
    for report in &reports {
        merged.merge(&report.tallies);
    }
    merged.work = global.level_work();
    charge_merged_work(control, global.level_work(), &merged);

    let chosen_idx = select_fallback_index(&reports).ok_or(Error::NumericalFailure {
        stage: Stage::Solve,
    })?;
    let chosen = reports
        .into_iter()
        .nth(chosen_idx)
        .ok_or(Error::NumericalFailure {
            stage: Stage::Solve,
        })?;
    if let Some(warm) = chosen.warm {
        install_warm(session, warm);
    }
    chosen.result
}

fn select_fallback_index(reports: &[WorkerReport]) -> Option<usize> {
    if let Some(i) = reports.iter().position(|r| {
        matches!(
            r.result,
            Ok(LpOutcome::Stopped {
                kind: StopKind::Cancelled,
                ..
            })
        )
    }) {
        return Some(i);
    }
    if let Some(i) = reports.iter().position(|r| {
        matches!(
            &r.result,
            Err(err) if !matches!(err, Error::NumericalFailure { .. } | Error::SingularBasis)
        )
    }) {
        return Some(i);
    }
    if let Some(i) = reports
        .iter()
        .position(|r| matches!(r.result, Ok(LpOutcome::DualInfeasible)))
    {
        return Some(i);
    }
    if let Some(i) = reports
        .iter()
        .position(|r| matches!(r.result, Ok(LpOutcome::Stopped { kind, .. }) if kind != StopKind::RaceCeiling))
    {
        return Some(i);
    }
    if let Some(i) = reports
        .iter()
        .position(|r| matches!(r.result, Ok(LpOutcome::Stopped { .. })))
    {
        return Some(i);
    }
    (!reports.is_empty()).then_some(0)
}
