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
    ClockDelta, CounterFamily, DetClock, FamilyWeights, GlobalClock, Ops, UnweightedStats, Work,
};
use milp_core::coord::WorkerId;
use milp_core::exec::{Execution, WorkerCount};

use super::barrier_run::solve_with_barrier;
use super::dispatch::{EngineChoice, LpProfile, SimplexEngine};
use super::{LpOutcome, Session};
use crate::simplex::{EdgeWeightEngine, EngineState};
use crate::types::{Col, Error, Position, RunControl, RunLimits, Stage, StopKind, Tallies};

/// Worker state snapshot returned to the parent session so warm basis and edge weights persist.
struct WorkerWarmState {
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

struct WorkerReport {
    worker: WorkerId,
    finish_work: u64,
    delta: ClockDelta,
    tallies: Tallies,
    result: Result<LpOutcome, Error>,
    warm: Option<WorkerWarmState>,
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
    let limits = control.limits();
    let cancel = control.clock().cancel_token().cloned();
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

fn reduce_reports(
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
            let capped = Work::new(r.delta.work().get().min(cap));
            let stats = if r.delta.work().get() <= cap {
                *r.delta.stats()
            } else {
                UnweightedStats::ZERO
            };
            ClockDelta::new(r.worker, stats, capped)
        }
        None => r.delta,
    });
    global.merge_deltas(deltas);

    // Internal invariant violations must never be masked by a sibling worker.
    if let Some(inv_idx) = reports
        .iter()
        .position(|r| matches!(r.result, Err(Error::Invariant(_))))
    {
        let mut merged = Tallies::default();
        for report in &reports {
            merged.merge(&report.tallies);
        }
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
