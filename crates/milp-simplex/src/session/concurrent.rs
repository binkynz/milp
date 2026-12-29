//! Deterministic multi-worker LP race over [`milp_core::exec::Execution`] and
//! [`Session::fork`], sharing immutable `Arc<SharedLpCore>` with zero matrix cloning.
//!
//! Roster: `W >= 3` executes `(Dual, Primal, Barrier)`; `W == 2` executes `(Dual, Barrier)` on
//! large/wide or large/dense structural profiles and `(Dual, Primal)` otherwise.
//! Workers share an `Arc<AtomicU64>` ceiling lowered by every certified terminal outcome. After
//! the synchronous epoch drains, terminal events (`Certified | Invariant`) are ordered strictly by
//! `(finish_work, kind_rank, WorkerId)` (with `Error::Invariant` ranking ahead of certified
//! outcomes on exact `finish_work` ties) so scheduling-dependent invariant overrides are
//! impossible, worker
//! [`ClockDelta`]s are merged in ascending [`WorkerId`] order with losing work clamped at the
//! winning mark, and the winner's [`WarmEngine`] is installed back into the parent session.

use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use milp_core::clock::{
    ClockDelta, CounterFamily, DetClock, FamilyWeights, GlobalClock, UnweightedStats, Work,
};
use milp_core::coord::WorkerId;
use milp_core::exec::{Execution, WorkerCount};

use super::dispatch::{EngineChoice, LpProfile, SimplexEngine};
use super::warm::WarmEngine;
use super::{LpOutcome, Session};
use crate::types::{ChildLimits, Error, RunControl, Stage, StopKind, Tallies};

struct RaceConfig<'a> {
    weights: FamilyWeights,
    child: &'a ChildLimits,
    ceiling: &'a AtomicU64,
}

pub(super) struct WorkerReport {
    pub(super) worker: WorkerId,
    pub(super) finish_work: u64,
    pub(super) delta: ClockDelta,
    pub(super) tallies: Tallies,
    pub(super) result: Result<LpOutcome, Error>,
    pub(super) warm: Option<WarmEngine>,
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

/// Executes a deterministic concurrent race, installing the winning [`WarmEngine`] directly back
/// into `session`.
/// # Errors
/// Returns [`Error`] if epoch execution fails or an unrecoverable/invariant error occurs.
pub(super) fn solve_concurrent(
    session: &mut Session,
    exec: &Execution,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    if let Some(stop) = control.check_stop() {
        return Ok(LpOutcome::stopped(stop, None, None));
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
    let child = control.child_limits()?;
    let cancel = child.cancel().cloned();
    let roster = Arc::new(roster);
    let template = Arc::new(session.fork());

    let reports = match sub_exec.execute_epoch(solve_id, cancel.as_ref(), {
        let ceiling = Arc::clone(&ceiling);
        let roster = Arc::clone(&roster);
        let template = Arc::clone(&template);
        let child = child.clone();
        move |worker| {
            let cfg = RaceConfig {
                weights,
                child: &child,
                ceiling: &ceiling,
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
            return Ok(LpOutcome::stopped(StopKind::Cancelled, None, None));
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
        EngineChoice::Barrier => session.solve_with_barrier(control),
    }
}

fn run_worker(
    worker: WorkerId,
    choice: EngineChoice,
    template: &Session,
    cfg: &RaceConfig<'_>,
) -> WorkerReport {
    let mut clock = match cfg.child.cancel() {
        Some(tok) => DetClock::with_cancel(worker, cfg.weights, tok.clone()),
        None => DetClock::new(worker, cfg.weights),
    };
    let mut control = RunControl::from_child(&mut clock, cfg.child).with_ceiling(cfg.ceiling);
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
    WorkerReport {
        worker,
        finish_work,
        delta,
        tallies,
        result,
        warm: Some(forked.warm),
    }
}

fn charge_merged_work(control: &mut RunControl<'_>, merged_work: Work, merged_tallies: &Tallies) {
    let base_tallies = *control.tallies();
    let _ = control.charge_work(CounterFamily::Engine, merged_work);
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

    // Order terminal events (`Certified | Invariant`) strictly by
    // `(finish_work, kind_rank, worker)` with `Error::Invariant` (0) ahead of certified outcomes
    // (1) on exact `finish_work` ties so scheduling-dependent invariant overrides are impossible.
    let first_terminal = reports
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            matches!(&r.result, Ok(outcome) if outcome.is_certified_terminal())
                || matches!(&r.result, Err(Error::Invariant(_)))
        })
        .min_by_key(|(_, r)| {
            let kind_rank = u8::from(!matches!(r.result, Err(Error::Invariant(_))));
            (r.finish_work, kind_rank, r.worker)
        })
        .map(|(idx, _)| idx);

    let winner_idx = first_terminal.filter(|&idx| {
        reports
            .get(idx)
            .is_some_and(|r| matches!(&r.result, Ok(o) if o.is_certified_terminal()))
    });
    let inv_idx = first_terminal.filter(|&idx| {
        reports
            .get(idx)
            .is_some_and(|r| matches!(r.result, Err(Error::Invariant(_))))
    });
    let win_work = first_terminal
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
                }) | Err(Error::LimitReached(StopKind::RaceCeiling))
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

    if let Some(inv_idx) = inv_idx {
        let mut merged = reports.get(inv_idx).map(|r| r.tallies).unwrap_or_default();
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
            session.warm.replace_with(warm);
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
        session.warm.replace_with(warm);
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
