//! Deterministic multi-worker LP race over [`milp_core::exec::Execution`] and
//! [`FrozenProblem`], sharing immutable `Arc<SharedLpCore>` with zero matrix, workspace, or
//! `Session` cloning.
//!
//! Roster: `W >= 3` executes `(Dual, Primal, Barrier)`; `W == 2` always executes
//! `(Dual, Barrier)` so both simplex and interior-point methods race deterministically.
//! Workers share an `Arc<AtomicU64>` ceiling lowered by every certified terminal outcome. After
//! the synchronous epoch drains, terminal events (`Certified | Invariant`) are ordered strictly by
//! `(finish_work, kind_rank, WorkerId)` (with `Error::Invariant` ranking ahead of certified
//! outcomes on exact `finish_work` ties) so scheduling-dependent invariant overrides are
//! impossible, worker [`ClockDelta`]s are merged in ascending [`WorkerId`] order with losing work
//! clamped at the winning mark, and the winner's [`WarmEngine`] is moved directly back into the
//! caller's warm state.

use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use milp_core::clock::{
    ChildLimits, ClockDelta, DetClock, FamilyWeights, GlobalClock, RunControl, StopKind, Tallies,
    UnweightedStats, Work,
};
use milp_core::coord::WorkerId;
use milp_core::exec::{self, Execution, WorkerCount, WorkerCtx};
use milp_core::invariant::{self, Origin};

use super::dispatch::{EngineChoice, ExecutedEngine, FrozenProblem, SolveOutcome};
use super::warm::WarmEngine;
use crate::cert::LpOutcome;
use crate::error::{Error, Stage};
use crate::policy::Policy;
use crate::simplex::SimplexWorkspace;

struct SharedRace {
    weights: FamilyWeights,
    child: ChildLimits,
    ceiling: AtomicU64,
    roster: RaceRoster,
    problem: FrozenProblem,
    policy: Policy,
    template_warm: WarmEngine,
}

/// Typed deterministic roster of engines scheduled for a concurrent race.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RaceRoster {
    Single,
    Pair,
    Triple,
}

impl RaceRoster {
    const SINGLE: [EngineChoice; 1] = [EngineChoice::Dual];
    const PAIR: [EngineChoice; 2] = [EngineChoice::Dual, EngineChoice::Barrier];
    const TRIPLE: [EngineChoice; 3] = [
        EngineChoice::Dual,
        EngineChoice::Primal,
        EngineChoice::Barrier,
    ];

    #[must_use]
    pub(super) const fn for_workers(workers: WorkerCount) -> Self {
        if workers.get() >= 3 {
            Self::Triple
        } else if workers.get() >= 2 {
            Self::Pair
        } else {
            Self::Single
        }
    }

    #[must_use]
    pub(super) const fn as_slice(self) -> &'static [EngineChoice] {
        match self {
            Self::Single => &Self::SINGLE,
            Self::Pair => &Self::PAIR,
            Self::Triple => &Self::TRIPLE,
        }
    }
}

/// Selected terminal event after deterministic ordering across worker reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TerminalPick {
    Certified(usize),
    Invariant(usize),
}

pub(super) struct WorkerReport {
    pub(super) worker: WorkerId,
    pub(super) finish_work: u64,
    pub(super) delta: ClockDelta,
    pub(super) tallies: Tallies,
    pub(super) engine: Option<ExecutedEngine>,
    pub(super) result: Result<LpOutcome, Error>,
    pub(super) warm: WarmEngine,
}

impl WorkerReport {
    /// Maps executor infrastructure failures to non-recoverable [`Error::Invariant`] so they can
    /// never be swallowed as recoverable numerical failures.
    pub(super) fn map_exec_error(err: &exec::Error) -> Error {
        let msg = match err {
            exec::Error::WorkerPanicked { .. } => "concurrent worker panicked",
            exec::Error::PoolShutDown => "concurrent thread pool is shut down",
            exec::Error::DuplicateSolve { .. } => {
                "concurrent epoch submitted with duplicate solve id"
            }
            exec::Error::Cancelled { .. } => "concurrent epoch cancelled",
            exec::Error::InvalidWorkerCount { .. } => "invalid concurrent worker count",
            exec::Error::InvalidNamePrefix => "invalid worker thread name prefix",
            exec::Error::InvalidStackSize => "invalid worker thread stack size",
            exec::Error::SpawnFailed { .. } => "failed to spawn concurrent worker thread",
            _ => "unexpected concurrent executor error",
        };
        Error::Invariant(Box::new(invariant::Error::new(Origin::Simplex, msg)))
    }

    /// Executes a deterministic concurrent race, installing the winning [`WarmEngine`] directly
    /// back into `warm`.
    /// # Errors
    /// Returns [`Error`] if epoch execution fails or an unrecoverable/invariant error occurs.
    pub(super) fn solve_concurrent(
        problem: FrozenProblem,
        warm: &mut WarmEngine,
        ws: &mut SimplexWorkspace,
        policy: &Policy,
        exec: &Execution,
        control: &mut RunControl<'_>,
    ) -> Result<SolveOutcome, Error> {
        if let Some(stop) = control.check_stop() {
            return Ok(SolveOutcome::new(
                LpOutcome::stopped(stop, None, None),
                ExecutedEngine::Dual,
            ));
        }
        let roster = RaceRoster::for_workers(exec.workers());
        let choices = roster.as_slice();
        if choices.len() <= 1 {
            let Some(&choice) = choices.first() else {
                return Err(Error::DimensionMismatch);
            };
            return problem
                .as_refs()
                .run_choice(choice, warm, ws, policy, control);
        }

        let roster_u16 = u16::try_from(choices.len()).map_err(|_| Error::DimensionMismatch)?;
        let capped = WorkerCount::new(roster_u16).map_err(|_| Error::DimensionMismatch)?;
        let sub_exec = exec.sub_executor(capped);
        let solve_id = sub_exec.next_solve_id();
        let weights = control.clock().weights();
        let child = control.child_limits()?;
        let cancel = child.cancel().cloned();
        let shared = Arc::new(SharedRace {
            weights,
            child,
            ceiling: AtomicU64::new(u64::MAX),
            roster,
            problem,
            policy: *policy,
            template_warm: warm.clone(),
        });

        let reports =
            match sub_exec.execute_epoch_with(solve_id, cancel.as_ref(), shared, |ctx, race| {
                Self::run_worker(ctx, race)
            }) {
                Ok(reports) => reports,
                Err(exec::Error::Cancelled { .. }) => {
                    return Ok(SolveOutcome::new(
                        LpOutcome::stopped(StopKind::Cancelled, None, None),
                        ExecutedEngine::Dual,
                    ));
                }
                Err(err) => return Err(Self::map_exec_error(&err)),
            };

        Self::reduce_reports(warm, reports, weights, control)
    }

    fn run_worker(ctx: WorkerCtx, race: &SharedRace) -> Self {
        let worker = ctx.worker();
        let mut warm = race.template_warm.clone();
        let Some(&choice) = race.roster.as_slice().get(worker.index()) else {
            return Self {
                worker,
                finish_work: 0,
                delta: ClockDelta::zero(worker),
                tallies: Tallies::default(),
                engine: None,
                result: Err(Error::DimensionMismatch),
                warm,
            };
        };
        let mut ws = SimplexWorkspace::new();
        let mut clock = match race.child.cancel() {
            Some(tok) => DetClock::with_cancel(worker, race.weights, tok.clone()),
            None => DetClock::new(worker, race.weights),
        };
        let mut control =
            RunControl::from_child(&mut clock, &race.child).with_ceiling(&race.ceiling);
        let run_res = race.problem.as_refs().run_choice(
            choice,
            &mut warm,
            &mut ws,
            &race.policy,
            &mut control,
        );
        let (engine, result) = match run_res {
            Ok(so) => (Some(so.engine), Ok(so.outcome)),
            Err(err) => (None, Err(err)),
        };
        let finish_work = control.clock().now().get();
        if matches!(&result, Ok(outcome) if outcome.is_certified_terminal()) {
            // Store finish_work + 1 because RunControl stops on `now >= cap`; using `finish_work`
            // would race with a sibling worker tying at exactly `finish_work`.
            let _ = race
                .ceiling
                .fetch_min(finish_work.saturating_add(1), Ordering::Release);
        }
        let tallies = control.into_tallies();
        let delta = clock.take_delta();
        Self {
            worker,
            finish_work,
            delta,
            tallies,
            engine,
            result,
            warm,
        }
    }

    /// Absorbs merged clock stats and work consistently across both `DetClock` and
    /// `RunControl::tallies`, merging only non-clock counters from `merged_tallies`.
    pub(super) fn absorb_merged_work(
        control: &mut RunControl<'_>,
        global: &GlobalClock,
        merged_tallies: &Tallies,
    ) {
        let delta = ClockDelta::new(
            control.clock().worker(),
            *global.stats(),
            global.level_work(),
        );
        control.absorb_delta(delta);
        let tallies = control.tallies_mut();
        tallies.iterations = tallies.iterations.saturating_add(merged_tallies.iterations);
        tallies.refactorizations = tallies
            .refactorizations
            .saturating_add(merged_tallies.refactorizations);
        tallies.exact_solves = tallies
            .exact_solves
            .saturating_add(merged_tallies.exact_solves);
    }

    pub(super) fn reduce_reports(
        warm: &mut WarmEngine,
        mut reports: Vec<Self>,
        weights: FamilyWeights,
        control: &mut RunControl<'_>,
    ) -> Result<SolveOutcome, Error> {
        reports.sort_by_key(|r| r.worker);

        // Order terminal events (`Certified | Invariant`) strictly by
        // `(finish_work, kind_rank, worker)` with `Error::Invariant` (0) ahead of certified
        // outcomes (1) on exact `finish_work` ties so scheduling-dependent invariant overrides
        // are impossible.
        let pick = reports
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
            .map(|(idx, r)| {
                if matches!(r.result, Err(Error::Invariant(_))) {
                    TerminalPick::Invariant(idx)
                } else {
                    TerminalPick::Certified(idx)
                }
            });

        let win_work = pick
            .and_then(|p| match p {
                TerminalPick::Certified(i) | TerminalPick::Invariant(i) => reports.get(i),
            })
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

        if let Some(TerminalPick::Invariant(inv_idx)) = pick {
            let merged = reports.get(inv_idx).map(|r| r.tallies).unwrap_or_default();
            Self::absorb_merged_work(control, &global, &merged);
            let failed = reports
                .into_iter()
                .nth(inv_idx)
                .ok_or(Error::NumericalFailure {
                    stage: Stage::Solve,
                })?;
            return Err(match failed.result {
                Err(err) => err,
                Ok(_) => Error::NumericalFailure {
                    stage: Stage::Solve,
                },
            });
        }

        if let Some(TerminalPick::Certified(idx)) = pick {
            let winner = reports
                .into_iter()
                .nth(idx)
                .ok_or(Error::NumericalFailure {
                    stage: Stage::Solve,
                })?;
            Self::absorb_merged_work(control, &global, &winner.tallies);
            warm.replace_with(winner.warm);
            let outcome = winner.result?;
            return Ok(SolveOutcome::new(
                outcome,
                winner.engine.unwrap_or(ExecutedEngine::Dual),
            ));
        }

        let mut merged = Tallies::default();
        for report in &reports {
            merged.merge(&report.tallies);
        }
        Self::absorb_merged_work(control, &global, &merged);

        let chosen_idx = Self::select_fallback_index(&reports).ok_or(Error::NumericalFailure {
            stage: Stage::Solve,
        })?;
        let chosen = reports
            .into_iter()
            .nth(chosen_idx)
            .ok_or(Error::NumericalFailure {
                stage: Stage::Solve,
            })?;
        warm.replace_with(chosen.warm);
        let outcome = chosen.result?;
        Ok(SolveOutcome::new(
            outcome,
            chosen.engine.unwrap_or(ExecutedEngine::Dual),
        ))
    }

    fn select_fallback_index(reports: &[Self]) -> Option<usize> {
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
        if let Some(i) = reports.iter().position(|r| {
            matches!(r.result, Ok(LpOutcome::Stopped { kind, .. }) if kind != StopKind::RaceCeiling)
        }) {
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
}
