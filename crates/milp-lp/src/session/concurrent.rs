//! Deterministic multi-worker LP race over [`milp_core::exec::Execution`] and
//! [`Session::fork`], sharing immutable `Arc<SharedLpCore>` with zero matrix cloning.
//!
//! Roster: `W >= 3` executes `(Dual, Primal, Barrier)`; `W == 2` always executes
//! `(Dual, Barrier)` so both simplex and interior-point methods race deterministically.
//! Workers share an `Arc<AtomicU64>` ceiling lowered by every certified terminal outcome. After
//! the synchronous epoch drains, terminal events (`Certified | Invariant`) are ordered strictly by
//! `(finish_work, kind_rank, WorkerId)` (with `Error::Invariant` ranking ahead of certified
//! outcomes on exact `finish_work` ties) so scheduling-dependent invariant overrides are
//! impossible, worker [`ClockDelta`]s are merged in ascending [`WorkerId`] order with losing work
//! clamped at the winning mark, and the winner's [`WarmEngine`] is installed back into the parent
//! session.

use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use milp_core::clock::{
    ChildLimits, ClockDelta, DetClock, FamilyWeights, GlobalClock, RunControl, StopKind, Tallies,
    UnweightedStats, Work,
};
use milp_core::coord::WorkerId;
use milp_core::exec::{self, Execution, WorkerCount, WorkerCtx};
use milp_core::invariant::{self, Origin};

use super::view::ExecutedEngine;
use super::warm::WarmEngine;
use super::{LpOutcome, Session};
use crate::error::{Error, Stage};
use crate::policy::{Method, Policy};

struct SharedRace {
    weights: FamilyWeights,
    child: ChildLimits,
    ceiling: AtomicU64,
    roster: RaceRoster,
    template: Session,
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
    /// back into `session`.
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
        let roster = RaceRoster::for_workers(exec.workers());
        let choices = roster.as_slice();
        if choices.len() <= 1 {
            let Some(&choice) = choices.first() else {
                return Err(Error::DimensionMismatch);
            };
            return Self::run_choice(session, choice, control);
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
            template: session.fork(),
        });

        let reports =
            match sub_exec.execute_epoch_with(solve_id, cancel.as_ref(), shared, |ctx, race| {
                Self::run_worker(ctx, race)
            }) {
                Ok(reports) => reports,
                Err(exec::Error::Cancelled { .. }) => {
                    return Ok(LpOutcome::stopped(StopKind::Cancelled, None, None));
                }
                Err(err) => return Err(Self::map_exec_error(&err)),
            };

        Self::reduce_reports(session, reports, weights, control)
    }

    fn run_choice(
        session: &mut Session,
        choice: EngineChoice,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        match choice {
            EngineChoice::Dual => {
                session.last_stats.engine = Some(ExecutedEngine::Dual);
                session.solve_single(SimplexEngine::Dual, control)
            }
            EngineChoice::Primal => {
                session.last_stats.engine = Some(ExecutedEngine::Primal);
                session.solve_single(SimplexEngine::Primal, control)
            }
            EngineChoice::Barrier => {
                session.last_stats.engine = Some(ExecutedEngine::Barrier);
                session.solve_with_barrier(control)
            }
        }
    }

    fn run_worker(ctx: WorkerCtx, race: &SharedRace) -> Self {
        let worker = ctx.worker();
        let mut forked = race.template.fork();
        let Some(&choice) = race.roster.as_slice().get(worker.index()) else {
            return Self {
                worker,
                finish_work: 0,
                delta: ClockDelta::zero(worker),
                tallies: Tallies::default(),
                engine: None,
                result: Err(Error::DimensionMismatch),
                warm: forked.problem.warm().clone(),
            };
        };
        let mut clock = match race.child.cancel() {
            Some(tok) => DetClock::with_cancel(worker, race.weights, tok.clone()),
            None => DetClock::new(worker, race.weights),
        };
        let mut control =
            RunControl::from_child(&mut clock, &race.child).with_ceiling(&race.ceiling);
        let result = Self::run_choice(&mut forked, choice, &mut control);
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
            engine: forked.last_stats.engine,
            result,
            warm: forked.problem.warm().clone(),
        }
    }

    /// Absorbs merged clock stats and work consistently across both `DetClock` and
    /// `RunControl::tallies`, merging only non-clock counters from `merged_tallies`.
    fn absorb_merged_work(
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
        session: &mut Session,
        mut reports: Vec<Self>,
        weights: FamilyWeights,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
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
            session.last_stats.engine = failed.engine;
            return failed.result;
        }

        if let Some(TerminalPick::Certified(idx)) = pick {
            let winner = reports
                .into_iter()
                .nth(idx)
                .ok_or(Error::NumericalFailure {
                    stage: Stage::Solve,
                })?;
            Self::absorb_merged_work(control, &global, &winner.tallies);
            session.last_stats.engine = winner.engine;
            session.problem.warm_mut().replace_with(winner.warm);
            return winner.result;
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
        session.last_stats.engine = chosen.engine;
        session.problem.warm_mut().replace_with(chosen.warm);
        chosen.result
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
}

/// Continuous matrix-work threshold (`nnz + rows + cols`) enabling automatic concurrent dispatch:
/// `W == 2` always pairs `(Dual, Barrier)` and `W >= 3` runs `(Dual, Primal, Barrier)`.
pub(super) const AUTO_CONCURRENT_WORK: usize = 16_384;

/// Simplex engine variant scheduled by the session dispatcher.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum SimplexEngine {
    /// Two-phase dual simplex.
    Dual,
    /// Two-phase primal simplex.
    Primal,
}

impl SimplexEngine {
    /// Returns the complementary simplex engine variant.
    #[must_use]
    pub(super) const fn alternate(self) -> Self {
        match self {
            Self::Dual => Self::Primal,
            Self::Primal => Self::Dual,
        }
    }
}

/// Engine variant scheduled inside a concurrent race roster.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum EngineChoice {
    /// Two-phase dual simplex.
    Dual,
    /// Two-phase primal simplex.
    Primal,
    /// Interior-point barrier solver with crossover and simplex cleanup.
    Barrier,
}

/// Top-level execution plan chosen for one solve call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum SolvePlan {
    /// Execute a single simplex engine on the caller's thread.
    Single(SimplexEngine),
    /// Execute the interior-point barrier method with crossover and simplex fallback.
    Barrier,
    /// Run a deterministic concurrent race across available workers.
    Concurrent,
}

/// Warm-start primal feasibility hint replacing raw `Option<bool>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StartHint {
    /// Cold start (no loaded basis factor).
    Cold,
    /// Warm basis whose iterate is primal-feasible within tolerance.
    WarmPrimalFeasible,
    /// Warm basis whose iterate is primal-infeasible.
    WarmPrimalInfeasible,
}

/// Lightweight O(1) structural and warm-start summary consumed by [`SolvePlan::select`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LpProfile {
    /// Active constraint row count.
    pub rows: usize,
    /// Structural variable count.
    pub cols: usize,
    /// Active nonzero coefficient count.
    pub nnz: usize,
    /// Warm-start primal feasibility hint.
    pub start_hint: StartHint,
    /// Whether active appended cut rows are present.
    pub has_cuts: bool,
}

impl LpProfile {
    /// Combined matrix work measure (`nnz + rows + cols`) avoiding single-axis dimension cliffs.
    #[must_use]
    pub(super) const fn matrix_work(self) -> usize {
        self.nnz.saturating_add(self.rows).saturating_add(self.cols)
    }
}

impl SolvePlan {
    /// Selects a deterministic [`SolvePlan`] from `profile`, `policy`, and `workers`.
    #[must_use]
    pub(super) const fn select(profile: LpProfile, policy: &Policy, workers: WorkerCount) -> Self {
        match policy.method() {
            Method::Primal => return Self::Single(SimplexEngine::Primal),
            Method::Dual => return Self::Single(SimplexEngine::Dual),
            Method::Auto | Method::Barrier => {}
        }

        match profile.start_hint {
            StartHint::WarmPrimalFeasible => return Self::Single(SimplexEngine::Primal),
            StartHint::WarmPrimalInfeasible => return Self::Single(SimplexEngine::Dual),
            StartHint::Cold => {}
        }

        if matches!(policy.method(), Method::Barrier) {
            return Self::Barrier;
        }

        if workers.get() >= 2
            && !profile.has_cuts
            && matches!(policy.method(), Method::Auto)
            && profile.matrix_work() >= AUTO_CONCURRENT_WORK
        {
            return Self::Concurrent;
        }

        Self::Single(SimplexEngine::Dual)
    }
}
