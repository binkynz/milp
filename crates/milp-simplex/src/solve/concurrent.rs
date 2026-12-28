//! Deterministic multi-worker concurrent LP race over [`milp_core::exec::Execution`].
//!
//! All workers share immutable `Arc<Model>` and `Arc<Scaling>` (zero matrix cloning!).
//! Roster selection depends solely on worker count `W` and model aspect ratio:
//! - `W >= 2`: `(Dual, Primal)`
//! - `W >= 6`: `+ Barrier`
//! - `W >= 10` and `max(m, n) >= 16 * min(m, n)`: `+ Sifting`
//!
//! A shared `Arc<AtomicU64>` ceiling (initialized to `u64::MAX`) lets every worker stop
//! deterministically once `clock.now().get() > ceiling.load(Ordering::Relaxed)`. Each
//! certified terminal worker lowers the ceiling via `fetch_min(finish_work, Relaxed)`.
//! After the synchronous epoch drains, the certified winner with minimum
//! `(finish_work, WorkerId)` is chosen, and all worker [`ClockDelta`]s are merged
//! deterministically in ascending [`WorkerId`] order with losing work capped at the
//! winning work mark so OS scheduling jitter never perturbs merged work totals.

use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use milp_core::clock::{
    BudgetCap, CancelToken, ClockDelta, DetClock, FamilyWeights, GlobalClock, StopCap,
    UnweightedStats, Work,
};
use milp_core::coord::WorkerId;
use milp_core::exec::{Execution, WorkerCount};

use super::recovery::{RecoveryStart, recover_warm};
use super::{EngineCheckpoint, WarmContext, certify, run_engine};
use crate::counter::{RunControl, StopKind, Tallies};
use crate::engine::bound::{BoundOverlay, ScaledLp, WorkingView};
use crate::engine::scale::Scaling;
use crate::engine::state::{EngineState, Iterate, ScaledCosts, SimplexWorkspace};
use crate::error::{Error, Stage};
use crate::model::Model;
use crate::outcome::LpOutcome;
use crate::policy::{EngineKind, SimplexPolicy};

/// Minimum worker count adding the barrier + crossover engine to the roster.
const BARRIER_MIN_WORKERS: u16 = 6;
/// Minimum worker count adding active-column-mask sifting on wide models.
const SIFTING_MIN_WORKERS: u16 = 10;
/// Aspect ratio threshold `n >= 16 * m` enabling concurrent sifting.
const SIFTING_ASPECT_RATIO: usize = 16;

/// Cooperative limits shared across all concurrent workers.
#[derive(Clone, Copy)]
struct RaceLimits {
    stop_cap: Option<StopCap>,
    budget_cap: Option<BudgetCap>,
    iter_limit: Option<u64>,
}

/// Shared immutable configuration passed into every concurrent worker (`8` fields).
struct RaceConfig<'a> {
    model: &'a Model,
    overlay: Option<&'a BoundOverlay>,
    scaling: &'a Scaling,
    lp: &'a ScaledLp,
    policy: SimplexPolicy,
    weights: FamilyWeights,
    ceiling: &'a AtomicU64,
    limits: RaceLimits,
}

/// Result emitted by a single concurrent worker before canonical reduction.
struct WorkerReport {
    worker: WorkerId,
    finish_work: u64,
    delta: ClockDelta,
    tallies: Tallies,
    result: Result<LpOutcome, Error>,
    checkpoint: Option<EngineCheckpoint>,
}

/// Builds the deterministic concurrent engine roster for `(workers, model)`.
pub(super) fn worker_roster(workers: WorkerCount, model: &Model) -> Vec<EngineKind> {
    let w = workers.get();
    let mut roster = Vec::new();
    if w >= 2 {
        roster.push(EngineKind::Dual);
        roster.push(EngineKind::Primal);
    } else {
        roster.push(EngineKind::Dual);
        return roster;
    }
    if w >= BARRIER_MIN_WORKERS {
        roster.push(EngineKind::Barrier);
    }
    let m = model.row_count().max(1);
    let n = model.var_count();
    if w >= SIFTING_MIN_WORKERS && n >= m.saturating_mul(SIFTING_ASPECT_RATIO) {
        roster.push(EngineKind::Sifting);
    }
    roster
}

/// Immutable problem data shared by reference across concurrent workers.
#[derive(Clone, Copy)]
pub(super) struct RaceInput<'a> {
    pub(super) model: &'a Arc<Model>,
    pub(super) overlay: Option<&'a Arc<BoundOverlay>>,
    pub(super) scaling: &'a Arc<Scaling>,
    pub(super) lp: &'a Arc<ScaledLp>,
}

/// Runs a deterministic concurrent LP race sharing immutable `Arc<Model>`, optional
/// `Arc<BoundOverlay>`, `Arc<Scaling>`, and `Arc<ScaledLp>`, returning the chosen outcome
/// and best [`EngineCheckpoint`] for downstream post-presolve recovery.
pub(super) fn solve_concurrent_with_checkpoint(
    input: RaceInput<'_>,
    policy: SimplexPolicy,
    exec: &Execution,
    control: &mut RunControl<'_>,
) -> Result<(Result<LpOutcome, Error>, Option<EngineCheckpoint>), Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok((Ok(LpOutcome::Stopped(stop)), None));
    }
    let model = input.model;
    let overlay = input.overlay;
    let scaling = input.scaling;
    let lp = input.lp;
    let roster = worker_roster(exec.workers(), model);
    if roster.len() <= 1 {
        let view = match overlay {
            Some(bounds) => WorkingView::from_bounds(model, bounds),
            None => WorkingView::from_model(model),
        };
        let (res, cp) = super::run_single_cold_with_checkpoint(
            view,
            scaling,
            lp,
            policy,
            EngineKind::Dual,
            control,
        )?;
        return Ok((res, Some(cp)));
    }

    let roster_len = u16::try_from(roster.len()).map_err(|_| Error::CapacityExceeded {
        kind: crate::error::TableKind::IndexTable,
        count: roster.len(),
        max: u32::from(u16::MAX),
    })?;
    let capped_workers = WorkerCount::new(roster_len).unwrap_or(WorkerCount::ONE);
    let sub_exec = exec.sub_executor(capped_workers);
    let solve_id = sub_exec.next_solve_id();
    let ceiling = Arc::new(AtomicU64::new(u64::MAX));
    let weights = control.weights();
    let cancels = Arc::new(control.cloned_cancels());
    let stop_cap = control.remaining_stop();
    let budget_cap = control.remaining_budget();
    let iter_limit = control.remaining_iterations();
    let roster = Arc::new(roster);
    let epoch_cancel = match cancels.as_slice() {
        [] => None,
        [single] => Some(single.clone()),
        _ => {
            let tokens = Arc::clone(&cancels);
            Some(CancelToken::with_hook(move || {
                tokens.iter().any(CancelToken::is_cancelled)
            }))
        }
    };

    let reports = sub_exec
        .execute_epoch(solve_id, epoch_cancel.as_ref(), {
            let model = Arc::clone(model);
            let overlay = overlay.map(Arc::clone);
            let scaling = Arc::clone(scaling);
            let lp = Arc::clone(lp);
            let ceiling = Arc::clone(&ceiling);
            let cancels = Arc::clone(&cancels);
            let roster = Arc::clone(&roster);
            move |worker| {
                let engine = roster
                    .get(worker.index())
                    .copied()
                    .unwrap_or(EngineKind::Dual);
                let cfg = RaceConfig {
                    model: &model,
                    overlay: overlay.as_deref(),
                    scaling: &scaling,
                    lp: &lp,
                    policy,
                    weights,
                    ceiling: &ceiling,
                    limits: RaceLimits {
                        stop_cap,
                        budget_cap,
                        iter_limit,
                    },
                };
                run_worker(worker, engine, &cfg, &cancels)
            }
        })
        .map_err(|_| Error::NumericalFailure {
            stage: Stage::ConcurrentExec,
        })?;

    reduce_reports(reports, weights, control)
}

/// Runs a deterministic concurrent LP race discarding the worker checkpoint.
pub(super) fn solve_concurrent(
    input: RaceInput<'_>,
    policy: SimplexPolicy,
    exec: &Execution,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    solve_concurrent_with_checkpoint(input, policy, exec, control)?.0
}

fn run_worker(
    worker: WorkerId,
    engine: EngineKind,
    cfg: &RaceConfig<'_>,
    cancels: &[CancelToken],
) -> WorkerReport {
    let mut clock = DetClock::new(worker, cfg.weights);
    let mut control = RunControl::new(&mut clock).with_work_ceiling(cfg.ceiling);
    for tok in cancels {
        control = control.with_cancel(tok);
    }
    if let Some(cap) = cfg.limits.stop_cap {
        control = control.with_stop(cap);
    }
    if let Some(cap) = cfg.limits.budget_cap {
        control = control.with_budget(cap);
    }
    if let Some(limit) = cfg.limits.iter_limit {
        control = control.with_iteration_limit(Some(limit));
    }

    let (result, checkpoint) = run_worker_solve(cfg, engine, &mut control);
    let finish_work = control.elapsed().get();
    if matches!(&result, Ok(outcome) if outcome.is_certified_terminal()) {
        let _ = cfg.ceiling.fetch_min(finish_work, Ordering::Relaxed);
    }
    let tallies = control.finish();
    let delta = clock.take_delta();
    WorkerReport {
        worker,
        finish_work,
        delta,
        tallies,
        result,
        checkpoint,
    }
}

fn run_worker_solve(
    cfg: &RaceConfig<'_>,
    engine: EngineKind,
    control: &mut RunControl<'_>,
) -> (Result<LpOutcome, Error>, Option<EngineCheckpoint>) {
    let view = match cfg.overlay {
        Some(bounds) => WorkingView::from_bounds(cfg.model, bounds),
        None => WorkingView::from_model(cfg.model),
    };
    let mut workspace = match SimplexWorkspace::for_model(cfg.model) {
        Ok(ws) => ws,
        Err(err) => return (Err(err), None),
    };
    let mut cp = match (|| -> Result<EngineCheckpoint, Error> {
        let costs = ScaledCosts::from_model(cfg.model, cfg.scaling)?;
        let basis = super::initial_cold_basis(view, cfg.lp, &cfg.policy, engine, control)?;
        let iterate = Iterate::initialize(view, cfg.scaling, basis.partition(), &costs)?;
        Ok(EngineCheckpoint {
            state: EngineState { basis, iterate },
            costs,
        })
    })() {
        Ok(cp) => cp,
        Err(err) => return (Err(err), None),
    };

    let result = (|| -> Result<LpOutcome, Error> {
        let ctx = WarmContext {
            view,
            scaling: cfg.scaling,
            lp: cfg.lp,
            policy: &cfg.policy,
        };
        let phase = run_engine(engine, ctx, &mut cp, &mut workspace, control)?;
        match certify::certify_phase_outcome(
            view,
            cfg.scaling,
            &cp.state.basis,
            &cp.state.iterate,
            phase,
            control,
        )? {
            certify::PhaseResolution::Done(outcome) => Ok(outcome),
            certify::PhaseResolution::ExactOverflow => Err(Error::ExactOverflow),
            certify::PhaseResolution::DualInfeasibleUncertified => recover_warm(
                ctx,
                RecoveryStart::dual_infeasible(engine),
                &mut cp,
                &mut workspace,
                control,
            ),
            certify::PhaseResolution::OptimalCertFailed => recover_warm(
                ctx,
                RecoveryStart::optimal_cert_failure(engine),
                &mut cp,
                &mut workspace,
                control,
            ),
            certify::PhaseResolution::Retry => recover_warm(
                ctx,
                RecoveryStart::breakdown(engine),
                &mut cp,
                &mut workspace,
                control,
            ),
        }
    })();
    (result, Some(cp))
}

fn reduce_reports(
    mut reports: Vec<WorkerReport>,
    weights: FamilyWeights,
    control: &mut RunControl<'_>,
) -> Result<(Result<LpOutcome, Error>, Option<EngineCheckpoint>), Error> {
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
    control.charge(global.level_work());

    // Internal invariant violations must never be masked by a certified sibling worker.
    if let Some(inv_idx) = reports
        .iter()
        .position(|r| matches!(r.result, Err(Error::Invariant(_))))
    {
        for report in &reports {
            control.merge_tallies(&report.tallies);
        }
        let mut iter = reports.into_iter();
        let failed = iter.nth(inv_idx).ok_or(Error::NumericalFailure {
            stage: Stage::ConcurrentExec,
        })?;
        return Ok((failed.result, failed.checkpoint));
    }

    if let Some(idx) = winner_idx {
        let mut iter = reports.into_iter();
        let winner = iter.nth(idx).ok_or(Error::NumericalFailure {
            stage: Stage::ConcurrentExec,
        })?;
        control.merge_tallies(&winner.tallies);
        return Ok((winner.result, winner.checkpoint));
    }

    for report in &reports {
        control.merge_tallies(&report.tallies);
    }
    let mut saw_cancelled = false;
    let mut first_stopped: Option<StopKind> = None;
    let mut first_err: Option<Error> = None;
    let mut dual_inf_cp: Option<EngineCheckpoint> = None;
    let mut other_ok: Option<(LpOutcome, Option<EngineCheckpoint>)> = None;
    let mut fallback_cp: Option<EngineCheckpoint> = None;
    for report in reports {
        match report.result {
            Ok(LpOutcome::Stopped(StopKind::Cancelled)) => {
                saw_cancelled = true;
            }
            Ok(LpOutcome::Stopped(stop)) => {
                if first_stopped.is_none() {
                    first_stopped = Some(stop);
                }
            }
            Ok(LpOutcome::DualInfeasible) => {
                if dual_inf_cp.is_none() {
                    dual_inf_cp = report.checkpoint;
                }
            }
            Ok(other) => {
                if other_ok.is_none() {
                    other_ok = Some((other, report.checkpoint));
                }
            }
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
                if fallback_cp.is_none() {
                    fallback_cp = report.checkpoint;
                }
            }
        }
    }
    let ctrl_stop = control.stop_reason();
    if saw_cancelled || matches!(ctrl_stop, Some(StopKind::Cancelled)) {
        return Ok((Ok(LpOutcome::Stopped(StopKind::Cancelled)), None));
    }
    if let Some(err) = first_err {
        return Ok((Err(err), fallback_cp));
    }
    if let Some(stop) = ctrl_stop {
        return Ok((Ok(LpOutcome::Stopped(stop)), None));
    }
    if let Some(stop) = first_stopped {
        return Ok((Ok(LpOutcome::Stopped(stop)), None));
    }
    if let Some(cp) = dual_inf_cp {
        return Ok((Ok(LpOutcome::DualInfeasible), Some(cp)));
    }
    if let Some((other, cp)) = other_ok {
        return Ok((Ok(other), cp));
    }
    Ok((
        Err(Error::NumericalFailure {
            stage: Stage::ConcurrentExec,
        }),
        fallback_cp,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduce_reports_preserves_first_worker_error_and_checkpoint() {
        let weights = FamilyWeights::default();
        let mut clock = DetClock::new(WorkerId::new(0), weights);
        let mut control = RunControl::new(&mut clock);
        let reports = vec![
            WorkerReport {
                worker: WorkerId::new(1),
                finish_work: 5,
                delta: ClockDelta::new(WorkerId::new(1), UnweightedStats::ZERO, Work::new(5)),
                tallies: Tallies::default(),
                result: Err(Error::SingularBasis { rank: 0, dim: 1 }),
                checkpoint: None,
            },
            WorkerReport {
                worker: WorkerId::new(0),
                finish_work: 3,
                delta: ClockDelta::new(WorkerId::new(0), UnweightedStats::ZERO, Work::new(3)),
                tallies: Tallies::default(),
                result: Err(Error::ExactOverflow),
                checkpoint: None,
            },
        ];
        let (res, _) = reduce_reports(reports, weights, &mut control).expect("reduce");
        assert_eq!(res, Err(Error::ExactOverflow));
    }

    #[test]
    fn reduce_reports_propagates_worker_error_over_non_cancel_stop_and_dual_infeasible() {
        let weights = FamilyWeights::default();
        for other in [
            LpOutcome::DualInfeasible,
            LpOutcome::Stopped(StopKind::WorkLimit),
            LpOutcome::Stopped(StopKind::BudgetLimit),
            LpOutcome::Stopped(StopKind::IterationLimit),
        ] {
            let mut clock = DetClock::new(WorkerId::new(0), weights);
            let mut control = RunControl::new(&mut clock);
            let reports = vec![
                WorkerReport {
                    worker: WorkerId::new(0),
                    finish_work: 2,
                    delta: ClockDelta::new(WorkerId::new(0), UnweightedStats::ZERO, Work::new(2)),
                    tallies: Tallies::default(),
                    result: Ok(other),
                    checkpoint: None,
                },
                WorkerReport {
                    worker: WorkerId::new(1),
                    finish_work: 3,
                    delta: ClockDelta::new(WorkerId::new(1), UnweightedStats::ZERO, Work::new(3)),
                    tallies: Tallies::default(),
                    result: Err(Error::ExactOverflow),
                    checkpoint: None,
                },
            ];
            let (res, _) = reduce_reports(reports, weights, &mut control).expect("reduce");
            assert_eq!(res, Err(Error::ExactOverflow));
        }

        // Charging global.level_work() trips StopKind::WorkLimit, yet DimensionMismatch still surfaces.
        let mut clock = DetClock::new(WorkerId::new(0), weights);
        let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(1)));
        let reports = vec![WorkerReport {
            worker: WorkerId::new(0),
            finish_work: 5,
            delta: ClockDelta::new(WorkerId::new(0), UnweightedStats::ZERO, Work::new(5)),
            tallies: Tallies::default(),
            result: Err(Error::DimensionMismatch),
            checkpoint: None,
        }];
        let (res, _) = reduce_reports(reports, weights, &mut control).expect("reduce");
        assert_eq!(res, Err(Error::DimensionMismatch));
    }

    #[test]
    fn reduce_reports_prefers_cancelled_over_worker_error() {
        let weights = FamilyWeights::default();
        let mut clock = DetClock::new(WorkerId::new(0), weights);
        let mut control = RunControl::new(&mut clock);
        let reports = vec![
            WorkerReport {
                worker: WorkerId::new(0),
                finish_work: 2,
                delta: ClockDelta::new(WorkerId::new(0), UnweightedStats::ZERO, Work::new(2)),
                tallies: Tallies::default(),
                result: Err(Error::NumericalFailure {
                    stage: Stage::ConcurrentExec,
                }),
                checkpoint: None,
            },
            WorkerReport {
                worker: WorkerId::new(1),
                finish_work: 2,
                delta: ClockDelta::new(WorkerId::new(1), UnweightedStats::ZERO, Work::new(2)),
                tallies: Tallies::default(),
                result: Ok(LpOutcome::Stopped(StopKind::Cancelled)),
                checkpoint: None,
            },
        ];
        let (res, _) = reduce_reports(reports, weights, &mut control).expect("reduce");
        assert!(matches!(res, Ok(LpOutcome::Stopped(StopKind::Cancelled))));
    }

    #[test]
    fn reduce_reports_never_suppresses_worker_invariant_error() {
        use milp_core::domain::{Endpoint, Interval};
        use milp_core::index::IndexVec;
        use milp_exact::value::Value;

        let mut builder = Model::builder();
        let x = builder
            .add_var(
                Interval::new(Endpoint::Finite(0), Endpoint::Finite(1)).expect("iv"),
                1,
            )
            .expect("x");
        let _ = x;
        let model = builder.build().expect("model");
        let cert = crate::cert::OptimalityCertificate::verify(
            &model,
            IndexVec::try_from_iter([Value::ZERO]).expect("p"),
            IndexVec::new(),
        )
        .expect("opt");
        let inv = milp_core::InvariantError::new(
            milp_core::invariant::Origin::Simplex,
            "simulated invariant failure",
        );
        let weights = FamilyWeights::default();
        let mut clock = DetClock::new(WorkerId::new(0), weights);
        let mut control = RunControl::new(&mut clock);
        let reports = vec![
            WorkerReport {
                worker: WorkerId::new(0),
                finish_work: 1,
                delta: ClockDelta::new(WorkerId::new(0), UnweightedStats::ZERO, Work::new(1)),
                tallies: Tallies::default(),
                result: Ok(LpOutcome::Optimal(cert)),
                checkpoint: None,
            },
            WorkerReport {
                worker: WorkerId::new(1),
                finish_work: 2,
                delta: ClockDelta::new(WorkerId::new(1), UnweightedStats::ZERO, Work::new(2)),
                tallies: Tallies::default(),
                result: Err(Error::Invariant(inv)),
                checkpoint: None,
            },
        ];
        let (res, _) = reduce_reports(reports, weights, &mut control).expect("reduce");
        assert!(matches!(res, Err(Error::Invariant(_))));
    }
}
