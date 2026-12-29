//! Rank-6 single-problem LP execution engine: deterministic dispatch, warm-start lifecycle,
//! declarative recovery ladder, barrier-with-crossover runner, and deterministic concurrent race.
//!
//! Strictly acyclic internal DAG: `dispatch -> warm -> recovery -> runner -> concurrent -> engine`.

mod concurrent;
mod dispatch;
mod recovery;
mod runner;
#[cfg(test)]
mod tests;
mod warm;

use milp_core::clock::RunControl;
use milp_core::exec::Execution;

use self::concurrent::WorkerReport;
pub use self::dispatch::ExecutedEngine;
use self::dispatch::SolvePlan;
pub(crate) use self::dispatch::{ActiveRefs, FrozenProblem, SolveOutcome};
pub(crate) use self::warm::{WarmEngine, WarmSnapshot};
use crate::error::Error;
use crate::policy::Policy;
use crate::simplex::SimplexWorkspace;

/// Immutable policy and executor configuration passed to [`Driver::solve`].
#[derive(Clone, Copy)]
pub(crate) struct SolveEnv<'a> {
    /// Solver policy controlling method, tolerances, and scaling.
    pub(crate) policy: &'a Policy,
    /// Execution backend governing worker count.
    pub(crate) exec: &'a Execution,
}

/// Single-problem LP execution entrypoint dispatching deterministically to simplex, barrier, or
/// a concurrent worker race while returning the exact [`ExecutedEngine`] that produced the
/// outcome.
pub(crate) struct Driver;

impl Driver {
    /// Solves `refs` using `warm` and `ws` under `env`, invoking `freeze` lazily only when
    /// deterministic concurrent dispatch is selected.
    /// # Errors
    /// Propagates non-recoverable structural, exact-overflow, or exhausted recovery errors.
    pub(crate) fn solve(
        refs: ActiveRefs<'_>,
        freeze: impl FnOnce() -> FrozenProblem,
        warm: &mut WarmEngine,
        ws: &mut SimplexWorkspace,
        env: SolveEnv<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<SolveOutcome, Error> {
        let hint = warm.start_hint(refs.lp, env.policy.primal_tol());
        match SolvePlan::select(refs.profile(hint), env.policy, env.exec.workers()) {
            SolvePlan::Single(engine) => refs.run_single(warm, ws, env.policy, engine, control),
            SolvePlan::Barrier => refs.run_barrier(warm, ws, env.policy, control),
            SolvePlan::Concurrent => {
                WorkerReport::solve_concurrent(freeze(), warm, ws, env.policy, env.exec, control)
            }
        }
    }
}
