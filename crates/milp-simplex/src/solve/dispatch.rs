//! Pre-allocation strategy selection before constructing basis, iterate, or workspace.

use milp_core::exec::Execution;

use crate::model::Model;
use crate::policy::{EngineKind, SimplexPolicy, SolveStrategy};

/// Problem dimension `max(m, n)` at which `SolveStrategy::Auto` enables concurrent solving
/// when at least two workers are available.
pub(super) const AUTO_CONCURRENT_DIM: usize = 3_000;

/// Selected execution plan determined strictly before allocating simplex state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DispatchPlan {
    /// Run a single LP engine on the caller's thread.
    Single(EngineKind),
    /// Run a deterministic multi-worker concurrent LP race.
    Concurrent,
}

/// Pre-allocation dispatch selector.
pub(super) struct Dispatcher;

impl Dispatcher {
    /// Selects a [`DispatchPlan`] strictly before allocating basis/iterate/workspace buffers.
    ///
    /// - Explicit `EngineKind` always wins.
    /// - `SolveStrategy::Concurrent` always runs the concurrent race.
    /// - `SolveStrategy::Auto` runs concurrent when `exec.workers().get() >= 2` and
    ///   `max(m, n) >= 3_000`.
    /// - Warm `Session` `Auto` selects `Primal` when `warm_primal_feasible == Some(true)` and
    ///   `Dual` otherwise.
    /// - Cold single-thread `Auto` always selects `Dual` (zero magic Sifting/Barrier cutoffs).
    #[must_use]
    pub(super) fn select(
        model: &Model,
        policy: &SimplexPolicy,
        exec: &Execution,
        warm_primal_feasible: Option<bool>,
    ) -> DispatchPlan {
        match policy.strategy() {
            SolveStrategy::Explicit(kind) => DispatchPlan::Single(kind),
            SolveStrategy::Concurrent => DispatchPlan::Concurrent,
            SolveStrategy::Auto => {
                if let Some(is_primal_feasible) = warm_primal_feasible {
                    return DispatchPlan::Single(if is_primal_feasible {
                        EngineKind::Primal
                    } else {
                        EngineKind::Dual
                    });
                }
                let max_dim = model.row_count().max(model.var_count());
                if exec.workers().get() >= 2 && max_dim >= AUTO_CONCURRENT_DIM {
                    DispatchPlan::Concurrent
                } else {
                    DispatchPlan::Single(EngineKind::Dual)
                }
            }
        }
    }
}
