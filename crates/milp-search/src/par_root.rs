//! Deterministic parallel Node 0 portfolio, initial sequential LP gate, and AuxSettlement adoption.

use std::sync::Arc;

use milp_core::{clock, exec, proof};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, session, verify};
use milp_model::policy;

use crate as search;
use crate::branch::{reduced_costs, state};

pub(crate) mod budgets;
mod opening;
mod root_lp;
mod rounds;
mod steering;

/// Bundled inputs calling [`run_opening_stage`] and [`run_rounds_stage`].
pub(crate) struct ParRootRequest<'a> {
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) execution: &'a exec::Execution,
    pub(crate) carried_incumbent: Option<search::IncumbentRecord>,
    pub(crate) exact_held: &'a [number::Rational],
    pub(crate) held_levels: proof::HeldLevels<'a>,
    /// Settled root propagation shared with the steering heuristics and the dive workers.
    pub(crate) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Mutable targets updated during [`run_opening_stage`] and [`run_rounds_stage`].
pub(crate) struct ParRootTargets<'a> {
    pub(crate) primary_lp: &'a mut session::LpSession,
    pub(crate) cut_pool: &'a mut pool::CutPool,
    pub(crate) fixings: &'a mut reduced_costs::GlobalFixingTable,
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) det_clock: &'a mut clock::DetClock,
    pub(crate) delta: &'a mut metrics::MetricsDelta,
    pub(crate) heur_scheduler: &'a mut scheduler::HeurScheduler,
    pub(crate) heur_delta: &'a mut scheduler::SchedulerDelta,
    pub(crate) observer: &'a mut dyn search::SearchObserver,
}

/// Cut/branch transition payload carried inside [`ParRootOutcome::ContinueToCuts`].
pub(crate) struct ParRootContinuation {
    pub(crate) primals: Option<Vec<f64>>,
    pub(crate) steering_primals: Option<Vec<f64>>,
    pub(crate) basis: Option<basis::BasisState>,
    pub(crate) safe_bound: Option<number::Rational>,
    pub(crate) reduced_costs: Option<verify::RawReducedCostBundle>,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    pub(crate) candidate_ray: Option<proof::Ray>,
}

/// Outcome of the initial root LP + parallel root portfolio phase prior to root cuts.
pub(crate) enum ParRootOutcome {
    /// Root relaxation settled infeasible.
    Infeasible,
    /// Root relaxation proved unbounded with an optional verified recession ray, incumbent, and
    /// fallback continuation if original-space unbounded certification is deferred.
    Unbounded {
        ray: Option<proof::Ray>,
        incumbent: Option<search::IncumbentRecord>,
        continuation: Box<ParRootContinuation>,
    },
    /// Cut/branch transition ready with accumulated bounds, primals, warm basis, and cuts.
    ContinueToCuts(Box<ParRootContinuation>),
    /// Work limit or external cancellation stopped Node 0 early.
    Stopped {
        reason: clock::StopReason,
        best_dual_bound: Option<number::Rational>,
        incumbent: Option<search::IncumbentRecord>,
        candidate_ray: Option<proof::Ray>,
    },
}

/// Best results of the root so far, threaded through the opening LP and the parallel rounds.
#[derive(Default)]
struct ParRootState {
    /// Shared with the workers of a round, which read it while the round is being merged.
    best_incumbent: Option<Arc<search::IncumbentRecord>>,
    best_safe_bound: Option<number::Rational>,
    best_basis: Option<basis::BasisState>,
    settled_primals: Option<Vec<f64>>,
    steering_primals: Option<Vec<f64>>,
    last_lp_outcome: Option<session::LpOutcome>,
    best_reduced_costs: Option<verify::RawReducedCostBundle>,
    candidate_ray: Option<proof::Ray>,
}

impl ParRootState {
    fn incumbent_objective(&self) -> Option<&number::Rational> {
        self.best_incumbent.as_ref().map(|inc| &inc.point.objective)
    }

    /// Replaces the incumbent, extending the attribution lineage of the one it succeeds.
    fn adopt_incumbent(&mut self, rec: search::IncumbentRecord) {
        let rec = rec.succeeding(self.best_incumbent.as_deref());
        self.best_incumbent = Some(Arc::new(rec));
    }

    fn is_lp_settled(&self) -> bool {
        self.last_lp_outcome
            .as_ref()
            .is_some_and(root_lp::is_settled)
    }

    fn stopped(self, reason: clock::StopReason) -> ParRootOutcome {
        ParRootOutcome::Stopped {
            reason,
            best_dual_bound: self.best_safe_bound,
            incumbent: self.best_incumbent.map(Arc::unwrap_or_clone),
            candidate_ray: self.candidate_ray,
        }
    }

    fn into_continuation(self) -> Box<ParRootContinuation> {
        Box::new(ParRootContinuation {
            primals: self.settled_primals,
            steering_primals: self.steering_primals,
            basis: self.best_basis,
            safe_bound: self.best_safe_bound,
            reduced_costs: self.best_reduced_costs,
            incumbent: self.best_incumbent.map(Arc::unwrap_or_clone),
            candidate_ray: self.candidate_ray,
        })
    }

    /// Outcome of a relaxation that `candidate_ray` proves unbounded next to a known incumbent.
    fn unbounded(self) -> ParRootOutcome {
        ParRootOutcome::Unbounded {
            ray: self.candidate_ray.clone(),
            incumbent: self.best_incumbent.as_deref().cloned(),
            continuation: self.into_continuation(),
        }
    }
}

/// Opaque opening-LP state carried into pass-2 steering and parallel root rounds.
pub(crate) struct OpeningStage {
    state: ParRootState,
    needs_pass2: bool,
}

impl OpeningStage {
    pub(crate) fn dual_bound(&self) -> Option<&number::Rational> {
        self.state.best_safe_bound.as_ref()
    }

    pub(crate) fn has_incumbent(&self) -> bool {
        self.state.best_incumbent.is_some()
    }

    pub(crate) fn candidate_ray(&self) -> Option<&proof::Ray> {
        self.state.candidate_ray.as_ref()
    }

    pub(crate) fn adopt_incumbent(&mut self, inc: search::IncumbentRecord) {
        self.state.best_incumbent = Some(Arc::new(inc));
    }
}

/// Result of the sequential opening LP stage before pass-2 steering and parallel root rounds.
pub(crate) enum OpeningStageOutcome {
    Done(ParRootOutcome),
    Ready(Box<OpeningStage>),
}

/// Runs the sequential opening LP pass before pass-2 steering and parallel root rounds.
pub(crate) fn run_opening_stage(
    req_in: &ParRootRequest<'_>,
    targets: &mut ParRootTargets<'_>,
) -> Result<OpeningStageOutcome, search::SearchError> {
    // The primary LP is solved between epochs, on the coordinator's own thread.
    targets.primary_lp.set_execution(req_in.execution.clone());
    let effective_workers = req_in.execution.workers().get() as usize;
    let initial = ParRootState {
        best_incumbent: req_in.carried_incumbent.clone().map(Arc::new),
        ..ParRootState::default()
    };
    match opening::run_opening_pass1_only(req_in, targets, initial, effective_workers)? {
        opening::OpeningOutcome::Done(out) => Ok(OpeningStageOutcome::Done(out)),
        opening::OpeningOutcome::Continue(acc, needs_pass2) => {
            Ok(OpeningStageOutcome::Ready(Box::new(OpeningStage {
                state: *acc,
                needs_pass2,
            })))
        }
    }
}

/// Runs pass-2 steering (when requested) and parallel root rounds after [`run_opening_stage`].
pub(crate) fn run_rounds_stage(
    req_in: &ParRootRequest<'_>,
    targets: &mut ParRootTargets<'_>,
    opening: OpeningStage,
    pre_lp_seed: Option<&[i64]>,
) -> Result<ParRootOutcome, search::SearchError> {
    let effective_workers = req_in.execution.workers().get() as usize;
    let acc = if opening.needs_pass2 {
        match opening::run_opening_pass2(req_in, targets, pre_lp_seed, opening.state)? {
            opening::OpeningOutcome::Done(out) => return Ok(out),
            opening::OpeningOutcome::Continue(acc, _) => *acc,
        }
    } else {
        opening.state
    };
    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(req_in.mip_policy, targets.global_clock, req_in.cancel)
    {
        targets.primary_lp.discard_pending_presolve_warm();
        return Ok(acc.stopped(reason));
    }

    targets.primary_lp.discard_pending_presolve_warm();
    if req_in.mip_policy.search.par_root.enabled.is_off() || effective_workers <= 1 {
        return Ok(ParRootOutcome::ContinueToCuts(acc.into_continuation()));
    }

    rounds::run_parallel_rounds(req_in, targets, acc, effective_workers)
}

#[cfg(test)]
pub(crate) mod tests;
