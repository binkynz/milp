//! Deterministic parallel Node 0 portfolio, initial sequential LP gate, and AuxSettlement adoption.

use std::sync::Arc;

use milp_core::{clock, exec, proof};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur::scheduler;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, session, verify};
use milp_model::policy;

use crate as search;
use crate::branch::{reduced_costs, state};

mod opening;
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

struct ParRootState {
    best_incumbent: Option<search::IncumbentRecord>,
    best_safe_bound: Option<number::Rational>,
    best_basis: Option<basis::BasisState>,
    settled_primals: Option<Vec<f64>>,
    steering_primals: Option<Vec<f64>>,
    last_lp_outcome: Option<session::LpOutcome>,
    best_reduced_costs: Option<verify::RawReducedCostBundle>,
    candidate_ray: Option<proof::Ray>,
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
        self.state.best_incumbent = Some(inc);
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
        best_incumbent: req_in.carried_incumbent.clone(),
        best_safe_bound: None,
        best_basis: None,
        settled_primals: None,
        steering_primals: None,
        last_lp_outcome: None,
        best_reduced_costs: None,
        candidate_ray: None,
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
        return Ok(ParRootOutcome::Stopped {
            reason,
            best_dual_bound: acc.best_safe_bound,
            incumbent: acc.best_incumbent,
            candidate_ray: acc.candidate_ray,
        });
    }

    targets.primary_lp.discard_pending_presolve_warm();
    if req_in.mip_policy.search.par_root.enabled.is_off() || effective_workers <= 1 {
        return Ok(ParRootOutcome::ContinueToCuts(Box::new(
            ParRootContinuation {
                primals: acc.settled_primals,
                steering_primals: acc.steering_primals,
                basis: acc.best_basis,
                safe_bound: acc.best_safe_bound,
                reduced_costs: acc.best_reduced_costs,
                incumbent: acc.best_incumbent,
                candidate_ray: acc.candidate_ray,
            },
        )));
    }

    rounds::run_parallel_rounds(req_in, targets, acc, effective_workers)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain, exec};
    use milp_cuts::pool;
    use milp_exact::number;
    use milp_heur::{self as heur, scheduler};
    use milp_model::kernel::metrics;
    use milp_model::lp_bridge::{direct, session};
    use milp_model::policy;

    use super::steering;
    use crate::branch::{reduced_costs, state};
    use crate::{self as search, root_cuts};

    fn run_par_root(
        req_in: super::ParRootRequest<'_>,
        mut targets: super::ParRootTargets<'_>,
    ) -> Result<super::ParRootOutcome, search::SearchError> {
        match super::run_opening_stage(&req_in, &mut targets)? {
            super::OpeningStageOutcome::Done(out) => Ok(out),
            super::OpeningStageOutcome::Ready(opening) => {
                super::run_rounds_stage(&req_in, &mut targets, *opening, None)
            }
        }
    }

    #[test]
    fn par_root_transfers_worker0_live_lp_when_cut_loop_settles() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.search.par_root.initial_lp_before_spawn = policy::Switch::Off;
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
        let mut primary_lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);
        assert!(primary_lp.tableau(&prob).is_none());

        let mut cut_pool = pool::CutPool::with_capacity(16);
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut det_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut delta = metrics::MetricsDelta::new();
        let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = scheduler::SchedulerDelta::new();
        let execution = exec::Execution::Dedicated(exec::WorkerCount::new(2).expect("2"));

        let out = run_par_root(
            super::ParRootRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                execution: &execution,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                cancel: None,
            },
            super::ParRootTargets {
                primary_lp: &mut primary_lp,
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                det_clock: &mut det_clock,
                delta: &mut delta,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut search::NullObserver,
            },
        )
        .expect("par_root");

        assert!(matches!(out, super::ParRootOutcome::ContinueToCuts(_)));
        assert!(
            primary_lp.tableau(&prob).is_some(),
            "primary_lp must inherit Worker 0's live factored LpSession when CutLoop settles"
        );
        let roles_r1 = steering::build_role_plan(2, &mip_policy.search.par_root, false);
        assert_eq!(
            roles_r1,
            vec![
                search::RootTaskRole::CutLoop,
                search::RootTaskRole::DiveWorker
            ]
        );
    }

    #[test]
    fn par_root_skips_parallel_rounds_when_initial_lp_already_settled() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.search.par_root.initial_lp_before_spawn = policy::Switch::On;
        mip_policy.search.budgets.root_stage_cap = Some(policy::DetBudget::from_ticks(4));
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
        let mut primary_lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);

        let mut cut_pool = pool::CutPool::with_capacity(16);
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut det_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut delta = metrics::MetricsDelta::new();
        let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = scheduler::SchedulerDelta::new();
        let execution = exec::Execution::Dedicated(exec::WorkerCount::new(4).expect("4"));

        let out = run_par_root(
            super::ParRootRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                execution: &execution,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                cancel: None,
            },
            super::ParRootTargets {
                primary_lp: &mut primary_lp,
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                det_clock: &mut det_clock,
                delta: &mut delta,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut search::NullObserver,
            },
        )
        .expect("par_root");

        assert!(matches!(out, super::ParRootOutcome::ContinueToCuts(_)));
        assert_eq!(
            delta
                .phase_sub_ticks
                .get(metrics::Phase::RootHeuristics.index())
                .copied()
                .unwrap_or(0),
            0,
            "settled initial LP must skip parallel DiveWorker heuristic rounds"
        );
        assert_eq!(
            delta
                .phase_sub_ticks
                .get(metrics::Phase::SubMip.index())
                .copied()
                .unwrap_or(0),
            0
        );
    }

    #[test]
    fn single_thread_lp_burst_decouples_from_root_parallel_threshold() {
        assert_eq!(steering::ROOT_PARALLEL_THRESHOLD_TICKS, 2_048);
        assert_eq!(steering::SINGLE_THREAD_LP_BURST_TICKS, 4_096);
        const {
            assert!(
                steering::SINGLE_THREAD_LP_BURST_TICKS > steering::ROOT_PARALLEL_THRESHOLD_TICKS
            )
        };
    }

    #[test]
    fn par_root_stamps_worker_incumbents_with_merged_worker_deltas_and_emits_dual_bound() {
        #[derive(Default)]
        struct Recorder {
            incumbents: Vec<u64>,
            bounds: Vec<u64>,
        }
        impl search::SearchObserver for Recorder {
            fn on_event(&mut self, event: &search::SearchEvent) {
                match event {
                    search::SearchEvent::IncumbentAccepted {
                        cumulative_sub_ticks,
                        ..
                    } => self.incumbents.push(*cumulative_sub_ticks),
                    search::SearchEvent::DualBoundImproved {
                        cumulative_sub_ticks,
                        ..
                    } => self.bounds.push(*cumulative_sub_ticks),
                    _ => {}
                }
            }
        }

        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..12).map(|_| mb.add_binary().expect("x")).collect();
        let lhs: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(2 + i % 5).unwrap_or(2)))
            .collect();
        mb.add_linear_domain(
            lhs,
            domain::Range::AtLeast(15),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(3 + i % 7).unwrap_or(3)))
            .collect();
        mb.add_level(
            objective::Sense::Minimize,
            obj,
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.search.par_root.initial_lp_before_spawn = policy::Switch::Off;
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
        let mut primary_lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);

        let mut cut_pool = pool::CutPool::with_capacity(16);
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut det_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut delta = metrics::MetricsDelta::new();
        let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = scheduler::SchedulerDelta::new();
        let mut rec = Recorder::default();
        let execution = exec::Execution::Dedicated(exec::WorkerCount::new(2).expect("2"));

        let out = run_par_root(
            super::ParRootRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                execution: &execution,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                cancel: None,
            },
            super::ParRootTargets {
                primary_lp: &mut primary_lp,
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                det_clock: &mut det_clock,
                delta: &mut delta,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut rec,
            },
        )
        .expect("par_root");

        assert!(matches!(out, super::ParRootOutcome::ContinueToCuts(_)));
        assert!(
            !rec.bounds.is_empty(),
            "expected DualBoundImproved in par_root"
        );
        if let Some(&stamp) = rec.incumbents.last() {
            assert!(stamp > 0);
            assert_eq!(stamp, global_clock.cumulative_sub_ticks());
        }
    }

    #[test]
    fn single_thread_par_root_records_pivots_and_bounds_steering_heuristics() {
        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..8).map(|_| mb.add_binary().expect("x")).collect();
        let lhs: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(2 + (i % 3)).unwrap_or(2)))
            .collect();
        mb.add_linear_domain(
            lhs,
            domain::Range::AtLeast(7),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(3 + (i % 5)).unwrap_or(3)))
            .collect();
        mb.add_level(
            objective::Sense::Minimize,
            obj,
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip_policy = policy::MipPolicy::default();
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
        let mut primary_lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);

        let mut cut_pool = pool::CutPool::with_capacity(16);
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut det_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut delta = metrics::MetricsDelta::new();
        let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = scheduler::SchedulerDelta::new();
        let execution = exec::Execution::Dedicated(exec::WorkerCount::new(1).expect("1"));

        let out = run_par_root(
            super::ParRootRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                execution: &execution,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                cancel: None,
            },
            super::ParRootTargets {
                primary_lp: &mut primary_lp,
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                det_clock: &mut det_clock,
                delta: &mut delta,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut search::NullObserver,
            },
        )
        .expect("par_root");

        assert!(matches!(out, super::ParRootOutcome::ContinueToCuts(_)));
        assert!(delta.lp_solves >= 1);
        assert!(delta.simplex_pivots >= 1);

        // Verify single-thread steering heuristics run bounded passes and charge RootHeuristics.
        let mut h_delta = metrics::MetricsDelta::new();
        let mut h_global = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut h_det =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut h_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut h_heur_delta = scheduler::SchedulerDelta::new();
        let _ = steering::run_single_thread_steering_heuristics(
            steering::SteeringRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                steering_primals: None,
                pre_lp_seed: None,
                best_incumbent: None,
                exact_held: &[],
                cancel: None,
            },
            (
                &mut h_det,
                &mut h_global,
                &mut h_delta,
                &mut h_scheduler,
                &mut h_heur_delta,
                &mut search::NullObserver,
            ),
        )
        .expect("steering");
        let heur_sub = h_delta
            .phase_sub_ticks
            .get(metrics::Phase::RootHeuristics.index())
            .copied()
            .unwrap_or(0);
        assert!(heur_sub > 0);
    }

    #[test]
    fn par_root_preserves_l_vs_2l_prefix_determinism_with_presolve_warm_start_across_ladder() {
        use milp_core::problem::column;
        use milp_core::space;
        use milp_exact::number;

        #[derive(Default)]
        struct Recorder {
            bounds: Vec<u64>,
        }
        impl search::SearchObserver for Recorder {
            fn on_event(&mut self, event: &search::SearchEvent) {
                if let search::SearchEvent::DualBoundImproved {
                    cumulative_sub_ticks,
                    ..
                } = event
                {
                    self.bounds.push(*cumulative_sub_ticks);
                }
            }
        }

        for n in [8_usize, 16, 32] {
            let mut mb = builder::Builder::new();
            let mut vars = Vec::with_capacity(n);
            for i in 0..n {
                // Include a binary block and continuous singleton/parallel structure so Root-LP
                // presolve triggers (`stats().reduced()`).
                let v = if i % 4 == 0 {
                    mb.add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).expect("c"),
                    )
                    .expect("c")
                } else {
                    mb.add_binary().expect("x")
                };
                vars.push(v);
            }
            for chunk in vars.chunks(4) {
                if let [c0, c1, c2, c3] = *chunk {
                    // Singleton + parallel pair + linking row per 4-variable block.
                    mb.add_linear_domain(
                        vec![(c0, 2)],
                        domain::Range::AtMost(14),
                        constraint::Origin::Model(constraint::Tag::new(0)),
                    )
                    .expect("s");
                    mb.add_linear_domain(
                        vec![(c0, 1), (c1, 1), (c2, 1)],
                        domain::Range::AtLeast(1),
                        constraint::Origin::Model(constraint::Tag::new(1)),
                    )
                    .expect("p1");
                    mb.add_linear_domain(
                        vec![(c1, 2), (c2, 2), (c3, 1)],
                        domain::Range::AtLeast(1),
                        constraint::Origin::Model(constraint::Tag::new(2)),
                    )
                    .expect("p2");
                }
            }
            let global_lhs: Vec<_> = vars.iter().map(|&v| (v, 1_i64)).collect();
            mb.add_linear_domain(
                global_lhs,
                domain::Range::AtLeast(i64::try_from(n / 3).unwrap_or(2)),
                constraint::Origin::Model(constraint::Tag::new(9)),
            )
            .expect("global");
            let obj: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, i64::try_from(2 + (i % 7)).unwrap_or(2)))
                .collect();
            let obj_sum: i64 = obj.iter().map(|&(_, c)| c).sum();
            mb.add_level(
                objective::Sense::Minimize,
                obj,
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = Arc::new(mb.build().expect("prob"));
            let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
            let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));

            let obj_val = number::Rational::from(obj_sum);
            let cand = heur::PrimalCandidate {
                values: vec![number::Rational::from(1_i64); n],
                objective: obj_val.clone(),
                source: heur::CandidateSource::Rounding,
                rule: None,
            };
            let carried = search::IncumbentRecord::new(
                cand,
                0,
                0,
                vec![obj_val],
                space::lazy::Source::Heuristic,
                search::Discovery::new(heur::ExecutionStage::PreLp, metrics::Phase::Presolve, 0),
            );

            let run_with_limit = |work_limit: Option<policy::DetBudget>,
                                  with_inc: bool,
                                  workers: u16| {
                let mut mip_policy = policy::MipPolicy::default();
                mip_policy.execution.work_limit = work_limit;
                let lowered =
                    Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
                let mut primary_lp =
                    session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);
                let mut cut_pool = pool::CutPool::with_capacity(16);
                let mut fixings = reduced_costs::GlobalFixingTable::new();
                let mut global_clock =
                    clock::GlobalClock::new(mip_policy.execution.family_weights());
                let mut det_clock = clock::DetClock::new(
                    clock::WorkerId::MAIN,
                    mip_policy.execution.family_weights(),
                );
                let mut delta = metrics::MetricsDelta::new();
                let mut heur_scheduler =
                    scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
                let mut heur_delta = scheduler::SchedulerDelta::new();
                let mut rec = Recorder::default();
                let execution =
                    exec::Execution::Dedicated(exec::WorkerCount::new(workers).expect("w"));

                let out = run_par_root(
                    super::ParRootRequest {
                        ctx: &ctx,
                        mip_policy: &mip_policy,
                        execution: &execution,
                        carried_incumbent: with_inc.then(|| carried.clone()),
                        exact_held: &[],
                        held_levels: milp_core::proof::HeldLevels::AllEarlier,
                        cancel: None,
                    },
                    super::ParRootTargets {
                        primary_lp: &mut primary_lp,
                        cut_pool: &mut cut_pool,
                        fixings: &mut fixings,
                        global_clock: &mut global_clock,
                        det_clock: &mut det_clock,
                        delta: &mut delta,
                        heur_scheduler: &mut heur_scheduler,
                        heur_delta: &mut heur_delta,
                        observer: &mut rec,
                    },
                )
                .expect("par_root");
                (out, global_clock.cumulative_sub_ticks(), delta, rec)
            };

            // Measure unlimited baseline and test tight L < burst with and without incumbent
            // (so both burst-capped and `burst_cap = None` single-thread paths are exercised).
            for (with_inc, workers) in [(false, 1_u16), (true, 1_u16), (false, 2_u16)] {
                let (out_inf, ticks_inf, delta_inf, rec_inf) =
                    run_with_limit(None, with_inc, workers);
                assert!(matches!(out_inf, super::ParRootOutcome::ContinueToCuts(_)));
                let burst_sub = policy::DetBudget::from_ticks(if workers > 1 {
                    steering::ROOT_PARALLEL_THRESHOLD_TICKS
                } else {
                    steering::SINGLE_THREAD_LP_BURST_TICKS
                })
                .sub_ticks();
                // Pick L strictly below both `burst_sub` and `ticks_inf * 2`, and verify L >= ticks_inf
                // matches 2*L and Unlimited identically while L_mid < ticks_inf preserves prefix events.
                let l_exact = policy::DetBudget::from_sub_ticks(ticks_inf.max(1));
                assert!(l_exact.sub_ticks() < burst_sub);
                let l_double =
                    policy::DetBudget::from_sub_ticks(ticks_inf.saturating_mul(2).max(2));
                let (_out_l, ticks_l, delta_l, rec_l) =
                    run_with_limit(Some(l_exact), with_inc, workers);
                let (_out_2l, ticks_2l, delta_2l, rec_2l) =
                    run_with_limit(Some(l_double), with_inc, workers);

                assert_eq!(ticks_l, ticks_inf, "n={n} inc={with_inc} w={workers}");
                assert_eq!(ticks_2l, ticks_inf, "n={n} inc={with_inc} w={workers}");
                assert_eq!(delta_l.lp_solves, delta_inf.lp_solves);
                assert_eq!(delta_2l.lp_solves, delta_inf.lp_solves);
                assert_eq!(delta_l.simplex_pivots, delta_inf.simplex_pivots);
                assert_eq!(delta_2l.simplex_pivots, delta_inf.simplex_pivots);
                assert_eq!(rec_l.bounds, rec_inf.bounds);
                assert_eq!(rec_2l.bounds, rec_inf.bounds);

                if ticks_inf > 4 {
                    let l_half = policy::DetBudget::from_sub_ticks((ticks_inf / 2).max(1));
                    let (out_h, ticks_h, delta_h, rec_h) =
                        run_with_limit(Some(l_half), with_inc, workers);
                    let (_out_2h, ticks_2h, _delta_2h, rec_2h) = run_with_limit(
                        Some(policy::DetBudget::from_sub_ticks(
                            l_half.sub_ticks().saturating_mul(2),
                        )),
                        with_inc,
                        workers,
                    );
                    assert!(matches!(out_h, super::ParRootOutcome::Stopped { .. }));
                    assert!(ticks_h <= ticks_2h);
                    assert!(delta_h.lp_solves <= delta_inf.lp_solves);
                    assert!(rec_h.bounds.len() <= rec_2h.bounds.len());
                    assert_eq!(
                        rec_2h.bounds.get(..rec_h.bounds.len()),
                        Some(rec_h.bounds.as_slice())
                    );
                }
            }
        }
    }

    #[test]
    fn par_root_with_carried_incumbent_bounds_warm_start_and_certifies_stopped_dual_bound() {
        use milp_core::problem::column;
        use milp_core::space;
        use milp_exact::number;

        for n in [20_usize, 40, 80] {
            let mut mb = builder::Builder::new();
            let mut vars = Vec::with_capacity(n + 1);
            for i in 0..=n {
                // One fixed variable out of `n + 1` (< 5% reduction, 0 activity tightenings)
                // exercises bounded `presolve_warm_start` skip + `primary_lp.solve` budget stop
                // with `carried_incumbent.is_some()`.
                let v = if i == 0 {
                    mb.add_column(
                        column::Column::bounded(1, 1, column::Integrality::Continuous).expect("c"),
                    )
                    .expect("c")
                } else {
                    mb.add_binary().expect("x")
                };
                vars.push(v);
            }
            for win in vars.get(1..).unwrap_or(&[]).windows(2) {
                if let [a, b] = *win {
                    mb.add_linear_domain(
                        vec![(a, 2), (b, 3)],
                        domain::Range::AtLeast(2),
                        constraint::Origin::Model(constraint::Tag::new(1)),
                    )
                    .expect("r");
                }
            }
            let obj: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, i64::try_from(2 + (i % 7)).unwrap_or(2)))
                .collect();
            let obj_sum: i64 = obj.iter().map(|&(_, c)| c).sum();
            mb.add_level(
                objective::Sense::Minimize,
                obj,
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = Arc::new(mb.build().expect("prob"));
            let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
            let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));

            let obj_val = number::Rational::from(obj_sum);
            let cand = heur::PrimalCandidate {
                values: vec![number::Rational::from(1_i64); n + 1],
                objective: obj_val.clone(),
                source: heur::CandidateSource::Rounding,
                rule: None,
            };
            let carried = search::IncumbentRecord::new(
                cand,
                0,
                0,
                vec![obj_val],
                space::lazy::Source::Heuristic,
                search::Discovery::new(heur::ExecutionStage::PreLp, metrics::Phase::Presolve, 0),
            );

            let run_carried = |work_limit: Option<policy::DetBudget>| {
                let mut mip_policy = policy::MipPolicy::default();
                mip_policy.execution.work_limit = work_limit;
                let lowered =
                    Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
                let mut primary_lp =
                    session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);
                let mut cut_pool = pool::CutPool::with_capacity(16);
                let mut fixings = reduced_costs::GlobalFixingTable::new();
                let mut global_clock =
                    clock::GlobalClock::new(mip_policy.execution.family_weights());
                let mut det_clock = clock::DetClock::new(
                    clock::WorkerId::MAIN,
                    mip_policy.execution.family_weights(),
                );
                let mut delta = metrics::MetricsDelta::new();
                let mut heur_scheduler =
                    scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
                let mut heur_delta = scheduler::SchedulerDelta::new();
                let execution = exec::Execution::Dedicated(exec::WorkerCount::new(1).expect("1"));

                let out = run_par_root(
                    super::ParRootRequest {
                        ctx: &ctx,
                        mip_policy: &mip_policy,
                        execution: &execution,
                        carried_incumbent: Some(carried.clone()),
                        exact_held: &[],
                        held_levels: milp_core::proof::HeldLevels::AllEarlier,
                        cancel: None,
                    },
                    super::ParRootTargets {
                        primary_lp: &mut primary_lp,
                        cut_pool: &mut cut_pool,
                        fixings: &mut fixings,
                        global_clock: &mut global_clock,
                        det_clock: &mut det_clock,
                        delta: &mut delta,
                        heur_scheduler: &mut heur_scheduler,
                        heur_delta: &mut heur_delta,
                        observer: &mut search::NullObserver,
                    },
                )
                .expect("par_root");
                let total_phase_sub: u64 = delta.phase_sub_ticks.iter().copied().sum();
                assert_eq!(
                    global_clock.cumulative_sub_ticks(),
                    total_phase_sub,
                    "n={n}: global_clock must match metrics phase_sub_ticks"
                );
                (out, global_clock.cumulative_sub_ticks())
            };

            let (full_out, full_ticks) = run_carried(None);
            assert!(matches!(full_out, super::ParRootOutcome::ContinueToCuts(_)));

            // Tight budget stopping inside single-thread carried-incumbent root LP must certify
            // a safe dual bound instead of returning `best_dual_bound: None` and keep delta balanced.
            let tight_sub = (full_ticks.saturating_mul(2) / 3).max(1);
            let (out, _) = run_carried(Some(policy::DetBudget::from_sub_ticks(tight_sub)));

            match out {
                super::ParRootOutcome::Stopped {
                    best_dual_bound, ..
                } => {
                    assert!(
                        best_dual_bound.is_some(),
                        "n={n}: Stopped with carried incumbent must preserve certified dual bound"
                    );
                }
                super::ParRootOutcome::ContinueToCuts(cont) => {
                    assert!(cont.safe_bound.is_some(), "n={n}: expected safe_bound");
                }
                _ => {}
            }
        }
    }

    #[test]
    fn par_root_round_lp_cap_remains_bounded_across_rounds_and_respects_root_stage_cap() {
        let ticks = |t: u64| policy::DetBudget::from_ticks(t).sub_ticks();
        let expected = [512_u64, 1_024, 2_048, 4_096, 4_096, 4_096];
        for (idx, &exp_ticks) in expected.iter().enumerate() {
            let round = u32::try_from(idx).unwrap_or(u32::MAX);
            assert_eq!(
                steering::par_root_round_lp_cap_sub_ticks(round, None),
                ticks(exp_ticks)
            );
            assert_eq!(
                steering::par_root_round_lp_cap_sub_ticks(
                    round,
                    Some(policy::DetBudget::from_ticks(768))
                ),
                ticks(exp_ticks.min(768))
            );
        }
    }

    #[test]
    fn single_thread_steering_passes_stay_lightweight_and_respect_zero_weights() {
        let ticks = |t: u64| policy::DetBudget::from_ticks(t).sub_ticks();
        let default_roles = policy::RootRolePolicy::default();
        for has_inc in [false, true] {
            let [(clique_cap, _), (jump_cap, _), (cons_cap, _), (dive_cap, _)] =
                steering::single_thread_steering_passes(&default_roles, has_inc);
            assert!(clique_cap > 0 && clique_cap <= ticks(steering::STEERING_CLIQUE_CAP_TICKS));
            assert!(jump_cap > 0 && jump_cap <= ticks(steering::STEERING_JUMP_CAP_TICKS));
            assert!(cons_cap > 0 && cons_cap <= ticks(steering::STEERING_CONSTRUCTIVE_CAP_TICKS));
            assert!(dive_cap > 0 && dive_cap <= ticks(steering::STEERING_DIVE_CAP_TICKS));
        }

        let mut boosted = default_roles;
        boosted.jump = policy::RootRoleShare::new(1_000, 100_000, 100_000);
        boosted.constructive = policy::RootRoleShare::new(1_000, 100_000, 100_000);
        boosted.dive_secondary = policy::RootRoleShare::new(1_000, 100_000, 100_000);
        let [(clique_cap, _), (jump_cap, _), (cons_cap, _), (dive_cap, _)] =
            steering::single_thread_steering_passes(&boosted, false);
        assert_eq!(clique_cap, ticks(steering::STEERING_CLIQUE_CAP_TICKS));
        assert_eq!(jump_cap, ticks(steering::STEERING_JUMP_CAP_TICKS));
        assert_eq!(cons_cap, ticks(steering::STEERING_CONSTRUCTIVE_CAP_TICKS));
        assert_eq!(dive_cap, ticks(steering::STEERING_DIVE_CAP_TICKS));

        let mut zeroed = default_roles;
        zeroed.jump = policy::RootRoleShare::new(0, 1_000, 1_000);
        zeroed.constructive = policy::RootRoleShare::new(0, 1_000, 1_000);
        zeroed.dive_secondary = policy::RootRoleShare::new(0, 1_000, 1_000);
        let [(clique_cap, _), (jump_cap, _), (cons_cap, _), (dive_cap, _)] =
            steering::single_thread_steering_passes(&zeroed, false);
        assert_eq!(clique_cap, 0);
        assert_eq!(jump_cap, 0);
        assert_eq!(cons_cap, 0);
        assert_eq!(dive_cap, 0);

        let mut zero_cap = default_roles;
        zero_cap.jump = policy::RootRoleShare::new(140, 0, 1_000);
        zero_cap.constructive = policy::RootRoleShare::new(120, 0, 0);
        zero_cap.dive_secondary = policy::RootRoleShare::new(60, 1_000, 0);
        let [(z_clique, _), (z_jump, _), (z_cons, _), (z_dive, _)] =
            steering::single_thread_steering_passes(&zero_cap, false);
        assert_eq!(z_clique, 0);
        assert_eq!(z_jump, 0);
        assert_eq!(z_cons, 0);
        assert!(z_dive > 0);
        let [(zi_clique, _), (zi_jump, _), (zi_cons, _), (zi_dive, _)] =
            steering::single_thread_steering_passes(&zero_cap, true);
        assert_eq!(zi_clique, 0);
        assert!(zi_jump > 0);
        assert_eq!(zi_cons, 0);
        assert_eq!(zi_dive, 0);
        const { assert!(steering::STEERING_TOTAL_CAP_TICKS >= steering::STEERING_COMP_CAP_TICKS) };
    }

    #[test]
    fn par_root_four_workers_respect_per_worker_stop_frames_without_overrun() {
        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..180).map(|_| mb.add_binary().expect("bin")).collect();
        for r in 0..24_usize {
            let terms: Vec<_> = vars
                .iter()
                .enumerate()
                .filter(|(i, _)| (i + r) % 6 == 0)
                .map(|(_, &v)| (v, 1_i64))
                .collect();
            mb.add_linear_domain(
                terms,
                domain::Range::Equal(8),
                constraint::Origin::Model(constraint::Tag::new(u32::try_from(r).unwrap_or(0))),
            )
            .expect("row");
        }
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(1 + (i % 13)).unwrap_or(1)))
            .collect();
        mb.add_level(
            objective::Sense::Minimize,
            obj,
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));

        #[derive(Default)]
        struct StopTestObserver {
            bounds: Vec<u64>,
            incumbents: Vec<u64>,
        }
        impl search::SearchObserver for StopTestObserver {
            fn on_event(&mut self, event: &search::SearchEvent) {
                match event {
                    search::SearchEvent::DualBoundImproved {
                        cumulative_sub_ticks,
                        ..
                    } => self.bounds.push(*cumulative_sub_ticks),
                    search::SearchEvent::IncumbentAccepted {
                        cumulative_sub_ticks,
                        ..
                    } => self.incumbents.push(*cumulative_sub_ticks),
                    _ => {}
                }
            }
        }

        let limit_l = policy::DetBudget::from_ticks(12);
        let limit_2l = policy::DetBudget::from_ticks(24);
        let run_case = |work_limit: Option<policy::DetBudget>| {
            let mut mip_policy = policy::MipPolicy::default();
            mip_policy.search.par_root.enabled = policy::Switch::On;
            mip_policy.search.par_root.initial_lp_before_spawn = policy::Switch::Off;
            mip_policy.execution.workers = policy::WorkerCount::const_clamped(4);
            mip_policy.execution.work_limit = work_limit;

            let mut primary_lp =
                session::LpSession::from_lowered(Arc::clone(&lowered), mip_policy.lp_bridge);
            let mut cut_pool = pool::CutPool::with_capacity(16);
            let mut fixings = reduced_costs::GlobalFixingTable::new();
            let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
            let mut det_clock =
                clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
            let mut delta = metrics::MetricsDelta::new();
            let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
            let mut heur_delta = scheduler::SchedulerDelta::new();
            let execution = exec::Execution::Dedicated(exec::WorkerCount::new(4).expect("4"));
            let mut rec = StopTestObserver::default();

            let out = run_par_root(
                super::ParRootRequest {
                    ctx: &ctx,
                    mip_policy: &mip_policy,
                    execution: &execution,
                    carried_incumbent: None,
                    exact_held: &[],
                    held_levels: milp_core::proof::HeldLevels::AllEarlier,
                    cancel: None,
                },
                super::ParRootTargets {
                    primary_lp: &mut primary_lp,
                    cut_pool: &mut cut_pool,
                    fixings: &mut fixings,
                    global_clock: &mut global_clock,
                    det_clock: &mut det_clock,
                    delta: &mut delta,
                    heur_scheduler: &mut heur_scheduler,
                    heur_delta: &mut heur_delta,
                    observer: &mut rec,
                },
            )
            .expect("par_root");
            let rem = det_clock.take_delta();
            if rem.sub_ticks() > 0 {
                global_clock.merge_deltas([rem]);
            }
            (out, global_clock.cumulative_sub_ticks(), rec)
        };

        let (out_l, work_l, rec_l) = run_case(Some(limit_l));
        let (_out_2l, _work_2l, rec_2l) = run_case(Some(limit_2l));
        let (_out_u, _work_u, rec_u) = run_case(None);

        assert!(
            matches!(
                out_l,
                super::ParRootOutcome::Stopped {
                    reason: clock::StopReason::WorkLimit,
                    ..
                }
            ),
            "4-worker tight limit must stop with WorkLimit"
        );
        // Per-worker stop frame must bound total merged 4-worker spend tightly around `limit_l`
        // (allow at most 1 tick per worker for atomic op overshoot, never 4 * limit_l).
        let max_allowed = limit_l
            .sub_ticks()
            .saturating_add(clock::DetClock::work_units_to_sub_ticks(4_096));
        assert!(
            work_l <= max_allowed,
            "4-worker par_root overran budget: spent {work_l} > {max_allowed}"
        );
        assert!(
            rec_2l.bounds.starts_with(&rec_l.bounds)
                && rec_2l.incumbents.starts_with(&rec_l.incumbents),
            "L events must be an exact prefix of 2*L events"
        );
        assert!(
            rec_u.bounds.starts_with(&rec_2l.bounds)
                && rec_u.incumbents.starts_with(&rec_2l.incumbents),
            "2*L events must be an exact prefix of unlimited events"
        );
    }

    #[test]
    fn par_root_round_keeps_points_ahead_of_a_stopped_worker_and_drops_the_rest() {
        #[derive(Clone, Debug, PartialEq, Eq)]
        enum Event {
            Incumbent(number::Rational, u64),
            Bound(u64),
        }
        #[derive(Default)]
        struct Recorder(Vec<Event>);
        impl search::SearchObserver for Recorder {
            fn on_event(&mut self, event: &search::SearchEvent) {
                match event {
                    search::SearchEvent::IncumbentAccepted {
                        objective,
                        cumulative_sub_ticks,
                        ..
                    } => self
                        .0
                        .push(Event::Incumbent(objective.clone(), *cumulative_sub_ticks)),
                    search::SearchEvent::DualBoundImproved {
                        cumulative_sub_ticks,
                        ..
                    } => self.0.push(Event::Bound(*cumulative_sub_ticks)),
                    _ => {}
                }
            }
        }

        // Odd-cycle vertex cover: the dive workers of one round find successively better covers.
        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..31).map(|_| mb.add_binary().expect("bin")).collect();
        for (i, &v) in vars.iter().enumerate() {
            let next = vars.get((i + 1) % vars.len()).copied().expect("next");
            mb.add_linear_domain(
                vec![(v, 1), (next, 1)],
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(u32::try_from(i).expect("tag"))),
            )
            .expect("row");
        }
        mb.add_level(
            objective::Sense::Minimize,
            vars.iter()
                .enumerate()
                .map(|(i, &v)| (v, i64::try_from(3 + (i * 5) % 11).expect("cost"))),
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let bundle =
            state::ProblemBundle::unreduced(Arc::new(mb.build().expect("prob"))).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
        let execution = exec::Execution::Dedicated(exec::WorkerCount::new(4).expect("4"));

        let run = |limit_sub: Option<u64>| {
            let mut mip_policy = policy::MipPolicy::default();
            mip_policy.search.par_root.initial_lp_before_spawn = policy::Switch::Off;
            mip_policy.execution.workers = policy::WorkerCount::const_clamped(4);
            mip_policy.execution.work_limit = limit_sub.map(policy::DetBudget::from_sub_ticks);
            let weights = mip_policy.execution.family_weights();
            let mut primary_lp =
                session::LpSession::from_lowered(Arc::clone(&lowered), mip_policy.lp_bridge);
            let mut global_clock = clock::GlobalClock::new(weights);
            let mut delta = metrics::MetricsDelta::new();
            let mut rec = Recorder::default();
            let out = run_par_root(
                super::ParRootRequest {
                    ctx: &ctx,
                    mip_policy: &mip_policy,
                    execution: &execution,
                    carried_incumbent: None,
                    exact_held: &[],
                    held_levels: milp_core::proof::HeldLevels::AllEarlier,
                    cancel: None,
                },
                super::ParRootTargets {
                    primary_lp: &mut primary_lp,
                    cut_pool: &mut pool::CutPool::with_capacity(16),
                    fixings: &mut reduced_costs::GlobalFixingTable::new(),
                    global_clock: &mut global_clock,
                    det_clock: &mut clock::DetClock::new(clock::WorkerId::MAIN, weights),
                    delta: &mut delta,
                    heur_scheduler: &mut scheduler::HeurScheduler::from_heur_policy(
                        &mip_policy.heur,
                    ),
                    heur_delta: &mut scheduler::SchedulerDelta::new(),
                    observer: &mut rec,
                },
            )
            .expect("par_root");
            let kept = match out {
                super::ParRootOutcome::Stopped { incumbent, .. } => {
                    Some(incumbent.map(|i| i.point.objective))
                }
                _ => None,
            };
            let work = global_clock.cumulative_sub_ticks();
            assert_eq!(
                work,
                delta.phase_sub_ticks.iter().sum::<u64>(),
                "phase work must match the clock at {limit_sub:?}"
            );
            (kept, work, rec.0)
        };

        let (stopped, total, all) = run(None);
        assert!(stopped.is_none());
        let stamps: Vec<u64> = all
            .iter()
            .filter_map(|e| match e {
                Event::Incumbent(_, at) => Some(*at),
                Event::Bound(_) => None,
            })
            .collect();
        let first = stamps.first().copied().expect("a worker finds a point");
        assert!(
            stamps.last().is_some_and(|&last| last > first) && first < total,
            "test needs points of two workers: {stamps:?} of {total}"
        );

        let (mut kept_before_stop, mut dropped_behind_stop) = (0_u32, 0_u32);
        for step in 1..=48_u64 {
            let limit = total.saturating_mul(step) / 48;
            let (out_l, work_l, ev_l) = run(Some(limit));
            let (_, _, ev_2l) = run(Some(limit.saturating_mul(2)));
            assert!(
                ev_2l.starts_with(&ev_l) && all.starts_with(&ev_2l),
                "L={limit}: {ev_l:?} vs 2L {ev_2l:?} vs unlimited {all:?}"
            );
            if let Some(best) = out_l {
                let last = ev_l.iter().rev().find_map(|e| match e {
                    Event::Incumbent(obj, _) => Some(obj.clone()),
                    Event::Bound(_) => None,
                });
                assert_eq!(best, last, "L={limit}");
                // Everything stamped inside the limit is kept; nothing behind the stop is.
                let due = stamps.iter().filter(|&&at| at < limit).count();
                let got = ev_l
                    .iter()
                    .filter(|e| matches!(e, Event::Incumbent(..)))
                    .count();
                assert_eq!(got, due, "L={limit} spent {work_l}: {ev_l:?} of {all:?}");
                kept_before_stop += u32::from(got > 0);
                dropped_behind_stop += u32::from(got < stamps.len());
            }
        }
        assert!(kept_before_stop > 0, "no limit kept a point before a stop");
        assert!(
            dropped_behind_stop > 0,
            "no limit dropped a trailing worker"
        );
    }

    #[test]
    fn pass2_presolve_resume_reserves_tail_certifies_budget_stop_and_never_touches_expired_clock() {
        use milp_core::problem::column;

        for blocks in [6_usize, 10, 14] {
            let mut mb = builder::Builder::new();
            let mut obj = Vec::new();
            let mut coupling = Vec::new();
            let mut xs = Vec::new();
            let mut ys = Vec::new();

            for b_idx in 0..blocks {
                let x = mb
                    .add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).expect("x"),
                    )
                    .expect("x");
                let y = mb
                    .add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).expect("y"),
                    )
                    .expect("y");
                let p1 = mb
                    .add_column(
                        column::Column::bounded(0, 4, column::Integrality::Continuous).expect("p1"),
                    )
                    .expect("p1");
                let p2 = mb
                    .add_column(
                        column::Column::bounded(0, 4, column::Integrality::Continuous).expect("p2"),
                    )
                    .expect("p2");
                let free_s = mb
                    .add_column(
                        column::Column::bounded(-50, 50, column::Integrality::Continuous)
                            .expect("f"),
                    )
                    .expect("f");

                mb.add_linear_domain(
                    vec![(x, 2)],
                    domain::Range::AtMost(14),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .expect("r0");
                mb.add_linear_domain(
                    vec![(free_s, 1), (x, 1)],
                    domain::Range::Equal(8),
                    constraint::Origin::Model(constraint::Tag::new(1)),
                )
                .expect("r1");
                mb.add_linear_domain(
                    vec![(x, 1), (p1, 1), (p2, 1)],
                    domain::Range::AtLeast(5),
                    constraint::Origin::Model(constraint::Tag::new(2)),
                )
                .expect("r2");
                mb.add_linear_domain(
                    vec![(y, 1), (p1, 2), (p2, 2)],
                    domain::Range::AtLeast(7),
                    constraint::Origin::Model(constraint::Tag::new(3)),
                )
                .expect("r3");
                let w = i64::try_from(b_idx + 1).unwrap_or(1);
                obj.extend([(x, 3 + w), (y, 5), (p1, 2), (p2, 2), (free_s, 1)]);
                coupling.push((x, 1));
                coupling.push((y, 1));
                xs.push(x);
                ys.push(y);
            }
            for win in xs.windows(2).chain(ys.windows(2)) {
                if let [a, b] = *win {
                    mb.add_linear_domain(
                        vec![(a, 1), (b, 1)],
                        domain::Range::AtLeast(5),
                        constraint::Origin::Model(constraint::Tag::new(4)),
                    )
                    .expect("w");
                }
            }
            mb.add_linear_domain(
                coupling,
                domain::Range::AtLeast(i64::try_from(blocks * 4).unwrap_or(1)),
                constraint::Origin::Model(constraint::Tag::new(5)),
            )
            .expect("c");
            mb.add_level(
                objective::Sense::Minimize,
                obj,
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = mb.build().expect("prob");
            let mip_pol = policy::MipPolicy::default();
            let full_req =
                root_cuts::purge::root_lp_request(&mip_pol, prob.constraints().len(), None);

            let mut fw_lp = session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
            let mut fw_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
            let fw_out = fw_lp
                .presolve_warm_start(full_req, 0, None, &mut fw_clk)
                .expect("warm");
            let red_ticks = fw_clk
                .spent_sub_ticks()
                .saturating_sub(fw_out.presolve_sub_ticks);

            let mut found_pending = false;
            for num in [1_u64, 2, 3] {
                let tight_sub = fw_out
                    .presolve_sub_ticks
                    .saturating_add((red_ticks.saturating_mul(num) / 4).max(1));
                let tight_req = session::LpRequest {
                    work: policy::DetBudget::from_sub_ticks(tight_sub),
                    ..full_req
                };

                // (a) Ample remaining Pass-2 budget completes reduced LP and polishes full LP.
                let mut lp_ok =
                    session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
                let mut clk_ok =
                    clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
                let _ = lp_ok
                    .presolve_warm_start(tight_req, 0, None, &mut clk_ok)
                    .expect("warm");
                if !lp_ok.has_pending_presolve_warm() {
                    continue;
                }
                found_pending = true;
                let t_pass2_ok = clk_ok.spent_sub_ticks();
                let mut delta_ok = metrics::MetricsDelta::new();
                let pass2_ok = steering::solve_pass2_with_optional_presolve_resume(
                    &mut lp_ok,
                    full_req,
                    None,
                    None,
                    &mut clk_ok,
                    &mut delta_ok,
                )
                .expect("pass2 ok");
                assert_eq!(pass2_ok.mode, steering::Pass2ResumeOutcome::ResumedActive);
                let session::LpOutcome::Optimal {
                    safe_bound: Some(opt_sb),
                    ..
                } = pass2_ok.outcome
                else {
                    panic!("expected optimal Pass-2 outcome");
                };
                assert!(!lp_ok.has_pending_presolve_warm());
                let pass2_ok_spent = clk_ok.spent_sub_ticks().saturating_sub(t_pass2_ok);

                // (b) Zero `DetClock` drift when `red_sess` already finishes within `3/4 * req2.work`.
                let mut lp_3q =
                    session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
                let mut clk_3q =
                    clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
                let _ = lp_3q
                    .presolve_warm_start(tight_req, 0, None, &mut clk_3q)
                    .expect("warm");
                assert!(lp_3q.has_pending_presolve_warm());
                let req_3q = session::LpRequest {
                    work: policy::DetBudget::from_sub_ticks(
                        pass2_ok_spent.saturating_mul(2).max(1),
                    ),
                    ..full_req
                };
                let mut delta_3q = metrics::MetricsDelta::new();
                let pass2_3q = steering::solve_pass2_with_optional_presolve_resume(
                    &mut lp_3q,
                    req_3q,
                    None,
                    None,
                    &mut clk_3q,
                    &mut delta_3q,
                )
                .expect("pass2 3q");
                assert_eq!(pass2_3q.mode, pass2_ok.mode);
                assert_eq!(pass2_3q.outcome, pass2_ok.outcome);
                assert_eq!(clk_3q.spent_sub_ticks(), clk_ok.spent_sub_ticks());
                assert_eq!(delta_3q.simplex_pivots, delta_ok.simplex_pivots);
                assert_eq!(delta_3q.lp_solves, delta_ok.lp_solves);

                // (c) Tiny `rem_after = 1` expires `active_clk` inside resume; Pass 2 must return
                // `ResumedExpired` without calling `primary_lp.solve` (`lp_solves == 0`).
                let mut lp_exp =
                    session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
                let mut clk_exp =
                    clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
                let _ = lp_exp
                    .presolve_warm_start(tight_req, 0, None, &mut clk_exp)
                    .expect("warm");
                assert!(lp_exp.has_pending_presolve_warm());
                let req_tiny =
                    root_cuts::purge::root_lp_request(&mip_pol, prob.constraints().len(), Some(1));
                let mut delta_exp = metrics::MetricsDelta::new();
                let pass2_exp = steering::solve_pass2_with_optional_presolve_resume(
                    &mut lp_exp,
                    req_tiny,
                    Some(1),
                    None,
                    &mut clk_exp,
                    &mut delta_exp,
                )
                .expect("pass2 exp");
                assert_eq!(pass2_exp.mode, steering::Pass2ResumeOutcome::ResumedExpired);
                assert_eq!(delta_exp.lp_solves, 0);
                assert!(matches!(
                    pass2_exp.outcome,
                    session::LpOutcome::Unsolved {
                        cause: milp_simplex::solve::Cause::Budget,
                        bound: None,
                    }
                ));
                assert!(!lp_exp.has_pending_presolve_warm());

                // (d) Pass-2 `Cause::Budget` (pivot- and work-limited) skips redundant unpresolved
                // polish (`lp_solves == 0`) while certifying the lifted exact bound before dropping
                // `Pending`.
                let mut lp_piv =
                    session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
                let mut clk_piv =
                    clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
                let _ = lp_piv
                    .presolve_warm_start(tight_req, 0, None, &mut clk_piv)
                    .expect("warm");
                assert!(lp_piv.has_pending_presolve_warm());
                let req_piv1 = session::LpRequest {
                    pivots: policy::PositiveCount::const_new(1),
                    ..full_req
                };
                let mut delta_piv = metrics::MetricsDelta::new();
                let pass2_piv = steering::solve_pass2_with_optional_presolve_resume(
                    &mut lp_piv,
                    req_piv1,
                    None,
                    None,
                    &mut clk_piv,
                    &mut delta_piv,
                )
                .expect("pass2 piv1");
                assert_eq!(delta_piv.lp_solves, 0);
                assert_eq!(delta_piv.simplex_pivots, 1);
                assert!(!lp_piv.has_pending_presolve_warm());
                assert!(pass2_piv.steering_primals.is_some());
                assert!(matches!(
                    pass2_piv.outcome,
                    session::LpOutcome::Unsolved {
                        cause: milp_simplex::solve::Cause::Budget,
                        bound: None,
                    }
                ));
                let steering::Pass2ResumeOutcome::ResumedBudget(Some(lifted_piv)) = pass2_piv.mode
                else {
                    panic!(
                        "expected ResumedBudget(Some(..)) on pivot-limited resume, got {:?}",
                        pass2_piv.mode
                    );
                };
                assert!(matches!(
                    lifted_piv.compare(&opt_sb.value()),
                    Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                ));

                // Work-budget `Cause::Budget` within a stop frame reserves tail budget for lifted
                // exact certification without triggering cold-factorized full-LP polish.
                let mut lp_work =
                    session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
                let mut clk_work =
                    clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
                let _ = lp_work
                    .presolve_warm_start(tight_req, 0, None, &mut clk_work)
                    .expect("warm");
                assert!(lp_work.has_pending_presolve_warm());
                let work_cap = (pass2_ok_spent / 2).max(16);
                let req_work = root_cuts::purge::root_lp_request(
                    &mip_pol,
                    prob.constraints().len(),
                    Some(work_cap),
                );
                let mut delta_work = metrics::MetricsDelta::new();
                let pass2_work = steering::solve_pass2_with_optional_presolve_resume(
                    &mut lp_work,
                    req_work,
                    Some(work_cap),
                    None,
                    &mut clk_work,
                    &mut delta_work,
                )
                .expect("pass2 work");
                assert_eq!(delta_work.lp_solves, 0);
                assert!(!lp_work.has_pending_presolve_warm());
                assert!(matches!(
                    pass2_work.outcome,
                    session::LpOutcome::Unsolved {
                        cause: milp_simplex::solve::Cause::Budget,
                        bound: None,
                    }
                ));
                if let steering::Pass2ResumeOutcome::ResumedBudget(Some(lifted_work)) =
                    pass2_work.mode
                {
                    assert!(matches!(
                        lifted_work.compare(&opt_sb.value()),
                        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                    ));
                } else {
                    assert!(matches!(
                        pass2_work.mode,
                        steering::Pass2ResumeOutcome::ResumedBudget(None)
                            | steering::Pass2ResumeOutcome::ResumedExpired
                    ));
                }
                break;
            }
            assert!(found_pending, "blocks={blocks} never hit pending warm");
        }
    }

    #[test]
    fn par_root_budget_paused_without_single_thread_steering_applies_partial_basis_before_pass1() {
        use milp_core::problem::column;

        for blocks in [6_usize, 10] {
            let mut mb = builder::Builder::new();
            let mut obj = Vec::new();
            let mut coupling = Vec::new();
            let mut xs = Vec::new();
            let mut ys = Vec::new();

            for b_idx in 0..blocks {
                let x = mb
                    .add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).expect("x"),
                    )
                    .expect("x");
                let y = mb
                    .add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).expect("y"),
                    )
                    .expect("y");
                let p1 = mb
                    .add_column(
                        column::Column::bounded(0, 4, column::Integrality::Continuous).expect("p1"),
                    )
                    .expect("p1");
                let p2 = mb
                    .add_column(
                        column::Column::bounded(0, 4, column::Integrality::Continuous).expect("p2"),
                    )
                    .expect("p2");
                let free_s = mb
                    .add_column(
                        column::Column::bounded(-50, 50, column::Integrality::Continuous)
                            .expect("free"),
                    )
                    .expect("free");

                mb.add_linear_domain(
                    vec![(x, 2)],
                    domain::Range::AtMost(14),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .expect("r0");
                mb.add_linear_domain(
                    vec![(free_s, 1), (x, 1)],
                    domain::Range::Equal(8),
                    constraint::Origin::Model(constraint::Tag::new(1)),
                )
                .expect("r1");
                mb.add_linear_domain(
                    vec![(x, 1), (p1, 1), (p2, 1)],
                    domain::Range::AtLeast(5),
                    constraint::Origin::Model(constraint::Tag::new(2)),
                )
                .expect("r2");
                mb.add_linear_domain(
                    vec![(y, 1), (p1, 2), (p2, 2)],
                    domain::Range::AtLeast(7),
                    constraint::Origin::Model(constraint::Tag::new(3)),
                )
                .expect("r3");
                let w = i64::try_from(b_idx + 1).unwrap_or(1);
                obj.extend([(x, 3 + w), (y, 5), (p1, 2), (p2, 2), (free_s, 1)]);
                coupling.push((x, 1));
                coupling.push((y, 1));
                xs.push(x);
                ys.push(y);
            }
            for win in xs.windows(2).chain(ys.windows(2)) {
                if let [a, b] = *win {
                    mb.add_linear_domain(
                        vec![(a, 1), (b, 1)],
                        domain::Range::AtLeast(5),
                        constraint::Origin::Model(constraint::Tag::new(4)),
                    )
                    .expect("w");
                }
            }
            mb.add_linear_domain(
                coupling,
                domain::Range::AtLeast(i64::try_from(blocks * 4).unwrap_or(1)),
                constraint::Origin::Model(constraint::Tag::new(5)),
            )
            .expect("c");
            mb.add_level(
                objective::Sense::Minimize,
                obj,
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = Arc::new(mb.build().expect("prob"));
            let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
            let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));

            let mut mip_policy = policy::MipPolicy::default();
            mip_policy.lp_bridge.pivot_floor = policy::PositiveCount::const_new(2);
            mip_policy.lp_bridge.max_node_pivots = policy::PositiveCount::const_new(2);
            mip_policy.search.par_root.max_rounds = policy::PositiveCount::const_new(1);

            let lowered =
                Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
            let mut primary_lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);
            let mut cut_pool = pool::CutPool::with_capacity(16);
            let mut fixings = reduced_costs::GlobalFixingTable::new();
            let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
            let mut det_clock =
                clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
            let mut delta = metrics::MetricsDelta::new();
            let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
            let mut heur_delta = scheduler::SchedulerDelta::new();
            let execution = exec::Execution::Dedicated(exec::WorkerCount::new(2).expect("2"));

            let out = run_par_root(
                super::ParRootRequest {
                    ctx: &ctx,
                    mip_policy: &mip_policy,
                    execution: &execution,
                    carried_incumbent: None,
                    exact_held: &[],
                    held_levels: milp_core::proof::HeldLevels::AllEarlier,
                    cancel: None,
                },
                super::ParRootTargets {
                    primary_lp: &mut primary_lp,
                    cut_pool: &mut cut_pool,
                    fixings: &mut fixings,
                    global_clock: &mut global_clock,
                    det_clock: &mut det_clock,
                    delta: &mut delta,
                    heur_scheduler: &mut heur_scheduler,
                    heur_delta: &mut heur_delta,
                    observer: &mut search::NullObserver,
                },
            )
            .expect("par_root");
            assert!(matches!(out, super::ParRootOutcome::ContinueToCuts(_)));
            assert!(!primary_lp.has_pending_presolve_warm());
            assert!(
                primary_lp.snapshot().carried_weights().is_some(),
                "blocks={blocks}: Pass-1 polish after BudgetPaused must preserve DSE weights"
            );
            assert!(
                delta.lp_solves >= 1,
                "blocks={blocks}: expected Pass-1 polish LP solve"
            );
            // Total pivots (2 reduced + up to 2 polish) must match the bounded Pass-1 execution.
            assert!(
                delta.simplex_pivots >= 3,
                "blocks={blocks}: expected reduced + Pass-1 polish pivots, got {}",
                delta.simplex_pivots
            );
        }
    }
}
