use std::sync::Arc;

use milp_core::{clock, domain, exec, problem, proof, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::policy;

use super::super::finalize;
use super::super::root_restart;
use crate::branch::{pseudocost, reduced_costs, state, store};
use crate::{self as search, barrier, commit, coordinator, root};

/// Events up to the last one stamped before `limit`. Stage events carry no stamp, so later ones
/// may or may not precede the limit.
fn events_before(events: &[search::SearchEvent], limit: u64) -> &[search::SearchEvent] {
    let stamped = |event: &search::SearchEvent| match event {
        search::SearchEvent::IncumbentAccepted {
            cumulative_sub_ticks,
            ..
        }
        | search::SearchEvent::DualBoundImproved {
            cumulative_sub_ticks,
            ..
        }
        | search::SearchEvent::EpochCommitted {
            cumulative_sub_ticks,
            ..
        } => Some(*cumulative_sub_ticks),
        search::SearchEvent::StageEntered { .. } | search::SearchEvent::LexLevelSettled { .. } => {
            None
        }
    };
    let end = events
        .iter()
        .rposition(|event| stamped(event).is_some_and(|work| work < limit))
        .map_or(0, |last| last + 1);

    events.get(..end).unwrap_or(events)
}

#[test]
fn restart_preserves_symmetry_and_l_vs_2l_prefix_determinism_on_symmetric_mip() {
    use milp_core::{check, exec};

    use crate::SolveDriver as _;

    // Symmetric 3xC_5 triangle-free vertex cover core (LP = 7.5, IP = 9) + 6 high-cost
    // variables (`f_0..f_5`, cost 10) in `sum f_j + sum sym >= 8` (LP = 8 < IP = 9, gap = 1)
    // fixed via reduced-cost fixing on tree entry so `should_restart_at_tree_entry` fires
    // while the 3xC_5 symmetric core remains active through presolve.
    let mut b = problem::builder::Builder::new();
    let mut cycles = Vec::with_capacity(3);
    let mut sym_cols = Vec::with_capacity(15);
    for _ in 0..3 {
        let cyc: Vec<_> = (0..5).map(|_| b.add_binary().expect("c")).collect();
        sym_cols.extend_from_slice(&cyc);
        cycles.push(cyc);
    }
    let fixed_cols: Vec<_> = (0..7).map(|_| b.add_binary().expect("f")).collect();
    let mut tag_id = 0_u32;
    let mut next_tag = || {
        let t = problem::constraint::Tag::new(tag_id);
        tag_id = tag_id.saturating_add(1);
        problem::constraint::Origin::Model(t)
    };
    for cyc in &cycles {
        for i in 0..cyc.len() {
            let u = cyc.get(i).copied().expect("u");
            let v = cyc.get((i + 1) % cyc.len()).copied().expect("v");
            b.add_linear_domain(vec![(u, 1), (v, 1)], domain::Range::AtLeast(1), next_tag())
                .expect("edge");
        }
    }
    // Non-redundant global covering constraint raising root LP from 7.5 to 8 (< IP = 9).
    let mut all_terms: Vec<_> = sym_cols.iter().map(|&c| (c, 1_i64)).collect();
    for &fc in &fixed_cols {
        all_terms.push((fc, 1));
    }
    b.add_linear_domain(all_terms, domain::Range::AtLeast(8), next_tag())
        .expect("global_cover");
    let mut obj_terms: Vec<_> = sym_cols.iter().map(|&c| (c, 1_i64)).collect();
    for &fc in &fixed_cols {
        obj_terms.push((fc, 10));
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        obj_terms,
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));

    // 1. Direct root_restart::apply_root_restart under SymmetryTrigger::Root preserves `ctx.symmetry` and syncs workers.
    for trigger in [
        policy::SymmetryTrigger::Root,
        policy::SymmetryTrigger::FirstBranch,
    ] {
        let mut mip = policy::MipPolicy::default();
        mip.symmetry.enabled = policy::Switch::On;
        mip.symmetry.trigger = trigger;

        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let mut ctx_val = state::LevelContext::new(bundle, 0, None).unwrap();
        let mut sym_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        let det = coordinator::records::run_bounded_symmetry(
            &ctx_val.problems.problem,
            &mip,
            None,
            None,
            &mut sym_clk,
        )
        .expect("sym detect");
        assert!(!det.propagator.is_empty(), "pre-restart must have symmetry");
        ctx_val.symmetry = Some(Arc::new(det.propagator));
        let mut ctx = Arc::new(ctx_val);

        let mut fixings = reduced_costs::GlobalFixingTable::new();
        for &fc in &fixed_cols {
            let _ = fixings.merge_fixings(&[reduced_costs::GlobalFixing::new(
                fc,
                domain::Side::Upper,
                0,
                ctx.problems.problem.validity(),
            )]);
        }
        let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
        frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
        let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier,
            cut_pool: pool::CutPool::with_capacity(8),
            fixings,
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(number::Rational::from(50_i64)),
            held_limits: Vec::new(),
            root_primals: None,
        });
        assert!(super::super::should_restart_at_tree_entry(
            &coord, &ctx, &mip, 0
        ));

        let lowered = Arc::new(
            milp_model::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model)
                .expect("lowered"),
        );
        let mut runner = barrier::BarrierRunner::new_with_lowered(
            exec::Execution::Dedicated(exec::WorkerCount::new(2).expect("workers")),
            exec::SolveId::new(1),
            &ctx,
            lowered,
            None,
            &mip,
            0,
        )
        .expect("runner");

        let mut global_clock = clock::GlobalClock::new(mip.execution.family_weights());
        let mut global_metrics = metrics::Metrics::new();
        let mut heur_scheduler = heur::scheduler::HeurScheduler::default();
        let mut heur_delta = heur::scheduler::SchedulerDelta::new();
        let mut observer = search::NullObserver;
        let mut steering = pseudocost::SteeringTable::new();
        let outcome = super::super::root_restart::apply_root_restart(
            &mut coord,
            &mut ctx,
            &mut runner,
            &mip,
            None,
            coordinator::SearchAccounting {
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut observer,
            },
            super::super::root_restart::RestartLaunch {
                root_basis: None,
                steering: &mut steering,
                cut_schedule: root::RootCutSchedule::RunInStage3,
            },
        )
        .expect("root_restart::apply_root_restart");
        assert!(matches!(
            outcome,
            super::super::root_restart::RootRestartOutcome::Restarted(_)
        ));
        assert!(
            ctx.symmetry.as_ref().is_some_and(|s| !s.is_empty()),
            "symmetry must remain active after restart for {trigger:?}"
        );
    }

    // 1b. Verify worker slots on a 2-worker BarrierRunner actually receive synced sym_prop
    //     after root_restart::apply_root_restart by dispatching symmetry-dominated orbitope nodes.
    {
        use crate::epoch;

        let mut ob = problem::builder::Builder::new();
        let mut mat = [[problem::column::Id::new(0); 3]; 3];
        for row in &mut mat {
            for cell in row {
                *cell = ob.add_binary().expect("x");
            }
        }
        let orb_fixed: Vec<_> = (0..5).map(|_| ob.add_binary().expect("f")).collect();
        let mut otag = 0_u32;
        let mut next_otag = || {
            let t = problem::constraint::Tag::new(otag);
            otag = otag.saturating_add(1);
            problem::constraint::Origin::Model(t)
        };
        for row in &mat {
            ob.add_linear_domain(
                row.iter().map(|&c| (c, 1)).collect(),
                domain::Range::AtMost(1),
                next_otag(),
            )
            .expect("row");
        }
        for c_idx in 0..3 {
            ob.add_linear_domain(
                mat.iter()
                    .filter_map(|r| r.get(c_idx).copied())
                    .map(|c| (c, 1))
                    .collect(),
                domain::Range::AtMost(1),
                next_otag(),
            )
            .expect("col");
        }
        let mut orb_obj: Vec<_> = mat
            .iter()
            .flat_map(|r| r.iter().copied())
            .map(|c| (c, 1_i64))
            .collect();
        for &fc in &orb_fixed {
            orb_obj.push((fc, 10));
        }
        ob.add_level(
            problem::objective::Sense::Minimize,
            orb_obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let orb_prob = Arc::new(ob.build().expect("orb_prob"));

        let mut mip = policy::MipPolicy::default();
        mip.presolve.enabled = policy::Switch::Off;
        mip.symmetry.enabled = policy::Switch::On;
        mip.symmetry.trigger = policy::SymmetryTrigger::Root;
        mip.symmetry.orbital_gate = policy::SymmetryGate::Always;
        let bundle = state::ProblemBundle::unreduced(orb_prob).expect("bundle");
        let mut ctx_val = state::LevelContext::new(bundle, 0, None).unwrap();
        let mut sym_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        let det = coordinator::records::run_bounded_symmetry(
            &ctx_val.problems.problem,
            &mip,
            None,
            None,
            &mut sym_clk,
        )
        .expect("orb sym");
        assert!(!det.propagator.orbitopes.is_empty());
        ctx_val.symmetry = Some(Arc::new(det.propagator));
        let mut ctx = Arc::new(ctx_val);

        let mut fixings = reduced_costs::GlobalFixingTable::new();
        for &fc in &orb_fixed {
            let _ = fixings.merge_fixings(&[reduced_costs::GlobalFixing::new(
                fc,
                domain::Side::Upper,
                0,
                ctx.problems.problem.validity(),
            )]);
        }
        let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
        frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
        let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier,
            cut_pool: pool::CutPool::with_capacity(8),
            fixings,
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(number::Rational::zero()),
            held_limits: Vec::new(),
            root_primals: None,
        });
        let lowered = Arc::new(
            milp_model::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model)
                .expect("lowered"),
        );
        let mut runner = barrier::BarrierRunner::new_with_lowered(
            exec::Execution::Dedicated(exec::WorkerCount::new(2).expect("workers")),
            exec::SolveId::new(1),
            &ctx,
            lowered,
            None,
            &mip,
            0,
        )
        .expect("runner");
        let mut global_clock = clock::GlobalClock::new(mip.execution.family_weights());
        let mut global_metrics = metrics::Metrics::new();
        let mut heur_scheduler = heur::scheduler::HeurScheduler::default();
        let mut heur_delta = heur::scheduler::SchedulerDelta::new();
        let mut observer = search::NullObserver;
        let mut steering = pseudocost::SteeringTable::new();
        let outcome = super::super::root_restart::apply_root_restart(
            &mut coord,
            &mut ctx,
            &mut runner,
            &mip,
            None,
            coordinator::SearchAccounting {
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut observer,
            },
            super::super::root_restart::RestartLaunch {
                root_basis: None,
                steering: &mut steering,
                cut_schedule: root::RootCutSchedule::RunInStage3,
            },
        )
        .expect("orb restart");
        assert!(matches!(
            outcome,
            super::super::root_restart::RootRestartOutcome::Restarted(_)
        ));

        // Build two symmetry-dominated nodes (forcing x_{0,1} = 1 with x_{0,0} = 0 violates
        // orbitope lex order). Both worker slots must fathom by symmetry with 0 LP solves.
        let x00 = mat.first().and_then(|r| r.first()).copied().expect("x00");
        let x01 = mat.first().and_then(|r| r.get(1)).copied().expect("x01");
        coord
            .tree
            .open
            .restart_with(store::FrontierQueue::new(mip.branch.node_selection));
        for seq in 10_u64..12_u64 {
            let nid = space::node::NodeId::new(1, seq);
            let mut node = store::StoredNode::root(nid, 1);
            node.tree.depth = 2;
            node.payload.deltas = vec![
                crate::branch::trail::PendingBoundDelta::new(
                    x00,
                    domain::Side::Upper,
                    0,
                    crate::branch::trail::BoxOrigin::Exact,
                )
                .with_depth(1),
                crate::branch::trail::PendingBoundDelta::new(
                    x01,
                    domain::Side::Lower,
                    1,
                    crate::branch::trail::BoxOrigin::Exact,
                )
                .with_depth(2),
            ];
            coord.tree.open.push_spawned(node);
        }
        let sched = heur::scheduler::HeurScheduler::default();
        let reg = milp_model::kernel::regime::SearchRegime::from_bounds_and_metrics(
            None,
            None,
            coord.primal_dual.best_dual_bound.as_ref(),
            &global_metrics,
            sched.global_consecutive_misses(),
            milp_model::kernel::regime::RegimeConfig::default(),
        );
        let tracker = milp_cuts::control::tree_policy::TreeFamilyTracker::new();
        let plan = epoch::plan_epoch_with_tracker(
            epoch::EpochPlanInput {
                epoch_index: 1,
                num_workers: runner.num_workers(),
                open: &mut coord.tree.open,
                bounds: epoch::EpochPlanBounds {
                    best_incumbent: None,
                    best_dual_bound: coord.primal_dual.best_dual_bound.as_ref(),
                    incumbent_pool_len: coord.primal_dual.incumbent_kernel_pool.len(),
                },
                telemetry: epoch::EpochPlanTelemetry {
                    search_regime: reg,
                    search_metrics: &global_metrics,
                    heur_scheduler: &sched,
                    has_fresh_tree_frac_snapshot: false,
                    exempt_sub_mip_sub_ticks: 0,
                },
                mip_policy: &mip,
                rule_costs: epoch::TreeRuleCosts::default(),
            },
            &tracker,
        );
        assert_eq!(plan.assignments.len(), 2);
        let view = runner
            .build_epoch_view(barrier::EpochViewInput {
                coord: &coord,
                ctx: &ctx,
                mip_policy: &mip,
                metrics: &global_metrics,
                heur_scheduler: &sched,
                search_regime: reg,
                global_clock: &global_clock,
                plan: &plan,
                #[cfg(feature = "vipr")]
                vipr_rec: None,
            })
            .expect("view");
        let results = runner
            .run_epoch(&plan, &view, None, None)
            .expect("run_epoch");
        assert_eq!(results.len(), 2);
        for res in results {
            assert_eq!(
                res.epoch_delta.metrics.lp_solves, 0,
                "worker {:?} must prune symmetry-dominated node without solving LP",
                res.worker_id
            );
        }
    }

    // 2. Full search with forced fixing-triggered restart across Inline & Dedicated(2)
    //    and Root & FirstBranch triggers verifies optimality, feasibility, and L vs 2*L prefix determinism.
    #[derive(Default)]
    struct CollectObserver {
        events: Vec<search::SearchEvent>,
    }
    impl search::SearchObserver for CollectObserver {
        fn on_event(&mut self, event: &search::SearchEvent) {
            self.events.push(event.clone());
        }
    }

    for trigger in [
        policy::SymmetryTrigger::Root,
        policy::SymmetryTrigger::FirstBranch,
    ] {
        for execution in [
            exec::Execution::Inline,
            exec::Execution::Dedicated(exec::WorkerCount::new(2).expect("workers")),
        ] {
            let mut pol = policy::MipPolicy::default();
            pol.presolve.enabled = policy::Switch::Off;
            pol.cuts.enabled = policy::Switch::Off;
            pol.heur.submip.enabled = policy::Switch::Off;
            pol.symmetry.enabled = policy::Switch::On;
            pol.symmetry.trigger = trigger;
            pol.search.par_root.restart_fixing_ratio_per_mille =
                policy::PerMille::const_clamped(100);
            pol.search.epoch.restart.progress_per_mille = policy::PerMille::const_clamped(100);

            let mut drv = search::KernelSearchDriver;
            let mut obs_full = CollectObserver::default();
            let req_full = search::SearchRequest::new(&prob, &pol, execution.clone());
            let out_full = drv.solve(req_full, &mut obs_full).expect("full solve");
            assert_eq!(out_full.status, search::SolveStatus::Optimal);
            assert!(
                out_full.metrics.restarts() >= 1,
                "expected at least one restart during full solve ({trigger:?}), got {}",
                out_full.metrics.restarts()
            );
            let inc = out_full.incumbent.as_ref().expect("optimal incumbent");
            assert_eq!(inc.point.objective, number::Rational::from(9_i64));
            assert!(
                check::check_problem(&prob, &inc.point.values, check::CheckMode::Integral).is_ok()
            );

            // Every limit, before and after the restart, must reproduce the unlimited run up to the
            // limit. The epoch a limit interrupts commits truncated, so it is not compared.
            let total_work = out_full
                .levels
                .first()
                .map_or(1_000_000, |l| l.work_spent_sub_ticks);
            let mut stops_after_restart = 0_usize;
            for percent in [
                5_u64, 10, 20, 35, 45, 50, 52, 60, 70, 80, 90, 95, 99, 100, 200,
            ] {
                let limit = total_work * percent / 100;
                let mut limited = pol;
                limited.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(limit));
                let mut obs = CollectObserver::default();
                let out = drv
                    .solve(
                        search::SearchRequest::new(&prob, &limited, execution.clone()),
                        &mut obs,
                    )
                    .expect("limited solve");
                if percent >= 100 {
                    assert_eq!(out.status, search::SolveStatus::Optimal);
                    assert_eq!(obs.events, obs_full.events);
                    continue;
                }
                if out.metrics.restarts() >= 1 {
                    stops_after_restart += 1;
                }
                let prefix = events_before(&obs.events, limit);
                assert!(!prefix.is_empty());
                assert_eq!(
                    prefix,
                    events_before(&obs_full.events, limit),
                    "events before {percent}% of the work must not depend on the limit \
                     ({trigger:?}, {execution:?})"
                );
            }
            assert!(
                stops_after_restart >= 5,
                "limits must also stop past the restart"
            );
        }
    }
}

#[test]
fn suspended_restart_root_preserves_pre_restart_symmetry_across_resume() {
    let mut b = problem::builder::Builder::new();
    let x: Vec<_> = (0..5).map(|_| b.add_binary().expect("x")).collect();
    let mut tag = 0_u32;
    let mut next_tag = || {
        let t = problem::constraint::Tag::new(tag);
        tag = tag.saturating_add(1);
        problem::constraint::Origin::Model(t)
    };
    for i in 0..5 {
        let u = x.get(i).copied().expect("u");
        let v = x.get((i + 1) % 5).copied().expect("v");
        b.add_linear_domain(vec![(u, 1), (v, 1)], domain::Range::AtLeast(1), next_tag())
            .expect("edge");
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        x.iter().map(|&c| (c, 1_i64)),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));

    let mut mip = policy::MipPolicy::default();
    mip.presolve.enabled = policy::Switch::Off;
    mip.search.par_root.enabled = policy::Switch::Off;
    mip.symmetry.enabled = policy::Switch::On;
    mip.symmetry.trigger = policy::SymmetryTrigger::FirstBranch;

    // 1. Verify PreRestartSymmetry::Absent vs Present under SymmetryTrigger::FirstBranch.
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let mut clk = clock::GlobalClock::new(mip.execution.family_weights());
    let mut met = metrics::Metrics::new();

    let mut ctx_absent = Arc::new(state::LevelContext::new(bundle.clone(), 0, None).unwrap());
    let st_absent = root_restart::detect_restarted_symmetry_if_due(
        &mut ctx_absent,
        &mip,
        None,
        &mut clk,
        &mut met,
        super::super::PreRestartSymmetry::Absent,
    )
    .expect("absent detect");
    assert_eq!(st_absent, super::super::SymmetryDetectionStatus::Pending);
    assert!(ctx_absent.symmetry.is_none());

    let mut ctx_present = Arc::new(state::LevelContext::new(bundle.clone(), 0, None).unwrap());
    let st_present = root_restart::detect_restarted_symmetry_if_due(
        &mut ctx_present,
        &mip,
        None,
        &mut clk,
        &mut met,
        super::super::PreRestartSymmetry::Present,
    )
    .expect("present detect");
    assert_eq!(st_present, super::super::SymmetryDetectionStatus::Checked);
    assert!(ctx_present.symmetry.is_some());

    // 2. Suspend root stage mid-restart and resume through RestartRootResume::Suspended
    //    under both PreRestartSymmetry::Present and PreRestartSymmetry::Absent.
    let mut ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let make_suspended_stage = |ctx_ref: &Arc<state::LevelContext>| {
        let mut cut_pool = pool::CutPool::with_capacity(64);
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
        let mut gmet = metrics::Metrics::new();
        let mut hs = heur::scheduler::HeurScheduler::default();
        let mut hd = heur::scheduler::SchedulerDelta::new();
        let mut obs = search::NullObserver;
        let out = root::run_root_stage(
            root::RootStageRequest {
                ctx: ctx_ref,
                mip_policy: &mip,
                execution: &exec::Execution::Inline,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: proof::HeldLevels::AllEarlier,
                cancel: None,
                state: root::types::RootStageResume {
                    warm_basis: None,
                    resume: None,
                    prior_root_lp_sub_ticks: 0,
                    prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
                },
                schedule: root::types::RootStageSchedule {
                    cut_schedule: root::RootCutSchedule::DeferToNextSlice,
                    pre_lp_cap: mip.search.budgets.root_stage_cap,
                },
            },
            root::RootStageTargets {
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut gclk,
                global_metrics: &mut gmet,
                heur_scheduler: &mut hs,
                heur_delta: &mut hd,
                observer: &mut obs,
            },
        )
        .expect("defer root stage");
        let root_lp = gmet.phase_sub_ticks(metrics::Phase::RootLp);
        match out {
            root::RootStageOutcome::Stopped {
                suspended: Some(stage),
                ..
            } => (stage, root_lp),
            _ => panic!("expected Stopped with SuspendedRootStage"),
        }
    };

    let init_coord_runner = |ctx_ref: &Arc<state::LevelContext>| {
        let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
        frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
        let coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier,
            cut_pool: pool::CutPool::with_capacity(64),
            fixings: reduced_costs::GlobalFixingTable::new(),
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(number::Rational::zero()),
            held_limits: Vec::new(),
            root_primals: None,
        });
        let lowered = Arc::new(
            milp_model::lp_bridge::direct::lower_kernel_model(&ctx_ref.problems.kernel_model)
                .expect("lowered"),
        );
        let runner = barrier::BarrierRunner::new_with_lowered(
            exec::Execution::Inline,
            exec::SolveId::new(1),
            ctx_ref,
            lowered,
            None,
            &mip,
            0,
        )
        .expect("runner");
        (coord, runner)
    };

    // Case A: Suspended with Pending + PreRestartSymmetry::Present restores symmetry on resume.
    let (stage_a, lp_a) = make_suspended_stage(&ctx);
    let (mut coord_a, mut runner_a) = init_coord_runner(&ctx);
    let mut gclk_a = clock::GlobalClock::new(mip.execution.family_weights());
    let mut gmet_a = metrics::Metrics::new();
    let mut hsched_a = heur::scheduler::HeurScheduler::default();
    let mut hdelta_a = heur::scheduler::SchedulerDelta::new();
    let mut obs_a = search::NullObserver;
    let resumed_present = super::super::root_restart::run_restarted_root(
        &mut coord_a,
        &mut ctx,
        &mut runner_a,
        &mip,
        None,
        coordinator::SearchAccounting {
            global_clock: &mut gclk_a,
            global_metrics: &mut gmet_a,
            heur_scheduler: &mut hsched_a,
            heur_delta: &mut hdelta_a,
            observer: &mut obs_a,
        },
        super::super::RestartRootResume::Suspended {
            pending: super::super::root_restart::SuspendedRestartRoot {
                stage: stage_a,
                root_lp_sub_ticks: lp_a,
                symmetry_status: super::super::SymmetryDetectionStatus::Pending,
                pre_restart_symmetry: super::super::PreRestartSymmetry::Present,
                warm_basis: None,
                carried_below: 0,
            },
            cut_schedule: root::RootCutSchedule::RunInStage3Resumable,
        },
    )
    .expect("resume present");
    match resumed_present {
        super::super::root_restart::RootRestartOutcome::Restarted(restarted) => {
            assert_eq!(
                restarted.symmetry_status,
                super::super::SymmetryDetectionStatus::Checked
            );
        }
        _ => panic!("expected Restarted on resumed root"),
    }
    assert!(
        ctx.symmetry.is_some(),
        "resuming root_restart::SuspendedRestartRoot with PreRestartSymmetry::Present must restore symmetry"
    );

    // Case B: Suspended with Pending + PreRestartSymmetry::Absent defers to FirstBranch.
    Arc::make_mut(&mut ctx).symmetry = None;
    let (stage_b, lp_b) = make_suspended_stage(&ctx);
    let (mut coord_b, mut runner_b) = init_coord_runner(&ctx);
    let mut gclk_b = clock::GlobalClock::new(mip.execution.family_weights());
    let mut gmet_b = metrics::Metrics::new();
    let mut hsched_b = heur::scheduler::HeurScheduler::default();
    let mut hdelta_b = heur::scheduler::SchedulerDelta::new();
    let mut obs_b = search::NullObserver;
    let resumed_absent = super::super::root_restart::run_restarted_root(
        &mut coord_b,
        &mut ctx,
        &mut runner_b,
        &mip,
        None,
        coordinator::SearchAccounting {
            global_clock: &mut gclk_b,
            global_metrics: &mut gmet_b,
            heur_scheduler: &mut hsched_b,
            heur_delta: &mut hdelta_b,
            observer: &mut obs_b,
        },
        super::super::RestartRootResume::Suspended {
            pending: super::super::root_restart::SuspendedRestartRoot {
                stage: stage_b,
                root_lp_sub_ticks: lp_b,
                symmetry_status: super::super::SymmetryDetectionStatus::Pending,
                pre_restart_symmetry: super::super::PreRestartSymmetry::Absent,
                warm_basis: None,
                carried_below: 0,
            },
            cut_schedule: root::RootCutSchedule::RunInStage3Resumable,
        },
    )
    .expect("resume absent");
    match resumed_absent {
        super::super::root_restart::RootRestartOutcome::Restarted(restarted) => {
            assert_eq!(
                restarted.symmetry_status,
                super::super::SymmetryDetectionStatus::Pending
            );
        }
        _ => panic!("expected Restarted on resumed root"),
    }
    assert!(
        ctx.symmetry.is_none(),
        "PreRestartSymmetry::Absent under FirstBranch keeps symmetry deferred until FirstBranch"
    );
}

#[test]
fn remap_restarted_frontier_preserves_depth_parent_and_lineage() {
    use milp_core::problem;

    let mip = policy::MipPolicy::default();
    let mut src = store::FrontierQueue::new(mip.branch.node_selection);
    let root_id = space::node::NodeId::new(0, 1);
    let c1_id = space::node::NodeId::new(0, 2);
    let c2_id = space::node::NodeId::new(0, 3);
    let root_lin = space::node::Lineage::root(root_id);
    let c1_lin = root_lin.child(c1_id);
    let c2_lin = root_lin.child(c2_id);
    let col0 = problem::column::Id::new(0);
    let col1 = problem::column::Id::new(1);

    src.push(store::StoredNode::new(
        c1_id,
        store::NodeTreeMeta {
            depth: 1,
            generation: 0,
            lineage: c1_lin,
            parent: Some(root_id),
            last_branch_col: Some(col0),
        },
        store::NodeBoundMeta {
            lower: Some(number::Rational::from(2_i64)),
            estimate: number::Rational::from(2_i64),
            parent_lp_obj: None,
        },
        Vec::new(),
    ));
    src.push(store::StoredNode::new(
        c2_id,
        store::NodeTreeMeta {
            depth: 1,
            generation: 0,
            lineage: c2_lin,
            parent: Some(root_id),
            last_branch_col: Some(col1),
        },
        store::NodeBoundMeta {
            lower: Some(number::Rational::from(3_i64)),
            estimate: number::Rational::from(3_i64),
            parent_lp_obj: None,
        },
        Vec::new(),
    ));

    let mut alloc = store::NodeAllocator::new(7, 1);
    let mut remapped =
        finalize::remap_restarted_frontier(src, &mut alloc, 7, mip.branch.node_selection);
    let n1 = remapped.pop_next().expect("n1");
    let n2 = remapped.pop_next().expect("n2");
    assert!(remapped.pop_next().is_none());

    assert_eq!(n1.tree.depth, 1);
    assert_eq!(n2.tree.depth, 1);
    assert_eq!(n1.tree.generation, 7);
    assert_eq!(n2.tree.generation, 7);
    assert_eq!(n1.id.epoch(), 7);
    assert_eq!(n2.id.epoch(), 7);
    assert!(n1.tree.parent.is_some());
    assert_eq!(n1.tree.parent, n2.tree.parent);
    let shared_parent = n1.tree.parent.expect("parent");
    assert_eq!(shared_parent.epoch(), 7);
    assert!(n1.tree.lineage.holds(shared_parent));
    assert!(n1.tree.lineage.holds(n1.id));
    assert!(n2.tree.lineage.holds(shared_parent));
    assert!(n2.tree.lineage.holds(n2.id));
    assert_eq!(n1.tree.last_branch_col, Some(col0));
    assert_eq!(n2.tree.last_branch_col, Some(col1));
}
