use std::sync::Arc;

use milp_core::{clock, domain, exec, problem, space};
use milp_exact::number;
use milp_heur as heur;
use milp_model::lp_bridge::session;
use milp_model::policy;

use super::slice_policy;
use crate::branch;

#[test]
fn entry_reduced_costs_outlive_every_root_restart_across_ladder() {
    for restarts in [1_u32, 2, 3] {
        // Tables are tagged by the generation that priced them; generation 0 is the entry.
        let mut current = Some(0_u32);
        let mut entry = None;
        let mut formulation = slice_policy::Formulation::Entry;
        for generation in 1..=restarts {
            entry = slice_policy::handoff_reduced_costs(formulation, current.take(), entry.take());
            current = Some(generation);
            formulation = slice_policy::Formulation::Restarted;
        }
        assert_eq!(
            slice_policy::handoff_reduced_costs(formulation, current, entry),
            Some(0)
        );
    }
    assert_eq!(
        slice_policy::handoff_reduced_costs(slice_policy::Formulation::Entry, Some(0_u32), None),
        Some(0)
    );
}

#[test]
fn deferred_root_polish_lifts_near_integer_bound_once_incumbent_enters_window() {
    let mut mb = problem::builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let z = mb.add_continuous(0, 10).unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (z, 1)],
        domain::Range::AtLeast(1),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 1), (z, 1)],
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = branch::state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let ctx_arc = Arc::new(branch::state::LevelContext::new(bundle, 0, None).unwrap());
    let lowered =
        Arc::new(super::direct::lower_kernel_model(&ctx_arc.problems.kernel_model).unwrap());
    let mip_policy = policy::MipPolicy::default();

    let mut root_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let mut lp = session::LpSession::from_lowered(Arc::clone(&lowered), mip_policy.lp_bridge);
    lp.activate_objective(0).unwrap();
    let outcome = lp
        .solve(
            session::LpRequest::from_policy(&mip_policy.lp_bridge),
            None,
            &mut root_clk,
        )
        .unwrap();
    assert!(matches!(outcome, session::LpOutcome::Optimal { .. }));
    let basis = lp.capture_basis(super::basis::CaptureWeights::Include);

    // Simulate a near-integer root LP dual bound (`1 - 1e-9`) initially paired with a weak
    // incumbent (`10`), so polish is deferred until incumbent enters the `<= 1e-7` window.
    let unpolished = number::Rational::new(999_999_999_i128, 1_000_000_000_i128).unwrap();
    let coord = super::commit::CoordinatorState::new(super::commit::CoordinatorInit {
        mip_policy,
        frontier: branch::store::FrontierQueue::new(mip_policy.branch.node_selection),
        cut_pool: milp_cuts::pool::CutPool::with_capacity(64),
        fixings: branch::reduced_costs::GlobalFixingTable::default(),
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: Some(unpolished.clone()),
        held_limits: Vec::new(),
        root_primals: None,
    });
    let exec_cfg = exec::Execution::Inline;
    let barrier_runner = super::barrier::BarrierRunner::new_with_lowered(
        exec_cfg,
        exec::SolveId::new(1),
        &ctx_arc,
        Arc::clone(&lowered),
        Some(&basis),
        &mip_policy,
        0,
    )
    .unwrap();
    let mut tree = super::ResumableTreeState {
        ctx_arc: Arc::clone(&ctx_arc),
        coord,
        barrier_runner,
        steering: branch::pseudocost::SteeringTable::new(),
        root: super::records::RootCarryover {
            basis: Some(basis.clone()),
            deferred_polish: Some(super::DeferredRootPolish {
                lowered: Arc::clone(&lowered),
                basis,
                deltas: Vec::new(),
                cuts: Vec::new(),
            }),
            initial_postsolve: Arc::clone(&ctx_arc.problems.postsolve),
            initial_root_dual: Some(unpolished.clone()),
            sub_mip_sub_ticks: 0,
        },
        rc_handoff: super::records::ReducedCostHandoff::default(),
        symmetry: super::records::SymmetryRuntime::default(),
        restart: super::records::RestartRuntime {
            restarts_done: 0,
            monitor: super::restart::RestartMonitor::new(0, Some(&unpolished), None),
            pending_root: None,
        },
        prior: super::records::PriorTreeState {
            metrics: super::metrics::Metrics::new(),
            heur: super::heur::scheduler::HeurScheduler::default(),
            #[cfg(feature = "vipr")]
            vipr_recorder: None,
        },
    };
    let mut gclk = clock::GlobalClock::new(mip_policy.execution.family_weights());
    let mut gmetrics = super::metrics::Metrics::new();

    let make_inc = |obj_val: i128| {
        let obj = number::Rational::from(obj_val);
        super::search::IncumbentRecord::new(
            heur::PrimalCandidate {
                values: vec![
                    number::Rational::from(1_i128),
                    obj.clone() - number::Rational::from(1_i128),
                ],
                objective: obj.clone(),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            1,
            100,
            vec![obj],
            space::lazy::Source::Node,
            super::search::Discovery::new(
                heur::ExecutionStage::Tree,
                super::metrics::Phase::NodeLp,
                100,
            ),
        )
    };

    tree.coord.primal_dual.incumbent = Some(make_inc(10));
    super::root_helpers::maybe_polish_deferred_root_dual_bound(
        &mut tree,
        &mip_policy,
        None,
        &mut gclk,
        &mut gmetrics,
    )
    .unwrap();
    assert!(tree.root.deferred_polish.is_some());
    assert_eq!(tree.coord.primal_dual.best_dual_bound, Some(unpolished));

    tree.coord.primal_dual.incumbent = Some(make_inc(1));
    super::root_helpers::maybe_polish_deferred_root_dual_bound(
        &mut tree,
        &mip_policy,
        None,
        &mut gclk,
        &mut gmetrics,
    )
    .unwrap();
    assert!(tree.root.deferred_polish.is_none());
    assert_eq!(
        tree.coord.primal_dual.best_dual_bound,
        Some(number::Rational::from(1_i128))
    );
}

#[test]
fn deferred_root_polish_aborts_on_crossed_delta_without_updating_dual_bound() {
    let mut mb = problem::builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let z = mb.add_continuous(0, 10).unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (z, 1)],
        domain::Range::AtLeast(1),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 1), (z, 1)],
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = branch::state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let ctx_arc = Arc::new(branch::state::LevelContext::new(bundle, 0, None).unwrap());
    let lowered =
        Arc::new(super::direct::lower_kernel_model(&ctx_arc.problems.kernel_model).unwrap());
    let mip_policy = policy::MipPolicy::default();

    let mut root_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let mut lp = session::LpSession::from_lowered(Arc::clone(&lowered), mip_policy.lp_bridge);
    lp.activate_objective(0).unwrap();
    let outcome = lp
        .solve(
            session::LpRequest::from_policy(&mip_policy.lp_bridge),
            None,
            &mut root_clk,
        )
        .unwrap();
    assert!(matches!(outcome, session::LpOutcome::Optimal { .. }));
    let basis = lp.capture_basis(super::basis::CaptureWeights::Include);

    let unpolished = number::Rational::new(999_999_999_i128, 1_000_000_000_i128).unwrap();
    let inc_obj = number::Rational::from(1_i128);
    let inc = super::search::IncumbentRecord::new(
        heur::PrimalCandidate {
            values: vec![
                number::Rational::from(1_i128),
                number::Rational::from(0_i128),
            ],
            objective: inc_obj.clone(),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        1,
        100,
        vec![inc_obj],
        space::lazy::Source::Node,
        super::search::Discovery::new(
            heur::ExecutionStage::Tree,
            super::metrics::Phase::NodeLp,
            100,
        ),
    );
    let coord = super::commit::CoordinatorState::new(super::commit::CoordinatorInit {
        mip_policy,
        frontier: branch::store::FrontierQueue::new(mip_policy.branch.node_selection),
        cut_pool: milp_cuts::pool::CutPool::with_capacity(64),
        fixings: branch::reduced_costs::GlobalFixingTable::default(),
        incumbent: Some(inc),
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: Some(unpolished.clone()),
        held_limits: Vec::new(),
        root_primals: None,
    });
    let barrier_runner = super::barrier::BarrierRunner::new_with_lowered(
        exec::Execution::Inline,
        exec::SolveId::new(1),
        &ctx_arc,
        Arc::clone(&lowered),
        Some(&basis),
        &mip_policy,
        0,
    )
    .unwrap();
    let mut tree = super::ResumableTreeState {
        ctx_arc: Arc::clone(&ctx_arc),
        coord,
        barrier_runner,
        steering: branch::pseudocost::SteeringTable::new(),
        root: super::records::RootCarryover {
            basis: Some(basis.clone()),
            deferred_polish: Some(super::DeferredRootPolish {
                lowered: Arc::clone(&lowered),
                basis,
                deltas: vec![(x0, domain::Side::Lower, 1), (x0, domain::Side::Upper, 0)],
                cuts: Vec::new(),
            }),
            initial_postsolve: Arc::clone(&ctx_arc.problems.postsolve),
            initial_root_dual: Some(unpolished.clone()),
            sub_mip_sub_ticks: 0,
        },
        rc_handoff: super::records::ReducedCostHandoff::default(),
        symmetry: super::records::SymmetryRuntime::default(),
        restart: super::records::RestartRuntime {
            restarts_done: 0,
            monitor: super::restart::RestartMonitor::new(0, Some(&unpolished), None),
            pending_root: None,
        },
        prior: super::records::PriorTreeState {
            metrics: super::metrics::Metrics::new(),
            heur: super::heur::scheduler::HeurScheduler::default(),
            #[cfg(feature = "vipr")]
            vipr_recorder: None,
        },
    };
    let mut gclk = clock::GlobalClock::new(mip_policy.execution.family_weights());
    let mut gmetrics = super::metrics::Metrics::new();

    super::root_helpers::maybe_polish_deferred_root_dual_bound(
        &mut tree,
        &mip_policy,
        None,
        &mut gclk,
        &mut gmetrics,
    )
    .unwrap();
    assert!(tree.root.deferred_polish.is_none());
    assert_eq!(tree.coord.primal_dual.best_dual_bound, Some(unpolished));
}

#[test]
fn restore_carried_pseudocosts_flushes_pending_alongside_cached_table() {
    let mut mip = policy::MipPolicy::default();
    mip.branch.sb_backoff.enabled = policy::Switch::On;
    mip.branch.sb_backoff.zero_gain_trigger_rounds =
        policy::PositiveCount::new(1, "zero_gain_trigger_rounds").expect("nz");
    mip.branch.sb_backoff.base_cooldown_nodes =
        policy::PositiveCount::new(4, "base_cooldown_nodes").expect("nz");

    let mut coord = crate::commit::CoordinatorState::new(crate::commit::CoordinatorInit {
        mip_policy: mip,
        frontier: branch::store::FrontierQueue::new(mip.branch.node_selection),
        cut_pool: milp_cuts::pool::CutPool::with_capacity(4),
        fixings: branch::reduced_costs::GlobalFixingTable::new(),
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    let rev_before = coord.tables.pseudocosts.rev;

    // 1. Cached table holds col 0 observation and active cooldown = 4; pending holds col 1
    // observation and cooldown_steps = 1 (consuming 1 step down to 3 remaining).
    let mut cached = branch::PseudocostTable::new();
    cached.record_observation(
        problem::column::Id::new(0),
        branch::BranchDirection::Down,
        2_000_000,
        10,
    );
    let mut cached_cooling = cached.clone();
    cached_cooling.note_sb_round_outcome(branch::SbRoundOutcome::ZeroGain, mip.branch.sb_backoff);
    let mut pending_obs_and_step = branch::pseudocost::PendingPseudocostUpdates::default();
    pending_obs_and_step
        .observations
        .push(branch::pseudocost::PseudocostObservation {
            col: problem::column::Id::new(1),
            dir: branch::BranchDirection::Up,
            unit_gain_ppm: 5_000_000,
            probe_work_sub_ticks: 20,
        });
    pending_obs_and_step.cooldown_steps = 1;

    super::restore_carried_pseudocosts(
        &mut coord,
        Some(Arc::new(cached_cooling)),
        Some(&pending_obs_and_step),
        &mip,
    );

    assert!(coord.tables.pseudocosts.rev > rev_before);
    let table = &coord.tables.pseudocosts.table;
    assert!(table.entry(problem::column::Id::new(0)).is_some());
    assert!(table.entry(problem::column::Id::new(1)).is_some());
    let mut stepped = table.as_ref().clone();
    stepped.step_node();
    stepped.step_node();
    assert!(stepped.in_cooldown());
    stepped.step_node();
    assert!(!stepped.in_cooldown());

    // 2. Cached table has no cooldown; pending holds a ZeroGain SB round alongside it.
    let rev_before_sb = coord.tables.pseudocosts.rev;
    let mut pending_sb = branch::pseudocost::PendingPseudocostUpdates::default();
    pending_sb.sb_rounds.push(branch::SbRoundOutcome::ZeroGain);
    super::restore_carried_pseudocosts(&mut coord, Some(Arc::new(cached)), Some(&pending_sb), &mip);
    assert!(coord.tables.pseudocosts.rev > rev_before_sb);
    assert!(coord.tables.pseudocosts.table.in_cooldown());
}

#[test]
fn retain_tables_requires_empty_orig_fixings_under_only_when_identity() {
    let mut mb = problem::builder::Builder::new();
    let x = mb.add_binary().expect("x");
    mb.add_level(
        problem::objective::Sense::Minimize,
        vec![(x, 1)],
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .expect("lvl");
    let prob = Arc::new(mb.build().expect("prob"));
    let bundle = branch::state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = branch::state::LevelContext::new(bundle, 0, None).unwrap();
    assert!(ctx.problems.postsolve.is_identity());

    let baked = branch::reduced_costs::GlobalFixing::new(
        x,
        domain::Side::Upper,
        0,
        ctx.objective.cutoff_validity(),
    );

    assert!(slice_policy::retain_tables(
        super::restart::finalize::TableRetention::OnlyWhenIdentity,
        &ctx,
        &[],
    ));
    assert!(!slice_policy::retain_tables(
        super::restart::finalize::TableRetention::OnlyWhenIdentity,
        &ctx,
        &[baked],
    ));
    assert!(slice_policy::retain_tables(
        super::restart::finalize::TableRetention::PreserveWorkingSpace,
        &ctx,
        &[baked],
    ));
}
