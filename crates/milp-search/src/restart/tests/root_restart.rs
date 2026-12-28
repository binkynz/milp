use std::sync::Arc;

use milp_core::space::{self, coord, validity};
use milp_core::{clock, domain, exec, problem};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{cut, cut_proof, metrics, structure};
use milp_model::lp_bridge::direct;
use milp_model::policy;

use super::super::root_restart;
use crate::branch::{reduced_costs, state, store};
use crate::{self as search, barrier, commit, coordinator, root};

#[test]
fn root_restart_resolves_the_fixed_root_and_carries_kept_pseudocosts_across_ladder() {
    for n in [8_usize, 24, 64] {
        // Fixing the costliest half to zero leaves the cheap half for the restarted root.
        let mut fx = super::fixtures::restart_fixture(n, |cols| {
            cols.iter()
                .skip(n / 2)
                .map(|&c| {
                    reduced_costs::GlobalFixing::new(
                        c,
                        domain::Side::Upper,
                        0,
                        structure::global_validity(),
                    )
                })
                .collect()
        });
        let old_ctx = Arc::clone(&fx.ctx);
        let old_inc = fx
            .coord
            .primal_dual
            .incumbent
            .as_ref()
            .map(|i| i.point.objective.clone());

        let outcome = super::fixtures::run_restart(&mut fx);
        assert!(matches!(
            outcome,
            super::super::root_restart::RootRestartOutcome::Restarted(_)
        ));
        assert!(!Arc::ptr_eq(&old_ctx, &fx.ctx));
        assert_eq!(fx.coord.restart.generation, 1);
        let inc = fx
            .coord
            .primal_dual
            .incumbent
            .as_ref()
            .map(|i| i.point.objective.clone());
        assert!(inc.is_some() && inc <= old_inc);
        // The re-solved root either closes the level or opens the restarted generation.
        if fx.coord.tree.open.is_empty_ignoring_proof() {
            assert!(
                fx.coord.primal_dual.best_dual_bound.is_some()
                    && fx.coord.primal_dual.best_dual_bound >= inc
            );
        }
        while let Some(node) = fx.coord.tree.open.pop_queued() {
            assert_eq!(node.tree.generation, 1);
        }
        for (i, &c) in fx.cols.iter().enumerate() {
            let mapped = root_restart::restarted_column(&old_ctx, &fx.ctx, c.into())
                .map(coord::PresolvedCol::id);
            // A fixed column either leaves the formulation or keeps its fixed bound.
            if i >= n / 2
                && let Some(m) = mapped
            {
                let col = fx.ctx.problems.problem.columns().get(m).expect("col");
                assert_eq!(col.upper(), problem::column::Side::Finite(0));
            }
            let carried = mapped.and_then(|m| fx.coord.tables.pseudocosts.shared().entry(m));
            assert_eq!(carried.is_some(), mapped.is_some());
        }
        assert_eq!(
            fx.coord.tables.pseudocosts.shared().global_up_mean_ppm(),
            Some(1_000)
        );
    }
}

#[test]
fn root_restart_on_contradictory_fixings_settles_the_incumbent_across_ladder() {
    for n in [8_usize, 24, 64] {
        let mut fx = super::fixtures::restart_fixture(n, |cols| {
            let v = structure::global_validity();
            cols.first().map_or_else(Vec::new, |&c| {
                vec![
                    reduced_costs::GlobalFixing::new(c, domain::Side::Lower, 1, v),
                    reduced_costs::GlobalFixing::new(c, domain::Side::Upper, 0, v),
                ]
            })
        });
        let inc = fx
            .coord
            .primal_dual
            .incumbent
            .as_ref()
            .map(|i| i.point.objective.clone());

        let outcome = super::fixtures::run_restart(&mut fx);
        assert!(matches!(
            outcome,
            super::super::root_restart::RootRestartOutcome::Closed
        ));
        assert!(fx.coord.tree.open.is_empty_ignoring_proof());
        assert_eq!(fx.coord.primal_dual.best_dual_bound, inc);

        fx.coord.primal_dual.incumbent = None;
        assert!(matches!(
            super::fixtures::run_restart(&mut fx),
            super::super::root_restart::RootRestartOutcome::Infeasible
        ));
    }
}

#[test]
fn clean_frontier_restart_preserves_tables_and_requires_high_or_eq_fixings() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("c0");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 1), (x1, 2)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();

    let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
    frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
    let mut fixings = reduced_costs::GlobalFixingTable::new();
    let _ = fixings.merge_fixings(&[reduced_costs::GlobalFixing::new(
        x0,
        domain::Side::Lower,
        1,
        ctx.problems.problem.validity(),
    )]);

    let mut pool = pool::CutPool::with_capacity(8);
    let cut_proof = cut_proof::CutProof::combined(
        validity::ValidityGuard::from_authorized(prob.validity(), false),
        cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
    );
    let dummy_cut = cut::Cut::new(
        cut::SeparatorSlot::Mir,
        vec![(x0, 1), (x1, 1)],
        1,
        cut_proof,
    )
    .expect("cut");
    let _ = pool.insert(dummy_cut);

    let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: mip,
        frontier,
        cut_pool: pool,
        fixings,
        incumbent: Some(crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: vec![number::Rational::from(1_i64), number::Rational::from(1_i64)],
                objective: number::Rational::from(3_i64),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![number::Rational::from(3_i64)],
        )),
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: Some(number::Rational::from(1_i64)),
        held_limits: Vec::new(),
        root_primals: None,
    });
    // Continuous sqrt(cols) DetClock interval: 2 cols -> cols_sqrt = 1, scale = 150 -> 1,200 WU.
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let mut m = metrics::Metrics::new();
    m.record_phase(metrics::Phase::NodeLp, wu(600));

    // Below sqrt(cols)-scaled DetClock interval, restart must not trigger.
    assert_eq!(
        super::super::evaluate_restart(
            &coord,
            &ctx,
            &m,
            &mip,
            0,
            Some(&number::Rational::from(1_i64)),
            None,
        ),
        super::super::RestartDecision::None
    );

    m.record_phase(metrics::Phase::NodeLp, wu(600));
    // With initial_dual = 1, best_dual = 1, inc = 3 -> 0% dual progress < 300‰,
    // while fixing_ratio_pm = 500 >= 300 -> triggers RestartRoot; with higher threshold (800‰)
    // it triggers CleanFrontier.
    let mut mip_high_prog = mip;
    mip_high_prog.search.epoch.restart.progress_per_mille = policy::PerMille::const_clamped(800);
    assert_eq!(
        super::super::evaluate_restart(
            &coord,
            &ctx,
            &m,
            &mip_high_prog,
            0,
            Some(&number::Rational::from(1_i64)),
            None,
        ),
        super::super::RestartDecision::CleanFrontier
    );

    // Closing 50% of the gap (initial_dual = 0, best_dual = 1, inc = 2) exceeds 300‰ -> RestartRoot.
    assert_eq!(
        super::super::evaluate_restart(
            &coord,
            &ctx,
            &m,
            &mip,
            0,
            Some(&number::Rational::from(0_i64)),
            None,
        ),
        super::super::RestartDecision::RestartRoot
    );

    let applied = super::super::root_restart::apply_clean_frontier_restart(
        &mut coord, &ctx, None, &mip, &mut m,
    )
    .expect("clean frontier restart");
    assert_eq!(
        applied,
        super::super::root_restart::CleanFrontierOutcome::Applied
    );
    assert_eq!(coord.tables.cuts.shared().len(), 1);
    assert_eq!(coord.restart.fixings_at_restart, 1);
    assert_eq!(
        super::super::evaluate_restart(
            &coord,
            &ctx,
            &m,
            &mip,
            1,
            Some(&number::Rational::from(1_i64)),
            None,
        ),
        super::super::RestartDecision::None
    );
}

#[test]
fn eq_heavy_clean_frontier_requires_minor_offset() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = problem::builder::Builder::new();
    let mut cols = Vec::with_capacity(320);
    for _ in 0..320 {
        cols.push(b.add_binary()?);
    }
    let (Some(&x0), Some(&x1), Some(&x2), Some(&x3), Some(&x4)) = (
        cols.first(),
        cols.get(1),
        cols.get(2),
        cols.get(3),
        cols.get(4),
    ) else {
        return Err("missing test columns".into());
    };
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::Equal(1),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )?;
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )?;
    let prob = Arc::new(b.build()?);
    assert_eq!(search::eq_row_ratio_pm(&prob), 1_000);
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob))?;
    let ctx = state::LevelContext::new(bundle, 0, None)?;
    let mip = policy::MipPolicy::default();
    let minor_offset = mip.search.par_root.restart_fixing_minor_offset.get();
    assert_eq!(minor_offset, 3);
    // At 320 cols, 3 fixings stay below the 10‰ minor ratio so only the eq-ratio path can fire.
    assert!(
        minor_offset.saturating_mul(1_000) / 320
            < mip.search.par_root.restart_fixing_minor_per_mille.get()
    );

    let eval_with = |fixing_cols: &[problem::column::Id]| -> super::super::RestartDecision {
        let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
        frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let validity = ctx.problems.problem.validity();
        let entries: Vec<_> = fixing_cols
            .iter()
            .map(|&col| reduced_costs::GlobalFixing::new(col, domain::Side::Lower, 1, validity))
            .collect();
        assert_eq!(fixings.merge_fixings(&entries), fixing_cols.len());
        let coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier,
            cut_pool: pool::CutPool::with_capacity(8),
            fixings,
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: None,
            held_limits: Vec::new(),
            root_primals: None,
        });
        let mut m = metrics::Metrics::new();
        // 320 cols -> cols_sqrt = 17, scale = 150 -> 20,400 WU minimum interval.
        m.record_phase(
            metrics::Phase::NodeLp,
            clock::DetClock::work_units_to_sub_ticks(20_400),
        );
        super::super::evaluate_restart(&coord, &ctx, &m, &mip, 0, None, None)
    };

    assert_eq!(eval_with(&[x2]), super::super::RestartDecision::None);
    assert_eq!(eval_with(&[x2, x3]), super::super::RestartDecision::None);
    assert_eq!(
        eval_with(&[x2, x3, x4]),
        super::super::RestartDecision::CleanFrontier
    );
    Ok(())
}

#[test]
fn run_restarted_root_propagates_unbounded_with_ray() {
    let mut b = problem::builder::Builder::new();
    let x = b
        .add_column(
            problem::column::Column::sided(
                problem::column::Side::Finite(0),
                problem::column::Side::Free,
                problem::column::Integrality::Continuous,
            )
            .expect("col"),
        )
        .expect("x");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x, -1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let mut ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();
    let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
    frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
    let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: mip,
        frontier,
        cut_pool: pool::CutPool::with_capacity(8),
        fixings: reduced_costs::GlobalFixingTable::new(),
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    let lowered =
        Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lowered"));
    let mut runner = barrier::BarrierRunner::new_with_lowered(
        exec::Execution::Dedicated(exec::WorkerCount::new(1).expect("workers")),
        exec::SolveId::new(1),
        &ctx,
        lowered,
        None,
        &mip,
        0,
    )
    .expect("runner");
    let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
    let mut gmet = metrics::Metrics::new();
    let mut hsched = heur::scheduler::HeurScheduler::default();
    let mut hdelta = heur::scheduler::SchedulerDelta::new();
    let mut obs = search::NullObserver;

    let out = super::super::root_restart::run_restarted_root(
        &mut coord,
        &mut ctx,
        &mut runner,
        &mip,
        None,
        coordinator::SearchAccounting {
            global_clock: &mut gclk,
            global_metrics: &mut gmet,
            heur_scheduler: &mut hsched,
            heur_delta: &mut hdelta,
            observer: &mut obs,
        },
        super::super::RestartRootResume::Fresh {
            cut_schedule: root::RootCutSchedule::RunInStage3,
            symmetry_status: super::super::SymmetryDetectionStatus::Checked,
            pre_restart_symmetry: super::super::PreRestartSymmetry::Absent,
            warm_basis: None,
            carried_below: 0,
        },
    )
    .expect("unbounded restarted root");
    assert!(matches!(
        out,
        super::super::root_restart::RootRestartOutcome::Unbounded { ray: Some(_) }
    ));
    assert!(coord.primal_dual.best_dual_bound.is_none());
    assert!(coord.tree.open.is_empty_ignoring_proof());
}

#[test]
fn run_restarted_root_infeasible_with_incumbent_rebuilds_worker_slots() {
    // Original problem has x >= 1, y >= 1; fixed incumbent sets x=1, y=1.
    // Calling root_restart::run_restarted_root on an infeasible ctx (x >= 2, x <= 1) with an incumbent
    // must rebuild worker slots onto the restarted formulation before returning Restarted.
    let mut b = problem::builder::Builder::new();
    let x = b.add_binary().expect("x");
    let y = b.add_binary().expect("y");
    b.add_linear_domain(
        vec![(x, 1), (y, 1)],
        domain::Range::AtMost(0),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("c0");
    b.add_linear_domain(
        vec![(x, 1), (y, 1)],
        domain::Range::AtLeast(2),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("c1");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x, 1), (y, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let infeas_prob = Arc::new(b.build().expect("infeas prob"));
    let mut b2 = problem::builder::Builder::new();
    let x2 = b2.add_binary().expect("x2");
    let y2 = b2.add_binary().expect("y2");
    let z2 = b2.add_binary().expect("z2");
    b2.add_level(
        problem::objective::Sense::Minimize,
        vec![(x2, 1), (y2, 1), (z2, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj2");
    let old_prob = Arc::new(b2.build().expect("old prob"));

    let old_ctx = Arc::new(
        state::LevelContext::new(
            state::ProblemBundle::unreduced(Arc::clone(&old_prob)).expect("old bundle"),
            0,
            None,
        )
        .unwrap(),
    );
    let mut new_ctx = Arc::new(
        state::LevelContext::new(
            state::ProblemBundle::unreduced(Arc::clone(&infeas_prob)).expect("new bundle"),
            0,
            None,
        )
        .unwrap(),
    );
    let mip = policy::MipPolicy::default();
    let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
    frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
    let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: mip,
        frontier,
        cut_pool: pool::CutPool::with_capacity(8),
        fixings: reduced_costs::GlobalFixingTable::new(),
        incumbent: Some(crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: vec![number::Rational::from(1_i64), number::Rational::from(1_i64)],
                objective: number::Rational::from(2_i64),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![number::Rational::from(2_i64)],
        )),
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: Some(number::Rational::zero()),
        held_limits: Vec::new(),
        root_primals: None,
    });
    coord.restart.generation = 2;
    let lowered_old =
        Arc::new(direct::lower_kernel_model(&old_ctx.problems.kernel_model).expect("lowered"));
    let mut runner = barrier::BarrierRunner::new_with_lowered(
        exec::Execution::Dedicated(exec::WorkerCount::new(1).expect("workers")),
        exec::SolveId::new(1),
        &old_ctx,
        lowered_old,
        None,
        &mip,
        0,
    )
    .expect("runner");
    let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
    let mut gmet = metrics::Metrics::new();
    let mut hsched = heur::scheduler::HeurScheduler::default();
    let mut hdelta = heur::scheduler::SchedulerDelta::new();
    let mut obs = search::NullObserver;

    let out = super::super::root_restart::run_restarted_root(
        &mut coord,
        &mut new_ctx,
        &mut runner,
        &mip,
        None,
        coordinator::SearchAccounting {
            global_clock: &mut gclk,
            global_metrics: &mut gmet,
            heur_scheduler: &mut hsched,
            heur_delta: &mut hdelta,
            observer: &mut obs,
        },
        super::super::RestartRootResume::Fresh {
            cut_schedule: root::RootCutSchedule::RunInStage3,
            symmetry_status: super::super::SymmetryDetectionStatus::Checked,
            pre_restart_symmetry: super::super::PreRestartSymmetry::Absent,
            warm_basis: None,
            carried_below: 0,
        },
    )
    .expect("infeasible with incumbent restarted root");
    assert!(matches!(
        out,
        super::super::root_restart::RootRestartOutcome::Restarted(_)
    ));
    assert_eq!(
        coord.primal_dual.best_dual_bound,
        Some(number::Rational::from(2_i64))
    );
    assert!(coord.tree.open.is_empty_ignoring_proof());
    // Verify worker slot was rebuilt to the 2-column restarted problem, not the stale 3-col one.
    let slot_cols = runner.worker_slot_num_cols(0);
    assert_eq!(slot_cols, Some(2));
}

#[test]
fn run_restarted_root_preserves_stopped_and_suspended_under_par_root_worker_stop() {
    let mut mb = problem::builder::Builder::new();
    let vars: Vec<_> = (0..180).map(|_| mb.add_binary().expect("bin")).collect();
    for r in 0..24_usize {
        let terms: Vec<_> = vars
            .iter()
            .enumerate()
            .filter(|(i, _)| (i + r) % 6 == 0)
            .map(|(_, &v)| (v, 1_i64))
            .collect();
        let row_origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(
            u32::try_from(r).unwrap_or(0),
        ));
        mb.add_linear_domain(terms, domain::Range::Equal(8), row_origin)
            .expect("row");
    }
    let obj: Vec<_> = vars
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(1 + (i % 13)).unwrap_or(1)))
        .collect();
    mb.add_level(
        problem::objective::Sense::Minimize,
        obj,
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = Arc::new(mb.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let mut ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));

    let mut mip = policy::MipPolicy::default();
    mip.search.par_root.enabled = policy::Switch::On;
    mip.search.par_root.initial_lp_before_spawn = policy::Switch::Off;
    mip.search.before_lp_gate.enabled = policy::Switch::Off;
    mip.execution.workers = policy::WorkerCount::const_clamped(4);
    let limit = policy::DetBudget::from_ticks(12);
    mip.execution.work_limit = Some(limit);

    let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: mip,
        frontier: store::FrontierQueue::new(mip.branch.node_selection),
        cut_pool: pool::CutPool::with_capacity(16),
        fixings: reduced_costs::GlobalFixingTable::new(),
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    let wcount = exec::WorkerCount::new(4).expect("4");
    let execution = exec::Execution::Dedicated(wcount);
    let mut runner = barrier::BarrierRunner::new_with_lowered(
        execution,
        exec::SolveId::new(1),
        &ctx,
        lowered,
        None,
        &mip,
        0,
    )
    .expect("runner");
    let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
    let mut gmet = metrics::Metrics::new();
    let mut hsched = heur::scheduler::HeurScheduler::from_heur_policy(&mip.heur);
    let mut hdelta = heur::scheduler::SchedulerDelta::new();
    let mut obs = search::NullObserver;

    let out = super::super::root_restart::run_restarted_root(
        &mut coord,
        &mut ctx,
        &mut runner,
        &mip,
        None,
        coordinator::SearchAccounting {
            global_clock: &mut gclk,
            global_metrics: &mut gmet,
            heur_scheduler: &mut hsched,
            heur_delta: &mut hdelta,
            observer: &mut obs,
        },
        super::super::RestartRootResume::Fresh {
            cut_schedule: root::RootCutSchedule::RunInStage3Resumable,
            symmetry_status: super::super::SymmetryDetectionStatus::Checked,
            pre_restart_symmetry: super::super::PreRestartSymmetry::Absent,
            warm_basis: None,
            carried_below: 0,
        },
    )
    .expect("restarted root under tight 4-worker limit");
    // A worker is stopped only once the workers ahead of it left too little work, so the round
    // spends the limit up to one atomic operation.
    let work = gclk.cumulative_sub_ticks();
    let overshoot = clock::DetClock::work_units_to_sub_ticks(1_024);
    assert!(
        (limit.sub_ticks()..limit.sub_ticks().saturating_add(overshoot)).contains(&work),
        "expected a stop at the global limit ({work} vs {})",
        limit.sub_ticks()
    );
    assert!(
        matches!(
            out,
            super::super::root_restart::RootRestartOutcome::Stopped {
                reason: clock::StopReason::WorkLimit,
                suspended: Some(_),
                ..
            }
        ),
        "expected authoritative Stopped(WorkLimit) with Some(suspended)"
    );
}

#[test]
fn root_restart_starts_from_the_previous_root_basis_with_fewer_pivots() {
    use milp_model::lp_bridge::{basis, session};

    let mip = policy::MipPolicy::default();
    let mut pivots = [0_u64; 2];
    for n in [24_usize, 48, 96] {
        let prob = crate::test_support::cover_problem(n);
        // Fixing the columns that the root leaves at zero keeps the optimum of the relaxation.
        let mut root = session::LpSession::from_problem(&prob, mip.lp_bridge).expect("root");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let solved = root
            .solve(
                session::LpRequest::from_policy(&mip.lp_bridge),
                None,
                &mut clk,
            )
            .expect("root solve");
        let session::LpOutcome::Optimal { primal, .. } = solved else {
            panic!("the root relaxation has an optimum");
        };
        let fix = |cols: &[problem::column::Id]| {
            cols.iter()
                .zip(&primal)
                .filter(|(_, value)| **value < 1e-9)
                .step_by(2)
                .map(|(&c, _)| {
                    reduced_costs::GlobalFixing::new(
                        c,
                        domain::Side::Upper,
                        0,
                        structure::global_validity(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let state = root.capture_basis(basis::CaptureWeights::Omit);

        let mut objectives = Vec::new();
        for (start, total) in [None, Some(&state)].into_iter().zip(&mut pivots) {
            let run = |limit: Option<u64>| {
                let mut mip = mip;
                mip.execution.work_limit = limit.map(policy::DetBudget::from_ticks);
                let mut fx = super::fixtures::restart_fixture_on(prob.clone(), fix);
                let (outcome, metrics) = super::fixtures::run_restart_from(&mut fx, start, &mip);
                assert!(matches!(
                    outcome,
                    root_restart::RootRestartOutcome::Restarted(_)
                ));
                let bound = fx.coord.primal_dual.best_dual_bound.clone();
                let incumbent = fx.coord.primal_dual.incumbent.map(|i| i.point.objective);
                (
                    metrics.simplex_pivots(),
                    metrics.lp_solves(),
                    bound,
                    incumbent,
                )
            };
            let unlimited = run(None);
            // A limit the restart never reaches must not steer it.
            let limit = 1_u64 << 30;
            assert_eq!(run(Some(limit)), unlimited);
            assert_eq!(run(Some(2 * limit)), unlimited);
            *total += unlimited.0;
            objectives.push(unlimited.3);
        }
        assert!(objectives.iter().all(Option::is_some));
    }
    let [cold, warm] = pivots;
    assert!(warm < cold, "warm {warm} against cold {cold}");
}
