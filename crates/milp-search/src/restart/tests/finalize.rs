use std::sync::Arc;

use milp_core::space::validity;
use milp_core::{clock, domain, problem};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{metrics, structure};
use milp_model::policy;
use milp_presolve::{postsolve, record as presolve_record};

use crate::branch::{self, reduced_costs, store};
use crate::{self as search, commit};

#[test]
fn clean_frontier_conflict_closes_optimal_with_incumbent_and_infeasible_without() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("level");
    let prob = Arc::new(b.build().expect("prob"));
    let st = structure::Structure::extract_from_model(
        &milp_model::kernel::model::Model::from_problem(&prob).expect("km"),
        &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform()),
    );
    let ctx = Arc::new(
        super::super::root_restart::build_level_ctx(
            Arc::clone(&prob),
            Arc::clone(&prob),
            postsolve::Postsolve::identity(),
            st,
            0,
        )
        .expect("ctx"),
    );
    let mip = policy::MipPolicy::default();
    let mut fixings = reduced_costs::GlobalFixingTable::new();
    let _ = fixings.merge_fixings(&[
        reduced_costs::GlobalFixing::new(x0, domain::Side::Lower, 1, prob.validity()),
        reduced_costs::GlobalFixing::new(x0, domain::Side::Upper, 0, prob.validity()),
    ]);

    // With an incumbent, conflicting cutoff-valid fixings close as optimal.
    let mut coord_opt = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: mip,
        frontier: store::FrontierQueue::new(mip.branch.node_selection),
        cut_pool: pool::CutPool::with_capacity(4),
        fixings: fixings.clone(),
        incumbent: Some(crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: vec![number::Rational::from(1_i64)],
                objective: number::Rational::from(1_i64),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![number::Rational::from(1_i64)],
        )),
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    let mut m = metrics::Metrics::new();
    assert_eq!(
        super::super::root_restart::apply_clean_frontier_restart(
            &mut coord_opt,
            &ctx,
            None,
            &mip,
            &mut m
        )
        .expect("clean frontier restart"),
        super::super::root_restart::CleanFrontierOutcome::Closed
    );
    assert_eq!(
        coord_opt.primal_dual.best_dual_bound,
        Some(number::Rational::from(1_i64))
    );
    assert!(coord_opt.tree.open.is_exhausted());

    // Without an incumbent, conflicting fixings report infeasible.
    let mut coord_inf = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: mip,
        frontier: store::FrontierQueue::new(mip.branch.node_selection),
        cut_pool: pool::CutPool::with_capacity(4),
        fixings,
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    assert_eq!(
        super::super::root_restart::apply_clean_frontier_restart(
            &mut coord_inf,
            &ctx,
            None,
            &mip,
            &mut m
        )
        .expect("clean frontier restart"),
        super::super::root_restart::CleanFrontierOutcome::Infeasible
    );
}

#[test]
fn finalize_tree_search_without_identity_preserves_pool_capacities() {
    let mut b = problem::builder::Builder::new();
    let _x = b.add_binary().expect("x");
    b.add_level(
        problem::objective::Sense::Minimize,
        Vec::<(problem::column::Id, i64)>::new(),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let mut mip = policy::MipPolicy::default();
    mip.kernel.max_clauses = policy::PositiveCount::new(96, "max_clauses").expect("max_clauses");
    mip.kernel.max_clause_width =
        policy::PositiveCount::new(12, "max_clause_width").expect("max_width");
    mip.cuts.pool_capacity = policy::PositiveCount::new(48, "pool_capacity").expect("pool_cap");

    let ps = postsolve::Postsolve::from_map(
        postsolve::PostsolveMap {
            orig_cols: 1,
            reduced_cols: 0,
            col_fates: vec![postsolve::Fate::Fixed {
                value: 0,
                fixing: presolve_record::Fixing::FixedInitially,
            }],
            row_fates: Vec::new(),
            reduced_to_orig: Vec::new(),
            substitutions: Vec::new(),
            transforms: Vec::new(),
            obj_offsets: vec![0],
            runs: Vec::new(),
        },
        Vec::new(),
    );
    let st = structure::Structure::default();
    let ctx = Arc::new(
        super::super::root_restart::build_level_ctx(
            Arc::clone(&prob),
            Arc::clone(&prob),
            ps,
            st,
            0,
        )
        .expect("ctx"),
    );
    let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: mip,
        frontier: store::FrontierQueue::new(mip.branch.node_selection),
        cut_pool: pool::CutPool::with_capacity(48),
        fixings: reduced_costs::GlobalFixingTable::new(),
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    coord.tables.clauses.replace(Arc::new(
        milp_model::kernel::conflict::ConflictStore::from_policy(&mip.kernel),
    ));
    let res = super::super::finalize::finalize_tree_search(
        super::super::finalize::TreeFinalizeInput {
            ctx: &ctx,
            #[cfg(feature = "vipr")]
            prob: &prob,
            active_level: problem::objective::LevelId::new(0),
            mip_policy: &mip,
            root: super::super::finalize::TreeRootState {
                basis: None,
                postsolve: None,
                reduced_costs: None,
                dual_bound: None,
            },
            exit: Some(super::super::finalize::TreeExit::Infeasible),
            candidate_ray: None,
            #[cfg(not(feature = "vipr"))]
            cert_pol: milp_model::kernel::cert_policy::CertificationPolicy::default(),
            table_retention: super::super::finalize::TableRetention::OnlyWhenIdentity,
            cancel: None,
        },
        coord,
        clock::GlobalClock::new(mip.execution.family_weights()),
        metrics::Metrics::new(),
        (
            heur::scheduler::HeurScheduler::default(),
            heur::scheduler::SchedulerDelta::new(),
        ),
        #[cfg(feature = "vipr")]
        None,
        &mut search::NullObserver,
    )
    .expect("finalize");
    assert_eq!(res.carryover.surviving_cuts.capacity(), 48);
    assert_eq!(res.carryover.surviving_clauses.max_clauses(), 96);
    assert_eq!(res.carryover.surviving_clauses.max_width(), 12);
}

#[test]
fn exhausted_tree_with_unproved_leaf_closure_never_reports_infeasible() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    b.add_linear_domain(
        vec![(x0, 1)],
        domain::Range::AtLeast(0),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("c0");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let mip = policy::MipPolicy::default();
    let ps = postsolve::Postsolve::identity();
    let st = structure::Structure::default();
    let ctx = Arc::new(
        super::super::root_restart::build_level_ctx(
            Arc::clone(&prob),
            Arc::clone(&prob),
            ps,
            st,
            0,
        )
        .expect("ctx"),
    );
    let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: mip,
        frontier: store::FrontierQueue::new(mip.branch.node_selection),
        cut_pool: pool::CutPool::with_capacity(8),
        fixings: reduced_costs::GlobalFixingTable::new(),
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    coord
        .tree
        .open
        .record_leaf_closure(branch::eval::LeafClosureProof::Unproved);

    let res = super::super::finalize::finalize_tree_search(
        super::super::finalize::TreeFinalizeInput {
            ctx: &ctx,
            #[cfg(feature = "vipr")]
            prob: &prob,
            active_level: problem::objective::LevelId::new(0),
            mip_policy: &mip,
            root: super::super::finalize::TreeRootState {
                basis: None,
                postsolve: None,
                reduced_costs: None,
                dual_bound: None,
            },
            exit: None,
            candidate_ray: None,
            #[cfg(not(feature = "vipr"))]
            cert_pol: milp_model::kernel::cert_policy::CertificationPolicy::default(),
            table_retention: super::super::finalize::TableRetention::OnlyWhenIdentity,
            cancel: None,
        },
        coord,
        clock::GlobalClock::new(mip.execution.family_weights()),
        metrics::Metrics::new(),
        (
            heur::scheduler::HeurScheduler::default(),
            heur::scheduler::SchedulerDelta::new(),
        ),
        #[cfg(feature = "vipr")]
        None,
        &mut search::NullObserver,
    )
    .expect("finalize");
    assert_eq!(
        res.outcome.status,
        search::SolveStatus::UnsettledStopped {
            reason: clock::StopReason::Fault,
        }
    );
    assert!(res.optimality.is_none());
}

#[test]
fn clean_frontier_closed_guards_unproved_leaf_and_dual_monotonicity() {
    let mip = policy::MipPolicy::default();
    let mut b = problem::builder::Builder::new();
    let x = b.add_binary().expect("x");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("level");
    let prob = Arc::new(b.build().expect("prob"));
    let ps = postsolve::Postsolve::identity();
    let st = structure::Structure::extract_from_model(
        &milp_model::kernel::model::Model::from_problem(&prob).expect("km"),
        &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform()),
    );
    let ctx = Arc::new(
        super::super::root_restart::build_level_ctx(
            Arc::clone(&prob),
            Arc::clone(&prob),
            ps,
            st,
            0,
        )
        .expect("ctx"),
    );

    let mut fixings = reduced_costs::GlobalFixingTable::new();
    let lvl = problem::objective::LevelId::new(0);
    let _ = fixings.merge_fixings(&[
        reduced_costs::GlobalFixing::new(x, domain::Side::Lower, 1, ctx.objective.base_validity),
        reduced_costs::GlobalFixing::new(x, domain::Side::Upper, 0, ctx.objective.base_validity),
    ]);

    let mk_inc = |obj: i64| {
        crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: vec![number::Rational::from(1_i64)],
                objective: number::Rational::from(obj),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![number::Rational::from(1_i64)],
        )
    };

    // 1. With an unproved leaf closure, Closed must NOT stamp best_dual_bound = inc,
    // and finalize_tree_search must return FeasibleStopped with no zero-gap dual bound.
    let mut coord_unproved = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: mip,
        frontier: store::FrontierQueue::new(mip.branch.node_selection),
        cut_pool: pool::CutPool::with_capacity(4),
        fixings: fixings.clone(),
        incumbent: Some(mk_inc(5)),
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    coord_unproved
        .tree
        .open
        .record_leaf_closure(branch::eval::LeafClosureProof::Unproved);
    let mut m = metrics::Metrics::new();
    assert_eq!(
        super::super::root_restart::apply_clean_frontier_restart(
            &mut coord_unproved,
            &ctx,
            None,
            &mip,
            &mut m
        )
        .expect("clean frontier restart"),
        super::super::root_restart::CleanFrontierOutcome::Closed
    );
    assert_eq!(coord_unproved.primal_dual.best_dual_bound, None);
    assert!(coord_unproved.tree.open.is_empty_ignoring_proof());

    let finalized = super::super::finalize::finalize_tree_search(
        super::super::finalize::TreeFinalizeInput {
            ctx: &ctx,
            #[cfg(feature = "vipr")]
            prob: &prob,
            active_level: lvl,
            mip_policy: &mip,
            root: super::super::finalize::TreeRootState {
                basis: None,
                postsolve: None,
                reduced_costs: None,
                dual_bound: None,
            },
            exit: None,
            candidate_ray: None,
            #[cfg(not(feature = "vipr"))]
            cert_pol: milp_model::kernel::cert_policy::CertificationPolicy::default(),
            table_retention: super::super::finalize::TableRetention::OnlyWhenIdentity,
            cancel: None,
        },
        coord_unproved,
        clock::GlobalClock::new(mip.execution.family_weights()),
        m,
        (
            heur::scheduler::HeurScheduler::default(),
            heur::scheduler::SchedulerDelta::new(),
        ),
        #[cfg(feature = "vipr")]
        None,
        &mut search::NullObserver,
    )
    .expect("finalize");
    assert!(matches!(
        finalized.outcome.status,
        search::SolveStatus::FeasibleStopped { .. }
    ));
    assert_eq!(finalized.outcome.best_dual_bound, None);

    // 2. When best_dual_bound is already strictly tighter than inc, Closed preserves it.
    let mut coord_tight = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: mip,
        frontier: store::FrontierQueue::new(mip.branch.node_selection),
        cut_pool: pool::CutPool::with_capacity(4),
        fixings,
        incumbent: Some(mk_inc(5)),
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: Some(number::Rational::from(10_i64)),
        held_limits: Vec::new(),
        root_primals: None,
    });
    let mut m2 = metrics::Metrics::new();
    assert_eq!(
        super::super::root_restart::apply_clean_frontier_restart(
            &mut coord_tight,
            &ctx,
            None,
            &mip,
            &mut m2
        )
        .expect("clean frontier restart"),
        super::super::root_restart::CleanFrontierOutcome::Closed
    );
    assert_eq!(
        coord_tight.primal_dual.best_dual_bound,
        Some(number::Rational::from(10_i64))
    );
}

#[test]
fn finalize_tree_search_with_identity_and_orig_fixings_discards_reduced_tables() {
    use milp_core::problem::{builder, constraint, objective};
    use milp_model::lp_bridge::basis;

    let mut b = builder::Builder::new();
    let x = b.add_binary().expect("x");
    b.add_linear_domain(
        vec![(x, 1)],
        domain::Range::AtLeast(0),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .expect("row");
    b.add_level(
        objective::Sense::Minimize,
        vec![(x, 1)],
        0_i64,
        objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let lvl = objective::LevelId::new(0);
    let st = structure::Structure::extract_from_model(
        &milp_model::kernel::model::Model::from_problem(&prob).expect("km"),
        &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform()),
    );
    let ctx = Arc::new(
        super::super::root_restart::build_level_ctx(
            Arc::clone(&prob),
            Arc::clone(&prob),
            postsolve::Postsolve::identity(),
            st,
            0,
        )
        .expect("ctx"),
    );
    assert!(ctx.problems.postsolve.is_identity());

    let mip = policy::MipPolicy::default();
    let mut cut_pool = pool::CutPool::with_capacity(8);
    let cut_proof = milp_model::kernel::cut_proof::CutProof::combined(
        validity::ValidityGuard::from_authorized(ctx.objective.base_validity, false),
        milp_model::kernel::cut_proof::CombinedProof::new(
            Vec::new(),
            Vec::new(),
            1,
            milp_model::kernel::cut_proof::RoundMode::Exact,
        ),
    );
    let cut = milp_model::kernel::cut::Cut::new(
        milp_model::kernel::cut::SeparatorSlot::Cglp,
        vec![(x, 1)],
        0,
        cut_proof,
    )
    .expect("cut");
    let _ = cut_pool.insert(cut).expect("ins");

    let mut fixings = reduced_costs::GlobalFixingTable::new();
    let level_val = ctx.objective.cutoff_validity();
    let baked = reduced_costs::GlobalFixing::new(x, domain::Side::Upper, 0, level_val);
    let _ = fixings.merge_fixings(&[baked]);

    let mut lp =
        milp_model::lp_bridge::session::LpSession::from_problem(&prob, mip.lp_bridge).expect("lp");
    let dummy_basis = lp.capture_basis(basis::CaptureWeights::from(policy::Switch::Off));

    let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: mip,
        frontier: store::FrontierQueue::new(mip.branch.node_selection),
        cut_pool,
        fixings,
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    // Simulate a restart whose presolve returned Unchanged (identity postsolve) after baking
    // a level-scoped cutoff fixing into `tightened_prob`.
    coord.fixings.orig_fixings.push(baked);

    let finalized = super::super::finalize::finalize_tree_search(
        super::super::finalize::TreeFinalizeInput {
            ctx: &ctx,
            #[cfg(feature = "vipr")]
            prob: &prob,
            active_level: lvl,
            mip_policy: &mip,
            root: super::super::finalize::TreeRootState {
                basis: Some(dummy_basis),
                postsolve: None,
                reduced_costs: None,
                dual_bound: None,
            },
            exit: Some(super::super::finalize::TreeExit::Stopped(
                clock::StopReason::WorkLimit,
            )),
            candidate_ray: None,
            #[cfg(not(feature = "vipr"))]
            cert_pol: milp_model::kernel::cert_policy::CertificationPolicy::default(),
            table_retention: super::super::finalize::TableRetention::OnlyWhenIdentity,
            cancel: None,
        },
        coord,
        clock::GlobalClock::new(mip.execution.family_weights()),
        metrics::Metrics::new(),
        (
            heur::scheduler::HeurScheduler::default(),
            heur::scheduler::SchedulerDelta::new(),
        ),
        #[cfg(feature = "vipr")]
        None,
        &mut search::NullObserver,
    )
    .expect("finalize");

    assert!(finalized.carryover.final_basis.is_none());
    assert!(finalized.carryover.surviving_cuts.is_empty());
    assert_eq!(finalized.carryover.surviving_clauses.unit_count(), 0);
    assert!(finalized.carryover.surviving_fixings.is_empty());
    assert!(finalized.carryover.surviving_pseudocosts.is_none());
    let cached = finalized.carryover.cached_reduced.expect("cached");
    assert!(cached.pseudocost_table.is_none());
    assert!(cached.orig_fixings.is_empty());
}
