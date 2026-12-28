use std::sync::Arc;

use milp_core::space::validity;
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
    let rev_before = coord.tables.pseudocosts.rev();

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

    assert!(coord.tables.pseudocosts.rev() > rev_before);
    let table = coord.tables.pseudocosts.shared();
    assert!(table.entry(problem::column::Id::new(0)).is_some());
    assert!(table.entry(problem::column::Id::new(1)).is_some());
    let mut stepped = table.as_ref().clone();
    stepped.step_node();
    stepped.step_node();
    assert!(stepped.in_cooldown());
    stepped.step_node();
    assert!(!stepped.in_cooldown());

    // 2. Cached table has no cooldown; pending holds a ZeroGain SB round alongside it.
    let rev_before_sb = coord.tables.pseudocosts.rev();
    let mut pending_sb = branch::pseudocost::PendingPseudocostUpdates::default();
    pending_sb.sb_rounds.push(branch::SbRoundOutcome::ZeroGain);
    super::restore_carried_pseudocosts(&mut coord, Some(Arc::new(cached)), Some(&pending_sb), &mip);
    assert!(coord.tables.pseudocosts.rev() > rev_before_sb);
    assert!(coord.tables.pseudocosts.shared().in_cooldown());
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

/// Interchangeable facilities with separate continuous flows, held at one exact level before a
/// second one: symmetry detection breaks them by static lex pairs.
fn parallel_facilities(k: u32) -> problem::Problem {
    let mut b = problem::builder::Builder::new();
    let ys: Vec<_> = (0..k).map(|_| b.add_binary().unwrap()).collect();
    let xs: Vec<_> = (0..k).map(|_| b.add_continuous(0, 10).unwrap()).collect();
    let tag = |idx| problem::constraint::Origin::Model(problem::constraint::Tag::new(idx));
    for (idx, (&y, &x)) in (0..k).zip(ys.iter().zip(&xs)) {
        b.add_linear_domain(vec![(x, 1), (y, -10)], domain::Range::AtMost(0), tag(idx))
            .unwrap();
    }
    b.add_linear_domain(
        xs.iter().map(|&x| (x, 1)).collect(),
        domain::Range::AtLeast(15),
        tag(k),
    )
    .unwrap();
    for (cols, cost) in [(&ys, 3_i64), (&xs, 1)] {
        b.add_level(
            problem::objective::Sense::Minimize,
            cols.iter().map(|&c| (c, cost)).collect::<Vec<_>>(),
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .unwrap();
    }
    b.build().unwrap()
}

/// Pair rows are on by default; the `static_lex` ablation removes rows and clauses alike and hands
/// the generators back to orbital fixing, so exactly one mechanism breaks them.
#[test]
fn static_lex_ablation_stops_pair_rows_and_restores_orbital_fixing() {
    use milp_model::ablation;
    use milp_sym::propagate;

    let prob = Arc::new(parallel_facilities(4));
    let mut ablated = ablation::AblationOverrides::default();
    ablated.disable(ablation::ComponentId::Symmetry(
        ablation::SymmetryKind::StaticLex,
    ));
    for (overrides, pairs_on) in [
        (ablation::AblationOverrides::default(), true),
        (ablated, false),
    ] {
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.symmetry = milp_sym::apply_ablation_policy(mip_policy.symmetry, &overrides);
        mip_policy.symmetry.orbital_gate = policy::SymmetryGate::Always;
        let mut clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut sym =
            super::records::run_bounded_symmetry(&prob, &mip_policy, None, None, &mut clk)
                .unwrap()
                .propagator;
        let bundle = branch::state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let mut ctx = branch::state::LevelContext::new(bundle, 0, None).unwrap();
        ctx.symmetry = Some(Arc::new(sym.clone()));
        let mut coord = super::commit::CoordinatorState::new(super::commit::CoordinatorInit {
            mip_policy,
            frontier: branch::store::FrontierQueue::new(mip_policy.branch.node_selection),
            cut_pool: milp_cuts::pool::CutPool::with_capacity(64),
            fixings: branch::reduced_costs::GlobalFixingTable::new(),
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: None,
            held_limits: Vec::new(),
            root_primals: None,
        });
        super::root_helpers::emit_static_lex_cuts_into_coord(
            &mut coord,
            &ctx,
            &mip_policy,
            &mut clk,
        );
        assert_eq!(coord.tables.cuts.shared().is_empty(), !pairs_on);
        assert_eq!(
            coord.tables.clauses.shared().live_multi_count() == 0,
            !pairs_on
        );

        // `y0 = 0` with its sibling closed: orbital fixing zeroes the orbit only without the rows.
        let mut boxes = vec![(0_i64, 1_i64); 4];
        boxes.extend([(0, 10); 4]);
        let path = [propagate::BranchDecision {
            column: problem::column::Id::new(0),
            branched_val: 0,
            sibling_explored: true,
        }];
        let out = sym.propagate_boxes(
            &mip_policy.symmetry,
            &mut boxes,
            propagate::BoxSearchContext::new(&path, 1, 1),
            None,
            &mut clk,
        );
        if pairs_on {
            assert!(matches!(
                out,
                propagate::PropagationOutcome::Propagated { ref fixings, .. } if fixings.is_empty()
            ));
        } else {
            assert!(matches!(
                out,
                propagate::PropagationOutcome::Propagated { ref fixings, .. } if !fixings.is_empty()
            ));
        }
        let follower = if pairs_on { (0, 1) } else { (0, 0) };
        assert_eq!(boxes.get(1..4), Some(&[follower; 3][..]));
    }
}

#[test]
fn symmetry_breaking_cuts_are_never_carried_across_levels() {
    let mip_policy = policy::MipPolicy::default();
    let cert_pol = super::cert_policy::CertificationPolicy::from_policy(mip_policy.cert);
    let mut clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let prob = Arc::new(parallel_facilities(4));
    let bundle = branch::state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let mut ctx = branch::state::LevelContext::new(bundle, 0, None).unwrap();
    let det =
        super::records::run_bounded_symmetry(&prob, &mip_policy, None, None, &mut clk).unwrap();
    assert!(!det.propagator.static_lex_pairs().is_empty());
    ctx.symmetry = Some(Arc::new(det.propagator));

    let mut coord = super::commit::CoordinatorState::new(super::commit::CoordinatorInit {
        mip_policy,
        frontier: branch::store::FrontierQueue::new(mip_policy.branch.node_selection),
        cut_pool: milp_cuts::pool::CutPool::with_capacity(64),
        fixings: branch::reduced_costs::GlobalFixingTable::new(),
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    super::root_helpers::emit_static_lex_cuts_into_coord(&mut coord, &ctx, &mip_policy, &mut clk);
    let lex_cuts = Arc::unwrap_or_clone(coord.tables.cuts.into_shared());
    // Validity alone would let them pass: they claim to hold at every level.
    assert!(!lex_cuts.is_empty());
    assert!(
        lex_cuts
            .iter()
            .all(|e| { e.cut().validity().reach() == space::validity::Reach::AllLevels })
    );

    let finished = super::CachedReducedState {
        ctx: Arc::new(ctx),
        pseudocost_table: None,
        orig_fixings: Vec::new(),
    };
    let ps = super::cut_carry::liftable_postsolve(&finished, cert_pol);
    assert!(ps.is_none());
    let mut working = super::holds::LexWorkingClone::new((*prob).clone(), &mip_policy);
    working.carried_cuts = lex_cuts;
    super::cut_carry::lift_carried(&mut working, ps, 64, &mut clk);
    assert!(working.carried_cuts.is_empty());
}

#[test]
fn static_lex_cuts_carry_uncertified_non_rank_one_proof() {
    use milp_model::kernel::cut_proof;

    let mip_policy = policy::MipPolicy::default();
    let mut clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let prob = Arc::new(parallel_facilities(4));
    let bundle = branch::state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let mut ctx = branch::state::LevelContext::new(bundle, 0, None).unwrap();
    let det =
        super::records::run_bounded_symmetry(&prob, &mip_policy, None, None, &mut clk).unwrap();
    assert!(!det.propagator.static_lex_pairs().is_empty());
    ctx.symmetry = Some(Arc::new(det.propagator));

    let mut coord = super::commit::CoordinatorState::new(super::commit::CoordinatorInit {
        mip_policy,
        frontier: branch::store::FrontierQueue::new(mip_policy.branch.node_selection),
        cut_pool: milp_cuts::pool::CutPool::with_capacity(64),
        fixings: branch::reduced_costs::GlobalFixingTable::new(),
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    super::root_helpers::emit_static_lex_cuts_into_coord(&mut coord, &ctx, &mip_policy, &mut clk);
    let lex_cuts = Arc::unwrap_or_clone(coord.tables.cuts.into_shared());
    assert!(!lex_cuts.is_empty());
    for entry in lex_cuts.iter() {
        let proof = entry.cut().proof();
        assert!(matches!(
            proof.evidence,
            cut_proof::ProofEvidence::Uncertified
        ));
        assert!(!proof.is_rank_one());
    }
}

/// Reduced-space cuts left over from another level have the wrong columns even when the new
/// level's own reduction is the identity.
#[test]
fn identity_setup_drops_cuts_that_are_not_in_working_space() {
    use milp_model::kernel::{cert_policy, cut, cut_proof, metrics};

    let prob = Arc::new(parallel_facilities(2));
    let mut mip_policy = policy::MipPolicy::default();
    mip_policy.presolve.enabled = policy::Switch::Off;
    for (in_working_space, expected) in [(true, 1), (false, 0)] {
        let mut clone_state = super::holds::LexWorkingClone::new((*prob).clone(), &mip_policy);
        let c = cut::Cut::new(
            cut::SeparatorSlot::Cglp,
            vec![(problem::column::Id::new(0), 1)],
            1,
            cut_proof::CutProof::uncertified(validity::ValidityGuard::from_authorized(
                prob.validity(),
                false,
            )),
        );
        let _ = clone_state.carried_cuts.insert(c.unwrap()).unwrap();
        clone_state.cuts_in_working_space = in_working_space;
        let input = super::SingleLevelInput {
            projected_basis: None,
            clone_state,
            active_level: problem::objective::LevelId::new(0),
            held_limits: Vec::new(),
            exact_held: Vec::new(),
            warm_start_points: Vec::new(),
            historical_sub_ticks: 0,
            historical_stats: clock::UnweightedStats::new([0; clock::CounterFamily::COUNT]),
            ablation: milp_model::ablation::AblationOverrides::default(),
        };
        let weights = mip_policy.execution.family_weights();
        let outcome = super::setup::build_or_reuse_level_ctx(
            input,
            super::setup::LevelSetupEnv {
                prob: &prob,
                active_level: problem::objective::LevelId::new(0),
                mip_policy: &mip_policy,
                execution: &exec::Execution::Inline,
                cert_pol: cert_policy::CertificationPolicy::from_policy(mip_policy.cert),
                cancel: None,
                cached_reduced: None,
            },
            super::setup::LevelSetupAccounting {
                global_clock: &mut clock::GlobalClock::new(weights),
                global_metrics: &mut metrics::Metrics::new(),
                heur_scheduler: &heur::scheduler::HeurScheduler::default(),
                heur_delta: heur::scheduler::SchedulerDelta::new(),
                pre_clk: &mut clock::DetClock::new(clock::WorkerId::MAIN, weights),
                #[cfg(feature = "vipr")]
                vipr_recorder: &mut None,
                observer: &mut crate::NullObserver,
            },
        )
        .unwrap();
        let super::setup::SetupOutcome::Ready(ready) = outcome else {
            panic!("setup must hand over a level context");
        };
        assert!(ready.ctx_arc.problems.postsolve.is_identity());
        assert_eq!(ready.input.clone_state.carried_cuts.len(), expected);
        assert!(!ready.input.clone_state.cuts_in_working_space);
    }
}

#[test]
fn run_root_restart_exempts_restarted_root_sub_mip_from_tree_global_headroom() {
    // Build a binary packing/covering problem with fractional root LP (odd cycles + knapsack)
    // and cuts disabled so the restarted root reaches Stage 4 heuristics and records Phase::SubMip.
    let mut mb = problem::builder::Builder::new();
    let n = 40_usize;
    let vars: Vec<_> = (0..n).map(|_| mb.add_binary().unwrap()).collect();
    for i in 0..n {
        let j = (i + 1) % n;
        let k = (i + 7) % n;
        let (vi, vj, vk) = (
            *vars.get(i).expect("var i"),
            *vars.get(j).expect("var j"),
            *vars.get(k).expect("var k"),
        );
        mb.add_linear_domain(
            vec![(vi, 1), (vj, 1), (vk, 1)],
            domain::Range::AtMost(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(
                u32::try_from(i).unwrap(),
            )),
        )
        .unwrap();
    }
    mb.add_linear_domain(
        vars.iter()
            .enumerate()
            .map(|(i, &c)| (c, (i as i64 % 7) + 3))
            .collect(),
        domain::Range::AtLeast(35),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(
            u32::try_from(n).unwrap(),
        )),
    )
    .unwrap();
    mb.add_level(
        problem::objective::Sense::Minimize,
        vars.iter()
            .enumerate()
            .map(|(i, &c)| (c, -((i as i64 % 11) + 5)))
            .collect::<Vec<_>>(),
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = branch::state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let ctx_arc = Arc::new(branch::state::LevelContext::new(bundle, 0, None).unwrap());
    let lowered =
        Arc::new(super::direct::lower_kernel_model(&ctx_arc.problems.kernel_model).unwrap());
    let mut mip_policy = policy::MipPolicy::default();
    mip_policy.presolve.enabled = policy::Switch::Off;
    mip_policy.cuts.enabled = policy::Switch::Off;
    mip_policy.search.par_root.enabled = policy::Switch::Off;
    mip_policy.heur.submip.enabled = policy::Switch::On;
    mip_policy.heur.submip.rens_enabled = policy::Switch::On;

    let mut coord = super::commit::CoordinatorState::new(super::commit::CoordinatorInit {
        mip_policy,
        frontier: branch::store::FrontierQueue::new(mip_policy.branch.node_selection),
        cut_pool: milp_cuts::pool::CutPool::with_capacity(64),
        fixings: branch::reduced_costs::GlobalFixingTable::default(),
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    // Install one valid global fixing so apply_root_restart runs instead of skipping.
    if let Some(&first_var) = vars.first() {
        coord.fixings.table.mutate(None, |tbl| {
            let _ = tbl.merge_fixings(&[branch::reduced_costs::GlobalFixing::new(
                first_var,
                domain::Side::Upper,
                0,
                ctx_arc.objective.base_validity,
            )]);
        });
    }
    let barrier_runner = super::barrier::BarrierRunner::new_with_lowered(
        exec::Execution::Inline,
        exec::SolveId::new(1),
        &ctx_arc,
        Arc::clone(&lowered),
        None,
        &mip_policy,
        0,
    )
    .unwrap();
    let initial_exempt = 12_345_u64;
    let mut tree = super::ResumableTreeState {
        ctx_arc: Arc::clone(&ctx_arc),
        coord,
        barrier_runner,
        steering: branch::pseudocost::SteeringTable::new(),
        root: super::records::RootCarryover {
            basis: None,
            deferred_polish: None,
            initial_postsolve: Arc::clone(&ctx_arc.problems.postsolve),
            initial_root_dual: None,
            sub_mip_sub_ticks: initial_exempt,
        },
        rc_handoff: super::records::ReducedCostHandoff::default(),
        symmetry: super::records::SymmetryRuntime::default(),
        restart: super::records::RestartRuntime {
            restarts_done: 0,
            monitor: super::restart::RestartMonitor::new(0, None, None),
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
    gmetrics.record_phase(super::metrics::Phase::SubMip, initial_exempt);
    let mut heur_scheduler = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
    let mut heur_delta = heur::scheduler::SchedulerDelta::new();
    let env = super::tree_loop::TreeResumeEnv {
        #[cfg(feature = "vipr")]
        prob: &prob,
        active_level: problem::objective::LevelId::new(0),
        mode: super::SolvePhaseMode::Full,
        table_retention: super::restart::finalize::TableRetention::PreserveWorkingSpace,
        mip_policy: &mip_policy,
        cancel: None,
        #[cfg(not(feature = "vipr"))]
        cert_pol: milp_model::kernel::cert_policy::CertificationPolicy::from_policy(
            mip_policy.cert,
        ),
    };
    let sub_mip_before = gmetrics.phase_sub_ticks(super::metrics::Phase::SubMip);
    let _step = super::root_helpers::run_root_restart(
        &mut tree,
        None,
        &env,
        super::SearchAccounting {
            global_clock: &mut gclk,
            global_metrics: &mut gmetrics,
            heur_scheduler: &mut heur_scheduler,
            heur_delta: &mut heur_delta,
            observer: &mut crate::NullObserver,
        },
    )
    .unwrap();
    let sub_mip_after = gmetrics.phase_sub_ticks(super::metrics::Phase::SubMip);
    let sub_mip_delta = sub_mip_after.saturating_sub(sub_mip_before);
    assert!(
        sub_mip_delta > 0,
        "expected restarted root to record positive Phase::SubMip work"
    );
    assert_eq!(
        tree.root.sub_mip_sub_ticks,
        initial_exempt.saturating_add(sub_mip_delta)
    );
    // Construct clean metrics having only the LP + TreeHeuristics phases to verify exact exemption.
    let mut lp_only = super::metrics::Metrics::new();
    lp_only.record_phase(
        super::metrics::Phase::RootLp,
        gmetrics.phase_sub_ticks(super::metrics::Phase::RootLp),
    );
    lp_only.record_phase(
        super::metrics::Phase::NodeLp,
        gmetrics.phase_sub_ticks(super::metrics::Phase::NodeLp),
    );
    lp_only.record_phase(
        super::metrics::Phase::TreeHeuristics,
        gmetrics.phase_sub_ticks(super::metrics::Phase::TreeHeuristics),
    );
    assert!(
        crate::epoch::global_tree_heur_headroom_sub_ticks(&lp_only, 0) > 0,
        "expected positive LP-only headroom so the exemption assertion is non-vacuous"
    );
    assert_eq!(
        crate::epoch::global_tree_heur_headroom_sub_ticks(&gmetrics, tree.root.sub_mip_sub_ticks),
        crate::epoch::global_tree_heur_headroom_sub_ticks(&lp_only, 0)
    );
    assert!(
        crate::epoch::global_tree_heur_headroom_sub_ticks(&gmetrics, initial_exempt)
            < crate::epoch::global_tree_heur_headroom_sub_ticks(
                &gmetrics,
                tree.root.sub_mip_sub_ticks
            )
    );
}

#[test]
fn run_root_restart_carries_steering_gains_and_clears_aux_scores() {
    let mut mb = problem::builder::Builder::new();
    let vars: Vec<_> = (0..6_usize).map(|_| mb.add_binary().unwrap()).collect();
    mb.add_linear_domain(
        vars.iter().map(|&c| (c, 1_i64)).collect(),
        domain::Range::AtLeast(2),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        problem::objective::Sense::Minimize,
        vars.iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap()))
            .collect::<Vec<_>>(),
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = branch::state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let old_ctx = Arc::new(branch::state::LevelContext::new(bundle, 0, None).unwrap());
    let lowered =
        Arc::new(super::direct::lower_kernel_model(&old_ctx.problems.kernel_model).unwrap());
    let mut mip_policy = policy::MipPolicy::default();
    mip_policy.presolve.enabled = policy::Switch::Off;
    mip_policy.cuts.enabled = policy::Switch::Off;
    mip_policy.search.par_root.enabled = policy::Switch::Off;

    let mut coord = super::commit::CoordinatorState::new(super::commit::CoordinatorInit {
        mip_policy,
        frontier: branch::store::FrontierQueue::new(mip_policy.branch.node_selection),
        cut_pool: milp_cuts::pool::CutPool::with_capacity(16),
        fixings: branch::reduced_costs::GlobalFixingTable::default(),
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    if let Some(&first_var) = vars.first() {
        coord.fixings.table.mutate(None, |tbl| {
            assert_eq!(
                tbl.merge_fixings(&[branch::reduced_costs::GlobalFixing::new(
                    first_var,
                    domain::Side::Upper,
                    0,
                    old_ctx.objective.base_validity,
                )]),
                1
            );
        });
    }
    let mut steering = branch::pseudocost::SteeringTable::new();
    for (i, &c) in vars.iter().enumerate() {
        steering.observe_per_unit(c, branch::BranchDirection::Down, 2e-4 + 1e-4 * (i as f64));
        steering.observe_per_unit(c, branch::BranchDirection::Up, 5e-4 + 1e-4 * (i as f64));
        steering.bump_conflict(c, 1.0);
        steering.record_inference(c, 2.0);
        steering.record_closure(c);
        steering.observe_branch_inferences(c, branch::BranchDirection::Up, 3.0);
    }
    let barrier_runner = super::barrier::BarrierRunner::new_with_lowered(
        exec::Execution::Dedicated(exec::WorkerCount::new(2).unwrap()),
        exec::SolveId::new(1),
        &old_ctx,
        lowered,
        None,
        &mip_policy,
        0,
    )
    .unwrap();
    let mut tree = super::ResumableTreeState {
        ctx_arc: Arc::clone(&old_ctx),
        coord,
        barrier_runner,
        steering,
        root: super::records::RootCarryover {
            basis: None,
            deferred_polish: None,
            initial_postsolve: Arc::clone(&old_ctx.problems.postsolve),
            initial_root_dual: None,
            sub_mip_sub_ticks: 0,
        },
        rc_handoff: super::records::ReducedCostHandoff::default(),
        symmetry: super::records::SymmetryRuntime::default(),
        restart: super::records::RestartRuntime {
            restarts_done: 0,
            monitor: super::restart::RestartMonitor::new(0, None, None),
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
    let mut heur_scheduler = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
    let mut heur_delta = heur::scheduler::SchedulerDelta::new();
    let env = super::tree_loop::TreeResumeEnv {
        #[cfg(feature = "vipr")]
        prob: &prob,
        active_level: problem::objective::LevelId::new(0),
        mode: super::SolvePhaseMode::Full,
        table_retention: super::restart::finalize::TableRetention::PreserveWorkingSpace,
        mip_policy: &mip_policy,
        cancel: None,
        #[cfg(not(feature = "vipr"))]
        cert_pol: milp_model::kernel::cert_policy::CertificationPolicy::from_policy(
            mip_policy.cert,
        ),
    };
    let step = super::root_helpers::run_root_restart(
        &mut tree,
        None,
        &env,
        super::SearchAccounting {
            global_clock: &mut gclk,
            global_metrics: &mut gmetrics,
            heur_scheduler: &mut heur_scheduler,
            heur_delta: &mut heur_delta,
            observer: &mut crate::NullObserver,
        },
    )
    .unwrap();
    assert_eq!(step, super::slice_policy::RestartStep::Continue);
    assert!(!Arc::ptr_eq(&old_ctx, &tree.ctx_arc));

    let mut mapped_count = 0_usize;
    for (i, &c) in vars.iter().enumerate() {
        let Some(new_col) = old_ctx
            .problems
            .postsolve
            .unmerged_original_column(c.into())
            .and_then(|o| tree.ctx_arc.problems.postsolve.unmerged_reduced_column(o))
            .map(milp_core::space::coord::PresolvedCol::id)
        else {
            continue;
        };
        mapped_count += 1;
        let expected_down = 2e-4 + 1e-4 * (i as f64);
        let expected_up = 5e-4 + 1e-4 * (i as f64);
        assert_eq!(
            tree.steering
                .side_mean(new_col, branch::BranchDirection::Down),
            Some((expected_down, 1))
        );
        assert_eq!(
            tree.steering
                .side_mean(new_col, branch::BranchDirection::Up),
            Some((expected_up, 1))
        );
        assert_eq!(
            branch::pseudocost::SteeringTable::closure_bonus_of(tree.steering.column(new_col)),
            0.0
        );
        assert_eq!(tree.steering.inference_preferred_direction(new_col), None);
    }
    assert!(mapped_count > 0);
    assert!(!tree.steering.has_conflicts());
    assert!(!tree.steering.has_inferences());
    assert_eq!(
        tree.barrier_runner.worker_slot_steering(0),
        Some(tree.steering.clone())
    );
    assert_eq!(
        tree.barrier_runner.worker_slot_steering(1),
        Some(tree.steering)
    );
}

#[test]
fn run_root_restart_skipped_leaves_steering_unchanged() {
    let mut mb = problem::builder::Builder::new();
    let vars: Vec<_> = (0..4_usize).map(|_| mb.add_binary().unwrap()).collect();
    mb.add_linear_domain(
        vars.iter().map(|&c| (c, 1_i64)).collect(),
        domain::Range::AtLeast(1),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        problem::objective::Sense::Minimize,
        vars.iter().map(|&c| (c, 1_i64)).collect::<Vec<_>>(),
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

    let mut steering = branch::pseudocost::SteeringTable::new();
    if let Some(&v0) = vars.first() {
        steering.observe_per_unit(v0, branch::BranchDirection::Down, 3e-4);
        steering.bump_conflict(v0, 2.0);
        steering.record_inference(v0, 4.0);
        steering.record_closure(v0);
        steering.observe_branch_inferences(v0, branch::BranchDirection::Up, 5.0);
    }
    let before = steering.clone();
    let coord = super::commit::CoordinatorState::new(super::commit::CoordinatorInit {
        mip_policy,
        frontier: branch::store::FrontierQueue::new(mip_policy.branch.node_selection),
        cut_pool: milp_cuts::pool::CutPool::with_capacity(8),
        fixings: branch::reduced_costs::GlobalFixingTable::default(),
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    let barrier_runner = super::barrier::BarrierRunner::new_with_lowered(
        exec::Execution::Inline,
        exec::SolveId::new(1),
        &ctx_arc,
        lowered,
        None,
        &mip_policy,
        0,
    )
    .unwrap();
    let mut tree = super::ResumableTreeState {
        ctx_arc: Arc::clone(&ctx_arc),
        coord,
        barrier_runner,
        steering,
        root: super::records::RootCarryover {
            basis: None,
            deferred_polish: None,
            initial_postsolve: Arc::clone(&ctx_arc.problems.postsolve),
            initial_root_dual: None,
            sub_mip_sub_ticks: 0,
        },
        rc_handoff: super::records::ReducedCostHandoff::default(),
        symmetry: super::records::SymmetryRuntime::default(),
        restart: super::records::RestartRuntime {
            restarts_done: 0,
            monitor: super::restart::RestartMonitor::new(0, None, None),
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
    let mut heur_scheduler = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
    let mut heur_delta = heur::scheduler::SchedulerDelta::new();
    let env = super::tree_loop::TreeResumeEnv {
        #[cfg(feature = "vipr")]
        prob: &prob,
        active_level: problem::objective::LevelId::new(0),
        mode: super::SolvePhaseMode::Full,
        table_retention: super::restart::finalize::TableRetention::PreserveWorkingSpace,
        mip_policy: &mip_policy,
        cancel: None,
        #[cfg(not(feature = "vipr"))]
        cert_pol: milp_model::kernel::cert_policy::CertificationPolicy::from_policy(
            mip_policy.cert,
        ),
    };
    let step = super::root_helpers::run_root_restart(
        &mut tree,
        None,
        &env,
        super::SearchAccounting {
            global_clock: &mut gclk,
            global_metrics: &mut gmetrics,
            heur_scheduler: &mut heur_scheduler,
            heur_delta: &mut heur_delta,
            observer: &mut crate::NullObserver,
        },
    )
    .unwrap();
    assert_eq!(step, super::slice_policy::RestartStep::Continue);
    assert!(Arc::ptr_eq(&ctx_arc, &tree.ctx_arc));
    assert_eq!(tree.steering, before);
}

#[test]
fn run_root_restart_quantum_resume_does_not_double_remap_steering() {
    let mut mb = problem::builder::Builder::new();
    let vars: Vec<_> = (0..180_usize).map(|_| mb.add_binary().unwrap()).collect();
    for r in 0..24_usize {
        let terms: Vec<_> = vars
            .iter()
            .enumerate()
            .filter(|(i, _)| (i + r) % 6 == 0)
            .map(|(_, &v)| (v, 1_i64))
            .collect();
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(
            u32::try_from(r).unwrap_or(0),
        ));
        mb.add_linear_domain(terms, domain::Range::Equal(8), origin)
            .unwrap();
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
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = branch::state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let old_ctx = Arc::new(branch::state::LevelContext::new(bundle, 0, None).unwrap());
    let lowered =
        Arc::new(super::direct::lower_kernel_model(&old_ctx.problems.kernel_model).unwrap());

    let mut mip_policy = policy::MipPolicy::default();
    mip_policy.presolve.enabled = policy::Switch::Off;
    mip_policy.search.par_root.enabled = policy::Switch::On;
    mip_policy.search.par_root.initial_lp_before_spawn = policy::Switch::Off;
    mip_policy.search.before_lp_gate.enabled = policy::Switch::Off;
    mip_policy.execution.workers = policy::WorkerCount::const_clamped(4);
    mip_policy.execution.work_limit = Some(policy::DetBudget::from_ticks(12));

    let mut coord = super::commit::CoordinatorState::new(super::commit::CoordinatorInit {
        mip_policy,
        frontier: branch::store::FrontierQueue::new(mip_policy.branch.node_selection),
        cut_pool: milp_cuts::pool::CutPool::with_capacity(16),
        fixings: branch::reduced_costs::GlobalFixingTable::default(),
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    if let Some(&first_var) = vars.first() {
        coord.fixings.table.mutate(None, |tbl| {
            assert_eq!(
                tbl.merge_fixings(&[branch::reduced_costs::GlobalFixing::new(
                    first_var,
                    domain::Side::Upper,
                    0,
                    old_ctx.objective.base_validity,
                )]),
                1
            );
        });
    }
    let mut steering = branch::pseudocost::SteeringTable::new();
    for &c in vars.iter().take(4) {
        steering.observe_per_unit(c, branch::BranchDirection::Down, 4e-4);
        steering.bump_conflict(c, 1.0);
    }
    let barrier_runner = super::barrier::BarrierRunner::new_with_lowered(
        exec::Execution::Dedicated(exec::WorkerCount::new(4).unwrap()),
        exec::SolveId::new(1),
        &old_ctx,
        lowered,
        None,
        &mip_policy,
        0,
    )
    .unwrap();
    let mut tree = super::ResumableTreeState {
        ctx_arc: Arc::clone(&old_ctx),
        coord,
        barrier_runner,
        steering,
        root: super::records::RootCarryover {
            basis: None,
            deferred_polish: None,
            initial_postsolve: Arc::clone(&old_ctx.problems.postsolve),
            initial_root_dual: None,
            sub_mip_sub_ticks: 0,
        },
        rc_handoff: super::records::ReducedCostHandoff::default(),
        symmetry: super::records::SymmetryRuntime::default(),
        restart: super::records::RestartRuntime {
            restarts_done: 0,
            monitor: super::restart::RestartMonitor::new(0, None, None),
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
    let mut heur_scheduler = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
    let mut heur_delta = heur::scheduler::SchedulerDelta::new();
    let env = super::tree_loop::TreeResumeEnv {
        #[cfg(feature = "vipr")]
        prob: &prob,
        active_level: problem::objective::LevelId::new(0),
        mode: super::SolvePhaseMode::TreeQuantum,
        table_retention: super::restart::finalize::TableRetention::PreserveWorkingSpace,
        mip_policy: &mip_policy,
        cancel: None,
        #[cfg(not(feature = "vipr"))]
        cert_pol: milp_model::kernel::cert_policy::CertificationPolicy::from_policy(
            mip_policy.cert,
        ),
    };
    let first = super::root_helpers::run_root_restart(
        &mut tree,
        None,
        &env,
        super::SearchAccounting {
            global_clock: &mut gclk,
            global_metrics: &mut gmetrics,
            heur_scheduler: &mut heur_scheduler,
            heur_delta: &mut heur_delta,
            observer: &mut crate::NullObserver,
        },
    )
    .unwrap();
    assert_eq!(
        first,
        super::slice_policy::RestartStep::Stopped(clock::StopReason::WorkLimit)
    );
    let pending = tree.restart.pending_root.take().expect("suspended root");
    assert!(!tree.steering.has_conflicts());
    let mapped_col = vars
        .iter()
        .find_map(|&c| {
            old_ctx
                .problems
                .postsolve
                .unmerged_original_column(c.into())
                .and_then(|o| tree.ctx_arc.problems.postsolve.unmerged_reduced_column(o))
                .map(milp_core::space::coord::PresolvedCol::id)
        })
        .expect("mapped column");
    assert_eq!(
        tree.steering
            .side_mean(mapped_col, branch::BranchDirection::Down),
        Some((4e-4, 1))
    );
    // Sentinel conflict bump survives resume only if `apply_root_restart` is bypassed.
    tree.steering.bump_conflict(mapped_col, 1.0);
    let before_resume = tree.steering.clone();

    let _resumed = super::root_helpers::run_root_restart(
        &mut tree,
        Some(pending),
        &env,
        super::SearchAccounting {
            global_clock: &mut gclk,
            global_metrics: &mut gmetrics,
            heur_scheduler: &mut heur_scheduler,
            heur_delta: &mut heur_delta,
            observer: &mut crate::NullObserver,
        },
    )
    .unwrap();
    assert_eq!(tree.steering, before_resume);
    assert!(tree.steering.has_conflicts());
    assert_eq!(
        tree.barrier_runner.worker_slot_steering(0),
        Some(tree.steering)
    );
}
