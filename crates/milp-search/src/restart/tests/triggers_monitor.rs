use std::sync::Arc;

use milp_core::{clock, domain, problem, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::policy;

use crate::branch::{reduced_costs, state, store};
use crate::{self as search, commit};

/// Moves the pseudocost table to the revision from which restarts count it as mature.
fn mature_pseudocosts(coord: &mut commit::CoordinatorState) {
    while coord.tables.pseudocosts.rev() < 64 {
        coord.tables.pseudocosts.mutate(None, |_| ());
    }
}

#[test]
fn restart_work_interval_scales_smoothly_with_sqrt_cols_without_node_floor() {
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..100).map(|_| b.add_binary().expect("x")).collect();
    b.add_linear_domain(
        vars.iter().map(|&v| (v, 1)).collect(),
        domain::Range::AtLeast(10),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("c0");
    b.add_level(
        problem::objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1)),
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
    for &v in vars.iter().take(40) {
        let _ = fixings.merge_fixings(&[reduced_costs::GlobalFixing::new(
            v,
            domain::Side::Lower,
            1,
            ctx.problems.problem.validity(),
        )]);
    }
    let coord = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: mip,
        frontier,
        cut_pool: pool::CutPool::with_capacity(8),
        fixings,
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: Some(number::Rational::from(10_i64)),
        held_limits: Vec::new(),
        root_primals: None,
    });

    // 100 cols -> cols_sqrt = 10, scale = 150 -> 10 * 150 * 8 = 12_000 WU (independent of node count).
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let mut m = metrics::Metrics::new();
    m.record_phase(metrics::Phase::NodeLp, wu(11_999));
    assert_eq!(
        super::super::evaluate_restart(&coord, &ctx, &m, &mip, 0, None, None),
        super::super::RestartDecision::None
    );

    m.record_phase(metrics::Phase::NodeLp, wu(1));
    assert_ne!(
        super::super::evaluate_restart(&coord, &ctx, &m, &mip, 0, None, None),
        super::super::RestartDecision::None
    );
}

#[test]
fn tree_entry_restart_follows_the_fixing_fraction_without_a_work_delay_across_ladder() {
    for n in [16_usize, 48, 128] {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        b.add_linear_domain(
            vars.iter().map(|&v| (v, 1)).collect(),
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let mip = policy::MipPolicy::default();
        let coord_with = |fixed: usize| {
            let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
            frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
            let mut fixings = reduced_costs::GlobalFixingTable::new();
            let fix: Vec<_> = vars
                .iter()
                .take(fixed)
                .map(|&v| {
                    reduced_costs::GlobalFixing::new(
                        v,
                        domain::Side::Upper,
                        0,
                        ctx.problems.problem.validity(),
                    )
                })
                .collect();
            let _ = fixings.merge_fixings(&fix);
            commit::CoordinatorState::new(commit::CoordinatorInit {
                mip_policy: mip,
                frontier,
                cut_pool: pool::CutPool::with_capacity(8),
                fixings,
                incumbent: None,
                incumbent_kernel_pool: Vec::new(),
                best_dual_bound: Some(number::Rational::zero()),
                held_limits: Vec::new(),
                root_primals: None,
            })
        };
        let progress =
            usize::try_from(mip.search.epoch.restart.progress_per_mille.get()).expect("per mille");
        let below = coord_with(n * progress / 1_000 - 1);
        let at = coord_with((n * progress).div_ceil(1_000));
        assert!(
            !super::super::should_restart_at_tree_entry(&below, &ctx, &mip, 0),
            "n={n}"
        );
        assert!(
            super::super::should_restart_at_tree_entry(&at, &ctx, &mip, 0),
            "n={n}"
        );
        let max = mip.search.epoch.restart.max_restarts.get();
        assert!(!super::super::should_restart_at_tree_entry(
            &at, &ctx, &mip, max
        ));
        let mut vipr = mip;
        vipr.cert.mode = policy::CertifiedMode::Vipr;
        assert!(!super::super::should_restart_at_tree_entry(
            &at, &ctx, &vipr, 0
        ));
    }
}

#[test]
fn clairvoyant_stall_ema_restart_triggers_on_divergence_and_escalates_cleanly() {
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..16).map(|_| b.add_binary().expect("x")).collect();
    b.add_linear_domain(
        vars.iter().map(|&v| (v, 1)).collect(),
        domain::Range::AtLeast(4),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("c0");
    b.add_level(
        problem::objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1)),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();

    // 16 cols -> cols_sqrt = 4, sqrt_scale = 150 -> base_min_work = 4 * 150 * 8 = 4_800 WU.
    // Clairvoyant requires 2x = 9_600 WU at restarts_done = 0, and 4x = 19_200 WU at restarts_done = 1.
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
    frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));

    // 1 mappable fixing (below high_fixings ratio), so clairvoyant stall triggers RestartRoot
    // when mappable fixings exist, or CleanFrontier when learned state exists without fixings.
    let mut fixings = reduced_costs::GlobalFixingTable::new();
    let _ = fixings.merge_fixings(&[reduced_costs::GlobalFixing::new(
        vars.first().copied().expect("var0"),
        domain::Side::Upper,
        0,
        ctx.problems.problem.validity(),
    )]);
    let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: mip,
        frontier,
        cut_pool: pool::CutPool::with_capacity(8),
        fixings,
        incumbent: Some(crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: vec![number::Rational::from(1_i64); 16],
                objective: number::Rational::from(16_i64),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![number::Rational::from(16_i64)],
        )),
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: Some(number::Rational::from(4_i64)),
        held_limits: Vec::new(),
        root_primals: None,
    });

    let mut monitor = super::super::RestartMonitor::new(
        0,
        coord.primal_dual.best_dual_bound.as_ref(),
        coord.primal_dual.incumbent.as_ref(),
    );
    // Simulate an initial productive epoch followed by sustained dual/primal stall.
    let mut m = metrics::Metrics::new();
    m.record_phase(metrics::Phase::RootLp, wu(1_000));
    m.record_phase(metrics::Phase::NodeLp, wu(1_000));
    monitor.record_epoch(
        wu(1_000),
        Some(&number::Rational::from(6_i64)),
        coord.primal_dual.incumbent.as_ref(),
        super::super::EpochProgress {
            dual: super::super::DualProgress::Improved,
            primal: super::super::PrimalProgress::Unchanged,
        },
        wu(1_000),
    );
    m.record_phase(metrics::Phase::NodeLp, wu(10_000));
    monitor.record_epoch(
        wu(11_000),
        Some(&number::Rational::from(6_i64)),
        coord.primal_dual.incumbent.as_ref(),
        super::super::EpochProgress {
            dual: super::super::DualProgress::Unchanged,
            primal: super::super::PrimalProgress::Unchanged,
        },
        wu(1_000),
    );

    // Feed tree_estimate with diverging remaining work (>> 4x root cost and >> 2x elapsed lp_work).
    let mut est = milp_model::kernel::estimate::TreeEstimator::default();
    est.begin_barrier(0, wu(1_000), Some(4.0));
    let mut view = milp_model::kernel::estimate::FrontierView {
        incumbent: Some(16.0),
        ..Default::default()
    };
    view.insert(1, Some(4.0));
    let _ = est.end_barrier(wu(2_000), &view);
    let _ = est.end_barrier(wu(5_000), &view);
    let prog = est.end_barrier(wu(100_000), &view);
    m.record_tree_progress(prog);
    assert!(prog.remaining_work_sub_ticks().unwrap_or(0) > wu(50_000));

    assert_eq!(
        super::super::evaluate_restart(
            &coord,
            &ctx,
            &m,
            &mip,
            0,
            Some(&number::Rational::from(4_i64)),
            Some(&monitor),
        ),
        super::super::RestartDecision::RestartRoot
    );

    // Escalated DetClock threshold blocks immediate re-trigger at restarts_done = 1.
    assert_eq!(
        super::super::evaluate_restart(
            &coord,
            &ctx,
            &m,
            &mip,
            1,
            Some(&number::Rational::from(4_i64)),
            Some(&monitor),
        ),
        super::super::RestartDecision::None
    );

    // Guarded cleanly when RestartRule::Off or CertifiedMode::Vipr.
    let mut off = mip;
    off.execution.restart_rule = policy::RestartRule::Off;
    assert_eq!(
        super::super::evaluate_restart(
            &coord,
            &ctx,
            &m,
            &off,
            0,
            Some(&number::Rational::from(4_i64)),
            Some(&monitor),
        ),
        super::super::RestartDecision::None
    );
    let mut vipr = mip;
    vipr.cert.mode = policy::CertifiedMode::Vipr;
    assert_eq!(
        super::super::evaluate_restart(
            &coord,
            &ctx,
            &m,
            &vipr,
            0,
            Some(&number::Rational::from(4_i64)),
            Some(&monitor),
        ),
        super::super::RestartDecision::None
    );

    // With zero global fixings and matured pseudocosts, clairvoyant stall triggers CleanFrontier.
    coord
        .fixings
        .table
        .replace(Arc::new(reduced_costs::GlobalFixingTable::new()));
    mature_pseudocosts(&mut coord);
    assert_eq!(
        super::super::evaluate_restart(
            &coord,
            &ctx,
            &m,
            &mip,
            0,
            Some(&number::Rational::from(4_i64)),
            Some(&monitor),
        ),
        super::super::RestartDecision::CleanFrontier
    );

    // CleanFrontier deltas must carry depth 0 so global fixings are not treated as depth-1 branches.
    let mut fixed_again = reduced_costs::GlobalFixingTable::new();
    let _ = fixed_again.merge_fixings(&[reduced_costs::GlobalFixing::new(
        vars.first().copied().expect("var0"),
        domain::Side::Upper,
        0,
        ctx.problems.problem.validity(),
    )]);
    coord.fixings.table.replace(Arc::new(fixed_again));
    assert_eq!(
        super::super::root_restart::apply_clean_frontier_restart(
            &mut coord, &ctx, None, &mip, &mut m
        )
        .expect("clean frontier restart"),
        super::super::root_restart::CleanFrontierOutcome::Applied
    );
    let cleaned_root = coord.tree.open.pop_queued().expect("cleaned root");
    assert!(
        cleaned_root
            .payload
            .deltas
            .iter()
            .all(|d| d.depth == Some(0)),
        "clean-frontier global fixings must carry depth 0"
    );
}

#[test]
fn extreme_bounds_never_poison_restart_monitor_velocity_ema() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let mag = num_bigint::BigInt::from(10_u32).pow(308);
    let big_neg = number::Rational::from_bigint_parts(-mag.clone(), num_bigint::BigInt::from(1))
        .expect("-1e308");
    let big_pos =
        number::Rational::from_bigint_parts(mag, num_bigint::BigInt::from(1)).expect("1e308");
    let inc_pos = crate::test_support::incumbent(
        heur::PrimalCandidate {
            values: Vec::new(),
            objective: big_pos.clone(),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        vec![big_pos.clone()],
    );
    let inc_neg = crate::test_support::incumbent(
        heur::PrimalCandidate {
            values: Vec::new(),
            objective: big_neg.clone(),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        vec![big_neg.clone()],
    );

    let mut monitor = super::super::RestartMonitor::new(0, Some(&big_neg), Some(&inc_pos));
    monitor.record_epoch(
        wu(1_000),
        Some(&big_pos),
        Some(&inc_pos),
        super::super::EpochProgress {
            dual: super::super::DualProgress::Improved,
            primal: super::super::PrimalProgress::Unchanged,
        },
        wu(1_000),
    );
    monitor.record_epoch(
        wu(2_000),
        Some(&big_neg),
        Some(&inc_neg),
        super::super::EpochProgress {
            dual: super::super::DualProgress::Unchanged,
            primal: super::super::PrimalProgress::Improved,
        },
        wu(1_000),
    );
    assert!(monitor.dual_velocity_ema.is_finite());
    assert!(monitor.primal_velocity_ema.is_finite());
    assert!(monitor.peak_velocity_ema.is_finite());
}

#[test]
fn first_incumbent_epoch_does_not_spike_peak_velocity_ema() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let dual0 = number::Rational::from(0_i64);
    let dual10 = number::Rational::from(10_i64);
    let inc100 = crate::test_support::incumbent(
        heur::PrimalCandidate {
            values: Vec::new(),
            objective: number::Rational::from(100_i64),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        vec![number::Rational::from(100_i64)],
    );
    let inc90 = crate::test_support::incumbent(
        heur::PrimalCandidate {
            values: Vec::new(),
            objective: number::Rational::from(90_i64),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        vec![number::Rational::from(90_i64)],
    );

    let mut monitor = super::super::RestartMonitor::new(0, Some(&dual0), None);
    // Short epoch landing the first incumbent must seed last_incumbent_obj without a spike.
    monitor.record_epoch(
        wu(1),
        Some(&dual0),
        Some(&inc100),
        super::super::EpochProgress {
            dual: super::super::DualProgress::Unchanged,
            primal: super::super::PrimalProgress::Improved,
        },
        wu(1_000),
    );
    assert_eq!(monitor.last_incumbent_obj, Some(100.0));
    assert_eq!(monitor.primal_velocity_ema, 0.0);
    assert_eq!(monitor.peak_velocity_ema, 0.0);

    // Subsequent normal dual-velocity epoch sets the peak from real dual progress.
    monitor.record_epoch(
        wu(1_001),
        Some(&dual10),
        Some(&inc100),
        super::super::EpochProgress {
            dual: super::super::DualProgress::Improved,
            primal: super::super::PrimalProgress::Unchanged,
        },
        wu(1_000),
    );
    assert!(monitor.dual_velocity_ema > 0.0);
    assert_eq!(monitor.primal_velocity_ema, 0.0);
    assert_eq!(monitor.peak_velocity_ema, monitor.dual_velocity_ema);

    // A real subsequent incumbent improvement yields positive primal velocity.
    monitor.record_epoch(
        wu(2_001),
        Some(&dual10),
        Some(&inc90),
        super::super::EpochProgress {
            dual: super::super::DualProgress::Unchanged,
            primal: super::super::PrimalProgress::Improved,
        },
        wu(1_000),
    );
    assert!(monitor.primal_velocity_ema > 0.0);

    // First incumbent arriving alongside a dual improvement counts only dual_gain,
    // normalized against the newly landed incumbent objective.
    let mut both = super::super::RestartMonitor::new(0, Some(&dual0), None);
    both.record_epoch(
        wu(1_000),
        Some(&dual10),
        Some(&inc100),
        super::super::EpochProgress {
            dual: super::super::DualProgress::Improved,
            primal: super::super::PrimalProgress::Improved,
        },
        wu(1_000),
    );
    let expected_dual = (1.0 - (-1.0_f64).exp()) * (10.0 / 100.0) / 1_000.0;
    assert_eq!(both.last_incumbent_obj, Some(100.0));
    assert_eq!(both.primal_velocity_ema, 0.0);
    assert!((both.dual_velocity_ema - expected_dual).abs() < 1e-12);
    assert_eq!(both.peak_velocity_ema, both.dual_velocity_ema);
}

#[test]
fn clairvoyant_stall_scaling_ladder_and_end_to_end_solve() {
    use milp_core::{check, exec};

    use crate::SolveDriver as _;

    let wu = clock::DetClock::work_units_to_sub_ticks;
    let mip = policy::MipPolicy::default();

    // 1. Escalating DetClock threshold across column counts [16, 64, 256] and restarts_done 0..=5.
    for cols_n in [16_usize, 64, 256] {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..cols_n).map(|_| b.add_binary().expect("x")).collect();
        b.add_linear_domain(
            vars.iter().map(|&v| (v, 1)).collect(),
            domain::Range::AtLeast(4),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(prob).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();

        let cols_sqrt = milp_core::util::integer_sqrt(cols_n as u64).max(1);
        let sqrt_scale = u64::from(mip.search.epoch.restart.sqrt_scale_per_mille.get());
        let base_wu = cols_sqrt.saturating_mul(sqrt_scale).saturating_mul(8);

        let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
        frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
        let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier,
            cut_pool: pool::CutPool::with_capacity(8),
            fixings: reduced_costs::GlobalFixingTable::new(),
            incumbent: Some(crate::test_support::incumbent(
                heur::PrimalCandidate {
                    values: vec![number::Rational::from(1_i64); cols_n],
                    objective: number::Rational::from(i128::try_from(cols_n).expect("cols")),
                    source: heur::CandidateSource::Rounding,
                    rule: None,
                },
                vec![number::Rational::from(
                    i128::try_from(cols_n).expect("cols"),
                )],
            )),
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(number::Rational::from(4_i64)),
            held_limits: Vec::new(),
            root_primals: None,
        });
        mature_pseudocosts(&mut coord);

        for restarts_done in 0..=5_u32 {
            let threshold_wu = base_wu.saturating_mul(2_u64 << restarts_done.min(4));
            let below_wu = threshold_wu.saturating_sub(1);

            let mut est = milp_model::kernel::estimate::TreeEstimator::default();
            est.begin_barrier(0, wu(1), Some(4.0));
            let mut view = milp_model::kernel::estimate::FrontierView {
                incumbent: Some(cols_n as f64),
                ..Default::default()
            };
            view.insert(1, Some(4.0));
            let _ = est.end_barrier(wu(10), &view);
            let _ = est.end_barrier(wu(100), &view);
            let prog = est.end_barrier(wu(threshold_wu.saturating_mul(16)), &view);

            let mut mon_below = super::super::RestartMonitor::new(
                0,
                coord.primal_dual.best_dual_bound.as_ref(),
                coord.primal_dual.incumbent.as_ref(),
            );
            mon_below.record_epoch(
                wu(1),
                Some(&number::Rational::from(5_i64)),
                coord.primal_dual.incumbent.as_ref(),
                super::super::EpochProgress {
                    dual: super::super::DualProgress::Improved,
                    primal: super::super::PrimalProgress::Unchanged,
                },
                wu(1_000),
            );
            mon_below.record_epoch(
                wu(below_wu),
                Some(&number::Rational::from(5_i64)),
                coord.primal_dual.incumbent.as_ref(),
                super::super::EpochProgress {
                    dual: super::super::DualProgress::Unchanged,
                    primal: super::super::PrimalProgress::Unchanged,
                },
                wu(1_000),
            );
            let mut m_below = metrics::Metrics::new();
            m_below.record_phase(metrics::Phase::NodeLp, wu(below_wu));
            m_below.record_tree_progress(prog);
            assert_eq!(
                super::super::evaluate_restart(
                    &coord,
                    &ctx,
                    &m_below,
                    &mip,
                    restarts_done,
                    Some(&number::Rational::from(4_i64)),
                    Some(&mon_below),
                ),
                super::super::RestartDecision::None,
                "cols={cols_n} restarts_done={restarts_done}: below threshold must not fire"
            );

            let mut mon_at = super::super::RestartMonitor::new(
                0,
                coord.primal_dual.best_dual_bound.as_ref(),
                coord.primal_dual.incumbent.as_ref(),
            );
            mon_at.record_epoch(
                wu(1),
                Some(&number::Rational::from(5_i64)),
                coord.primal_dual.incumbent.as_ref(),
                super::super::EpochProgress {
                    dual: super::super::DualProgress::Improved,
                    primal: super::super::PrimalProgress::Unchanged,
                },
                wu(1_000),
            );
            mon_at.record_epoch(
                wu(threshold_wu.saturating_add(1)),
                Some(&number::Rational::from(5_i64)),
                coord.primal_dual.incumbent.as_ref(),
                super::super::EpochProgress {
                    dual: super::super::DualProgress::Unchanged,
                    primal: super::super::PrimalProgress::Unchanged,
                },
                wu(1_000),
            );
            let mut m_at = metrics::Metrics::new();
            m_at.record_phase(metrics::Phase::NodeLp, wu(threshold_wu));
            m_at.record_tree_progress(prog);
            assert_eq!(
                super::super::evaluate_restart(
                    &coord,
                    &ctx,
                    &m_at,
                    &mip,
                    restarts_done,
                    Some(&number::Rational::from(4_i64)),
                    Some(&mon_at),
                ),
                super::super::RestartDecision::CleanFrontier,
                "cols={cols_n} restarts_done={restarts_done}: at escalated threshold must fire"
            );
        }
    }

    // 2. End-to-end KernelSearchDriver solve triggering a mid-tree clairvoyant stall restart
    //    (without tree-entry fixings) and solving to exact optimality.
    let mut b = problem::builder::Builder::new();
    let mut cycles = Vec::with_capacity(8);
    let mut all_vars = Vec::with_capacity(40);
    for _ in 0..8 {
        let cyc: Vec<_> = (0..5).map(|_| b.add_binary().expect("c")).collect();
        all_vars.extend_from_slice(&cyc);
        cycles.push(cyc);
    }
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
    b.add_level(
        problem::objective::Sense::Minimize,
        all_vars.iter().map(|&v| (v, 1_i64)).collect::<Vec<_>>(),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");

    let mut pol = policy::MipPolicy::default();
    pol.presolve.enabled = policy::Switch::Off;
    pol.cuts.enabled = policy::Switch::Off;
    pol.heur.enabled = policy::Switch::Off;
    pol.symmetry.enabled = policy::Switch::Off;
    pol.search.epoch.epoch_work_budget = policy::DetBudget::from_ticks(1);
    pol.search.epoch.restart.sqrt_scale_per_mille = policy::PerMille::const_clamped(1);

    let mut drv = search::KernelSearchDriver;
    let mut obs = search::NullObserver;
    let out = drv
        .solve(
            search::SearchRequest::new(&prob, &pol, exec::Execution::Inline),
            &mut obs,
        )
        .expect("solve");
    assert_eq!(out.status, search::SolveStatus::Optimal);
    assert!(
        out.metrics.restarts() >= 1,
        "expected mid-tree clairvoyant stall restart, got {}",
        out.metrics.restarts()
    );
    let inc = out.incumbent.as_ref().expect("optimal incumbent");
    assert_eq!(inc.point.objective, number::Rational::from(24_i64));
    assert!(check::check_problem(&prob, &inc.point.values, check::CheckMode::Integral).is_ok());
}
