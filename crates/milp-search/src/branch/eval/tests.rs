//! Unit tests for bound dominance, dual-bound polishing, candidate collection, and post-cut LP budgets.

use std::sync::Arc;

use milp_core::domain;
use milp_core::problem::{builder, column, constraint, objective};
use milp_core::space::{node as space_node, validity};
use milp_exact::number;

use crate::branch::{eval, state, store, tree_cuts};

#[test]
fn bound_dominance_checks_at_most_and_strictly_better_incumbent() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let _ = mb
        .add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let lb_five = number::Rational::from(5_i128);
    assert!(eval::is_bound_dominated(
        &prob,
        objective::Position::Last,
        Some(&lb_five),
        Some(&lb_five),
    ));
}

#[test]
fn node_validity_scopes_non_root_nodes_below_self() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let expected_global = prob.validity();
    let ctx =
        state::LevelContext::new(state::ProblemBundle::unreduced(prob).unwrap(), 0, None).unwrap();

    let root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
    assert_eq!(eval::node_validity(&ctx, &root), Some(expected_global));

    let mut child = store::StoredNode::root(space_node::NodeId::new(0, 7), 0);
    child.tree.depth = 1;
    assert_eq!(
        eval::node_validity(&ctx, &child),
        Some(validity::Validity::below(space_node::NodeId::new(0, 7)))
    );
}

#[test]
fn node_validity_refuses_a_foreign_base_scope_instead_of_widening_its_reach() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let mut ctx =
        state::LevelContext::new(state::ProblemBundle::unreduced(prob).unwrap(), 0, None).unwrap();
    let cutoff = ctx.objective.cutoff_validity();
    let mut child = store::StoredNode::root(space_node::NodeId::new(0, 7), 0);
    child.tree.depth = 1;

    ctx.objective.base_validity = cutoff;
    let scoped = eval::node_validity(&ctx, &child).expect("a global base joins every node");
    assert_eq!(scoped.reach(), cutoff.reach());
    assert_eq!(
        scoped.region(),
        validity::Region::Below(space_node::NodeId::new(0, 7))
    );

    let foreign = validity::Validity::below(space_node::NodeId::new(0, 3));
    ctx.objective.base_validity = cutoff.join(foreign).unwrap();
    assert_eq!(eval::node_validity(&ctx, &child), None);
}

#[test]
fn should_polish_dual_bound_triggers_for_small_gap_or_integer_lattice_window() {
    use milp_model::policy;

    let inc = milp_exact::number::Rational::from(100_i128);
    let lb_wide = milp_exact::number::Rational::from(99_i128);
    let lb_near_int = milp_exact::number::Rational::new(999_999, 10_000).unwrap();
    // Absent incumbent must never polish, even when node_lb is within 1e-5 below an integer.
    assert!(!eval::polish::should_polish_dual_bound(
        policy::CertifiedMode::Off,
        None,
        Some(&lb_wide),
    ));
    assert!(!eval::polish::should_polish_dual_bound(
        policy::CertifiedMode::Off,
        None,
        Some(&lb_near_int),
    ));
    assert!(!eval::polish::should_polish_dual_bound(
        policy::CertifiedMode::Vipr,
        Some(&inc),
        Some(&milp_exact::number::Rational::new(999_999_999, 10_000_000).unwrap()),
    ));
    // Wide gap (> 1e-7 * max(1, |inc|)) must not polish.
    assert!(!eval::polish::should_polish_dual_bound(
        policy::CertifiedMode::Off,
        Some(&inc),
        Some(&lb_near_int),
    ));
    // Zero or negative gap must not polish.
    assert!(!eval::polish::should_polish_dual_bound(
        policy::CertifiedMode::Off,
        Some(&inc),
        Some(&inc),
    ));
    // Within 1e-7 * max(1, |inc|) and non-Vipr must polish.
    let lb_tiny_gap = milp_exact::number::Rational::new(999_999_990, 10_000_000).unwrap();
    assert!(eval::polish::should_polish_dual_bound(
        policy::CertifiedMode::Off,
        Some(&inc),
        Some(&lb_tiny_gap),
    ));
    assert!(eval::polish::should_polish_dual_bound(
        policy::CertifiedMode::Checked,
        Some(&inc),
        Some(&lb_tiny_gap),
    ));
}

#[test]
fn post_cut_lp_resolve_respects_remaining_frame_budget() {
    use milp_core::clock;
    use milp_cuts::pool;
    use milp_model::kernel::cut;
    use milp_model::kernel::metrics as kernel_metrics;
    use milp_model::lp_bridge::session;
    use milp_model::policy;
    use milp_simplex::solve as simplex_solve;

    for copies in [1_usize, 2, 4] {
        let mut mb = builder::Builder::new();
        let mut obj_terms = Vec::with_capacity(copies * 2);
        for i in 0..copies {
            let x0 = mb.add_binary().unwrap();
            let x1 = mb.add_binary().unwrap();
            mb.add_linear_domain(
                vec![(x0, 2), (x1, 2)],
                domain::Range::AtLeast(3),
                constraint::Origin::Model(constraint::Tag::new(u32::try_from(i).unwrap())),
            )
            .unwrap();
            obj_terms.push((x0, 1_i64));
            obj_terms.push((x1, 2_i64));
        }
        mb.add_level(
            objective::Sense::Minimize,
            obj_terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let mut mip = policy::MipPolicy::default();
        mip.cuts.family_bits = 1_u32 << cut::SeparatorSlot::Gomory.bit();
        let mut lp =
            session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
        let tr = crate::branch::test_helpers::trail_from_problem(&ctx.problems.problem).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let session::LpOutcome::Optimal { primal, .. } = lp
            .solve(
                session::LpRequest::from_policy(&mip.lp_bridge),
                None,
                &mut clk,
            )
            .unwrap()
        else {
            panic!("copies={copies}: expected initial Optimal LP");
        };

        let nid = space_node::NodeId::new(0, 2);
        let mut node = store::StoredNode::root(nid, 0);
        node.tree.depth = 1;
        let mut cuts_policy = mip.cuts;
        cuts_policy.family_bits = 1_u32 << cut::SeparatorSlot::Gomory.bit();

        // Measure an uncapped cut round first to calibrate a frame strictly smaller than
        // separation + post-cut LP re-solve (`total_unframed_sub - 1`), so cuts still apply
        // while the post-cut LP re-solve hits the remaining frame budget cleanly.
        let mut unframed_lp =
            session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
        let _ = unframed_lp
            .solve(
                session::LpRequest::from_policy(&mip.lp_bridge),
                None,
                &mut clk,
            )
            .unwrap();
        let mut unframed_pool = pool::CutPool::with_capacity(64);
        let mut unframed_metrics = kernel_metrics::MetricsDelta::new();
        let before_unframed = clk.spent_sub_ticks();
        let unframed_res = crate::branch::test_helpers::run_node_cut_round(
            tree_cuts::NodeCutRoundRequest {
                ctx: &ctx,
                node: &node,
                primals: &primal,
                cuts_policy,
                lp_cutoff: None,
                cancel: None,
            },
            &tr,
            &mut unframed_lp,
            &mut unframed_pool,
            &mut unframed_metrics,
            &mut clk,
        )
        .unwrap();
        let total_unframed_sub = clk.spent_sub_ticks().saturating_sub(before_unframed);
        assert!(
            unframed_res.cuts_applied_count > 0,
            "copies={copies}: expected Gomory cuts applied"
        );
        assert!(
            total_unframed_sub > 1,
            "copies={copies}: expected non-trivial unframed work"
        );

        let mut framed_pool = pool::CutPool::with_capacity(64);
        let mut framed_metrics = kernel_metrics::MetricsDelta::new();
        let frame_cap = (total_unframed_sub / 2).max(1);
        let mut frame = clk.push_frame_sub_ticks(frame_cap);
        let framed_res = crate::branch::test_helpers::run_node_cut_round(
            tree_cuts::NodeCutRoundRequest {
                ctx: &ctx,
                node: &node,
                primals: &primal,
                cuts_policy,
                lp_cutoff: None,
                cancel: None,
            },
            &tr,
            &mut lp,
            &mut framed_pool,
            &mut framed_metrics,
            frame.clock_mut(),
        )
        .unwrap();
        let _ = frame.finish();
        assert!(
            framed_res.cuts_applied_count > 0,
            "copies={copies}: expected cuts applied before post-cut LP budget halt"
        );
        assert!(
            matches!(
                framed_res.resolved_lp,
                Some(session::LpOutcome::Unsolved {
                    cause: simplex_solve::Cause::Budget,
                    ..
                })
            ),
            "copies={copies}: expected post-cut LP resolve to halt on Budget, got {:?}",
            framed_res.resolved_lp
        );
    }
}

#[test]
fn collect_fractional_candidates_basic_matches_dense_across_width_ladder() {
    use milp_core::clock;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    for (cols, upper_rhs) in [(4_usize, 5_i64), (32, 5), (256, 5), (32, 4)] {
        let mut b = builder::Builder::new();
        let mut vars = Vec::with_capacity(cols);
        for _ in 0..cols {
            vars.push(b.add_binary().unwrap());
        }
        let t0: Vec<_> = vars.iter().map(|&c| (c, 2_i64)).collect();
        let t1: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from((i % 3) + 1).unwrap_or(1)))
            .collect();
        b.add_linear_domain(
            t0,
            domain::Range::AtMost(upper_rhs),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        b.add_linear_domain(
            t1,
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, -i64::try_from((i % 7) + 1).unwrap_or(1)))
            .collect();
        b.add_level(
            objective::Sense::Minimize,
            obj,
            0_i64,
            objective::HoldRule::Exact,
        )
        .unwrap();
        let prob = Arc::new(b.build().unwrap());
        let tr = crate::branch::test_helpers::trail_from_problem(&prob).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let req = session::LpRequest::from_policy(&lp_pol);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let primals = match lp.solve(req, None, &mut clk).unwrap() {
            session::LpOutcome::Optimal { primal, .. } => primal,
            other => panic!("cols={cols}: unexpected {other:?}"),
        };

        let conflict_scores: Vec<f64> = (0..cols)
            .map(|i| f64::from(u32::try_from(i % 5).unwrap()))
            .collect();
        let inference_gains: Vec<u64> = (0..cols)
            .map(|i| u64::try_from((i % 4) * 10).unwrap_or(0))
            .collect();
        let mut expected = Vec::new();
        eval::candidates::fill_fractional_candidates_dense(
            &prob,
            &tr,
            &primals,
            &conflict_scores,
            4.0,
            &inference_gains,
            &mut expected,
        );
        let mut basic = Vec::new();
        eval::candidates::fill_fractional_candidates_basic_dense(
            &prob,
            &tr,
            &primals,
            eval::candidates::DenseCandidateScores {
                conflict_scores: &conflict_scores,
                conflict_max: 4.0,
                inference_gains: &inference_gains,
            },
            lp.basic_mip_columns(),
            &mut basic,
        );
        assert_eq!(basic, expected, "cols={cols}, rhs={upper_rhs}");
        let basic_ids: Vec<column::Id> = lp.basic_mip_columns().collect();
        assert_eq!(
            eval::candidates::has_fractional_integer_in(
                &prob,
                &tr,
                &primals,
                basic_ids.into_iter()
            ),
            !expected.is_empty()
        );
    }
}
