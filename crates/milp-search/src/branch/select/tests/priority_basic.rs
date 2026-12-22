use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, metadata};
use milp_core::space::node as space_node;
use milp_model::policy;

use super::super::budget;
use crate::branch::{self, select, test_helpers};

#[test]
fn first_index_cursor_matches_linear_find_across_ladder() {
    for k in 1..=3_u32 {
        // Insertion-ordered keys with duplicates and gaps, queried by a sorted superset.
        let keys: Vec<u32> = (0..4 * k).map(|i| (i * 7 + k) % (3 * k)).collect();
        let mut queries: Vec<u32> = (0..4 * k).collect();
        queries.extend(keys.iter().copied());
        queries.sort_unstable();
        let mut order = Vec::new();
        budget::FirstIndexCursor::fill_order(keys.iter().copied(), &mut order);
        let mut cursor = budget::FirstIndexCursor::from_sorted(&order);
        for q in queries {
            let naive = keys.iter().position(|&key| key == q);
            assert_eq!(cursor.seek(q), naive, "k={k} q={q}");
        }
    }
}

#[test]
fn reliability_selector_respects_priority_and_deterministic_tiebreak() {
    let mut sel = select::ReliabilitySelector::new(7);
    let pol = policy::BranchPolicy::default();
    let metrics = milp_model::kernel::metrics::Metrics::new();
    let candidates = vec![
        branch::BranchCandidate {
            col: column::Id::new(2),
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 100,
            inference_gain_ppm: 100,
            priority_class: metadata::PriorityClass::new(2),
        },
        branch::BranchCandidate {
            col: column::Id::new(1),
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
        branch::BranchCandidate {
            col: column::Id::new(0),
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
    ];
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let step = sel
        .select_branch(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 0,
                policy: &pol,
                candidates: &candidates,
                metrics: &metrics,
            },
            &mut clk,
        )
        .unwrap();
    // Priority 0 beats priority 2, and column 0 beats column 1 on equal scores.
    assert_eq!(step.selected_col, column::Id::new(0));
}

#[test]
fn select_with_lp_probes_and_applies_forced_fixing_when_one_arm_fathoms() {
    use milp_model::lp_bridge::session;

    let mut mb = milp_core::problem::builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    // 2 x0 + 2 x1 >= 3, 2 x2 + 2 x3 >= 1, min x0 + 2 x1 + x2 + 2 x3 -> LP optimal
    // (x0=1, x1=0.5, x2=0.5, x3=0); probing x1<=0 fathoms -> fixes x1>=1!
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 2)],
        domain::Range::AtLeast(3),
        milp_core::problem::constraint::Origin::Model(milp_core::problem::constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x2, 2), (x3, 2)],
        domain::Range::AtLeast(1),
        milp_core::problem::constraint::Origin::Model(milp_core::problem::constraint::Tag::new(1)),
    )
    .unwrap();
    mb.add_level(
        milp_core::problem::objective::Sense::Minimize,
        vec![(x0, 1), (x1, 2), (x2, 1), (x3, 2)],
        0_i64,
        milp_core::problem::objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let parent_obj = match lp
        .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
        .unwrap()
    {
        session::LpOutcome::Optimal {
            objective_approx, ..
        } => objective_approx,
        other => panic!("unexpected LP outcome {other:?}"),
    };

    let mut tr = test_helpers::trail_from_problem(&prob).unwrap();
    let mut sel = select::ReliabilitySelector::new(5);
    let pol = policy::BranchPolicy::default();
    let metrics = milp_model::kernel::metrics::Metrics::new();
    let cands = vec![
        branch::BranchCandidate {
            col: x1,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 100,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
        branch::BranchCandidate {
            col: x2,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 10,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
    ];
    let before_ticks = clk.spent_sub_ticks();
    let out = sel
        .select_with_lp(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 0,
                policy: &pol,
                candidates: &cands,
                metrics: &metrics,
            },
            select::LpSelectContext {
                parent_obj,
                cutoff: None,
                obj_offset: 0,
                resolve_pass: 0,
                lp_hold: None,
                objective: None,
            },
            &mut lp,
            &mut tr,
            None,
            &mut clk,
        )
        .unwrap();

    assert!(clk.spent_sub_ticks() > before_ticks);
    assert_eq!(
        out,
        select::LpSelectOutcome::TightenedResolve(vec![branch::DomainBoundChange::new(
            x1,
            domain::Side::Lower,
            1,
        )])
    );
    assert_eq!(tr.bounds(x1), Some(domain::Bounds::new(1, 1).unwrap()));
    assert_eq!(
        lp.column_bounds(x1),
        Some(domain::Bounds::new(1, 1).unwrap())
    );
}

#[test]
fn honor_priority_orders_off_allows_higher_scored_lower_priority_candidate() {
    let c0 = column::Id::new(0);
    let c1 = column::Id::new(1);
    let mut pol = policy::BranchPolicy::default();
    pol.scoring.honor_priority_orders = policy::Switch::Off;

    let mut selector = select::ReliabilitySelector::new(7);
    let metrics = milp_model::kernel::metrics::Metrics::new();
    let candidates = vec![
        branch::BranchCandidate {
            col: c0,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 100,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
        branch::BranchCandidate {
            col: c1,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 50_000,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(5),
        },
    ];
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let step = selector
        .select_branch(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 1,
                policy: &pol,
                candidates: &candidates,
                metrics: &metrics,
            },
            &mut clk,
        )
        .unwrap();
    assert_eq!(step.selected_col, c1);
}

#[test]
fn select_with_lp_preserves_l_vs_2l_prefix_determinism() {
    use milp_core::problem::{builder, constraint, objective};
    use milp_model::lp_bridge::session;

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 2), (x2, 2)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 2), (x1, 3), (x2, 4)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let pol = policy::BranchPolicy::default();
    let metrics = milp_model::kernel::metrics::Metrics::new();

    let run_seq = |extra_step: bool| {
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let session::LpOutcome::Optimal {
            objective_approx: parent_obj,
            ..
        } = lp
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
            .unwrap()
        else {
            panic!("expected Optimal");
        };
        let mut tr = test_helpers::trail_from_problem(&prob).unwrap();
        let mut sel = select::ReliabilitySelector::new(42);
        let cands = vec![
            super::make_test_cand(x0, 0.5, 100, 200),
            super::make_test_cand(x1, 0.5, 100, 200),
        ];
        let first = sel
            .select_with_lp(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 1),
                    depth: 0,
                    policy: &pol,
                    candidates: &cands,
                    metrics: &metrics,
                },
                select::LpSelectContext::new(parent_obj, None, 0),
                &mut lp,
                &mut tr,
                None,
                &mut clk,
            )
            .unwrap();
        let prefix_ticks = clk.spent_sub_ticks();
        let prefix_table = sel.table().clone();
        if extra_step {
            let _ = sel
                .select_with_lp(
                    branch::BranchInput {
                        node_id: space_node::NodeId::new(0, 2),
                        depth: 1,
                        policy: &pol,
                        candidates: &cands,
                        metrics: &metrics,
                    },
                    select::LpSelectContext::new(parent_obj, None, 0),
                    &mut lp,
                    &mut tr,
                    None,
                    &mut clk,
                )
                .unwrap();
        }
        (first, prefix_ticks, prefix_table)
    };

    let (r_l, t_l, tab_l) = run_seq(false);
    let (r_2l, t_2l, tab_2l) = run_seq(true);
    assert_eq!(r_l, r_2l);
    assert_eq!(t_l, t_2l);
    assert_eq!(tab_l, tab_2l);
}
