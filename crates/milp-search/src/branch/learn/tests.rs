use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{builder, column, constraint, objective};
use milp_core::space::{node as space_node, validity};
use milp_model::kernel::{conflict, model, structure, trail as kernel_trail};
use milp_model::lp_bridge::session;
use milp_model::policy;

use super::farkas;
use super::farkas_extract;
use crate::branch::{learn, trail};

#[test]
fn resolves_1uip_and_exports_learned_clause_into_pending_delta_sync() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let mut store = conflict::ConflictStore::with_limits(64, 16);
    let level0 = objective::LevelId::new(0);
    let global = structure::global_validity();
    let mut tr = trail::BranchTrail::from_model(&km);

    // Clause C1: (x1 <= 0 OR x2 >= 1); Clause C2: (x1 <= 0 OR x3 >= 1)
    let c1_id = store
        .insert_with_lbd(
            &[
                kernel_trail::Literal::upper(x1, 0),
                kernel_trail::Literal::lower(x2, 1),
            ],
            validity::ValidityGuard::from_authorized(global, false),
            1,
            level0,
            None,
            &mut clk,
        )
        .unwrap();
    let c2_id = store
        .insert_with_lbd(
            &[
                kernel_trail::Literal::upper(x1, 0),
                kernel_trail::Literal::lower(x3, 1),
            ],
            validity::ValidityGuard::from_authorized(global, false),
            1,
            level0,
            None,
            &mut clk,
        )
        .unwrap();

    // Depth 1: x0 == 1. Depth 2: x1 == 1 -> propagates x2 >= 1 (C1) and x3 >= 1 (C2).
    let _ = tr
        .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr
        .push_decision(kernel_trail::Literal::lower(x1, 1), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr
        .tighten(
            x2,
            domain::Side::Lower,
            1,
            kernel_trail::TrailReason::Clause { id: c1_id },
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();
    let _ = tr
        .tighten(
            x3,
            domain::Side::Lower,
            1,
            kernel_trail::TrailReason::Clause { id: c2_id },
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();

    // Initial conflict has TWO depth-2 literals: (x0 <= 0 OR x2 <= 0 OR x3 <= 0).
    // 1-UIP resolution resolves out x3 and x2 back to single UIP x1: (x0 <= 0 OR x1 <= 0).
    let node_id = space_node::NodeId::new(0, 1);
    let lin = space_node::Lineage::root(node_id);
    let mut pending_clauses = Vec::new();
    let summary = learn::ConflictAnalyzer::analyze_and_export(
        learn::LearnContext {
            kernel_model: &km,
            structure: Some(&st),
            active_level: level0,
            base_validity: global,
            lineage: Some(&lin),
            node_id,
            certified: policy::CertifiedMode::default(),
            clauses_enabled: policy::Switch::On,
            max_clause_len: 16,
        },
        &[
            kernel_trail::Literal::upper(x0, 0),
            kernel_trail::Literal::upper(x2, 0),
            kernel_trail::Literal::upper(x3, 0),
        ],
        &tr,
        &mut store,
        &mut pending_clauses,
        &mut clk,
    );

    assert!(summary.clause_id.is_some());
    assert_eq!(pending_clauses.len(), 1);
    let exported = pending_clauses.first().unwrap();
    assert_eq!(
        exported.literals,
        vec![
            kernel_trail::Literal::upper(x0, 0),
            kernel_trail::Literal::upper(x1, 0),
        ]
    );
    assert_eq!(exported.guard.validity(), global);

    // Delta-sync replay onto a peer worker's empty store succeeds identically.
    let mut peer_store = conflict::ConflictStore::with_limits(64, 16);
    let imported = learn::ConflictAnalyzer::apply_epoch_clauses(
        &mut peer_store,
        &pending_clauses,
        level0,
        None,
        &mut clk,
    );
    assert_eq!(imported, 1);

    let mut peer_tr = kernel_trail::Trail::from_model(&km);
    let _ = peer_tr
        .push_decision(kernel_trail::Literal::lower(x0, 1))
        .unwrap();
    let prop = peer_store.propagate(&mut peer_tr, level0, None, &mut clk);
    assert_eq!(
        prop,
        conflict::ConflictPropOutcome::Consistent { applied: 1 }
    );
    assert_eq!(peer_tr.box_of(x1).unwrap().fixed_value(), Some(0));

    // Certified VIPR mode must NOT emit standalone non-derived conflict clauses.
    let mut vipr_pending = Vec::new();
    let vipr_sum = learn::ConflictAnalyzer::learn_from_infeasible_trail(
        learn::LearnContext {
            kernel_model: &km,
            structure: Some(&st),
            active_level: level0,
            base_validity: global,
            lineage: Some(&lin),
            node_id,
            certified: policy::CertifiedMode::Vipr,
            clauses_enabled: policy::Switch::On,
            max_clause_len: 16,
        },
        &prob,
        &tr,
        &mut store,
        &mut vipr_pending,
        &mut clk,
    );
    assert!(vipr_sum.clause_id.is_none());
    assert!(vipr_pending.is_empty());

    // Certified Farkas ray extracts a tight learned clause excluding uninvolved variables.
    let mut x2_mb = builder::Builder::new();
    let a = x2_mb.add_binary().unwrap();
    let b = x2_mb.add_binary().unwrap();
    let c = x2_mb.add_binary().unwrap();
    x2_mb
        .add_linear_domain(
            vec![(a, 1), (b, 1)],
            domain::Range::AtLeast(2),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(0),
            ),
        )
        .unwrap();
    x2_mb
        .add_level(
            objective::Sense::Minimize,
            vec![(a, 1), (b, 1), (c, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let f_prob = x2_mb.build().unwrap();
    let f_km = model::Model::from_problem(&f_prob).unwrap();
    let mut f_tr = trail::BranchTrail::from_model(&f_km);
    // Push an unrelated decision on `c` first, then `a == 0`.
    let _ = f_tr
        .push_decision(kernel_trail::Literal::lower(c, 1), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = f_tr
        .push_decision(kernel_trail::Literal::upper(a, 0), trail::BoxOrigin::Exact)
        .unwrap();
    let mut f_lp = milp_model::lp_bridge::session::LpSession::from_problem(
        &f_prob,
        policy::LpBridgePolicy::default(),
    )
    .unwrap();
    let _ = f_lp.tighten_column(c, domain::Side::Lower, 1).unwrap();
    let _ = f_lp.tighten_column(a, domain::Side::Upper, 0).unwrap();
    let lp_out = f_lp
        .solve(
            milp_model::lp_bridge::session::LpRequest::from_policy(
                &policy::LpBridgePolicy::default(),
            ),
            None,
            &mut clk,
        )
        .unwrap();
    assert!(matches!(
        lp_out,
        milp_model::lp_bridge::session::LpOutcome::Infeasible { .. }
    ));
    let f_ray = f_lp.last_farkas_ray().expect("farkas ray").clone();
    let f_bundle =
        crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(f_prob)).unwrap();
    let f_ctx = crate::branch::state::LevelContext::new(f_bundle, 0, None).unwrap();
    let f_node = crate::branch::store::StoredNode::root(node_id, 0);
    let mut f_store = conflict::ConflictStore::with_limits(64, 16);
    let mut f_metrics = milp_model::kernel::metrics::MetricsDelta::default();
    let mut f_pc = crate::branch::pseudocost::PendingPseudocostUpdates::new();
    let mut f_exported = Vec::new();
    learn::ConflictAnalyzer::record_farkas_infeasible(
        (&f_ctx, &f_node, policy::MipPolicy::default()),
        Some(&f_ray),
        &f_tr,
        &mut f_store,
        learn::ConflictRecordingTargets {
            metrics: &mut f_metrics,
            pseudocosts: &mut f_pc,
            learned_clauses: &mut f_exported,
        },
        &mut clk,
    );
    // Tight Farkas conflict yields unit `(a >= 1)` without mentioning unrelated `c`.
    assert_eq!(f_exported.len(), 1);
    assert_eq!(
        f_exported.first().unwrap().literals,
        vec![kernel_trail::Literal::lower(a, 1)]
    );
    assert!(f_pc.conflict_bumps.iter().any(|&(col, _)| col == a));

    let _ = column::Integrality::Integer;
}

#[test]
fn extract_farkas_narrow_matches_wide_across_exponent_and_overflow_ladder() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let c0 = mb
        .add_column(column::Column::bounded(2, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    // Cut 0: x0 + x1 + c0 >= 3 -> (when c0 >= 2, active; on backtrack we test x0 <= 0, x1 <= 0)
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 1), (c0, 1)],
        domain::Range::AtLeast(4),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 3), (c0, -1)],
        domain::Range::AtLeast(2),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();
    let node_id = space_node::NodeId::new(0, 1);
    let mut tr = trail::BranchTrail::from_model(&km);
    let _ = tr
        .push_decision(kernel_trail::Literal::upper(x0, 0), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr
        .push_decision(kernel_trail::Literal::upper(x1, 0), trail::BoxOrigin::Exact)
        .unwrap();
    let bundle = crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(prob)).unwrap();
    let ctx = crate::branch::state::LevelContext::new(bundle, 0, None).unwrap();
    let node = crate::branch::store::StoredNode::root(node_id, 0);
    let l_ctx = learn::build_learn_context(&ctx, &node, policy::MipPolicy::default());
    let store = conflict::ConflictStore::with_limits(64, 16);

    // Positive, negative, and continuous-cancellation cases: narrow matches wide bit-identically.
    for (n0, e0, n1, e1) in [(3_i64, -2_i16, 2_i64, 1_i16), (1, 0, 1, 0), (3, 5, 2, 2)] {
        let ray = session::FarkasRay {
            entries: vec![
                session::FarkasRayEntry {
                    origin: session::FarkasRowOrigin::LinearRow(0),
                    multiplier: session::DyadicMultiplier {
                        numerator: n0,
                        exponent: e0,
                    },
                },
                session::FarkasRayEntry {
                    origin: session::FarkasRowOrigin::LinearRow(1),
                    multiplier: session::DyadicMultiplier {
                        numerator: n1,
                        exponent: e1,
                    },
                },
            ],
        };
        let mut wide_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut narrow_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let wide = farkas_extract::extract_farkas_wide(
            l_ctx,
            objective::Position::Last,
            &farkas::ChargedRows::of_ray(l_ctx.kernel_model, &ray).unwrap(),
            &tr,
            &store,
            &mut wide_clk,
        )
        .unwrap();
        let narrow = farkas::extract_farkas_conflict(
            l_ctx,
            objective::Position::Last,
            &ray,
            &tr,
            &store,
            &mut narrow_clk,
        )
        .unwrap();
        assert_eq!(narrow.support_columns, wide.support_columns, "({e0},{e1})");
        assert_eq!(
            narrow.initial_literals, wide.initial_literals,
            "({e0},{e1})"
        );
        assert_eq!(narrow.validity, wide.validity, "({e0},{e1})");
        assert!(narrow_clk.family_count(clock::CounterFamily::Correction384) > 0);
        assert_eq!(
            narrow_clk.family_count(clock::CounterFamily::CorrectionWide),
            0
        );
    }

    // Large exponent spread (> 126) forces NarrowFarkas::Overflow -> wide fallback.
    let overflow_ray = session::FarkasRay {
        entries: vec![
            session::FarkasRayEntry {
                origin: session::FarkasRowOrigin::LinearRow(0),
                multiplier: session::DyadicMultiplier {
                    numerator: 1,
                    exponent: 100,
                },
            },
            session::FarkasRayEntry {
                origin: session::FarkasRowOrigin::LinearRow(1),
                multiplier: session::DyadicMultiplier {
                    numerator: 1,
                    exponent: -40,
                },
            },
        ],
    };
    let mut overflow_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let res = farkas::extract_farkas_conflict(
        l_ctx,
        objective::Position::Last,
        &overflow_ray,
        &tr,
        &store,
        &mut overflow_clk,
    )
    .unwrap();
    assert!(!res.initial_literals.is_empty());
    assert!(overflow_clk.family_count(clock::CounterFamily::CorrectionWide) > 0);
}

#[test]
fn farkas_bound_widening_widens_general_integers_and_relaxes_steered_bounds() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 10).unwrap();
    let x1 = mb.add_integer(0, 10).unwrap();
    let x2 = mb.add_binary().unwrap();
    // 2*x0 + 3*x1 + 1*x2 <= 10
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 3), (x2, 1)],
        domain::Range::AtMost(10),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1), (x2, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();
    let node_id = space_node::NodeId::new(0, 1);
    let ray = session::FarkasRay {
        entries: vec![session::FarkasRayEntry {
            origin: session::FarkasRowOrigin::LinearRow(0),
            multiplier: session::DyadicMultiplier {
                numerator: -1,
                exponent: 0,
            },
        }],
    };
    let bundle = crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(prob)).unwrap();
    let ctx = crate::branch::state::LevelContext::new(bundle, 0, None).unwrap();
    let node = crate::branch::store::StoredNode::root(node_id, 0);
    let l_ctx = learn::build_learn_context(&ctx, &node, policy::MipPolicy::default());
    let store = conflict::ConflictStore::with_limits(64, 16);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    // Case A: Steered x2 == 1 has cost 1 <= slack 9 -> relaxed (slack = 8), then x0 >= 5 widens
    // by 8/2 = 4 down to x0 >= 1 (lit x0 <= 0) while x1 >= 3 keeps x1 <= 2.
    let mut tr_steered = trail::BranchTrail::from_model(&km);
    let _ = tr_steered
        .push_decision(kernel_trail::Literal::lower(x0, 5), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr_steered
        .push_decision(kernel_trail::Literal::lower(x1, 3), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr_steered
        .push_decision(
            kernel_trail::Literal::lower(x2, 1),
            trail::BoxOrigin::Steered,
        )
        .unwrap();
    let analysis_a = farkas::extract_farkas_conflict(
        l_ctx,
        objective::Position::Last,
        &ray,
        &tr_steered,
        &store,
        &mut clk,
    )
    .unwrap();
    assert_eq!(
        analysis_a.initial_literals,
        vec![
            kernel_trail::Literal::upper(x0, 0),
            kernel_trail::Literal::upper(x1, 2),
        ]
    );

    // Case B: Insufficient slack to relax steered x1 >= 3 (cost 9 > slack 0) suppresses clause.
    let mut tr_tight = trail::BranchTrail::from_model(&km);
    let _ = tr_tight
        .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr_tight
        .push_decision(
            kernel_trail::Literal::lower(x1, 3),
            trail::BoxOrigin::Steered,
        )
        .unwrap();
    let analysis_b = farkas::extract_farkas_conflict(
        l_ctx,
        objective::Position::Last,
        &ray,
        &tr_tight,
        &store,
        &mut clk,
    )
    .unwrap();
    assert!(analysis_b.initial_literals.is_empty());

    // Case C: Zero-slack exact integers fast-path emits un-widened negated literals.
    let mut tr_zero = trail::BranchTrail::from_model(&km);
    let _ = tr_zero
        .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr_zero
        .push_decision(kernel_trail::Literal::lower(x1, 3), trail::BoxOrigin::Exact)
        .unwrap();
    let analysis_c = farkas::extract_farkas_conflict(
        l_ctx,
        objective::Position::Last,
        &ray,
        &tr_zero,
        &store,
        &mut clk,
    )
    .unwrap();
    assert_eq!(
        analysis_c.initial_literals,
        vec![
            kernel_trail::Literal::upper(x0, 0),
            kernel_trail::Literal::upper(x1, 2),
        ]
    );
}

#[test]
fn farkas_bound_widening_continuity_ladder() {
    for width_w in [5_i64, 8, 12, 16] {
        for slack_steps in [0_i64, 1, 2, 4] {
            let mut mb = builder::Builder::new();
            let x_main = mb.add_integer(0, 32).unwrap();
            let cap_rhs = 2 * (width_w - slack_steps) - 1;
            mb.add_linear_domain(
                vec![(x_main, 2)],
                domain::Range::AtMost(cap_rhs),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            mb.add_level(
                objective::Sense::Minimize,
                vec![(x_main, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let km = model::Model::from_problem(&prob).unwrap();
            let mut tr = trail::BranchTrail::from_model(&km);
            let _ = tr
                .push_decision(
                    kernel_trail::Literal::lower(x_main, width_w),
                    trail::BoxOrigin::Exact,
                )
                .unwrap();
            let ray = session::FarkasRay {
                entries: vec![session::FarkasRayEntry {
                    origin: session::FarkasRowOrigin::LinearRow(0),
                    multiplier: session::DyadicMultiplier {
                        numerator: -1,
                        exponent: 0,
                    },
                }],
            };
            let bundle =
                crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(prob)).unwrap();
            let ctx = crate::branch::state::LevelContext::new(bundle, 0, None).unwrap();
            let node = crate::branch::store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
            let l_ctx = learn::build_learn_context(&ctx, &node, policy::MipPolicy::default());
            let store = conflict::ConflictStore::with_limits(64, 16);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let analysis = farkas::extract_farkas_conflict(
                l_ctx,
                objective::Position::Last,
                &ray,
                &tr,
                &store,
                &mut clk,
            )
            .unwrap();
            let expected_lower = (width_w - slack_steps).max(1);
            assert_eq!(
                analysis.initial_literals,
                vec![kernel_trail::Literal::upper(x_main, expected_lower - 1)],
                "w={width_w} steps={slack_steps}"
            );
        }
    }
}

#[test]
fn farkas_widening_narrow_and_wide_agree_on_both_sides_and_steered_relaxation() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 10).unwrap();
    let x1 = mb.add_integer(0, 10).unwrap();
    let x2 = mb.add_integer(0, 10).unwrap();
    let big = mb.add_binary().unwrap();
    // Row 0: 2*x0 - 2*x1 - x2 <= -11; with x0 >= 6, x1 <= 4, steered x2 <= 8, min_act = -4 -> slack = 6.
    mb.add_linear_domain(
        vec![(x0, 2), (x1, -2), (x2, -1)],
        domain::Range::AtMost(-11),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(big, 1)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(constraint::Tag::new(1)),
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
    let km = model::Model::from_problem(&prob).unwrap();
    let mut tr = trail::BranchTrail::from_model(&km);
    let _ = tr
        .push_decision(kernel_trail::Literal::lower(x0, 6), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr
        .push_decision(kernel_trail::Literal::upper(x1, 4), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr
        .push_decision(
            kernel_trail::Literal::upper(x2, 8),
            trail::BoxOrigin::Steered,
        )
        .unwrap();

    let bundle = crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(prob)).unwrap();
    let ctx = crate::branch::state::LevelContext::new(bundle, 0, None).unwrap();
    let node = crate::branch::store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
    let l_ctx = learn::build_learn_context(&ctx, &node, policy::MipPolicy::default());
    let store = conflict::ConflictStore::with_limits(64, 16);

    let narrow_ray = session::FarkasRay {
        entries: vec![session::FarkasRayEntry {
            origin: session::FarkasRowOrigin::LinearRow(0),
            multiplier: session::DyadicMultiplier {
                numerator: -1,
                exponent: 0,
            },
        }],
    };
    let wide_ray = session::FarkasRay {
        entries: vec![
            session::FarkasRayEntry {
                origin: session::FarkasRowOrigin::LinearRow(0),
                multiplier: session::DyadicMultiplier {
                    numerator: -1,
                    exponent: 0,
                },
            },
            session::FarkasRayEntry {
                origin: session::FarkasRowOrigin::LinearRow(1),
                multiplier: session::DyadicMultiplier {
                    numerator: -1,
                    exponent: 130,
                },
            },
        ],
    };
    let mut clk_n = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut clk_w = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let res_n = farkas::extract_farkas_conflict(
        l_ctx,
        objective::Position::Last,
        &narrow_ray,
        &tr,
        &store,
        &mut clk_n,
    )
    .unwrap();
    let res_w = farkas::extract_farkas_conflict(
        l_ctx,
        objective::Position::Last,
        &wide_ray,
        &tr,
        &store,
        &mut clk_w,
    )
    .unwrap();

    assert!(clk_w.family_count(clock::CounterFamily::CorrectionWide) > 0);
    // x2 steered upper=8 relaxes to root upper=10 (cost 2, slack 6->4); x0 lower=6 widens
    // by 2 to 4 (`x0 <= 3`), exhausting slack; x1 upper=4 stays (`x1 >= 5`).
    let expected = vec![
        kernel_trail::Literal::upper(x0, 3),
        kernel_trail::Literal::lower(x1, 5),
    ];
    assert_eq!(res_n.initial_literals, expected);
    assert_eq!(res_w.initial_literals, expected);
}

#[test]
fn farkas_widening_and_1uip_preserve_node_local_and_level_reach_clause_validity() {
    use milp_core::space::validity;

    let mip = policy::MipPolicy::default();
    let root_id = space_node::NodeId::new(0, 0);
    let node_id = space_node::NodeId::new(0, 7);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    // Case 1: Subtree-local clause implies x >= 3, then global tightening pushes x >= 5, and
    // Farkas widening widens x back to x >= 3 (`x <= 2`); learned clause must stay Below(node_id).
    let mut mb1 = builder::Builder::new();
    let y = mb1.add_binary().unwrap();
    let x = mb1.add_integer(0, 10).unwrap();
    let w = mb1.add_integer(0, 10).unwrap();
    // Global implication `-3*y + w >= 0` (so `y >= 1 => w >= 3`).
    mb1.add_linear_domain(
        vec![(y, -3), (w, 1)],
        domain::Range::AtLeast(0),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    // Global constraint `2*x + 2*w <= 11` (row 1).
    mb1.add_linear_domain(
        vec![(x, 2), (w, 2)],
        domain::Range::AtMost(11),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    mb1.add_level(
        objective::Sense::Minimize,
        vec![(y, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob1 = mb1.build().unwrap();
    let km1 = model::Model::from_problem(&prob1).unwrap();
    let bundle1 =
        crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(prob1)).unwrap();
    let ctx1 = crate::branch::state::LevelContext::new(bundle1, 0, None).unwrap();
    let mut node1 = crate::branch::store::StoredNode::root(root_id, 0);
    node1.id = node_id;
    node1.tree.lineage = node1.tree.lineage.child(node_id);

    let mut store1 = conflict::ConflictStore::with_limits(64, 16);
    let c_local = store1
        .insert_with_lbd(
            &[
                kernel_trail::Literal::upper(y, 0),
                kernel_trail::Literal::lower(x, 3),
            ],
            validity::ValidityGuard::from_authorized(validity::Validity::below(node_id), false),
            2,
            objective::LevelId::new(0),
            Some(&node1.tree.lineage),
            &mut clk,
        )
        .unwrap();

    let mut tr1 = trail::BranchTrail::from_model(&km1);
    let _ = tr1
        .push_decision(kernel_trail::Literal::lower(y, 1), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr1
        .tighten(
            x,
            domain::Side::Lower,
            3,
            kernel_trail::TrailReason::Clause { id: c_local },
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();
    let _ = tr1
        .tighten(
            x,
            domain::Side::Lower,
            5,
            kernel_trail::TrailReason::Constraint {
                id: constraint::Id::new(1),
            },
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();
    let _ = tr1
        .tighten(
            w,
            domain::Side::Lower,
            3,
            kernel_trail::TrailReason::Constraint {
                id: constraint::Id::new(0),
            },
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();

    let ray1 = session::FarkasRay {
        entries: vec![session::FarkasRayEntry {
            origin: session::FarkasRowOrigin::LinearRow(1),
            multiplier: session::DyadicMultiplier {
                numerator: -1,
                exponent: 0,
            },
        }],
    };
    let mut metrics1 = milp_model::kernel::metrics::MetricsDelta::default();
    let mut pc1 = crate::branch::pseudocost::PendingPseudocostUpdates::new();
    let mut exported1 = Vec::new();
    learn::ConflictAnalyzer::record_farkas_infeasible(
        (&ctx1, &node1, mip),
        Some(&ray1),
        &tr1,
        &mut store1,
        learn::ConflictRecordingTargets {
            metrics: &mut metrics1,
            pseudocosts: &mut pc1,
            learned_clauses: &mut exported1,
        },
        &mut clk,
    );
    // Must NOT leak into global `exported1`, and stored unit clause must be scoped Below(node_id).
    assert!(exported1.is_empty());
    assert!(
        store1
            .units()
            .iter()
            .any(|u| u.literal == kernel_trail::Literal::upper(y, 0)
                && u.validity.region() == validity::Region::Below(node_id))
    );

    // Case 2: Level-scoped clause (`Reach::Level(0), Region::Global`) preserves `Reach::Level(0)`
    // across both direct Farkas widening and 1-UIP clause resolution.
    let mut mb2 = builder::Builder::new();
    let yl = mb2.add_binary().unwrap();
    let xl = mb2.add_integer(0, 10).unwrap();
    mb2.add_linear_domain(
        vec![(xl, 2)],
        domain::Range::AtMost(5),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb2.add_level(
        objective::Sense::Minimize,
        vec![(yl, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    mb2.add_level(
        objective::Sense::Minimize,
        vec![(xl, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob2 = mb2.build().unwrap();
    let km2 = model::Model::from_problem(&prob2).unwrap();
    let bundle2 =
        crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(prob2)).unwrap();
    let ctx2 = crate::branch::state::LevelContext::new(bundle2, 0, None).unwrap();
    let node2 = crate::branch::store::StoredNode::root(root_id, 0);

    let mut store2 = conflict::ConflictStore::with_limits(64, 16);
    let level0_val =
        objective::View::new(objective::LevelId::new(0), objective::Position::Last).at_cutoff();
    let c_level = store2
        .insert_with_lbd(
            &[
                kernel_trail::Literal::upper(yl, 0),
                kernel_trail::Literal::lower(xl, 3),
            ],
            validity::ValidityGuard::from_authorized(level0_val, false),
            2,
            objective::LevelId::new(0),
            None,
            &mut clk,
        )
        .unwrap();

    let mut tr2 = trail::BranchTrail::from_model(&km2);
    let _ = tr2
        .push_decision(kernel_trail::Literal::lower(yl, 1), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr2
        .tighten(
            xl,
            domain::Side::Lower,
            3,
            kernel_trail::TrailReason::Clause { id: c_level },
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();
    let _ = tr2
        .tighten(
            xl,
            domain::Side::Lower,
            5,
            kernel_trail::TrailReason::Constraint {
                id: constraint::Id::new(0),
            },
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();

    let ray2 = session::FarkasRay {
        entries: vec![session::FarkasRayEntry {
            origin: session::FarkasRowOrigin::LinearRow(0),
            multiplier: session::DyadicMultiplier {
                numerator: -1,
                exponent: 0,
            },
        }],
    };
    let mut exported2 = Vec::new();
    learn::ConflictAnalyzer::record_farkas_infeasible(
        (&ctx2, &node2, mip),
        Some(&ray2),
        &tr2,
        &mut store2,
        learn::ConflictRecordingTargets {
            metrics: &mut metrics1,
            pseudocosts: &mut pc1,
            learned_clauses: &mut exported2,
        },
        &mut clk,
    );
    assert_eq!(exported2.len(), 1);
    assert_eq!(
        exported2.first().unwrap().guard.validity().reach(),
        validity::Reach::Level(objective::LevelId::new(0))
    );
}

#[test]
fn learn_from_infeasible_trail_aborts_on_objective_cutoff() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();
    let global = prob.validity();
    let mut tr = trail::BranchTrail::from_model(&km);
    let _ = tr
        .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr
        .tighten(
            x1,
            domain::Side::Upper,
            0,
            kernel_trail::TrailReason::ObjectiveCutoff {
                level: objective::LevelId::new(0),
            },
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();

    let mut store = conflict::ConflictStore::with_limits(64, 16);
    let mut exported = Vec::new();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let sum = learn::ConflictAnalyzer::learn_from_infeasible_trail(
        learn::LearnContext {
            kernel_model: &km,
            structure: None,
            active_level: objective::LevelId::new(0),
            base_validity: global,
            lineage: None,
            node_id: space_node::NodeId::new(0, 1),
            certified: policy::CertifiedMode::Off,
            clauses_enabled: policy::Switch::On,
            max_clause_len: 16,
        },
        &prob,
        &tr,
        &mut store,
        &mut exported,
        &mut clk,
    );
    assert!(sum.delta_clause.is_none());
    assert!(sum.clause_id.is_none());
    assert!(exported.is_empty());
}

#[test]
fn farkas_global_cut_narrows_all_levels_to_level_cutoff() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();
    let global = prob.validity();
    let ctx = learn::LearnContext {
        kernel_model: &km,
        structure: None,
        active_level: objective::LevelId::new(0),
        base_validity: global,
        lineage: None,
        node_id: space_node::NodeId::new(0, 2),
        certified: policy::CertifiedMode::Off,
        clauses_enabled: policy::Switch::On,
        max_clause_len: 16,
    };
    let origin = session::FarkasRowOrigin::GlobalCut {
        terms: vec![(x0, 1)],
        range: domain::Range::AtMost(0),
    };
    let (narrowed, _, _) =
        farkas::resolve_farkas_row(ctx, objective::LevelId::new(0), &origin, global)
            .expect("global cut resolves");
    assert_eq!(
        narrowed.reach(),
        milp_core::space::validity::Reach::Level(objective::LevelId::new(0))
    );
}
