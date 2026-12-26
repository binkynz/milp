use milp_core::domain;
use milp_core::problem::{builder, constraint, objective};
use milp_model::kernel::{model, trail as kernel_trail};

use super::propagate;
use crate::branch::{explain, trail};

#[test]
fn explains_linear_row_forcing_and_conflict() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    // x0 + x1 + x2 <= 1
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::AtMost(1),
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
    let km = model::Model::from_problem(&prob).unwrap();

    let mut tr = trail::BranchTrail::from_model(&km);
    let _ = tr
        .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr
        .tighten(
            x1,
            domain::Side::Lower,
            1,
            kernel_trail::TrailReason::Decision,
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();

    let conf = explain::explain_linear_conflict(&km, &tr, 0);
    assert!(conf.is_some());
    let (lits, tainted) = conf.unwrap();
    assert!(!tainted);
    // Should derive x0 <= 0 OR x1 <= 0 OR x2 <= 0.
    assert_eq!(lits.len(), 3);
}

#[test]
fn continuous_tightened_column_aborts_linear_conflict_clause_learning() {
    let mut mb = builder::Builder::new();
    let c1 = mb.add_continuous(0, 100).unwrap();
    let c2 = mb.add_continuous(0, 100).unwrap();
    let b = mb.add_binary().unwrap();
    // c1 - c2 + 60 b <= 44
    mb.add_linear_domain(
        vec![(c1, 1), (c2, -1), (b, 60)],
        domain::Range::AtMost(44),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(b, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();

    let mut tr = trail::BranchTrail::from_model(&km);
    // Tighten c1 >= 39 and c2 <= 54 and decide b = 1 -> min activity 39 - 54 + 60 = 45 > 44.
    let _ = tr
        .push_decision(kernel_trail::Literal::lower(b, 1), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr
        .tighten(
            c1,
            domain::Side::Lower,
            39,
            kernel_trail::TrailReason::Constraint {
                id: constraint::Id::new(0),
            },
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();
    let _ = tr
        .tighten(
            c2,
            domain::Side::Upper,
            54,
            kernel_trail::TrailReason::Constraint {
                id: constraint::Id::new(0),
            },
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();

    assert!(
        explain::explain_linear_conflict(&km, &tr, 0).is_none(),
        "must NOT omit tightened continuous bounds and emit false unit [b <= 0]"
    );

    // When c1 remains at its global root lower bound 0 and c2 keeps global upper bound 100,
    // wait: if row had c1 - c2 + 60 b <= 44, c1 >= 0 & c2 <= 54 wouldn't trigger unless c1=0,c2=0;
    // check c1=0 (root), c2<=0 (tightened? no, let's test unmodified root continuous var!):
    let mut mb2 = builder::Builder::new();
    let rc = mb2.add_continuous(10, 20).unwrap();
    let rb = mb2.add_binary().unwrap();
    // rc + 10 rb <= 15 (violated iff rb = 1 since root rc >= 10 holds globally)
    mb2.add_linear_domain(
        vec![(rc, 1), (rb, 10)],
        domain::Range::AtMost(15),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb2.add_level(
        objective::Sense::Minimize,
        vec![(rb, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob2 = mb2.build().unwrap();
    let km2 = model::Model::from_problem(&prob2).unwrap();
    let mut tr2 = trail::BranchTrail::from_model(&km2);
    let _ = tr2
        .push_decision(kernel_trail::Literal::lower(rb, 1), trail::BoxOrigin::Exact)
        .unwrap();
    let (lits2, _) = explain::explain_linear_conflict(&km2, &tr2, 0).expect("root continuous ok");
    assert_eq!(lits2, vec![kernel_trail::Literal::upper(rb, 0)]);
}

#[test]
fn propagation_budgets_scale_smoothly_and_cap_sub_phases() {
    let (root_prop, root_sym, root_cl) = propagate::propagation_work_units(0);
    assert_eq!(root_prop, 12_288);
    assert_eq!(root_sym, 4_096);
    assert_eq!(root_cl, 4_096);

    let (d1_prop, d1_sym, d1_cl) = propagate::propagation_work_units(1);
    assert_eq!(d1_prop, 1_075);
    assert!(d1_sym < d1_prop && d1_sym >= 256);
    assert!(d1_cl < d1_prop && d1_cl >= 256);

    let (d8_prop, _, _) = propagate::propagation_work_units(8);
    let (deep_prop, deep_sym, deep_cl) = propagate::propagation_work_units(10_000);
    assert!(d1_prop >= d8_prop && d8_prop >= deep_prop);
    assert_eq!(deep_prop, 256);
    assert_eq!(deep_sym, 256);
    assert_eq!(deep_cl, 256);
}

#[test]
fn tighten_and_propagate_node_advances_trail_depth_to_node_depth() {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::space::node as space_node;
    use milp_model::kernel::{conflict, metrics, propagation};
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    use crate::branch::{pseudocost, state, store};

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();

    let mut tr = trail::BranchTrail::from_model(&ctx.problems.kernel_model);
    let mut lp =
        session::LpSession::from_kernel_model(&ctx.problems.kernel_model, mip.lp_bridge).unwrap();
    let mut prop = propagation::Propagation::new_idle(Arc::clone(&ctx.problems.kernel_model));
    prop.sync_root_boxes_idle(tr.kernel());
    let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut metrics = metrics::MetricsDelta::default();
    let mut ps = pseudocost::PendingPseudocostUpdates::new();
    let mut learned = Vec::new();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

    let nid = space_node::NodeId::new(0, 1);
    let node = store::StoredNode::new(
        nid,
        store::NodeTreeMeta {
            depth: 2,
            generation: 0,
            lineage: space_node::Lineage::root(nid),
            parent: None,
            last_branch_col: Some(x1),
        },
        store::NodeBoundMeta {
            lower: None,
            estimate: milp_exact::number::Rational::zero(),
            parent_lp_obj: None,
        },
        vec![
            trail::PendingBoundDelta::new(x0, domain::Side::Lower, 1, trail::BoxOrigin::Exact)
                .with_depth(1),
            trail::PendingBoundDelta::new(x1, domain::Side::Upper, 0, trail::BoxOrigin::Exact)
                .with_depth(2),
        ],
    );
    let mut st = explain::PropagateNodeState {
        ctx: &ctx,
        node: &node,
        bounds: explain::PropagateBounds {
            global_fixings: &[],
            incumbent_bound: None,
            incumbent_rank: None,
            mip,
            nodes_explored: 5,
        },
        engine: explain::PropagateEngine {
            trail: &mut tr,
            lp: &mut lp,
            propagator: &mut prop,
            sym_prop: None,
            clauses: Some(&mut clauses),
        },
        output: explain::PropagateOutput {
            metrics: &mut metrics,
            pseudocosts: &mut ps,
            learned_clauses: &mut learned,
        },
    };
    assert!(explain::tighten_and_propagate_node(&mut st, &mut clk).unwrap());
    assert_eq!(st.engine.trail.depth(), 2);
    let bp = propagate::build_symmetry_branch_path(&node, &ctx.problems.kernel_model);
    assert_eq!(bp.len(), 2);
    assert_eq!(bp.first().unwrap().branched_val, 1);
    assert_eq!(bp.get(1).unwrap().branched_val, 0);
    assert!(!bp.first().unwrap().sibling_explored);
}

#[test]
fn explains_inactive_only_if_and_iff_with_positive_trigger_disjunct() {
    for mode in [
        constraint::IndicatorMode::OnlyIf,
        constraint::IndicatorMode::Iff,
    ] {
        let mut mb = builder::Builder::new();
        let y = mb.add_binary().unwrap();
        let x1 = mb.add_integer(0, 5).unwrap();
        let x2 = mb.add_integer(0, 6).unwrap();
        // y == 1 [OnlyIf / Iff] (x1 + x2 <= 5): when y = 0, x1 + x2 >= 6 holds.
        mb.add_indicator_domain(
            y,
            constraint::ActiveOn::One,
            mode,
            vec![(x1, 1), (x2, 1)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(y, -1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let mut tr = trail::BranchTrail::from_model(&km);
        let _ = tr
            .push_decision(kernel_trail::Literal::upper(y, 0), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr
            .push_decision(kernel_trail::Literal::upper(x2, 3), trail::BoxOrigin::Exact)
            .unwrap();
        let ind_id = km.indicators().first().expect("indicator").id;
        let derived = kernel_trail::Literal::lower(x1, 3);
        let out = explain::explain_trail_bound(
            &km,
            None,
            &tr,
            derived,
            kernel_trail::TrailReason::Constraint { id: ind_id },
        );
        let explain::ExplainOutcome::Antecedent { literals, tainted } = out else {
            panic!("expected Antecedent for {mode:?}");
        };
        assert!(!tainted);
        // Must emit `y >= 1` (`Literal::lower(y, 1)`), NEVER `y <= 0` (`If` trigger polarity).
        assert!(literals.contains(&kernel_trail::Literal::lower(y, 1)));
        assert!(!literals.contains(&kernel_trail::Literal::upper(y, 0)));
        assert!(literals.contains(&kernel_trail::Literal::lower(x2, 4)));
        assert!(literals.contains(&derived));
    }
}

#[test]
fn explain_linear_terms_omits_unsteered_root_continuous_and_rejects_tightened_or_steered() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 5).unwrap();
    let x1 = mb.add_integer(0, 5).unwrap();
    let c = mb.add_continuous(2, 8).unwrap();
    // 3*x0 + 2*x1 + c >= 10 -> with x1 <= 0 and root c <= 8, forces 3*x0 >= 2 => x0 >= 1.
    mb.add_linear_domain(
        vec![(x0, 3), (x1, 2), (c, 1)],
        domain::Range::AtLeast(10),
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
    let km = model::Model::from_problem(&prob).unwrap();
    let row_id = km.linear_rows().first().expect("row").id;
    let derived = kernel_trail::Literal::lower(x0, 1);

    let mut tr = trail::BranchTrail::from_model(&km);
    let _ = tr
        .push_decision(kernel_trail::Literal::upper(x1, 0), trail::BoxOrigin::Exact)
        .unwrap();
    let out = explain::explain_trail_bound(
        &km,
        None,
        &tr,
        derived,
        kernel_trail::TrailReason::Constraint { id: row_id },
    );
    let explain::ExplainOutcome::Antecedent { literals, tainted } = out else {
        panic!("expected root continuous omission in explain_linear_terms");
    };
    assert!(!tainted);
    assert_eq!(literals, vec![derived, kernel_trail::Literal::lower(x1, 1)]);

    // Tightened continuous bound must NOT be omitted.
    let mut tr_tight = tr.clone();
    let _ = tr_tight
        .tighten(
            c,
            domain::Side::Upper,
            7,
            kernel_trail::TrailReason::Decision,
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();
    assert_eq!(
        explain::explain_trail_bound(
            &km,
            None,
            &tr_tight,
            derived,
            kernel_trail::TrailReason::Constraint { id: row_id },
        ),
        explain::ExplainOutcome::Unexplainable
    );

    // Steered continuous bound must abort even when bound value equals a finite integer.
    let mut mb_steered = builder::Builder::new();
    let sx0 = mb_steered.add_integer(0, 5).unwrap();
    let sx1 = mb_steered.add_integer(0, 5).unwrap();
    let sc = mb_steered.add_continuous(2, 9).unwrap();
    mb_steered
        .add_linear_domain(
            vec![(sx0, 3), (sx1, 2), (sc, 1)],
            domain::Range::AtLeast(10),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    mb_steered
        .add_level(
            objective::Sense::Minimize,
            vec![(sx0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let prob_steered = mb_steered.build().unwrap();
    let km_steered = model::Model::from_problem(&prob_steered).unwrap();
    let srow_id = km_steered.linear_rows().first().expect("row").id;
    let mut tr_steered = trail::BranchTrail::from_model(&km_steered);
    let _ = tr_steered
        .push_decision(
            kernel_trail::Literal::upper(sx1, 0),
            trail::BoxOrigin::Exact,
        )
        .unwrap();
    let _ = tr_steered
        .tighten(
            sc,
            domain::Side::Upper,
            8,
            kernel_trail::TrailReason::Decision,
            trail::BoxOrigin::Steered,
            false,
        )
        .unwrap();
    assert_eq!(
        explain::explain_trail_bound(
            &km_steered,
            None,
            &tr_steered,
            kernel_trail::Literal::lower(sx0, 1),
            kernel_trail::TrailReason::Constraint { id: srow_id },
        ),
        explain::ExplainOutcome::Unexplainable
    );
}

#[test]
fn clique_exactly_one_support_none_emits_clique_reason_and_explains_1uip_soundly() {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_model::kernel::{conflict, propagation, structure};

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    // Linear row x2 + x3 <= 1 conflicts once x2 = 1 (from clique) and x3 = 1 (from x1 = 0).
    mb.add_linear_domain(
        vec![(x2, 1), (x3, 1)],
        domain::Range::AtMost(1),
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
    let km = Arc::new(model::Model::from_problem(&prob).unwrap());
    let mut st = structure::Structure::new();
    let c_idx = st.cliques.insert(structure::CliqueRecord {
        members: vec![
            structure::BinaryLiteral::new(x0, structure::BinaryPolarity::One),
            structure::BinaryLiteral::new(x1, structure::BinaryPolarity::One),
            structure::BinaryLiteral::new(x2, structure::BinaryPolarity::One),
        ],
        sense: structure::CliqueSense::ExactlyOne,
        support: None,
        validity: structure::global_validity(),
    });
    let _ = st.implications.insert(structure::ImplicationEdge {
        trigger: kernel_trail::Literal::upper(x1, 0),
        implied: kernel_trail::Literal::lower(x3, 1),
        support: None,
        validity: structure::global_validity(),
    });

    let mut tr = trail::BranchTrail::from_model(&km);
    let _ = tr
        .push_decision(kernel_trail::Literal::upper(x0, 0), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr
        .push_decision(kernel_trail::Literal::upper(x1, 0), trail::BoxOrigin::Exact)
        .unwrap();

    let mut prop = propagation::Propagation::new(Arc::clone(&km));
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let out = prop.propagate(
        tr.kernel_mut(),
        &st,
        objective::LevelId::new(0),
        None,
        &mut clk,
    );
    tr.sync_propagated_entries_from(0, trail::BoxOrigin::Exact);
    let propagation::PropagateOutcome::Conflict {
        constraint,
        witness,
    } = out
    else {
        panic!("expected linear conflict after clique propagation");
    };
    assert_eq!(tr.box_of(x2).unwrap().fixed_value(), Some(1));
    assert_eq!(
        tr.kernel().current_reason(x2, domain::Side::Lower),
        kernel_trail::TrailReason::Clique { index: c_idx }
    );

    let (conf_lits, tainted) =
        explain::explain_propagation_conflict(&km, Some(&st), &tr, constraint, witness)
            .expect("conflict explained");
    assert!(!tainted);
    let store = conflict::ConflictStore::with_limits(64, 16);
    let mut ops = 0_u64;
    let learned = store
        .resolve_1uip(
            &conf_lits,
            &km,
            tr.kernel(),
            |col, side, applied, reason| {
                let lit = kernel_trail::Literal::new(col, side, applied);
                match explain::explain_trail_bound(&km, Some(&st), &tr, lit, reason) {
                    explain::ExplainOutcome::Antecedent { literals, .. } => Some(literals),
                    explain::ExplainOutcome::Unexplainable => None,
                }
            },
            &mut ops,
        )
        .expect("1-UIP clause learned");

    // Must preserve BOTH x0 >= 1 (depth 1) and x1 >= 1 (depth 2, asserting).
    assert_eq!(
        kernel_trail::normalize_disjunction(&learned.literals),
        vec![
            kernel_trail::Literal::lower(x0, 1),
            kernel_trail::Literal::lower(x1, 1),
        ]
    );
    assert_eq!(learned.asserting, kernel_trail::Literal::lower(x1, 1));
    assert_eq!(learned.backtrack_level, 1);

    // Exhaustive semantic soundness check over all 2^4 assignments.
    for mask in 0_u8..16 {
        let v = [
            i64::from(mask & 1),
            i64::from((mask >> 1) & 1),
            i64::from((mask >> 2) & 1),
            i64::from((mask >> 3) & 1),
        ];
        if v[0] + v[1] + v[2] == 1 && (v[1] == 1 || v[3] == 1) && v[2] + v[3] <= 1 {
            let sat = learned.literals.iter().any(|lit| {
                let val = *v.get(lit.column.slot()).unwrap();
                match lit.side {
                    domain::Side::Lower => val >= lit.value,
                    domain::Side::Upper => val <= lit.value,
                }
            });
            assert!(sat, "learned clause violated by feasible assignment {v:?}");
        }
    }
}

#[test]
fn clique_at_most_one_propagation_and_clique_conflicts_explain_soundly() {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_model::kernel::{propagation, structure};

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = Arc::new(model::Model::from_problem(&prob).unwrap());
    let mut st = structure::Structure::new();
    // x0 + (1 - x1) + x2 <= 1
    let amo_idx = st.cliques.insert(structure::CliqueRecord {
        members: vec![
            structure::BinaryLiteral::new(x0, structure::BinaryPolarity::One),
            structure::BinaryLiteral::new(x1, structure::BinaryPolarity::Zero),
            structure::BinaryLiteral::new(x2, structure::BinaryPolarity::One),
        ],
        sense: structure::CliqueSense::AtMostOne,
        support: None,
        validity: structure::global_validity(),
    });
    // ExactlyOne(x0, x1, x2)
    let eo_idx = st.cliques.insert(structure::CliqueRecord {
        members: vec![
            structure::BinaryLiteral::new(x0, structure::BinaryPolarity::One),
            structure::BinaryLiteral::new(x1, structure::BinaryPolarity::One),
            structure::BinaryLiteral::new(x2, structure::BinaryPolarity::One),
        ],
        sense: structure::CliqueSense::ExactlyOne,
        support: None,
        validity: structure::global_validity(),
    });

    // 1) AtMostOne propagation with support == None.
    let mut st_amo = structure::Structure::new();
    st_amo
        .cliques
        .insert(st.cliques.records().get(amo_idx).unwrap().clone());
    let mut tr1 = trail::BranchTrail::from_model(&km);
    let _ = tr1
        .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
        .unwrap();
    let mut prop1 = propagation::Propagation::new(Arc::clone(&km));
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let out1 = prop1.propagate(
        tr1.kernel_mut(),
        &st_amo,
        objective::LevelId::new(0),
        None,
        &mut clk,
    );
    tr1.sync_propagated_entries_from(0, trail::BoxOrigin::Exact);
    assert!(matches!(
        out1,
        propagation::PropagateOutcome::Consistent { applied: 2 }
    ));
    assert_eq!(
        tr1.kernel().current_reason(x1, domain::Side::Lower),
        kernel_trail::TrailReason::Clique { index: 0 }
    );
    let ante_x1 = explain::explain_trail_bound(
        &km,
        Some(&st_amo),
        &tr1,
        kernel_trail::Literal::lower(x1, 1),
        kernel_trail::TrailReason::Clique { index: 0 },
    );
    assert_eq!(
        ante_x1,
        explain::ExplainOutcome::Antecedent {
            literals: vec![
                kernel_trail::Literal::upper(x0, 0),
                kernel_trail::Literal::lower(x1, 1),
            ],
            tainted: false,
        }
    );

    // 2) AtMostOne true_count > 1 conflict.
    let mut tr2 = trail::BranchTrail::from_model(&km);
    let _ = tr2
        .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr2
        .push_decision(kernel_trail::Literal::lower(x2, 1), trail::BoxOrigin::Exact)
        .unwrap();
    let mut prop2 = propagation::Propagation::new(Arc::clone(&km));
    let out2 = prop2.propagate(
        tr2.kernel_mut(),
        &st_amo,
        objective::LevelId::new(0),
        None,
        &mut clk,
    );
    let propagation::PropagateOutcome::Conflict {
        constraint: None,
        witness: Some(w2),
    } = out2
    else {
        panic!("expected clique conflict");
    };
    let (lits2, tainted2) =
        explain::explain_propagation_conflict(&km, Some(&st_amo), &tr2, None, Some(w2))
            .expect("clique conflict explained");
    assert!(!tainted2);
    assert_eq!(
        lits2,
        vec![
            kernel_trail::Literal::upper(x0, 0),
            kernel_trail::Literal::upper(x2, 0),
        ]
    );

    // 3) ExactlyOne non_false == 0 conflict.
    let mut st_eo = structure::Structure::new();
    st_eo
        .cliques
        .insert(st.cliques.records().get(eo_idx).unwrap().clone());
    let mut tr3 = trail::BranchTrail::from_model(&km);
    let _ = tr3
        .push_decision(kernel_trail::Literal::upper(x0, 0), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr3
        .push_decision(kernel_trail::Literal::upper(x1, 0), trail::BoxOrigin::Exact)
        .unwrap();
    let _ = tr3
        .push_decision(kernel_trail::Literal::upper(x2, 0), trail::BoxOrigin::Exact)
        .unwrap();
    let mut prop3 = propagation::Propagation::new(Arc::clone(&km));
    let out3 = prop3.propagate(
        tr3.kernel_mut(),
        &st_eo,
        objective::LevelId::new(0),
        None,
        &mut clk,
    );
    let propagation::PropagateOutcome::Conflict {
        constraint: None,
        witness: Some(w3),
    } = out3
    else {
        panic!("expected ExactlyOne non_false==0 conflict");
    };
    let (lits3, tainted3) =
        explain::explain_propagation_conflict(&km, Some(&st_eo), &tr3, None, Some(w3))
            .expect("ExactlyOne conflict explained");
    assert!(!tainted3);
    assert_eq!(
        lits3,
        vec![
            kernel_trail::Literal::lower(x0, 1),
            kernel_trail::Literal::lower(x1, 1),
            kernel_trail::Literal::lower(x2, 1),
        ]
    );
}

#[test]
fn non_linear_conflicts_cardinality_indicator_implication_and_clique_record_in_pass() {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::space::node as space_node;
    use milp_model::kernel::{conflict, metrics, propagation, structure};
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    use crate::branch::{pseudocost, state, store};

    fn assert_clause_sound_over_binaries(
        n: usize,
        lits: &[kernel_trail::Literal],
        feasible: impl Fn(&[i64]) -> bool,
    ) {
        for mask in 0_usize..(1_usize << n) {
            let vals: Vec<i64> = (0..n).map(|i| i64::from(((mask >> i) & 1) != 0)).collect();
            if feasible(&vals) {
                let sat = lits.iter().any(|lit| {
                    let val = *vals.get(lit.column.slot()).unwrap();
                    match lit.side {
                        domain::Side::Lower => val >= lit.value,
                        domain::Side::Upper => val <= lit.value,
                    }
                });
                assert!(sat, "clause {lits:?} falsified by feasible {vals:?}");
            }
        }
    }

    // 1) Cardinality AtMost(1) conflict through tighten_and_propagate_node.
    {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        mb.add_cardinality(
            vec![x0, x1, x2],
            constraint::CardinalitySense::AtMost,
            1,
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
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let mip = policy::MipPolicy::default();
        let mut tr = trail::BranchTrail::from_model(&ctx.problems.kernel_model);
        let mut lp =
            session::LpSession::from_kernel_model(&ctx.problems.kernel_model, mip.lp_bridge)
                .unwrap();
        let mut prop = propagation::Propagation::new(Arc::clone(&ctx.problems.kernel_model));
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut metrics = metrics::MetricsDelta::default();
        let mut ps = pseudocost::PendingPseudocostUpdates::new();
        let mut learned = Vec::new();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let nid = space_node::NodeId::new(0, 1);
        let node = store::StoredNode::new(
            nid,
            store::NodeTreeMeta {
                depth: 2,
                generation: 0,
                lineage: space_node::Lineage::root(nid),
                parent: None,
                last_branch_col: Some(x1),
            },
            store::NodeBoundMeta {
                lower: None,
                estimate: milp_exact::number::Rational::zero(),
                parent_lp_obj: None,
            },
            vec![
                trail::PendingBoundDelta::new(x0, domain::Side::Lower, 1, trail::BoxOrigin::Exact)
                    .with_depth(1),
                trail::PendingBoundDelta::new(x1, domain::Side::Lower, 1, trail::BoxOrigin::Exact)
                    .with_depth(2),
            ],
        );
        let mut st = explain::PropagateNodeState {
            ctx: &ctx,
            node: &node,
            bounds: explain::PropagateBounds {
                global_fixings: &[],
                incumbent_bound: None,
                incumbent_rank: None,
                mip,
                nodes_explored: 1,
            },
            engine: explain::PropagateEngine {
                trail: &mut tr,
                lp: &mut lp,
                propagator: &mut prop,
                sym_prop: None,
                clauses: Some(&mut clauses),
            },
            output: explain::PropagateOutput {
                metrics: &mut metrics,
                pseudocosts: &mut ps,
                learned_clauses: &mut learned,
            },
        };
        assert!(!explain::tighten_and_propagate_node(&mut st, &mut clk).unwrap());
        assert_eq!(metrics.clauses_learned, 1);
        assert_eq!(learned.len(), 1);
        let learned_rec = learned.first().unwrap();
        assert_clause_sound_over_binaries(3, &learned_rec.literals, |v| {
            v.first().unwrap() + v.get(1).unwrap() + v.get(2).unwrap() <= 1
        });
    }

    // 2) Cardinality AtLeast(2) conflict.
    {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        mb.add_cardinality(
            vec![x0, x1, x2],
            constraint::CardinalitySense::AtLeast,
            2,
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
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut tr = trail::BranchTrail::from_model(&km);
        let _ = tr
            .push_decision(kernel_trail::Literal::upper(x0, 0), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr
            .push_decision(kernel_trail::Literal::upper(x2, 0), trail::BoxOrigin::Exact)
            .unwrap();
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::new();
        let out = prop.propagate(
            tr.kernel_mut(),
            &st,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        let propagation::PropagateOutcome::Conflict {
            constraint,
            witness,
        } = out
        else {
            panic!("expected AtLeast cardinality conflict");
        };
        let (lits, tainted) =
            explain::explain_propagation_conflict(&km, Some(&st), &tr, constraint, witness)
                .expect("cardinality conflict explained");
        assert!(!tainted);
        assert_eq!(
            lits,
            vec![
                kernel_trail::Literal::lower(x0, 1),
                kernel_trail::Literal::lower(x2, 1),
            ]
        );
        assert_clause_sound_over_binaries(3, &lits, |v| {
            v.first().unwrap() + v.get(1).unwrap() + v.get(2).unwrap() >= 2
        });
    }

    // 3) Indicator conflicts: If (with root continuous) and OnlyIf (Between range).
    {
        let mut mb = builder::Builder::new();
        let y = mb.add_binary().unwrap();
        let x = mb.add_integer(0, 5).unwrap();
        let c = mb.add_continuous(5, 20).unwrap();
        // y == 1 [If] (2*x + c <= 8): c >= 5 at root, so y=1 & x>=2 => 4+5=9 > 8.
        mb.add_indicator_domain(
            y,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::If,
            vec![(x, 2), (c, 1)],
            domain::Range::AtMost(8),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(y, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut tr = trail::BranchTrail::from_model(&km);
        let _ = tr
            .push_decision(kernel_trail::Literal::lower(y, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr
            .push_decision(kernel_trail::Literal::lower(x, 2), trail::BoxOrigin::Exact)
            .unwrap();
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::new();
        let out = prop.propagate(
            tr.kernel_mut(),
            &st,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        let propagation::PropagateOutcome::Conflict {
            constraint,
            witness,
        } = out
        else {
            panic!("expected indicator If conflict");
        };
        let (lits, tainted) =
            explain::explain_propagation_conflict(&km, Some(&st), &tr, constraint, witness)
                .expect("indicator If conflict explained");
        assert!(!tainted);
        assert_eq!(
            lits,
            vec![
                kernel_trail::Literal::upper(y, 0),
                kernel_trail::Literal::upper(x, 1),
            ]
        );

        // Inactive OnlyIf conflict with Between(1, 3) payload.
        let mut mb2 = builder::Builder::new();
        let y2 = mb2.add_binary().unwrap();
        let b0 = mb2.add_binary().unwrap();
        let b1 = mb2.add_binary().unwrap();
        mb2.add_indicator_domain(
            y2,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::OnlyIf,
            vec![(b0, 1), (b1, 1)],
            domain::Range::between(1, 3).unwrap(),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb2.add_level(
            objective::Sense::Minimize,
            vec![(y2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob2 = mb2.build().unwrap();
        let km2 = Arc::new(model::Model::from_problem(&prob2).unwrap());
        let mut tr2 = trail::BranchTrail::from_model(&km2);
        let _ = tr2
            .push_decision(kernel_trail::Literal::upper(y2, 0), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr2
            .push_decision(kernel_trail::Literal::lower(b0, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let mut prop2 = propagation::Propagation::new(Arc::clone(&km2));
        let out2 = prop2.propagate(
            tr2.kernel_mut(),
            &st,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        let propagation::PropagateOutcome::Conflict {
            constraint: c2,
            witness: w2,
        } = out2
        else {
            panic!("expected indicator OnlyIf conflict");
        };
        let (lits2, _) = explain::explain_propagation_conflict(&km2, Some(&st), &tr2, c2, w2)
            .expect("indicator OnlyIf conflict explained");
        assert_clause_sound_over_binaries(3, &lits2, |v| {
            let sum = v.get(1).unwrap() + v.get(2).unwrap();
            !(1..=3).contains(&sum) || *v.first().unwrap() == 1
        });
    }

    // 4) Implication conflict with support == None (including continuous implied column).
    {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let c = mb.add_continuous(5, 10).unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut st = structure::Structure::new();
        let _ = st.implications.insert(structure::ImplicationEdge {
            trigger: kernel_trail::Literal::lower(x0, 1),
            implied: kernel_trail::Literal::upper(x1, 0),
            support: None,
            validity: structure::global_validity(),
        });
        let _ = st.implications.insert(structure::ImplicationEdge {
            trigger: kernel_trail::Literal::upper(x0, 0),
            implied: kernel_trail::Literal::upper(c, 4),
            support: None,
            validity: structure::global_validity(),
        });

        // Binary-binary implication conflict.
        let mut tr = trail::BranchTrail::from_model(&km);
        let _ = tr
            .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr
            .push_decision(kernel_trail::Literal::lower(x1, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = prop.propagate(
            tr.kernel_mut(),
            &st,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        let propagation::PropagateOutcome::Conflict {
            constraint: None,
            witness: Some(w),
        } = out
        else {
            panic!("expected binary implication conflict");
        };
        let (lits, tainted) =
            explain::explain_propagation_conflict(&km, Some(&st), &tr, None, Some(w))
                .expect("implication conflict explained");
        assert!(!tainted);
        assert_eq!(
            lits,
            vec![
                kernel_trail::Literal::upper(x0, 0),
                kernel_trail::Literal::upper(x1, 0),
            ]
        );

        // Binary-to-continuous implication conflict (c >= 5 at root falsifies c <= 4).
        let mut tr_c = trail::BranchTrail::from_model(&km);
        let _ = tr_c
            .push_decision(kernel_trail::Literal::upper(x0, 0), trail::BoxOrigin::Exact)
            .unwrap();
        let mut prop_c = propagation::Propagation::new(Arc::clone(&km));
        let out_c = prop_c.propagate(
            tr_c.kernel_mut(),
            &st,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        let propagation::PropagateOutcome::Conflict {
            constraint: None,
            witness: Some(wc),
        } = out_c
        else {
            panic!("expected continuous implication conflict");
        };
        let (lits_c, _) =
            explain::explain_propagation_conflict(&km, Some(&st), &tr_c, None, Some(wc))
                .expect("continuous implication conflict explained");
        assert_eq!(
            lits_c,
            vec![
                kernel_trail::Literal::lower(x0, 1),
                kernel_trail::Literal::upper(c, 4),
            ]
        );
    }
}

#[test]
fn sibling_explored_only_set_when_opposite_binary_sibling_closes() {
    use milp_core::space::node as space_node;

    use crate::branch::store;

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

    let root_id = space_node::NodeId::new(0, 0);
    let root_lin = space_node::Lineage::root(root_id);
    let mk_child = |seq: u64, col, side, val| {
        let id = space_node::NodeId::new(0, seq);
        store::StoredNode::new(
            id,
            store::NodeTreeMeta {
                depth: 1,
                generation: 0,
                lineage: root_lin.child(id),
                parent: Some(root_id),
                last_branch_col: Some(col),
            },
            store::NodeBoundMeta {
                lower: None,
                estimate: milp_exact::number::Rational::zero(),
                parent_lp_obj: None,
            },
            vec![
                trail::PendingBoundDelta::new(col, side, val, trail::BoxOrigin::Exact)
                    .with_depth(1),
            ],
        )
    };

    let left = mk_child(1, x0, domain::Side::Upper, 0);
    let mut right = mk_child(2, x0, domain::Side::Lower, 1);
    let mut other = mk_child(3, x1, domain::Side::Lower, 1);
    assert!(
        !propagate::build_symmetry_branch_path(&left, &km)
            .first()
            .unwrap()
            .sibling_explored
    );
    assert!(
        !propagate::build_symmetry_branch_path(&right, &km)
            .first()
            .unwrap()
            .sibling_explored
    );

    assert!(trail::mark_opposite_binary_sibling_explored(
        &left.payload.deltas,
        &mut right.payload.deltas,
        1,
    ));
    assert!(!trail::mark_opposite_binary_sibling_explored(
        &left.payload.deltas,
        &mut other.payload.deltas,
        1,
    ));
    assert!(
        propagate::build_symmetry_branch_path(&right, &km)
            .first()
            .unwrap()
            .sibling_explored
    );
    assert!(
        !propagate::build_symmetry_branch_path(&other, &km)
            .first()
            .unwrap()
            .sibling_explored
    );
}

#[test]
fn explain_trail_bound_checks_implication_validity_and_level_origin_rows() {
    use milp_core::space::{node as space_node, validity};
    use milp_model::kernel::structure;

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(1),
        constraint::Origin::Level(objective::LevelId::new(0)),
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

    let mut st = structure::Structure::new();
    let node_id = space_node::NodeId::new(0, 7);
    let _ = st.implications.insert(structure::ImplicationEdge {
        trigger: kernel_trail::Literal::lower(x0, 1),
        implied: kernel_trail::Literal::upper(x1, 0),
        support: None,
        validity: validity::Validity::below(node_id),
    });
    let _ = st.implications.insert(structure::ImplicationEdge {
        trigger: kernel_trail::Literal::lower(x0, 1),
        implied: kernel_trail::Literal::upper(x2, 0),
        support: None,
        validity: objective::View::new(objective::LevelId::new(0), objective::Position::Last)
            .at_cutoff(),
    });

    let mut tr = trail::BranchTrail::from_model(&km);
    let _ = tr
        .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
        .unwrap();

    let local_imp = explain::explain_trail_bound(
        &km,
        Some(&st),
        &tr,
        kernel_trail::Literal::upper(x1, 0),
        kernel_trail::TrailReason::Implication { trigger: x0 },
    );
    assert!(matches!(
        local_imp,
        explain::ExplainOutcome::Antecedent { tainted: true, .. }
    ));

    let level_imp = explain::explain_trail_bound(
        &km,
        Some(&st),
        &tr,
        kernel_trail::Literal::upper(x2, 0),
        kernel_trail::TrailReason::Implication { trigger: x0 },
    );
    assert!(matches!(
        level_imp,
        explain::ExplainOutcome::Antecedent { tainted: true, .. }
    ));

    // Missing edge for (x0=1 -> x1>=1) must be Unexplainable.
    let missing = explain::explain_trail_bound(
        &km,
        Some(&st),
        &tr,
        kernel_trail::Literal::lower(x1, 1),
        kernel_trail::TrailReason::Implication { trigger: x0 },
    );
    assert_eq!(missing, explain::ExplainOutcome::Unexplainable);

    // Origin::Level linear constraint must be marked tainted.
    let lvl_row = explain::explain_trail_bound(
        &km,
        Some(&st),
        &tr,
        kernel_trail::Literal::upper(x1, 0),
        kernel_trail::TrailReason::Constraint {
            id: constraint::Id::new(0),
        },
    );
    assert!(matches!(
        lvl_row,
        explain::ExplainOutcome::Antecedent { tainted: true, .. }
    ));
}

#[test]
fn explain_cardinality_rejects_wrong_sense_value_membership_and_unforced_counts() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let outside = mb.add_binary().unwrap();
    // x0 + x1 <= 1
    let cid = mb
        .add_cardinality(
            vec![x0, x1],
            constraint::CardinalitySense::AtMost,
            1,
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1), (outside, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();

    let tr_empty = trail::BranchTrail::from_model(&km);
    // Unforced (zero fixed ones for AtMost(1)).
    assert_eq!(
        explain::explain_trail_bound(
            &km,
            None,
            &tr_empty,
            kernel_trail::Literal::upper(x1, 0),
            kernel_trail::TrailReason::Constraint { id: cid },
        ),
        explain::ExplainOutcome::Unexplainable
    );

    let mut tr = trail::BranchTrail::from_model(&km);
    let _ = tr
        .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
        .unwrap();
    // Wrong sense: AtMost cannot force Lower(1).
    assert_eq!(
        explain::explain_trail_bound(
            &km,
            None,
            &tr,
            kernel_trail::Literal::lower(x1, 1),
            kernel_trail::TrailReason::Constraint { id: cid },
        ),
        explain::ExplainOutcome::Unexplainable
    );
    // Wrong value: Upper(1) does not match binary upper bound 0.
    assert_eq!(
        explain::explain_trail_bound(
            &km,
            None,
            &tr,
            kernel_trail::Literal::upper(x1, 1),
            kernel_trail::TrailReason::Constraint { id: cid },
        ),
        explain::ExplainOutcome::Unexplainable
    );
    // Column not in cardinality constraint.
    assert_eq!(
        explain::explain_trail_bound(
            &km,
            None,
            &tr,
            kernel_trail::Literal::upper(outside, 0),
            kernel_trail::TrailReason::Constraint { id: cid },
        ),
        explain::ExplainOutcome::Unexplainable
    );
    // Valid forced Upper(0) on x1 when x0 == 1.
    let ok = explain::explain_trail_bound(
        &km,
        None,
        &tr,
        kernel_trail::Literal::upper(x1, 0),
        kernel_trail::TrailReason::Constraint { id: cid },
    );
    assert!(matches!(
        ok,
        explain::ExplainOutcome::Antecedent { tainted: false, .. }
    ));
}
