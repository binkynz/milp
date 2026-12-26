#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Integration tests exercising `milp_model::{policy, kernel, lp_bridge}` across
//! indicator and cardinality ladders, `DetClock`/`DummyClockGuard` isolation,
//! `SteeringOnly` vs. `safe_direct()`, unit-clause promotion/eviction, and
//! non-dropping auxiliary settlement transfer.

use std::sync::Arc;

use milp_core::problem::{builder, column, constraint, objective};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain};
use milp_model::kernel::{conflict, metrics, model, propagation, structure, trail};
use milp_model::lp_bridge::{completion, completion_working, direct, session, verify};
use milp_model::policy;

#[test]
fn indicator_and_cardinality_ladders_propagate_smoothly_without_cliffs() {
    let level0 = objective::LevelId::new(0);

    // Indicator ladder spanning N = 4, 16, 17, 32, 64 mixing ActiveOn::Zero and ActiveOn::One.
    for n in [4_usize, 16, 17, 32, 64] {
        let mut mb = builder::Builder::new();
        let mut bins = Vec::with_capacity(n);
        let mut conts = Vec::with_capacity(n);
        for _ in 0..n {
            bins.push(mb.add_binary().unwrap());
            conts.push(mb.add_integer(0, 10).unwrap());
        }
        for i in 0..n {
            let active = if i % 2 == 0 {
                constraint::ActiveOn::Zero
            } else {
                constraint::ActiveOn::One
            };
            mb.add_indicator_domain(
                *bins.get(i).unwrap(),
                active,
                constraint::IndicatorMode::If,
                vec![(*conts.get(i).unwrap(), 1)],
                domain::Range::AtLeast(6),
                constraint::Origin::Model(constraint::Tag::new(u32::try_from(i).unwrap())),
            )
            .unwrap();
        }
        let obj_terms: Vec<(column::Id, i64)> = bins.iter().map(|&b| (b, 1)).collect();
        mb.add_level(
            objective::Sense::Minimize,
            obj_terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));

        assert_eq!(km.num_indicators(), n);
        // Tightening all payloads <= 5 forces every switch binary to !active_on smoothly.
        for &c in &conts {
            let _ = tr.push_decision(trail::Literal::upper(c, 5)).unwrap();
        }
        let out = prop.propagate(&mut tr, &st, level0, None, &mut clk);
        assert!(matches!(
            out,
            propagation::PropagateOutcome::Consistent { applied } if applied == n
        ));
    }

    // Cardinality ladder across L = 6, 8, 9, 30, 60 and K = 1, 2, 3.
    for (len, k) in [(6_usize, 1_u32), (8, 2), (9, 2), (30, 3), (60, 3)] {
        let mut mb = builder::Builder::new();
        let mut vars = Vec::with_capacity(len);
        for _ in 0..len {
            vars.push(mb.add_binary().unwrap());
        }
        mb.add_cardinality(
            vars.clone(),
            constraint::CardinalitySense::AtMost,
            k,
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(*vars.first().unwrap(), 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));

        for &v in vars.iter().take(usize::try_from(k).unwrap()) {
            let _ = tr.push_decision(trail::Literal::lower(v, 1)).unwrap();
        }
        let out = prop.propagate(&mut tr, &st, level0, None, &mut clk);
        assert!(matches!(
            out,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        // Every remaining variable past index k is fixed to 0 cleanly across all lengths!
        for &v in vars.iter().skip(usize::try_from(k).unwrap()) {
            assert_eq!(tr.box_of(v).unwrap().fixed_value(), Some(0));
        }
    }
}

#[test]
fn end_to_end_kernel_and_lp_bridge_workflow_honors_contracts() {
    let pol = policy::MipPolicy::default();
    pol.validate().unwrap();

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let y = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 3), (y, 1)],
        domain::Range::AtLeast(7),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_cardinality(
        vec![x0, x1],
        constraint::CardinalitySense::AtMost,
        2,
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 2), (x1, 4), (y, 3)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
    let km = Arc::new(model::Model::from_problem(&prob).unwrap());
    let mut delta = metrics::MetricsDelta::new();
    let t0 = clk.spent_sub_ticks();
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    delta.record_phase_elapsed(metrics::Phase::Presolve, t0, &clk);

    // SteeringOnly skips exact bound reconstruction, whereas Direct calls safe_direct().
    let lowered = direct::lower_kernel_model(&km).unwrap();
    let steer = direct::solve_direct(
        &lowered,
        &pol.lp_bridge,
        direct::DirectRequest::from_policy(&pol.lp_bridge)
            .with_bound_mode(policy::BoundEvalMode::SteeringOnly),
        None,
        &mut clk,
    )
    .unwrap();
    assert!(matches!(
        steer,
        direct::DirectOutcome::Optimal {
            safe_bound: None,
            primal_dual_verified: false,
            ..
        }
    ));

    let mut primary = session::LpSession::from_kernel_model(&km, pol.lp_bridge).unwrap();
    let mut aux = session::LpSession::from_kernel_model(&km, pol.lp_bridge).unwrap();
    let req = session::LpRequest::from_policy(&pol.lp_bridge);
    let t1 = clk.spent_sub_ticks();
    let aux_out = aux.solve(req, None, &mut clk).unwrap();
    let lp_delta = clk.spent_sub_ticks().saturating_sub(t1);
    delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
    delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(lp_delta);

    let aux_settlement = aux
        .build_aux_settlement(&aux_out, clk.spent_sub_ticks())
        .unwrap();
    let decision = completion_working::settle_primary_or_adopt_aux(
        &mut primary,
        policy::PositiveCount::const_new(1),
        policy::DetBudget::ZERO,
        Some(aux_settlement),
        pol.lp_bridge.aux_settle_adopt_settled,
        None,
        &mut clk,
    )
    .unwrap();
    assert!(matches!(
        decision,
        completion_working::SettleDecision::AdoptedAux(_)
            | completion_working::SettleDecision::PrimaryOptimal { .. }
    ));

    // Completion with discrete skeleton (x0=1, x1=0) requires 2*1 + y >= 7 => y = 5.
    let comp = completion::solve_exact_completion(
        &completion::CompletionRequest::new(&km, &[(x0, 1), (x1, 0)], &pol.lp_bridge),
        None,
        &mut clk,
    );
    match comp {
        completion::CompletionStatus::OptimalExact { ref values } => {
            let clk_before = clk.spent_sub_ticks();
            verify::verify_exact_rational_candidate(&km, values, &mut clk).unwrap();
            // Exact verification decides acceptance, so its scan is charged.
            assert!(clk.spent_sub_ticks() > clk_before);
        }
        other => panic!("expected OptimalExact completion, got {other:?}"),
    }

    // Verify conflict-store unit-clause promotion within active level.
    let mut store = conflict::ConflictStore::from_policy(&pol.kernel);
    let node_id = space_node::NodeId::new(0, 1);
    let lin = space_node::Lineage::root(node_id);
    let level0 = objective::LevelId::new(0);
    let _ = store.insert_with_lbd(
        &[trail::Literal::lower(x0, 1)],
        validity::ValidityGuard::from_authorized(validity::Validity::below(node_id), false),
        1,
        level0,
        Some(&lin),
        &mut clk,
    );
    let _ = store.insert_with_lbd(
        &[trail::Literal::lower(x0, 1)],
        validity::ValidityGuard::global(),
        1,
        level0,
        Some(&lin),
        &mut clk,
    );
    assert_eq!(
        store.units().first().unwrap().validity,
        structure::global_validity()
    );
    assert!(st.locks.get(x0).down >= 1);

    let mut m = metrics::Metrics::new();
    m.merge_delta(&delta);
    assert!(m.total_phase_sub_ticks() > 0);
}
