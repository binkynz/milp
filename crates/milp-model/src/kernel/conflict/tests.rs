use milp_core::clock;
use milp_core::problem::{builder, column, objective};
use milp_core::space::{node as space_node, validity};

use crate::kernel::{conflict, model, structure, trail};

#[test]
fn a_tainted_clause_is_stored_only_below_its_node() {
    let node_id = space_node::NodeId::new(0, 3);
    let lineage = space_node::Lineage::root(node_id);
    let level = objective::LevelId::new(0);
    let lits = [trail::Literal::upper(column::Id::new(0), 0)];
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut store = conflict::ConflictStore::with_limits(8, 4);
    let tainted = validity::ValidityGuard::global().mark_sym_tainted();

    let refused = store.insert_with_lbd(&lits, tainted, 1, level, Some(&lineage), &mut clk);
    assert_eq!(refused, None);
    assert_eq!(store.unit_count(), 0);

    let local = tainted.mark_node_local(node_id, Some(&lineage)).unwrap();
    let id = store
        .insert_with_lbd(&lits, local, 1, level, Some(&lineage), &mut clk)
        .unwrap();
    assert_eq!(
        store.clause_validity(id),
        Some(validity::Validity::below(node_id))
    );
}

#[test]
fn duplicate_unit_clause_promotes_local_to_global_and_evicts_expired_locals() {
    let mut store = conflict::ConflictStore::with_limits(2, 16);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let level0 = objective::LevelId::new(0);
    let global = structure::global_validity();
    let node_a = space_node::NodeId::new(0, 1);
    let node_b = space_node::NodeId::new(0, 2);
    let node_c = space_node::NodeId::new(0, 3);
    let lin_a = space_node::Lineage::root(node_a);
    let lin_c = space_node::Lineage::root(node_c);

    let x0 = column::Id::new(0);
    let x1 = column::Id::new(1);
    let x2 = column::Id::new(2);

    // Insert local unit x0 >= 1 below node_a, then deduplicate under Global: must upgrade.
    let id0 = store
        .insert_with_lbd(
            &[trail::Literal::lower(x0, 1)],
            validity::ValidityGuard::from_authorized(validity::Validity::below(node_a), false),
            2,
            level0,
            Some(&lin_a),
            &mut clk,
        )
        .unwrap();
    let id0_dup = store
        .insert_with_lbd(
            &[trail::Literal::lower(x0, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            1,
            level0,
            Some(&lin_a),
            &mut clk,
        )
        .unwrap();
    assert_eq!(id0, id0_dup);
    assert_eq!(store.units().first().unwrap().validity, global);

    // Fill capacity (max_clauses = 2) with local unit at node_b.
    assert!(
        store
            .insert_with_lbd(
                &[trail::Literal::upper(x1, 0)],
                validity::ValidityGuard::from_authorized(validity::Validity::below(node_b), false),
                1,
                level0,
                Some(&lin_a),
                &mut clk,
            )
            .is_some()
    );
    assert_eq!(store.unit_count(), 2);

    // Under disjoint lineage lin_c, inserting a new Global unit evicts the expired local unit!
    let id2 = store
        .insert_with_lbd(
            &[trail::Literal::lower(x2, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            1,
            level0,
            Some(&lin_c),
            &mut clk,
        )
        .unwrap();
    assert_eq!(store.unit_count(), 2);
    assert!(
        store
            .units()
            .iter()
            .any(|u| u.id == id2 && u.validity == global)
    );
    assert!(
        store
            .units()
            .iter()
            .any(|u| u.id == id0 && u.validity == global)
    );
}

#[test]
fn unit_lookup_by_id_matches_linear_scan_after_interleaved_inserts_and_evictions() {
    for width in 1_usize..=3 {
        let mut store = conflict::ConflictStore::with_limits(64, 16);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let level0 = objective::LevelId::new(0);
        let global = structure::global_validity();
        let keep_node = space_node::NodeId::new(0, 1);
        let drop_node = space_node::NodeId::new(0, 2);
        let keep_lineage = space_node::Lineage::root(keep_node);
        let mut issued = Vec::new();
        for raw in 0_u32..12 {
            let col = column::Id::new(raw);
            let scope = if raw % 3 == 0 {
                validity::Validity::below(drop_node)
            } else {
                global
            };
            if let Some(id) = store.insert_with_lbd(
                &[trail::Literal::lower(col, 1)],
                validity::ValidityGuard::from_authorized(scope, false),
                1,
                level0,
                None,
                &mut clk,
            ) {
                issued.push(id);
            }
            let wide: Vec<trail::Literal> = (0..=width)
                .map(|k| {
                    let offset = u32::try_from(k).unwrap();
                    trail::Literal::upper(column::Id::new(raw + 20 + offset), 0)
                })
                .collect();
            if let Some(id) = store.insert_with_lbd(
                &wide,
                validity::ValidityGuard::from_authorized(global, false),
                2,
                level0,
                None,
                &mut clk,
            ) {
                issued.push(id);
            }
        }
        store.retain_for_level(level0, Some(&keep_lineage));
        assert!(
            store
                .units()
                .windows(2)
                .all(|w| w.first().map(|u| u.id) < w.last().map(|u| u.id))
        );
        for &id in &issued {
            let linear = store.units().iter().find(|u| u.id == id);
            match linear {
                Some(unit) => {
                    assert_eq!(
                        store.clause_slice(id),
                        Some(std::slice::from_ref(&unit.literal))
                    );
                    assert_eq!(store.clause_validity(id), Some(unit.validity));
                }
                None => assert!(store.clause_slice(id).is_none_or(|lits| lits.len() != 1)),
            }
        }
    }
}

#[test]
fn resolve_1uip_contracts_implication_chain_into_single_asserting_literal() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();

    let store = conflict::ConflictStore::with_limits(64, 16);
    let mut tr = trail::Trail::from_model(&km);

    // Decision level 1: x0 == 1. Decision level 2: x1 == 1 => x2 == 1 and x3 == 1.
    let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
    let _ = tr.push_decision(trail::Literal::lower(x1, 1)).unwrap();
    let _ = tr
        .propagate(
            trail::Literal::lower(x2, 1),
            trail::TrailReason::Implication { trigger: x1 },
        )
        .unwrap();
    let _ = tr
        .propagate(
            trail::Literal::lower(x3, 1),
            trail::TrailReason::Implication { trigger: x1 },
        )
        .unwrap();

    // Conflict at level 2: (!x0) OR (!x2) OR (!x3) — two level-2 literals resolve to 1-UIP (!x1).
    let conflict_lits = vec![
        trail::Literal::upper(x0, 0),
        trail::Literal::upper(x2, 0),
        trail::Literal::upper(x3, 0),
    ];
    let mut work_ops = 0_u64;
    let learned = store
        .resolve_1uip(
            &conflict_lits,
            &km,
            &tr,
            |col, _side, _applied, _reason| {
                if col == x3 {
                    Some(vec![
                        trail::Literal::upper(x1, 0),
                        trail::Literal::lower(x3, 1),
                    ])
                } else if col == x2 {
                    Some(vec![
                        trail::Literal::upper(x1, 0),
                        trail::Literal::lower(x2, 1),
                    ])
                } else {
                    None
                }
            },
            &mut work_ops,
        )
        .unwrap();

    // Three input literals, at least one visited trail entry and one merge are counted.
    assert!(work_ops > 3, "resolution work count {work_ops}");
    assert_eq!(learned.asserting, trail::Literal::upper(x1, 0));
    assert_eq!(learned.backtrack_level, 1);
    assert_eq!(learned.lbd, 2);
}

#[test]
fn two_watched_literals_relocates_cascades_and_detects_conflict() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();

    let mut store = conflict::ConflictStore::with_limits(64, 16);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let level0 = objective::LevelId::new(0);
    let global = structure::global_validity();

    // C1: (x0 >= 1 OR x1 >= 1 OR x2 >= 1); C2: (x2 <= 0 OR x3 >= 1).
    store
        .insert_with_lbd(
            &[
                trail::Literal::lower(x0, 1),
                trail::Literal::lower(x1, 1),
                trail::Literal::lower(x2, 1),
            ],
            validity::ValidityGuard::from_authorized(global, false),
            2,
            level0,
            None,
            &mut clk,
        )
        .unwrap();
    store
        .insert_with_lbd(
            &[trail::Literal::upper(x2, 0), trail::Literal::lower(x3, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            2,
            level0,
            None,
            &mut clk,
        )
        .unwrap();

    let mut tr = trail::Trail::from_model(&km);
    let mark_root = tr.mark();
    let _ = tr.push_decision(trail::Literal::upper(x0, 0)).unwrap();
    let out1 = store.propagate(&mut tr, level0, None, &mut clk);
    assert_eq!(
        out1,
        conflict::ConflictPropOutcome::Consistent { applied: 0 }
    );
    assert_eq!(tr.box_of(x2).unwrap().fixed_value(), None);

    // Falsify second literal -> swaps watch past x2, forces x2 == 1 -> cascades C2 to x3 == 1.
    let _ = tr.push_decision(trail::Literal::upper(x1, 0)).unwrap();
    let out2 = store.propagate(&mut tr, level0, None, &mut clk);
    assert_eq!(
        out2,
        conflict::ConflictPropOutcome::Consistent { applied: 2 }
    );
    assert_eq!(tr.box_of(x2).unwrap().fixed_value(), Some(1));
    assert_eq!(tr.box_of(x3).unwrap().fixed_value(), Some(1));

    // Rollback and falsify all literals of C1 -> must detect conflict despite moved watches.
    tr.rollback_to(mark_root);
    let _ = tr.push_decision(trail::Literal::upper(x0, 0)).unwrap();
    let _ = tr.push_decision(trail::Literal::upper(x1, 0)).unwrap();
    let _ = tr.push_decision(trail::Literal::upper(x2, 0)).unwrap();
    let out3 = store.propagate(&mut tr, level0, None, &mut clk);
    assert!(matches!(
        out3,
        conflict::ConflictPropOutcome::Conflict { .. }
    ));
}

#[test]
fn resolve_1uip_resolves_widened_general_integer_literal_at_exact_falsifying_step() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 10).unwrap();
    let x1 = mb.add_integer(0, 10).unwrap();
    let x2 = mb.add_integer(0, 10).unwrap();
    let x3 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();

    let store = conflict::ConflictStore::with_limits(64, 16);
    let mut tr = trail::Trail::from_model(&km);

    // Depth 1: x0 >= 1.
    let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
    // Depth 2: x1 >= 4 implies x2 >= 5 and x3 >= 1, and x2 is further tightened to >= 7.
    let _ = tr.push_decision(trail::Literal::lower(x1, 4)).unwrap();
    let _ = tr
        .propagate(
            trail::Literal::lower(x2, 5),
            trail::TrailReason::Implication { trigger: x1 },
        )
        .unwrap();
    let _ = tr
        .propagate(
            trail::Literal::lower(x2, 7),
            trail::TrailReason::Implication { trigger: x0 },
        )
        .unwrap();
    let _ = tr
        .propagate(
            trail::Literal::lower(x3, 1),
            trail::TrailReason::Implication { trigger: x1 },
        )
        .unwrap();

    // Conflict contains widened general-integer literal (x2 <= 2), first falsified by x2 >= 5.
    let conflict_lits = vec![
        trail::Literal::upper(x0, 0),
        trail::Literal::upper(x2, 2),
        trail::Literal::upper(x3, 0),
    ];
    let mut seen_x2_applied = Vec::new();
    let mut work_ops = 0_u64;
    let learned = store
        .resolve_1uip(
            &conflict_lits,
            &km,
            &tr,
            |col, _side, applied, reason| {
                if col == x2 {
                    seen_x2_applied.push(applied);
                }
                match reason {
                    trail::TrailReason::Implication { trigger } if trigger == x1 => Some(vec![
                        trail::Literal::upper(x1, 3),
                        trail::Literal::lower(col, applied),
                    ]),
                    _ => None,
                }
            },
            &mut work_ops,
        )
        .expect("1-UIP learned clause");

    assert_eq!(seen_x2_applied, vec![5]);
    assert_eq!(
        learned.literals,
        vec![trail::Literal::upper(x1, 3), trail::Literal::upper(x0, 0)]
    );
    assert_eq!(learned.asserting, trail::Literal::upper(x1, 3));
    assert_eq!(learned.backtrack_level, 1);
    assert!(learned.resolved_clauses.is_empty());
}

#[test]
fn resolve_1uip_resolves_widened_upper_bound_and_records_resolved_clause_ids() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 10).unwrap();
    let x1 = mb.add_integer(0, 10).unwrap();
    let x2 = mb.add_integer(0, 10).unwrap();
    let x3 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();

    let mut store = conflict::ConflictStore::with_limits(64, 16);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let node_id = space_node::NodeId::new(0, 2);
    let lineage = space_node::Lineage::root(space_node::NodeId::new(0, 0)).child(node_id);
    let cid = store
        .insert_with_lbd(
            &[trail::Literal::upper(x1, 3), trail::Literal::upper(x2, 5)],
            validity::ValidityGuard::from_authorized(validity::Validity::below(node_id), false),
            2,
            objective::LevelId::new(0),
            Some(&lineage),
            &mut clk,
        )
        .unwrap();

    let mut tr = trail::Trail::from_model(&km);
    let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
    let _ = tr.push_decision(trail::Literal::lower(x1, 4)).unwrap();
    let _ = tr
        .propagate(
            trail::Literal::upper(x2, 5),
            trail::TrailReason::Clause { id: cid },
        )
        .unwrap();
    let _ = tr
        .propagate(
            trail::Literal::upper(x2, 3),
            trail::TrailReason::Implication { trigger: x0 },
        )
        .unwrap();
    let _ = tr
        .propagate(
            trail::Literal::lower(x3, 1),
            trail::TrailReason::Implication { trigger: x1 },
        )
        .unwrap();

    // Conflict contains widened Side::Lower literal `x2 >= 7`, first falsified by `x2 <= 5`.
    let conflict_lits = vec![
        trail::Literal::upper(x0, 0),
        trail::Literal::lower(x2, 7),
        trail::Literal::upper(x3, 0),
    ];
    let mut work_ops = 0_u64;
    let learned = store
        .resolve_1uip(
            &conflict_lits,
            &km,
            &tr,
            |col, _side, applied, reason| match reason {
                trail::TrailReason::Implication { trigger } if trigger == x1 => Some(vec![
                    trail::Literal::upper(x1, 3),
                    trail::Literal::lower(col, applied),
                ]),
                _ => None,
            },
            &mut work_ops,
        )
        .expect("1-UIP learned clause");
    assert_eq!(learned.resolved_clauses, vec![cid]);
    assert_eq!(
        learned.literals,
        vec![trail::Literal::upper(x1, 3), trail::Literal::upper(x0, 0)]
    );
}

#[test]
fn resolve_1uip_computes_exact_lbd_and_clause_slice_parity_across_depths() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    let x4 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();

    let mut store = conflict::ConflictStore::with_limits(64, 16);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let level0 = objective::LevelId::new(0);
    let global = structure::global_validity();
    let unit_id = store
        .insert_with_lbd(
            &[trail::Literal::upper(x0, 0)],
            validity::ValidityGuard::from_authorized(global, false),
            1,
            level0,
            None,
            &mut clk,
        )
        .unwrap();
    let multi_id = store
        .insert_with_lbd(
            &[
                trail::Literal::upper(x1, 0),
                trail::Literal::upper(x2, 0),
                trail::Literal::lower(x3, 1),
            ],
            validity::ValidityGuard::from_authorized(global, false),
            2,
            level0,
            None,
            &mut clk,
        )
        .unwrap();
    let missing_id = trail::ClauseId::new(999);
    assert_eq!(
        store.clause_slice(unit_id),
        Some([trail::Literal::upper(x0, 0)].as_slice())
    );
    assert_eq!(
        store.clause_slice(multi_id),
        Some(
            [
                trail::Literal::upper(x1, 0),
                trail::Literal::upper(x2, 0),
                trail::Literal::lower(x3, 1),
            ]
            .as_slice()
        )
    );
    assert_eq!(store.clause_slice(missing_id), None);

    let mut tr = trail::Trail::from_model(&km);
    let _ = tr.push_decision(trail::Literal::lower(x1, 1)).unwrap(); // depth 1
    let _ = tr.push_decision(trail::Literal::lower(x2, 1)).unwrap(); // depth 2
    let _ = tr
        .propagate(
            trail::Literal::lower(x3, 1),
            trail::TrailReason::Clause { id: multi_id },
        )
        .unwrap(); // depth 2
    let _ = tr
        .propagate(
            trail::Literal::lower(x4, 1),
            trail::TrailReason::Implication { trigger: x3 },
        )
        .unwrap(); // depth 2

    let conflict_lits = vec![
        trail::Literal::upper(x1, 0),
        trail::Literal::upper(x3, 0),
        trail::Literal::upper(x4, 0),
        trail::Literal::upper(x4, 0),
    ];
    let mut work_ops = 0_u64;
    let learned = store
        .resolve_1uip(
            &conflict_lits,
            &km,
            &tr,
            |col, _side, applied, reason| match reason {
                trail::TrailReason::Implication { trigger } if trigger == x3 && col == x4 => {
                    Some(vec![
                        trail::Literal::upper(x2, 0),
                        trail::Literal::lower(x4, applied),
                    ])
                }
                _ => None,
            },
            &mut work_ops,
        )
        .expect("1-UIP learned clause");
    assert_eq!(learned.asserting, trail::Literal::upper(x2, 0));
    assert_eq!(learned.backtrack_level, 1);
    assert_eq!(learned.lbd, 2);
    assert_eq!(learned.resolved_clauses, vec![multi_id]);
    assert_eq!(
        learned.literals,
        vec![trail::Literal::upper(x2, 0), trail::Literal::upper(x1, 0)]
    );
    assert!(
        usize::try_from(work_ops).is_ok_and(|ops| ops >= conflict_lits.len()),
        "resolution must charge work ops for the conflict literals, got {work_ops}"
    );
}

#[test]
fn global_only_pruning_fast_path_and_promotion_keep_counters_exact_and_propagate() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();

    let mut store = conflict::ConflictStore::with_limits(16, 16);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let level0 = objective::LevelId::new(0);
    let global = structure::global_validity();
    let node_a = space_node::NodeId::new(0, 1);
    let node_b = space_node::NodeId::new(0, 2);
    let lin_a = space_node::Lineage::root(node_a);

    // Global unit + Global multi-literal clause -> zero Below counters.
    let _ = store
        .insert_with_lbd(
            &[trail::Literal::lower(x0, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            1,
            level0,
            None,
            &mut clk,
        )
        .unwrap();
    let _ = store
        .insert_with_lbd(
            &[trail::Literal::upper(x1, 0), trail::Literal::lower(x2, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            2,
            level0,
            None,
            &mut clk,
        )
        .unwrap();
    assert_eq!(store.local_unit_count(), 0);
    assert_eq!(store.local_multi_count(), 0);
    assert!(!store.has_local_clauses());

    // Fast-path pruning with zero local clauses leaves Global clauses intact.
    store.prune_closed_node(node_a);
    store.retain_for_open_lineages(level0, &[]);
    assert_eq!(store.unit_count(), 1);
    assert_eq!(store.live_multi_count(), 1);

    // Local unit + local multi-literal clause increment counters, then promotion to Global clears them.
    let _ = store
        .insert_with_lbd(
            &[trail::Literal::lower(x3, 1)],
            validity::ValidityGuard::from_authorized(validity::Validity::below(node_a), false),
            1,
            level0,
            Some(&lin_a),
            &mut clk,
        )
        .unwrap();
    let _ = store
        .insert_with_lbd(
            &[trail::Literal::upper(x0, 0), trail::Literal::lower(x3, 1)],
            validity::ValidityGuard::from_authorized(validity::Validity::below(node_a), false),
            2,
            level0,
            Some(&lin_a),
            &mut clk,
        )
        .unwrap();
    assert_eq!(store.local_unit_count(), 1);
    assert_eq!(store.local_multi_count(), 1);
    assert!(store.has_local_clauses());

    let _ = store
        .insert_with_lbd(
            &[trail::Literal::lower(x3, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            1,
            level0,
            Some(&lin_a),
            &mut clk,
        )
        .unwrap();
    let _ = store
        .insert_with_lbd(
            &[trail::Literal::upper(x0, 0), trail::Literal::lower(x3, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            2,
            level0,
            Some(&lin_a),
            &mut clk,
        )
        .unwrap();
    assert_eq!(store.local_unit_count(), 0);
    assert_eq!(store.local_multi_count(), 0);
    assert!(!store.has_local_clauses());

    // Pruning under disjoint/empty lineage must not disturb Global propagation.
    store.prune_closed_node(node_b);
    store.retain_for_open_lineages(level0, &[]);
    let mut tr = trail::Trail::from_model(&km);
    let _ = tr.push_decision(trail::Literal::lower(x1, 1)).unwrap();
    let out = store.propagate(&mut tr, level0, None, &mut clk);
    assert_eq!(
        out,
        conflict::ConflictPropOutcome::Consistent { applied: 3 }
    );
    assert_eq!(tr.box_of(x0).unwrap().lower.finite(), Some(1));
    assert_eq!(tr.box_of(x2).unwrap().lower.finite(), Some(1));
    assert_eq!(tr.box_of(x3).unwrap().lower.finite(), Some(1));
}

#[test]
fn prune_closed_node_and_open_lineage_drop_dead_below_clauses_and_keep_global_propagation() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    let x4 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();

    let mut store = conflict::ConflictStore::with_limits(32, 16);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let level0 = objective::LevelId::new(0);
    let global = structure::global_validity();
    let root = space_node::NodeId::new(0, 1);
    let left = space_node::NodeId::new(0, 2);
    let right = space_node::NodeId::new(0, 3);
    let lin_root = space_node::Lineage::root(root);
    let lin_left = lin_root.child(left);
    let lin_right = lin_root.child(right);

    let g_unit = store
        .insert_with_lbd(
            &[trail::Literal::lower(x0, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            1,
            level0,
            None,
            &mut clk,
        )
        .unwrap();
    let g_multi = store
        .insert_with_lbd(
            &[trail::Literal::upper(x1, 0), trail::Literal::lower(x2, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            2,
            level0,
            None,
            &mut clk,
        )
        .unwrap();
    let r_unit = store
        .insert_with_lbd(
            &[trail::Literal::lower(x3, 1)],
            validity::ValidityGuard::from_authorized(validity::Validity::below(root), false),
            1,
            level0,
            Some(&lin_root),
            &mut clk,
        )
        .unwrap();
    let l_unit = store
        .insert_with_lbd(
            &[trail::Literal::upper(x4, 0)],
            validity::ValidityGuard::from_authorized(validity::Validity::below(left), false),
            1,
            level0,
            Some(&lin_left),
            &mut clk,
        )
        .unwrap();
    let l_multi = store
        .insert_with_lbd(
            &[trail::Literal::upper(x0, 0), trail::Literal::upper(x3, 0)],
            validity::ValidityGuard::from_authorized(validity::Validity::below(left), false),
            2,
            level0,
            Some(&lin_left),
            &mut clk,
        )
        .unwrap();
    let ri_multi = store
        .insert_with_lbd(
            &[trail::Literal::lower(x1, 1), trail::Literal::upper(x4, 0)],
            validity::ValidityGuard::from_authorized(validity::Validity::below(right), false),
            2,
            level0,
            Some(&lin_right),
            &mut clk,
        )
        .unwrap();
    assert_eq!(store.local_unit_count(), 2);
    assert_eq!(store.local_multi_count(), 2);

    // Immediately prune closed `left`: drops `l_unit` & `l_multi`, preserves `root`, `right`, and Global.
    store.prune_closed_node(left);
    assert_eq!(store.local_unit_count(), 1);
    assert_eq!(store.local_multi_count(), 1);
    assert!(store.clause_validity(l_unit).is_none());
    assert!(store.clause_validity(l_multi).is_none());
    assert_eq!(
        store.clause_validity(r_unit),
        Some(validity::Validity::below(root))
    );
    assert_eq!(
        store.clause_validity(ri_multi),
        Some(validity::Validity::below(right))
    );

    // Retain for `lin_left` (without `right`): drops `ri_multi`, keeps `r_unit` (ancestor) and Global.
    store.retain_for_open_lineages(level0, &[&lin_left]);
    assert_eq!(store.local_unit_count(), 1);
    assert_eq!(store.local_multi_count(), 0);
    assert!(store.clause_validity(ri_multi).is_none());
    assert!(store.clause_validity(r_unit).is_some());
    assert_eq!(store.clause_validity(g_unit), Some(global));
    assert_eq!(store.clause_validity(g_multi), Some(global));

    // Retain for empty open lineage: drops remaining `r_unit` while Global remains intact and propagates.
    store.retain_for_open_lineages(level0, &[]);
    assert_eq!(store.local_unit_count(), 0);
    assert_eq!(store.local_multi_count(), 0);
    assert!(!store.has_local_clauses());
    assert!(store.clause_validity(r_unit).is_none());

    let mut tr = trail::Trail::from_model(&km);
    let _ = tr.push_decision(trail::Literal::lower(x1, 1)).unwrap();
    let out = store.propagate(&mut tr, level0, None, &mut clk);
    assert_eq!(
        out,
        conflict::ConflictPropOutcome::Consistent { applied: 2 }
    );
    assert_eq!(tr.box_of(x0).unwrap().lower.finite(), Some(1));
    assert_eq!(tr.box_of(x2).unwrap().lower.finite(), Some(1));
}

#[test]
fn capacity_prune_evicts_below_multi_clauses_before_global() {
    let mut store = conflict::ConflictStore::with_limits(4, 16);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let level0 = objective::LevelId::new(0);
    let global = structure::global_validity();
    let node_a = space_node::NodeId::new(0, 1);
    let lin_a = space_node::Lineage::root(node_a);

    // 2 Global clauses with high LBD (worse raw LBD than the local clauses).
    let mut global_ids = Vec::new();
    for i in 0_u32..2 {
        let c0 = column::Id::new(i * 2);
        let c1 = column::Id::new(i * 2 + 1);
        let id = store
            .insert_with_lbd(
                &[trail::Literal::upper(c0, 0), trail::Literal::upper(c1, 0)],
                validity::ValidityGuard::from_authorized(global, false),
                8,
                level0,
                None,
                &mut clk,
            )
            .unwrap();
        global_ids.push(id);
    }

    // 2 Below(node_a) clauses with low LBD = 1.
    let mut local_ids = Vec::new();
    for i in 2_u32..4 {
        let c0 = column::Id::new(i * 2);
        let c1 = column::Id::new(i * 2 + 1);
        let id = store
            .insert_with_lbd(
                &[trail::Literal::upper(c0, 0), trail::Literal::upper(c1, 0)],
                validity::ValidityGuard::from_authorized(validity::Validity::below(node_a), false),
                1,
                level0,
                Some(&lin_a),
                &mut clk,
            )
            .unwrap();
        local_ids.push(id);
    }
    assert_eq!(store.live_multi_count(), 4);
    assert_eq!(store.local_multi_count(), 2);

    // Inserting a 5th Global clause hits max_clauses=4 -> target=2, so both Below clauses
    // must be evicted before either Global clause!
    let g3 = store
        .insert_with_lbd(
            &[
                trail::Literal::upper(column::Id::new(10), 0),
                trail::Literal::upper(column::Id::new(11), 0),
            ],
            validity::ValidityGuard::from_authorized(global, false),
            5,
            level0,
            None,
            &mut clk,
        )
        .unwrap();
    assert_eq!(store.live_multi_count(), 3);
    assert_eq!(store.local_multi_count(), 0);
    for gid in global_ids {
        assert!(store.clause_validity(gid).is_some());
    }
    assert!(store.clause_validity(g3).is_some());
    for lid in local_ids {
        assert!(store.clause_validity(lid).is_none());
    }
}

#[test]
fn propagate_unit_and_watched_clause_return_invariant_on_invalid_column() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let km = model::Model::from_problem(&mb.build().unwrap()).unwrap();
    let level0 = objective::LevelId::new(0);
    let global = structure::global_validity();
    let invalid = column::Id::new(99);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

    // Unit clause on an out-of-range column must return Invariant(_), not Conflict.
    let mut unit_store = conflict::ConflictStore::with_limits(8, 8);
    let _ = unit_store
        .insert_with_lbd(
            &[trail::Literal::lower(invalid, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            1,
            level0,
            None,
            &mut clk,
        )
        .unwrap();
    let mut tr_unit = trail::Trail::from_model(&km);
    let unit_out = unit_store.propagate(&mut tr_unit, level0, None, &mut clk);
    assert!(
        matches!(unit_out, conflict::ConflictPropOutcome::Invariant(_)),
        "expected unit Invariant, got {unit_out:?}"
    );

    // Multi-literal watched clause forcing an out-of-range column must return Invariant(_).
    let mut watch_store = conflict::ConflictStore::with_limits(8, 8);
    let _ = watch_store
        .insert_with_lbd(
            &[
                trail::Literal::upper(x0, 0),
                trail::Literal::lower(invalid, 1),
            ],
            validity::ValidityGuard::from_authorized(global, false),
            2,
            level0,
            None,
            &mut clk,
        )
        .unwrap();
    let mut tr_watch = trail::Trail::from_model(&km);
    let _ = tr_watch
        .push_decision(trail::Literal::lower(x0, 1))
        .unwrap();
    let watch_out = watch_store.propagate(&mut tr_watch, level0, None, &mut clk);
    assert!(
        matches!(watch_out, conflict::ConflictPropOutcome::Invariant(_)),
        "expected watched-clause Invariant, got {watch_out:?}"
    );
}

#[test]
fn incremental_propagate_matches_fresh_across_push_backtrack_unit_and_scope() {
    let mut mb = builder::Builder::new();
    let x: Vec<_> = (0..6).map(|_| mb.add_binary().unwrap()).collect();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(*x.first().unwrap(), 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(*x.get(1).unwrap(), 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();
    let level0 = objective::LevelId::new(0);
    let level1 = objective::LevelId::new(1);
    let level1_validity = objective::View::new(level1, objective::Position::Last).at_cutoff();
    let global = structure::global_validity();
    let root = space_node::NodeId::new(0, 1);
    let child_a = space_node::NodeId::new(0, 2);
    let child_b = space_node::NodeId::new(0, 3);
    let lin_a = space_node::Lineage::root(root).child(child_a);
    let lin_b = space_node::Lineage::root(root).child(child_b);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

    let mut inc = conflict::ConflictStore::with_limits(32, 16);
    let x0 = *x.first().unwrap();
    let x1 = *x.get(1).unwrap();
    let x2 = *x.get(2).unwrap();
    let x3 = *x.get(3).unwrap();
    let x4 = *x.get(4).unwrap();
    let x5 = *x.get(5).unwrap();

    // Global chain: x0 => x1 => x2.
    let _ = inc
        .insert_with_lbd(
            &[trail::Literal::upper(x0, 0), trail::Literal::lower(x1, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            2,
            level0,
            None,
            &mut clk,
        )
        .unwrap();
    let _ = inc
        .insert_with_lbd(
            &[trail::Literal::upper(x1, 0), trail::Literal::lower(x2, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            2,
            level0,
            None,
            &mut clk,
        )
        .unwrap();
    // Local clause below child_a: x0 => x3.
    let _ = inc
        .insert_with_lbd(
            &[trail::Literal::upper(x0, 0), trail::Literal::lower(x3, 1)],
            validity::ValidityGuard::from_authorized(validity::Validity::below(child_a), false),
            2,
            level0,
            Some(&lin_a),
            &mut clk,
        )
        .unwrap();
    // Level-1 clause: x0 => x4.
    let _ = inc
        .insert_with_lbd(
            &[trail::Literal::upper(x0, 0), trail::Literal::lower(x4, 1)],
            validity::ValidityGuard::from_authorized(level1_validity, false),
            2,
            level1,
            None,
            &mut clk,
        )
        .unwrap();

    let check_parity = |inc_store: &mut conflict::ConflictStore,
                        inc_tr: &mut trail::Trail,
                        lvl: objective::LevelId,
                        lin: Option<&space_node::Lineage>,
                        clk: &mut clock::DetClock| {
        let mut fresh_store = inc_store.clone();
        fresh_store.sync.invalidate();
        let mut fresh_tr = inc_tr.clone();
        let inc_out = inc_store.propagate(inc_tr, lvl, lin, clk);
        let fresh_out = fresh_store.propagate(&mut fresh_tr, lvl, lin, clk);
        assert_eq!(inc_out, fresh_out);
        assert_eq!(inc_tr.boxes(), fresh_tr.boxes());
    };

    let mut tr = trail::Trail::from_model(&km);
    // 1. Root + repeated idempotent call on same trail/scope.
    check_parity(&mut inc, &mut tr, level0, Some(&lin_a), &mut clk);
    check_parity(&mut inc, &mut tr, level0, Some(&lin_a), &mut clk);

    // 2. Forward push triggers global chain + local child_a clause.
    let mark = tr.mark();
    let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
    check_parity(&mut inc, &mut tr, level0, Some(&lin_a), &mut clk);
    assert_eq!(tr.box_of(x2).unwrap().fixed_value(), Some(1));
    assert_eq!(tr.box_of(x3).unwrap().fixed_value(), Some(1));

    // 3. Backtrack and switch lineage to child_b, push same-length alternate decision.
    tr.rollback_to(mark);
    let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
    check_parity(&mut inc, &mut tr, level0, Some(&lin_b), &mut clk);
    assert_eq!(tr.box_of(x2).unwrap().fixed_value(), Some(1));
    assert_eq!(tr.box_of(x3).unwrap().fixed_value(), None);

    // 4. Promote local clause (x0 => x3) to Global while synced on lin_b!
    let _ = inc
        .insert_with_lbd(
            &[trail::Literal::upper(x0, 0), trail::Literal::lower(x3, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            2,
            level0,
            Some(&lin_b),
            &mut clk,
        )
        .unwrap();
    check_parity(&mut inc, &mut tr, level0, Some(&lin_b), &mut clk);
    assert_eq!(tr.box_of(x3).unwrap().fixed_value(), Some(1));

    // 5. Switch to level 1 (must activate x0 => x4 without stale sync).
    check_parity(&mut inc, &mut tr, level1, Some(&lin_b), &mut clk);
    assert_eq!(tr.box_of(x4).unwrap().fixed_value(), Some(1));

    // 6. Insert a new unit clause while synced on trail (must propagate immediately).
    let _ = inc
        .insert_with_lbd(
            &[trail::Literal::lower(x5, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            1,
            level1,
            Some(&lin_b),
            &mut clk,
        )
        .unwrap();
    check_parity(&mut inc, &mut tr, level1, Some(&lin_b), &mut clk);
    assert_eq!(tr.box_of(x5).unwrap().fixed_value(), Some(1));
}

#[test]
fn watch_list_in_place_removal_preserves_multiclause_propagation() {
    let mut mb = builder::Builder::new();
    let x: Vec<_> = (0..5).map(|_| mb.add_binary().unwrap()).collect();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(*x.first().unwrap(), 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let km = model::Model::from_problem(&mb.build().unwrap()).unwrap();
    let level0 = objective::LevelId::new(0);
    let global = structure::global_validity();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let mut store = conflict::ConflictStore::with_limits(16, 16);

    let x0 = *x.first().unwrap();
    let x1 = *x.get(1).unwrap();
    let x2 = *x.get(2).unwrap();
    let x3 = *x.get(3).unwrap();
    let x4 = *x.get(4).unwrap();
    for other in [x2, x3, x4] {
        let _ = store
            .insert_with_lbd(
                &[
                    trail::Literal::upper(x0, 0),
                    trail::Literal::upper(x1, 0),
                    trail::Literal::lower(other, 1),
                ],
                validity::ValidityGuard::from_authorized(global, false),
                2,
                level0,
                None,
                &mut clk,
            )
            .unwrap();
    }
    let mut tr = trail::Trail::from_model(&km);
    let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
    assert!(matches!(
        store.propagate(&mut tr, level0, None, &mut clk),
        conflict::ConflictPropOutcome::Consistent { applied: 0 }
    ));
    let _ = tr.push_decision(trail::Literal::lower(x1, 1)).unwrap();
    assert!(matches!(
        store.propagate(&mut tr, level0, None, &mut clk),
        conflict::ConflictPropOutcome::Consistent { applied: 3 }
    ));
    for other in [x2, x3, x4] {
        assert_eq!(tr.box_of(other).unwrap().fixed_value(), Some(1));
    }
}

#[test]
fn resolve_1uip_handles_unsorted_premise_and_duplicate_threshold_weakening() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 10).unwrap();
    let x1 = mb.add_integer(0, 10).unwrap();
    let x2 = mb.add_integer(0, 10).unwrap();
    let x3 = mb.add_integer(0, 10).unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let km = model::Model::from_problem(&mb.build().unwrap()).unwrap();
    let store = conflict::ConflictStore::with_limits(64, 16);
    let mut tr = trail::Trail::from_model(&km);

    // Level 1: x0 >= 6 and x1 <= 3. Level 2: x2 >= 5 (decision) => x3 >= 5 (propagated).
    let _ = tr.push_decision(trail::Literal::lower(x0, 6)).unwrap();
    let _ = tr
        .propagate(trail::Literal::upper(x1, 3), trail::TrailReason::Decision)
        .unwrap();
    let _ = tr.push_decision(trail::Literal::lower(x2, 5)).unwrap();
    let _ = tr
        .propagate(
            trail::Literal::lower(x3, 5),
            trail::TrailReason::Implication { trigger: x2 },
        )
        .unwrap();

    let conflict_lits = vec![
        trail::Literal::upper(x0, 3),
        trail::Literal::lower(x1, 6),
        trail::Literal::upper(x2, 4),
        trail::Literal::upper(x3, 4),
    ];

    // Sorted premise containing duplicate `(column, side)` entries on both `Upper` (`x0`)
    // and `Lower` (`x1`) to exercise in-place weakening (`max` on Upper, `min` on Lower).
    let sorted_premise = vec![
        trail::Literal::upper(x0, 2),
        trail::Literal::upper(x0, 4),
        trail::Literal::lower(x1, 5),
        trail::Literal::lower(x1, 4),
        trail::Literal::upper(x2, 4),
        trail::Literal::lower(x3, 5),
    ];
    let mut unsorted_premise = sorted_premise.clone();
    unsorted_premise.reverse();

    let mut work_sorted = 0_u64;
    let learned_sorted = store
        .resolve_1uip(
            &conflict_lits,
            &km,
            &tr,
            |col, _side, _applied, _reason| (col == x3).then(|| sorted_premise.clone()),
            &mut work_sorted,
        )
        .unwrap();

    let mut work_unsorted = 0_u64;
    let learned_unsorted = store
        .resolve_1uip(
            &conflict_lits,
            &km,
            &tr,
            |col, _side, _applied, _reason| (col == x3).then(|| unsorted_premise.clone()),
            &mut work_unsorted,
        )
        .unwrap();

    let mut expected_combined = vec![
        trail::Literal::upper(x0, 3),
        trail::Literal::lower(x1, 6),
        trail::Literal::upper(x2, 4),
    ];
    expected_combined.extend(
        sorted_premise
            .iter()
            .copied()
            .filter(|&l| l != trail::Literal::lower(x3, 5)),
    );
    let mut expected_literals = trail::normalize_disjunction(&expected_combined);
    let asserting_pos = expected_literals
        .iter()
        .position(|&l| l.column == x2)
        .unwrap();
    expected_literals.swap(0, asserting_pos);

    let shorter_premise = vec![
        trail::Literal::upper(x0, 4),
        trail::Literal::lower(x1, 4),
        trail::Literal::upper(x2, 4),
        trail::Literal::lower(x3, 5),
    ];
    let mut work_shorter = 0_u64;
    let learned_shorter = store
        .resolve_1uip(
            &conflict_lits,
            &km,
            &tr,
            |col, _side, _applied, _reason| (col == x3).then(|| shorter_premise.clone()),
            &mut work_shorter,
        )
        .unwrap();

    assert_eq!(learned_sorted, learned_unsorted);
    assert_eq!(learned_sorted, learned_shorter);
    assert_eq!(work_sorted, work_unsorted);
    assert!(
        work_sorted > work_shorter,
        "longer premise must charge strictly more resolution work: longer={work_sorted} shorter={work_shorter}"
    );
    assert_eq!(learned_sorted.literals, expected_literals);
    assert_eq!(learned_sorted.asserting, trail::Literal::upper(x2, 4));
    assert_eq!(learned_sorted.backtrack_level, 1);
    assert_eq!(learned_sorted.lbd, 2);
    assert!(
        learned_sorted
            .literals
            .contains(&trail::Literal::upper(x0, 4))
    );
    assert!(
        learned_sorted
            .literals
            .contains(&trail::Literal::lower(x1, 4))
    );
}

#[test]
fn resolve_1uip_selects_deepest_falsified_literal_when_none_is_at_current_depth() {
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
    let km = model::Model::from_problem(&prob).unwrap();

    let mut tr = trail::Trail::from_model(&km);
    tr.push_decision(trail::Literal::upper(x0, 0)).unwrap();
    tr.push_decision(trail::Literal::upper(x1, 0)).unwrap();
    tr.push_decision(trail::Literal::upper(x2, 0)).unwrap();
    assert_eq!(tr.depth(), 3);

    // x0 is falsified at depth 1 and x1 at depth 2; neither is at current_depth (3).
    let conflict_lits = vec![trail::Literal::lower(x0, 1), trail::Literal::lower(x1, 1)];
    let store = conflict::ConflictStore::with_limits(16, 8);
    let mut work_ops = 0_u64;
    let learned = store
        .resolve_1uip(
            &conflict_lits,
            &km,
            &tr,
            |_col, _side, _applied, _reason| None,
            &mut work_ops,
        )
        .expect("should select deepest falsified literal");
    assert_eq!(learned.asserting, trail::Literal::lower(x1, 1));
    assert_eq!(learned.backtrack_level, 1);
    assert_eq!(learned.lbd, 2);
}
