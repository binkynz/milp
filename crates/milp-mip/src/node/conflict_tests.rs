//! Unit tests for conflict trail resolution, clause propagation, and row explanation.

use std::collections::BTreeSet;
use std::sync::Arc;

use milp_core::model::{builder, column, level, row};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain, row_origin};
use milp_lp::{node as lp_node, solver as lp_solver};

use crate::node::{conflict, learn, trail};

#[test]
fn clause_store_normalizes_propagates_and_respects_level_validity() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    let obj = b.objective(vec![(x, 1), (y, 1)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))
    .unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = b.build();

    let l0 = level::Id::new(0);
    let l1 = level::Id::new(1);
    let at_l0 = level::View::new(l0, level::Position::Earlier).at_cutoff();

    let mut store = conflict::ConflictClauseStore::default();
    // Clause (x <= 0 OR y >= 1) valid only at level 0.
    let cid = store
        .insert_with_lbd(
            vec![
                trail::Literal::new(x, domain::Side::Upper, 0),
                trail::Literal::new(y, domain::Side::Lower, 1),
            ],
            1,
            at_l0,
            &BTreeSet::new(),
        )
        .unwrap();

    let mut trail = trail::DomainTrail::from_problem(&problem);
    trail.tighten(
        x,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Branch,
        problem.validity(),
    );

    // At level 1, the level-0 cutoff clause must NOT fire.
    let out_l1 = store.propagate(&mut trail, l1, None, 1, 100);
    assert_eq!(
        out_l1,
        conflict::ClausePropagationOutcome::Holds {
            tightened: 0,
            steps: 0
        }
    );

    // At level 0, it propagates y >= 1 via watched literals.
    let out_l0 = store.propagate(&mut trail, l0, None, 1, 100);
    assert!(matches!(
        out_l0,
        conflict::ClausePropagationOutcome::Holds { tightened: 1, .. }
    ));
    assert_eq!(trail.bounds(y), Some(domain::Bounds::new(1, 1).unwrap()));
    assert!(store.get(cid).is_some());

    store.drop_level(l1);
    assert_eq!(store.clause_count(), 0);
}

#[test]
fn objective_cutoff_propagation_tightens_integer_bounds() {
    let mut b = builder::Builder::new();
    let x = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let y = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let obj = b.objective(vec![(x, 3), (y, 2)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = b.build();

    let mut trail = trail::DomainTrail::from_problem(&problem);
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    // 3x + 2y <= 7 -> x <= 2, y <= 3.
    let out = learn::ConflictAnalyzer::propagate_objective_cutoff(
        &problem,
        level::Id::new(0),
        7,
        0,
        &mut trail,
        &mut clk,
    );
    assert_eq!(out, trail::TightenOutcome::Tightened);
    assert_eq!(trail.bounds(x).unwrap().upper(), 2);
    assert_eq!(trail.bounds(y).unwrap().upper(), 3);
}

#[test]
fn uip_resolution_learns_clause_from_branch_and_propagation() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    // x - y <= 0 (so x >= 1 implies y >= 1) and x + y <= 1 (conflict when x >= 1, y >= 1)
    let r0 = b
        .add_row(row::Row::at_most(
            vec![(x, 1), (y, -1)],
            0,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
    let r1 = b
        .add_row(row::Row::at_most(
            vec![(x, 1), (y, 1)],
            1,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
    let obj = b.objective(vec![(x, -1), (y, -1)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = b.build();

    let mut trail = trail::DomainTrail::from_problem(&problem);
    let mut store = conflict::ConflictClauseStore::default();
    trail.tighten(
        x,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    trail.tighten(
        y,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Propagation { row: r0 },
        problem.validity(),
    );
    // Contradiction on row r1: x >= 1 & y >= 1 violates x + y <= 1; resolving y >= 1 via r0
    // yields unit clause x <= 0.
    let res = learn::ConflictAnalyzer::resolve_1uip(
        &problem,
        &trail,
        learn::ConflictSeed::Row(r1),
        1,
        level::Id::new(0),
        &mut store,
        &BTreeSet::new(),
    );
    let cid = res.learned_clause.unwrap();
    assert_eq!(store.unit_count(), 1);
    assert_eq!(
        store.units().first().map(|u| (u.id, u.lit)),
        Some((cid, trail::Literal::new(x, domain::Side::Upper, 0)))
    );
}

#[test]
fn farkas_signs_and_unjustified_row_implication_fail_closed() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    // z has lower bound 0 and Free upper bound so its upper origin starts Steered.
    let z = b
        .add_column(
            column::Column::sided(
                column::Side::Finite(0),
                column::Side::Free,
                column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    let r_upper = b
        .add_row(row::Row::at_most(
            vec![(x, 1), (y, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
    let _r_lower = b
        .add_row(row::Row::at_least(
            vec![(x, 2), (y, 2)],
            3,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
    let obj = b.objective(vec![(x, 1)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = b.build();

    let trail = trail::DomainTrail::from_problem(&problem);
    assert!(!trail.is_upper_exact(z));
    assert!(trail.is_lower_exact(z));

    // Bogus propagation reason: r_upper (x + y <= 1) cannot imply y >= 1.
    let mut bogus_trail = trail.clone();
    bogus_trail.tighten(
        x,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    bogus_trail.tighten(
        y,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Propagation { row: r_upper },
        problem.validity(),
    );
    let mut store = conflict::ConflictClauseStore::default();
    let res = learn::ConflictAnalyzer::resolve_1uip(
        &problem,
        &bogus_trail,
        learn::ConflictSeed::Row(r_upper),
        1,
        level::Id::new(0),
        &mut store,
        &BTreeSet::new(),
    );
    assert!(res.learned_clause.is_some());
    // Must retain both (x <= 0) and (y <= 0) because r_upper did NOT explain y >= 1.
    assert_eq!(store.unit_count(), 0);
    assert_eq!(store.clause_count(), 1);

    // Real LP Farkas certificate on x + y <= 1 & x + y >= 3 verifies analyze_farkas signs.
    let mut nlp =
        lp_node::NodeLp::new(Arc::new(problem.clone()), lp_solver::LpOptions::default()).unwrap();
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let out = nlp
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    let lp_node::NodeOutcome::Infeasible { farkas } = out else {
        panic!("expected infeasible LP with Farkas certificate");
    };
    if let Some((row, _cols)) = learn::ConflictAnalyzer::analyze_farkas(
        &farkas,
        &problem,
        level::Id::new(0),
        &space_node::Lineage::default(),
        16,
    ) {
        // Valid learned <= row cannot hold at (0,0,0) if constant contradicts, or must be
        // satisfied by every feasible point (here none). Specifically rhs must be < 0 since all
        // coeffs sum to 0 when x+y cancelled between x+y<=1 and x+y>=3!
        assert!(
            row.terms.is_empty() && row.upper < 0,
            "expected infeasible Farkas combination 0 <= {}, got {:?}",
            row.upper,
            row.terms
        );
    }
}

#[test]
fn empty_trail_skips_watched_clause_scans() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    let obj = b.objective(vec![(x, 1), (y, 1)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = b.build();

    let mut store = conflict::ConflictClauseStore::default();
    store
        .insert_with_lbd(
            vec![
                trail::Literal::new(x, domain::Side::Upper, 0),
                trail::Literal::new(y, domain::Side::Upper, 0),
            ],
            1,
            problem.validity(),
            &BTreeSet::new(),
        )
        .unwrap();

    let mut empty_trail = trail::DomainTrail::from_problem(&problem);
    let out = store.propagate(&mut empty_trail, level::Id::new(0), None, 0, 100);
    assert_eq!(
        out,
        conflict::ClausePropagationOutcome::Holds {
            tightened: 0,
            steps: 0
        }
    );
}

#[test]
fn farkas_with_cut_multiplier_and_row_to_clause_respects_validity() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    let z = b.add_column(column::Column::binary().unwrap()).unwrap();
    // x + y + z <= 3 (slack) and global conflict cut x + y <= 1, while node fixes x=1, y=1.
    b.add_row(row::Row::at_most(
        vec![(x, 1), (y, 1), (z, 1)],
        3,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    let obj = b.objective(vec![(x, 1), (y, 1), (z, 1)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = Arc::new(b.build());

    let mut nlp =
        lp_node::NodeLp::new(Arc::clone(&problem), lp_solver::LpOptions::default()).unwrap();
    nlp.append_cut(
        &[(x, 1), (y, 1)],
        1,
        problem.validity(),
        row_origin::RowRef::Conflict(row_origin::ConflictRef::new(0)),
    )
    .unwrap();
    nlp.tighten(x, domain::Side::Lower, 1).unwrap();
    nlp.tighten(y, domain::Side::Lower, 1).unwrap();

    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let out = nlp
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    let lp_node::NodeOutcome::Infeasible { farkas } = out else {
        panic!("expected infeasible LP from conflict cut + x=1, y=1");
    };

    let active_cuts = nlp.active_cuts_list();
    let (row, cols) = learn::ConflictAnalyzer::analyze_farkas_with_cuts(
        &farkas,
        &problem,
        level::Id::new(0),
        &space_node::Lineage::default(),
        16,
        &active_cuts,
    )
    .expect("global cut multiplier should yield conflict row");
    assert_eq!(cols, vec![x, y]);

    let clause_from_lp =
        learn::ConflictAnalyzer::farkas_row_to_clause_with_lp(&row, &problem, &nlp, 16)
            .expect("should convert Farkas row into 2-literal clause");
    assert_eq!(
        clause_from_lp.lits,
        vec![
            trail::Literal::new(x, domain::Side::Upper, 0),
            trail::Literal::new(y, domain::Side::Upper, 0),
        ]
    );

    let mut tr = trail::DomainTrail::from_problem(&problem);
    tr.tighten(
        x,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    tr.tighten(
        y,
        domain::Side::Lower,
        1,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    let clause_from_trail =
        learn::ConflictAnalyzer::farkas_row_to_clause_with_trail(&row, &problem, &tr, 16)
            .expect("should convert Farkas row against trail");
    assert_eq!(clause_from_trail.lits, clause_from_lp.lits);
    assert_eq!(clause_from_trail.lbd, 2);

    // Subtree-local cut validity must fail closed.
    let mut local_cuts = active_cuts;
    if let Some(first) = local_cuts.first_mut() {
        first.validity = validity::Validity::below(space_node::NodeId::new(0, 1));
    }
    assert!(
        learn::ConflictAnalyzer::analyze_farkas_with_cuts(
            &farkas,
            &problem,
            level::Id::new(0),
            &space_node::Lineage::default(),
            16,
            &local_cuts,
        )
        .is_none()
    );
}
