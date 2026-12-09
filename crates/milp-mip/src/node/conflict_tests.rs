//! Unit tests for conflict trail resolution, clause propagation, and row explanation.

use std::collections::BTreeSet;
use std::sync::Arc;

use milp_core::model::{builder, column, level, row};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain, row_origin};
use milp_exact::number;
use milp_lp::{node as lp_node, solver as lp_solver};

use crate::config;
use crate::node::{conflict, learn, trail};
use crate::solve;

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

#[test]
fn continuous_premise_4var_counterexample_resolves_to_discrete_clause_and_never_prunes_feasible() {
    let mut b = builder::Builder::new();
    let b1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let b2 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    let z = b
        .add_column(column::Column::bounded(0, 2, column::Integrality::Continuous).unwrap())
        .unwrap();

    // 2*b2 + 2*z >= 2
    let r0 = b
        .add_row(row::Row::at_least(
            vec![(b2, 2), (z, 2)],
            2,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
    // 2*z - b1 - 2*y <= 1
    let r1 = b
        .add_row(row::Row::at_most(
            vec![(z, 2), (b1, -1), (y, -2)],
            1,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
    // b1 - y >= 0
    let r2 = b
        .add_row(row::Row::at_least(
            vec![(b1, 1), (y, -1)],
            0,
            row::Origin::Model(row::Tag::new(2)),
        ))
        .unwrap();
    // 2*z + 2*b1 >= 1
    b.add_row(row::Row::at_least(
        vec![(z, 2), (b1, 2)],
        1,
        row::Origin::Model(row::Tag::new(3)),
    ))
    .unwrap();
    // Unique optimum is (b1, b2, y, z) = (0, 1, 0, 0.5) with objective 1; any solution with
    // b1 = 1 has objective >= 10.
    let obj = b.objective(vec![(b1, 10), (b2, 1), (y, 1)]).unwrap();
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

    assert_eq!(
        trail::Literal::new(z, domain::Side::Lower, 1).negated_if_integer(&problem),
        None
    );
    assert_eq!(
        trail::Literal::new(b1, domain::Side::Lower, 1).negated_if_integer(&problem),
        Some(trail::Literal::new(b1, domain::Side::Upper, 0))
    );

    // Depth 1: branch b2 <= 0 -> r0 propagates continuous premise z >= 1.
    // Depth 2: branch b1 <= 0 -> r2 propagates y <= 0, causing contradiction on r1.
    // 1-UIP resolution must resolve continuous z >= 1 back through r0 at depth 1 and emit
    // (b1 >= 1) OR (b2 >= 1), never an invalid discrete negation (z <= 0).
    let mut tr = trail::DomainTrail::from_problem(&problem);
    tr.tighten(
        b2,
        domain::Side::Upper,
        0,
        1,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    tr.tighten(
        z,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Propagation { row: r0 },
        problem.validity(),
    );
    tr.tighten(
        b1,
        domain::Side::Upper,
        0,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    tr.tighten(
        y,
        domain::Side::Upper,
        0,
        2,
        trail::TrailReason::Propagation { row: r2 },
        problem.validity(),
    );

    let mut store = conflict::ConflictClauseStore::default();
    let outcome = learn::ConflictAnalyzer::resolve_1uip(
        &problem,
        &tr,
        learn::ConflictSeed::Row(r1),
        2,
        level::Id::new(0),
        &mut store,
        &BTreeSet::new(),
    );
    let cid = outcome
        .learned_clause
        .expect("resolvable continuous premise should yield integer conflict clause");
    assert_eq!(outcome.lbd, 2);
    let learned = store.get(cid).expect("learned binary clause stored");
    assert!(
        learned.literals.iter().all(|lit| lit.column != z),
        "learned clause must never contain continuous column z: {:?}",
        learned.literals
    );
    assert_eq!(
        learned.literals,
        vec![
            trail::Literal::new(b1, domain::Side::Lower, 1),
            trail::Literal::new(b2, domain::Side::Lower, 1),
        ]
    );

    // Confirm propagation with the learned clause does not falsify or prune (0, 1, 0, 0.5).
    let mut check_trail = trail::DomainTrail::from_problem(&problem);
    check_trail.tighten(
        b1,
        domain::Side::Upper,
        0,
        1,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    check_trail.tighten(
        b2,
        domain::Side::Lower,
        1,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    let prop = store.propagate(
        &mut check_trail,
        level::Id::new(0),
        Some(&space_node::Lineage::default()),
        2,
        64,
    );
    assert!(matches!(
        prop,
        conflict::ClausePropagationOutcome::Holds { tightened: 0, .. }
    ));
    assert_eq!(
        check_trail.bounds(z).map(|b| (b.lower(), b.upper())),
        Some((0, 2))
    );

    // Unresolvable continuous premise must abort discrete clause learning safely.
    let mut unresolvable_trail = trail::DomainTrail::from_problem(&problem);
    unresolvable_trail.tighten(
        z,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    unresolvable_trail.tighten(
        b1,
        domain::Side::Upper,
        0,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    unresolvable_trail.tighten(
        y,
        domain::Side::Upper,
        0,
        2,
        trail::TrailReason::Propagation { row: r2 },
        problem.validity(),
    );
    let aborted = learn::ConflictAnalyzer::resolve_1uip(
        &problem,
        &unresolvable_trail,
        learn::ConflictSeed::Row(r1),
        2,
        level::Id::new(0),
        &mut store,
        &BTreeSet::new(),
    );
    assert_eq!(aborted.learned_clause, None);
    assert!(aborted.learned_columns.is_empty());

    // End-to-end MIP solve must prove optimality at (0, 1, 0, 0.5) with objective 1.
    let prob_arc = Arc::new(problem);
    let solved = solve::solve(Arc::clone(&prob_arc), &config::EngineConfig::default()).unwrap();
    assert_eq!(solved.verdict(), solve::LevelVerdict::Optimal);
    let inc = solved
        .incumbent()
        .expect("feasible optimum (0, 1, 0, 0.5) must be found");
    assert_eq!(inc.candidate.active_value, number::Rational::from(1));
    assert_eq!(
        inc.candidate.values,
        vec![
            number::Rational::from(0),
            number::Rational::from(1),
            number::Rational::from(0),
            number::Rational::new(1, 2).unwrap(),
        ]
    );
}

#[test]
fn farkas_row_and_probe_lbd_count_distinct_decision_levels() {
    let mut b = builder::Builder::new();
    let x0 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x2 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let w = b
        .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
        .unwrap();
    // Root-slack row so x0 + x1 + x2 <= 2 is only violated when all three are 1.
    b.add_row(row::Row::at_most(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        3,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    // Row violated when w >= 2 and x1 >= 1: x1 + w <= 2.
    let r_w = b
        .add_row(row::Row::at_most(
            vec![(x1, 1), (w, 1)],
            2,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
    let obj = b
        .objective(vec![(x0, 1), (x1, 1), (x2, 1), (w, 1)])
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
    let problem = Arc::new(b.build());

    // Build an LP infeasible under cut x0 + x1 + x2 <= 2 and bounds x0 >= 1, x1 >= 1, x2 >= 1.
    let mut nlp =
        lp_node::NodeLp::new(Arc::clone(&problem), lp_solver::LpOptions::default()).unwrap();
    nlp.append_cut(
        &[(x0, 1), (x1, 1), (x2, 1)],
        2,
        problem.validity(),
        row_origin::RowRef::Conflict(row_origin::ConflictRef::new(0)),
    )
    .unwrap();
    nlp.tighten(x0, domain::Side::Lower, 1).unwrap();
    nlp.tighten(x1, domain::Side::Lower, 1).unwrap();
    nlp.tighten(x2, domain::Side::Lower, 1).unwrap();

    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let lp_out = nlp
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    let lp_node::NodeOutcome::Infeasible { farkas } = lp_out else {
        panic!("expected infeasible LP from 3-literal conflict cut");
    };
    let active_cuts = nlp.active_cuts_list();
    let (row, _cols) = learn::ConflictAnalyzer::analyze_farkas_with_cuts(
        &farkas,
        &problem,
        level::Id::new(0),
        &space_node::Lineage::default(),
        16,
        &active_cuts,
    )
    .unwrap();

    // Trail has x0 at depth 1 and both x1, x2 at depth 2: 3 literals but only 2 distinct depths.
    let mut tr = trail::DomainTrail::from_problem(&problem);
    tr.tighten(
        x0,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    tr.tighten(
        x1,
        domain::Side::Lower,
        1,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    tr.tighten(
        x2,
        domain::Side::Lower,
        1,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );

    let from_trail =
        learn::ConflictAnalyzer::farkas_row_to_clause_with_trail(&row, &problem, &tr, 16)
            .expect("should convert 3-literal Farkas row against trail");
    assert_eq!(from_trail.lits.len(), 3);
    assert_eq!(from_trail.lbd, 2);

    // Probe scenario: x0 (depth 1) & x1 (depth 2) on trail, x2 probed at depth 2 -> LBD == 2.
    let mut probe_tr = trail::DomainTrail::from_problem(&problem);
    probe_tr.tighten(
        x0,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    probe_tr.tighten(
        x1,
        domain::Side::Lower,
        1,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    let probe = learn::ProbeLiteral::new(x2, domain::Side::Lower, 1, 2);
    let from_lp_with_probe = learn::ConflictAnalyzer::farkas_row_to_clause_with_lp_with_trail(
        &row,
        &problem,
        &nlp,
        &probe_tr,
        Some(probe),
        16,
    )
    .expect("should convert LP Farkas row with probe LBD");
    assert_eq!(from_lp_with_probe.lits.len(), 3);
    assert_eq!(from_lp_with_probe.lbd, 2);

    // Multi-depth tightening on the same column: w >= 1 (depth 1) and w >= 2 (depth 3).
    // Row x1 + w <= 2 uses w >= 2 (established at depth 3) and x1 >= 1 (depth 2) -> LBD == 2.
    let mut multi_tr = trail::DomainTrail::from_problem(&problem);
    multi_tr.tighten(
        w,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    multi_tr.tighten(
        x1,
        domain::Side::Lower,
        1,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    multi_tr.tighten(
        w,
        domain::Side::Lower,
        2,
        3,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    let mut store = conflict::ConflictClauseStore::default();
    let multi_res = learn::ConflictAnalyzer::resolve_1uip(
        &problem,
        &multi_tr,
        learn::ConflictSeed::Row(r_w),
        3,
        level::Id::new(0),
        &mut store,
        &BTreeSet::new(),
    );
    assert!(multi_res.learned_clause.is_some());
    assert_eq!(multi_res.lbd, 2);
}

#[test]
fn conflict_clause_propagation_uses_true_asserting_decision_level() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    let z = b.add_column(column::Column::binary().unwrap()).unwrap();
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
    let problem = b.build();

    let mut store = conflict::ConflictClauseStore::default();
    // Global unit clause z <= 0 and binary clause (x <= 0) OR (y <= 0).
    let unit_id = store
        .insert_with_lbd(
            vec![trail::Literal::new(z, domain::Side::Upper, 0)],
            1,
            problem.validity(),
            &BTreeSet::new(),
        )
        .unwrap();
    let bin_id = store
        .insert_with_lbd(
            vec![
                trail::Literal::new(x, domain::Side::Upper, 0),
                trail::Literal::new(y, domain::Side::Upper, 0),
            ],
            2,
            problem.validity(),
            &BTreeSet::new(),
        )
        .unwrap();

    // Branch x >= 1 at depth 1 while propagating at current node depth 3.
    // Global unit propagation must record depth 0; watched clause propagation of y <= 0
    // (falsified only by x >= 1 at depth 1) must record asserting depth 1, not 3.
    let mut tr = trail::DomainTrail::from_problem(&problem);
    tr.tighten(
        x,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    let prop = store.propagate(
        &mut tr,
        level::Id::new(0),
        Some(&space_node::Lineage::default()),
        3,
        64,
    );
    assert!(matches!(
        prop,
        conflict::ClausePropagationOutcome::Holds { tightened: 2, .. }
    ));

    let z_entry = tr
        .entries()
        .iter()
        .find(|e| e.column == z && e.side == domain::Side::Upper && e.new_value == 0)
        .expect("unit clause should propagate z <= 0");
    assert_eq!(z_entry.depth, 0);
    assert_eq!(z_entry.reason, trail::TrailReason::Clause { id: unit_id });

    let y_entry = tr
        .entries()
        .iter()
        .find(|e| e.column == y && e.side == domain::Side::Upper && e.new_value == 0)
        .expect("watched clause should propagate y <= 0");
    assert_eq!(y_entry.depth, 1);
    assert_eq!(y_entry.reason, trail::TrailReason::Clause { id: bin_id });
}

#[test]
fn gub_propagation_resolves_continuous_epigraph_to_binary_conflict_clause() {
    use milp_lp::structure::{self, graph, tables};

    let mut b = builder::Builder::new();
    let z = b
        .add_column(column::Column::bounded(0, 100, column::Integrality::Continuous).unwrap())
        .unwrap();
    let x0 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let c0 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let c1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let eo_row = b
        .add_row(row::Row::equal(
            vec![(x0, 1), (x1, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
    let gub_row = b
        .add_row(row::Row::at_least(
            vec![(z, 1), (x0, -10), (x1, -25)],
            0,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
    let clash_row = b
        .add_row(row::Row::at_most(
            vec![(z, 1), (c0, 10), (c1, 10)],
            30,
            row::Origin::Model(row::Tag::new(2)),
        ))
        .unwrap();
    let obj = b.objective(vec![(z, 1)]).unwrap();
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

    let mut st = structure::Structure::new();
    st.gub_links.insert(tables::GubLink::new(
        (gub_row, Some(eo_row)),
        (z, 1),
        (Some(0), None),
        graph::CliqueSense::ExactlyOne,
        vec![
            tables::GubTerm::new(
                graph::BinaryLiteral::new(x0, graph::LiteralPolarity::Positive),
                10,
            ),
            tables::GubTerm::new(
                graph::BinaryLiteral::new(x1, graph::LiteralPolarity::Positive),
                25,
            ),
        ],
        problem.validity(),
    ));

    let mut tr = trail::DomainTrail::from_problem(&problem);
    // Depth 1: c0 >= 1; Depth 2: x0 <= 0 -> GUB propagation sets z >= 25 (continuous), c1 >= 1 causes clash_row conflict (25 + 10 + 10 > 30).
    tr.tighten(
        c0,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    tr.tighten(
        c1,
        domain::Side::Lower,
        1,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    tr.tighten(
        x0,
        domain::Side::Upper,
        0,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    tr.tighten(
        z,
        domain::Side::Lower,
        25,
        2,
        trail::TrailReason::GubPropagation {
            row: gub_row,
            clique_row: Some(eo_row),
            link_index: 0,
        },
        problem.validity(),
    );

    let mut store = conflict::ConflictClauseStore::default();
    let res = learn::ConflictAnalyzer::resolve_1uip_in(
        learn::ResolutionContext::new(&problem, &tr, Some(&st)),
        learn::ConflictSeed::Row(clash_row),
        2,
        level::Id::new(0),
        &mut store,
        &BTreeSet::new(),
    );
    assert!(
        res.learned_clause.is_some(),
        "continuous z tightened via GUB propagation must resolve cleanly to binary premises"
    );
    let cid = res.learned_clause.unwrap();
    let learned = store.get(cid).unwrap();
    assert!(learned.literals.iter().all(|lit| lit.column != z));
    assert!(learned.literals.iter().any(|lit| lit.column == x0));
}

#[test]
fn csr_tombstone_compaction_and_separate_lower_upper_watches() {
    let mut b = builder::Builder::new();
    let c0 = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let c1 = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let c2 = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let c3 = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let c4 = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let c5 = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let obj = b.objective(vec![(c0, 1)]).unwrap();
    let l0 = b
        .level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Earlier,
        ))
        .unwrap();
    let l1 = b
        .level(level::Level::new(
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
    let at_l0 = level::View::new(l0, level::Position::Earlier).at_cutoff();

    // Insert 10 level-0 clauses that will be evicted, plus 10 global clauses.
    for k in 0..10_i64 {
        let _ = store
            .insert_with_lbd(
                vec![
                    trail::Literal::new(c2, domain::Side::Upper, k),
                    trail::Literal::new(c3, domain::Side::Lower, 9 - k),
                ],
                2,
                at_l0,
                &BTreeSet::new(),
            )
            .unwrap();
    }
    for k in 0..9_i64 {
        let _ = store
            .insert_with_lbd(
                vec![
                    trail::Literal::new(c4, domain::Side::Upper, k),
                    trail::Literal::new(c5, domain::Side::Lower, 10 - k),
                ],
                2,
                problem.validity(),
                &BTreeSet::new(),
            )
            .unwrap();
    }
    // 4-literal global clause containing BOTH sides of c0:
    // (c0 <= 1) OR (c0 >= 5) OR (c1 <= 0) OR (c2 >= 8).
    let multi_id = store
        .insert_with_lbd(
            vec![
                trail::Literal::new(c0, domain::Side::Upper, 1),
                trail::Literal::new(c0, domain::Side::Lower, 5),
                trail::Literal::new(c1, domain::Side::Upper, 0),
                trail::Literal::new(c2, domain::Side::Lower, 8),
            ],
            2,
            problem.validity(),
            &BTreeSet::new(),
        )
        .unwrap();
    assert_eq!(store.clause_count(), 20);

    // Dropping level 0 removes 10/20 = 50% clauses, triggering deterministic tombstone compaction.
    store.drop_level(l1);
    assert_eq!(store.clause_count(), 10);
    let (headers_len, tombstones, _lits_len) = store.arena_stats();
    assert_eq!(tombstones, 0);
    assert_eq!(headers_len, 10);
    assert!(store.get(multi_id).is_some());

    // Tighten c0 >= 2 (falsifies c0 <= 1, shifts watch onto c1 <= 0 or c2 >= 8).
    let mut tr = trail::DomainTrail::from_problem(&problem);
    tr.tighten(
        c0,
        domain::Side::Lower,
        2,
        1,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    tr.tighten(
        c2,
        domain::Side::Upper,
        7,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    let out1 = store.propagate(&mut tr, l1, None, 2, 100);
    assert!(matches!(
        out1,
        conflict::ClausePropagationOutcome::Holds { tightened: 0, .. }
    ));

    // Now falsify c0 >= 5 by tightening c0 <= 4 (Upper side tightening triggers lower_watches).
    // Remaining open literal c1 <= 0 must propagate at asserting depth 2.
    tr.tighten(
        c0,
        domain::Side::Upper,
        4,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    let out2 = store.propagate(&mut tr, l1, None, 2, 100);
    assert!(matches!(
        out2,
        conflict::ClausePropagationOutcome::Holds { tightened: 1, .. }
    ));
    assert_eq!(tr.bounds(c1).map(|b| b.upper()), Some(0));
    assert_eq!(
        tr.upper_reason(c1),
        trail::TrailReason::Clause { id: multi_id }
    );
}

#[test]
fn row_contradiction_slack_relaxation_yields_stronger_shorter_clauses() {
    let mut b = builder::Builder::new();
    let x0 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x2 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let w = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    // x0 - x1 <= 0 (x0 >= 1 => x1 >= 1), and 2*x0 + 3*x1 + x2 <= 4 (slack drops x2 >= 1).
    let r_imp = b
        .add_row(row::Row::at_most(
            vec![(x0, 1), (x1, -1)],
            0,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
    let r_conf = b
        .add_row(row::Row::at_most(
            vec![(x0, 2), (x1, 3), (x2, 1)],
            4,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
    let r_drop = b
        .add_row(row::Row::at_most(
            vec![(x0, 5), (x1, 2), (x2, 1)],
            4,
            row::Origin::Model(row::Tag::new(2)),
        ))
        .unwrap();
    let r_partial = b
        .add_row(row::Row::at_most(
            vec![(w, 2)],
            5,
            row::Origin::Model(row::Tag::new(3)),
        ))
        .unwrap();
    let obj = b
        .objective(vec![(x0, 1), (x1, 1), (x2, 1), (w, 1)])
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

    let mut tr = trail::DomainTrail::from_problem(&problem);
    tr.tighten(
        x0,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    tr.tighten(
        x1,
        domain::Side::Lower,
        1,
        1,
        trail::TrailReason::Propagation { row: r_imp },
        problem.validity(),
    );
    tr.tighten(
        x2,
        domain::Side::Lower,
        1,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    tr.tighten(
        w,
        domain::Side::Lower,
        5,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );

    // 1. Row 5*x0 + 2*x1 + 1*x2 <= 4 has min_act=8, slack=3: drops x2 (depth 2, cost 1)
    // and x1 (depth 1, cost 2), collapsing directly to unit clause (x0 <= 0).
    let mut store_drop = conflict::ConflictClauseStore::default();
    let res_drop = learn::ConflictAnalyzer::resolve_1uip(
        &problem,
        &tr,
        learn::ConflictSeed::Row(r_drop),
        2,
        level::Id::new(0),
        &mut store_drop,
        &BTreeSet::new(),
    );
    let drop_id = res_drop
        .learned_clause
        .expect("slack-relaxed row contradiction must emit unit clause");
    assert_eq!(
        store_drop.units().first().map(|u| (u.id, u.lit)),
        Some((drop_id, trail::Literal::new(x0, domain::Side::Upper, 0)))
    );

    // 2. Partial integer relaxation: 2*w <= 5 with w >= 5 has min_act=10, slack=4 -> relaxes w >= 5
    // down to w >= 3, strengthening unit clause from (w <= 4) to (w <= 2).
    let mut store_partial = conflict::ConflictClauseStore::default();
    let res_partial = learn::ConflictAnalyzer::resolve_1uip(
        &problem,
        &tr,
        learn::ConflictSeed::Row(r_partial),
        2,
        level::Id::new(0),
        &mut store_partial,
        &BTreeSet::new(),
    );
    let partial_id = res_partial
        .learned_clause
        .expect("partial relaxation must emit tighter unit clause");
    assert_eq!(
        store_partial.units().first().map(|u| (u.id, u.lit)),
        Some((partial_id, trail::Literal::new(w, domain::Side::Upper, 2)))
    );

    // 3. 1-UIP resolution on r_conf at depth 2 drops redundant x2 >= 1 (cost 1 == slack 1), leaving
    // two depth-2 premises (x0 >= 1, x1 >= 1), then resolves x1 via r_imp into unit clause (x0 <= 0).
    let mut tr2 = trail::DomainTrail::from_problem(&problem);
    tr2.tighten(
        x0,
        domain::Side::Lower,
        1,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    tr2.tighten(
        x1,
        domain::Side::Lower,
        1,
        2,
        trail::TrailReason::Propagation { row: r_imp },
        problem.validity(),
    );
    tr2.tighten(
        x2,
        domain::Side::Lower,
        1,
        2,
        trail::TrailReason::Branch,
        problem.validity(),
    );
    let mut store = conflict::ConflictClauseStore::default();
    let res = learn::ConflictAnalyzer::resolve_1uip(
        &problem,
        &tr2,
        learn::ConflictSeed::Row(r_conf),
        2,
        level::Id::new(0),
        &mut store,
        &BTreeSet::new(),
    );
    let cid = res
        .learned_clause
        .expect("should learn unit clause x0 <= 0");
    assert_eq!(store.unit_count(), 1);
    assert_eq!(
        store.units().first().map(|u| (u.id, u.lit)),
        Some((cid, trail::Literal::new(x0, domain::Side::Upper, 0)))
    );
}
