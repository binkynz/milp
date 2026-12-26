//! Adversarial edge-case and regression tests for `milp-sym`.

use std::collections::{BTreeSet, VecDeque};

use milp_core::{clock, domain, problem};
use milp_model::policy;

use crate::{factors, graph, orbitope, propagate, search, verify};

fn test_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
}

fn verify_perm(
    verifier: &verify::AutomorphismVerifier,
    perm: &verify::Permutation,
    clk: &mut clock::DetClock,
) -> bool {
    let mut scratch = verify::VerifyScratch::default();
    verifier.verify_with_scratch(perm, &mut scratch, clk)
}

fn tag(i: u32) -> problem::constraint::Origin {
    problem::constraint::Origin::Model(problem::constraint::Tag::new(i))
}

fn swap_perm(a: problem::column::Id, b: problem::column::Id) -> verify::Permutation {
    let sa = a.get();
    let sb = b.get();
    let mut support = vec![(sa, sb), (sb, sa)];
    support.sort_unstable();
    verify::Permutation { support }
}

fn generated_group_order(gens: &[verify::Permutation], num_cols: usize) -> usize {
    let id: Vec<u32> = (0..num_cols)
        .filter_map(|i| u32::try_from(i).ok())
        .collect();
    let dense_gens: Vec<Vec<u32>> = gens.iter().map(|g| g.to_dense(num_cols)).collect();
    let mut seen: BTreeSet<Vec<u32>> = BTreeSet::new();
    let mut queue: VecDeque<Vec<u32>> = VecDeque::new();
    seen.insert(id.clone());
    queue.push_back(id);
    while let Some(cur) = queue.pop_front() {
        for g in &dense_gens {
            let next: Vec<u32> = cur
                .iter()
                .map(|&x| g.get(x as usize).copied().unwrap_or(x))
                .collect();
            if seen.insert(next.clone()) {
                queue.push_back(next);
            }
        }
        assert!(seen.len() <= 256, "unexpected group blowup");
    }

    seen.len()
}

fn free_col(
    lower: problem::column::Side,
    upper: problem::column::Side,
    integrality: problem::column::Integrality,
) -> Result<problem::column::Column, problem::column::Error> {
    problem::column::Column::sided(lower, upper, integrality)
}

#[test]
fn free_sides_are_separated_from_finite_limit_bounds_and_match_each_other() {
    let lim = domain::BOUND_LIMIT;
    let pairs = [
        (
            (problem::column::Side::Free, problem::column::Side::Free),
            (
                problem::column::Side::Finite(-lim),
                problem::column::Side::Finite(lim),
            ),
            "both_free_vs_both_finite_limit",
        ),
        (
            (
                problem::column::Side::Free,
                problem::column::Side::Finite(0),
            ),
            (
                problem::column::Side::Finite(-lim),
                problem::column::Side::Finite(0),
            ),
            "lower_free_vs_lower_finite_limit",
        ),
        (
            (
                problem::column::Side::Finite(0),
                problem::column::Side::Free,
            ),
            (
                problem::column::Side::Finite(0),
                problem::column::Side::Finite(lim),
            ),
            "upper_free_vs_upper_finite_limit",
        ),
    ];

    for ((l0, u0), (l1, u1), label) in pairs {
        let mut b = problem::builder::Builder::new();
        let c0 = b
            .add_column(free_col(l0, u0, problem::column::Integrality::Continuous).unwrap())
            .unwrap();
        let c1 = b
            .add_column(free_col(l1, u1, problem::column::Integrality::Continuous).unwrap())
            .unwrap();
        let c2 = b
            .add_column(free_col(l0, u0, problem::column::Integrality::Continuous).unwrap())
            .unwrap();
        b.add_linear_domain(
            vec![(c0, 1), (c1, 1), (c2, 1)],
            domain::Range::between(-5, 5).unwrap(),
            tag(0),
        )
        .unwrap();
        b.objective(vec![(c0, 1), (c1, 1), (c2, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let ctx = graph::DetectionContext::default();
        let g = graph::SymGraph::from_problem(&prob, ctx, &mut clk).unwrap();
        let colors = g.init_colors();
        assert_ne!(
            colors.get(c0.slot()),
            colors.get(c1.slot()),
            "{label}: free vs finite limit must receive distinct colors"
        );
        assert_eq!(
            colors.get(c0.slot()),
            colors.get(c2.slot()),
            "{label}: identical free columns must share a color"
        );

        let verifier = verify::AutomorphismVerifier::from_problem(&prob, ctx, &mut clk).unwrap();
        assert!(
            !verify_perm(&verifier, &swap_perm(c0, c1), &mut clk),
            "{label}"
        );
        assert!(
            verify_perm(&verifier, &swap_perm(c0, c2), &mut clk),
            "{label}"
        );
    }
}

#[test]
fn ranged_rows_duplicate_canceling_terms_and_negative_coeffs() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();

    // Symmetric ranged row on (x0, x1) with duplicate/canceling entries matching x0 - 3*x1 + ...
    b.add_linear_domain(
        vec![(x0, -3), (x0, 2), (x0, 2), (x1, -3), (x1, 4)],
        domain::Range::between(0, 1).unwrap(),
        tag(0),
    )
    .unwrap();
    // Separate negated-coefficient ranged row coupling x2 asymmetrically.
    b.add_linear_domain(
        vec![(x0, -2), (x2, 2)],
        domain::Range::between(-1, 1).unwrap(),
        tag(1),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x1, -2), (x2, 2)],
        domain::Range::between(-1, 1).unwrap(),
        tag(2),
    )
    .unwrap();
    // Canceling zero row on x0 only must not break (x0, x1) symmetry.
    b.add_linear_domain(vec![(x0, 7), (x0, -7)], domain::Range::Equal(0), tag(3))
        .unwrap();
    // Duplicate objective terms that cancel to equal net weight (-2) on x0 and x1.
    b.objective(vec![(x0, -5), (x0, 3), (x1, -2), (x2, -2)])
        .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let det = crate::detect_symmetries(
        &prob,
        policy::SymmetryPolicy::default(),
        graph::DetectionContext::default(),
        None,
        &mut clk,
    )
    .unwrap();
    let verifier = verify::AutomorphismVerifier::from_problem(
        &prob,
        graph::DetectionContext::default(),
        &mut clk,
    )
    .unwrap();
    assert!(verify_perm(&verifier, &swap_perm(x0, x1), &mut clk));
    assert!(!verify_perm(&verifier, &swap_perm(x0, x2), &mut clk));
    assert_eq!(generated_group_order(&det.generators, 3), 2);
}

#[test]
fn negated_unit_ranged_row_forms_packing_orbitope() {
    let mut b = problem::builder::Builder::new();
    let x00 = b.add_binary().unwrap();
    let x01 = b.add_binary().unwrap();
    let x10 = b.add_binary().unwrap();
    let x11 = b.add_binary().unwrap();

    // -x00 - x01 in [-1, 0] is equivalent to packing x00 + x01 <= 1.
    b.add_linear_domain(
        vec![(x00, -1), (x01, -1)],
        domain::Range::between(-1, 0).unwrap(),
        tag(0),
    )
    .unwrap();
    // -x10 - x11 == -1 is equivalent to partitioning x10 + x11 == 1.
    b.add_linear_domain(vec![(x10, -1), (x11, -1)], domain::Range::Equal(-1), tag(1))
        .unwrap();
    // Column couplings keep only simultaneous column swaps symmetric.
    b.add_linear_domain(
        vec![(x00, -1), (x10, -1)],
        domain::Range::AtLeast(-1),
        tag(2),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x01, -1), (x11, -1)],
        domain::Range::AtLeast(-1),
        tag(3),
    )
    .unwrap();
    b.objective(vec![(x00, 1), (x01, 1), (x10, 2), (x11, 2)])
        .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let det = crate::detect_symmetries(
        &prob,
        policy::SymmetryPolicy::default(),
        graph::DetectionContext::default(),
        None,
        &mut clk,
    )
    .unwrap();
    assert_eq!(det.propagator.orbitopes.len(), 1);
    let orb = det.propagator.orbitopes.first().unwrap();
    assert_eq!(orb.kind, orbitope::OrbitopeKind::Packing);
    assert_eq!(orb.partitioning_rows, 1);
    assert_eq!(orb.staircase_rows, 2);
}

#[test]
fn indicators_separate_modes_polarity_and_literal_payload_coeff() {
    let modes = [
        problem::constraint::IndicatorMode::If,
        problem::constraint::IndicatorMode::OnlyIf,
        problem::constraint::IndicatorMode::Iff,
    ];
    for i in 0..modes.len() {
        for j in (i + 1)..modes.len() {
            let mut b = problem::builder::Builder::new();
            let a = b.add_binary().unwrap();
            let c = b.add_binary().unwrap();
            let y = b.add_continuous(0, 10).unwrap();
            b.add_indicator_domain(
                a,
                problem::constraint::ActiveOn::One,
                modes.get(i).copied().unwrap(),
                vec![(y, 1)],
                domain::Range::AtMost(5),
                tag(0),
            )
            .unwrap();
            b.add_indicator_domain(
                c,
                problem::constraint::ActiveOn::One,
                modes.get(j).copied().unwrap(),
                vec![(y, 1)],
                domain::Range::AtMost(5),
                tag(1),
            )
            .unwrap();
            let prob = b.build().unwrap();
            let mut clk = test_clock();
            let ctx = graph::DetectionContext::default();
            let g = graph::SymGraph::from_problem(&prob, ctx, &mut clk).unwrap();
            let v = verify::AutomorphismVerifier::from_problem(&prob, ctx, &mut clk).unwrap();
            assert_eq!(g.num_verts() - g.num_cols(), 2);
            assert_ne!(
                g.init_colors().get(g.num_cols()),
                g.init_colors().get(g.num_cols() + 1),
                "indicator modes must receive distinct constraint vertex colors"
            );
            let det = crate::detect_symmetries(
                &prob,
                policy::SymmetryPolicy::default(),
                ctx,
                None,
                &mut clk,
            )
            .unwrap();
            assert!(det.generators.is_empty());
            assert_eq!(det.stop_reason, search::SearchStopReason::TrivialNoSymmetry);
            assert!(!verify_perm(&v, &swap_perm(a, c), &mut clk));
        }
    }

    // problem::constraint::ActiveOn::Zero vs problem::constraint::ActiveOn::One, and literal appearing in payload with different coeff.
    {
        let mut b = problem::builder::Builder::new();
        let a = b.add_binary().unwrap();
        let c = b.add_binary().unwrap();
        let y = b.add_continuous(0, 10).unwrap();
        b.add_indicator_domain(
            a,
            problem::constraint::ActiveOn::Zero,
            problem::constraint::IndicatorMode::Iff,
            vec![(y, 1)],
            domain::Range::AtMost(5),
            tag(0),
        )
        .unwrap();
        b.add_indicator_domain(
            c,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::Iff,
            vec![(y, 1)],
            domain::Range::AtMost(5),
            tag(1),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let mut clk = test_clock();
        let ctx = graph::DetectionContext::default();
        let v = verify::AutomorphismVerifier::from_problem(&prob, ctx, &mut clk).unwrap();
        assert!(!verify_perm(&v, &swap_perm(a, c), &mut clk));
    }

    // Literal also appearing in payload (bypassing builder restriction via `Problem::new`):
    // canceling terms match zero payload; differing non-zero weight is rejected.
    {
        let a = problem::column::Id::new(0);
        let c = problem::column::Id::new(1);
        let d = problem::column::Id::new(2);
        let y = problem::column::Id::new(3);
        let cols = problem::column::Columns::new(vec![
            problem::column::Column::binary().unwrap(),
            problem::column::Column::binary().unwrap(),
            problem::column::Column::binary().unwrap(),
            problem::column::Column::bounded(0, 10, problem::column::Integrality::Continuous)
                .unwrap(),
        ]);
        let cons = problem::constraint::Constraints::new(vec![
            problem::constraint::Constraint::indicator(
                problem::constraint::IndicatorConstraint::with_mode(
                    a,
                    problem::constraint::ActiveOn::One,
                    problem::constraint::IndicatorMode::If,
                    vec![(a, 2), (a, -2), (y, 1)],
                    domain::Range::AtMost(5),
                ),
                tag(0),
            ),
            problem::constraint::Constraint::indicator(
                problem::constraint::IndicatorConstraint::with_mode(
                    c,
                    problem::constraint::ActiveOn::One,
                    problem::constraint::IndicatorMode::If,
                    vec![(y, 1)],
                    domain::Range::AtMost(5),
                ),
                tag(1),
            ),
            problem::constraint::Constraint::indicator(
                problem::constraint::IndicatorConstraint::with_mode(
                    d,
                    problem::constraint::ActiveOn::One,
                    problem::constraint::IndicatorMode::If,
                    vec![(d, 1), (y, 1)],
                    domain::Range::AtMost(5),
                ),
                tag(2),
            ),
        ]);
        let prob = problem::Problem::new(
            cols,
            cons,
            problem::objective::Objectives::default(),
            problem::metadata::TieOrder::default(),
            problem::metadata::PriorityOrder::default(),
            problem::metadata::Annotations::default(),
        );
        let mut clk = test_clock();
        let ctx = graph::DetectionContext::default();
        let v = verify::AutomorphismVerifier::from_problem(&prob, ctx, &mut clk).unwrap();
        let det = crate::detect_symmetries(
            &prob,
            policy::SymmetryPolicy::default(),
            ctx,
            None,
            &mut clk,
        )
        .unwrap();
        assert!(verify_perm(&v, &swap_perm(a, c), &mut clk));
        assert!(!verify_perm(&v, &swap_perm(a, d), &mut clk));
        assert_eq!(generated_group_order(&det.generators, 4), 2);
    }

    // Literal vs payload swap symmetry accepted when symmetric.
    {
        let mut b = problem::builder::Builder::new();
        let a = b.add_binary().unwrap();
        let c = b.add_binary().unwrap();
        b.add_indicator_domain(
            a,
            problem::constraint::ActiveOn::Zero,
            problem::constraint::IndicatorMode::OnlyIf,
            vec![(c, 1)],
            domain::Range::Equal(0),
            tag(0),
        )
        .unwrap();
        b.add_indicator_domain(
            c,
            problem::constraint::ActiveOn::Zero,
            problem::constraint::IndicatorMode::OnlyIf,
            vec![(a, 1)],
            domain::Range::Equal(0),
            tag(1),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let mut clk = test_clock();
        let det = crate::detect_symmetries(
            &prob,
            policy::SymmetryPolicy::default(),
            graph::DetectionContext::default(),
            None,
            &mut clk,
        )
        .unwrap();
        assert_eq!(generated_group_order(&det.generators, 2), 2);
    }
}

#[test]
fn cardinalities_separate_senses_rhs_and_duplicate_multiplicities() {
    let senses = [
        problem::constraint::CardinalitySense::AtMost,
        problem::constraint::CardinalitySense::AtLeast,
        problem::constraint::CardinalitySense::Equal,
    ];
    for i in 0..senses.len() {
        for j in (i + 1)..senses.len() {
            let mut b = problem::builder::Builder::new();
            let a = b.add_binary().unwrap();
            let c = b.add_binary().unwrap();
            let z = b.add_binary().unwrap();
            b.add_cardinality(vec![a, z], senses.get(i).copied().unwrap(), 1, tag(0))
                .unwrap();
            b.add_cardinality(vec![c, z], senses.get(j).copied().unwrap(), 1, tag(1))
                .unwrap();
            let prob = b.build().unwrap();
            let mut clk = test_clock();
            let v = verify::AutomorphismVerifier::from_problem(
                &prob,
                graph::DetectionContext::default(),
                &mut clk,
            )
            .unwrap();
            assert!(!verify_perm(&v, &swap_perm(a, c), &mut clk));
        }
    }

    // Distinct rhs (1 vs 2) with identical sense must be separated and rejected.
    {
        let mut b = problem::builder::Builder::new();
        let a = b.add_binary().unwrap();
        let c = b.add_binary().unwrap();
        let z0 = b.add_binary().unwrap();
        let z1 = b.add_binary().unwrap();
        b.add_cardinality(
            vec![a, z0, z1],
            problem::constraint::CardinalitySense::AtMost,
            1,
            tag(0),
        )
        .unwrap();
        b.add_cardinality(
            vec![c, z0, z1],
            problem::constraint::CardinalitySense::AtMost,
            2,
            tag(1),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let mut clk = test_clock();
        let ctx = graph::DetectionContext::default();
        let det = crate::detect_symmetries(
            &prob,
            policy::SymmetryPolicy::default(),
            ctx,
            None,
            &mut clk,
        )
        .unwrap();
        let v = verify::AutomorphismVerifier::from_problem(&prob, ctx, &mut clk).unwrap();
        assert!(!verify_perm(&v, &swap_perm(a, c), &mut clk));
        assert!(verify_perm(&v, &swap_perm(z0, z1), &mut clk));
        assert_eq!(generated_group_order(&det.generators, 4), 2);
    }
    // Symmetric pair of matching Equal cardinalities preserves (a, c) swap.
    {
        let mut b = problem::builder::Builder::new();
        let a = b.add_binary().unwrap();
        let c = b.add_binary().unwrap();
        let z0 = b.add_binary().unwrap();
        let z1 = b.add_binary().unwrap();
        b.add_cardinality(
            vec![a, z0],
            problem::constraint::CardinalitySense::Equal,
            1,
            tag(0),
        )
        .unwrap();
        b.add_cardinality(
            vec![c, z1],
            problem::constraint::CardinalitySense::Equal,
            1,
            tag(1),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let mut clk = test_clock();
        let det = crate::detect_symmetries(
            &prob,
            policy::SymmetryPolicy::default(),
            graph::DetectionContext::default(),
            None,
            &mut clk,
        )
        .unwrap();
        // Two disjoint symmetric pairs {a, z0} and {c, z1} generate D_4 (order 8).
        assert_eq!(generated_group_order(&det.generators, 4), 8);
    }
    // Duplicate cardinality column multiplicities via `Problem::new` are preserved
    // in both graph edge colors and exact verification.
    {
        let a = problem::column::Id::new(0);
        let c = problem::column::Id::new(1);
        let cols = problem::column::Columns::new(vec![
            problem::column::Column::binary().unwrap(),
            problem::column::Column::binary().unwrap(),
        ]);
        let asym_prob = problem::Problem::new(
            cols.clone(),
            problem::constraint::Constraints::new(vec![
                problem::constraint::Constraint::cardinality(
                    problem::constraint::CardinalityConstraint::at_most(vec![a, a, c], 2),
                    tag(0),
                ),
            ]),
            problem::objective::Objectives::default(),
            problem::metadata::TieOrder::default(),
            problem::metadata::PriorityOrder::default(),
            problem::metadata::Annotations::default(),
        );
        let mut clk = test_clock();
        let ctx = graph::DetectionContext::default();
        let v_asym = verify::AutomorphismVerifier::from_problem(&asym_prob, ctx, &mut clk).unwrap();
        assert!(!verify_perm(&v_asym, &swap_perm(a, c), &mut clk));
        let det_asym = crate::detect_symmetries(
            &asym_prob,
            policy::SymmetryPolicy::default(),
            ctx,
            None,
            &mut clk,
        )
        .unwrap();
        assert!(det_asym.generators.is_empty());

        let sym_prob = problem::Problem::new(
            cols,
            problem::constraint::Constraints::new(vec![
                problem::constraint::Constraint::cardinality(
                    problem::constraint::CardinalityConstraint::at_most(vec![a, a, c], 2),
                    tag(0),
                ),
                problem::constraint::Constraint::cardinality(
                    problem::constraint::CardinalityConstraint::at_most(vec![a, c, c], 2),
                    tag(1),
                ),
            ]),
            problem::objective::Objectives::default(),
            problem::metadata::TieOrder::default(),
            problem::metadata::PriorityOrder::default(),
            problem::metadata::Annotations::default(),
        );
        let det_sym = crate::detect_symmetries(
            &sym_prob,
            policy::SymmetryPolicy::default(),
            ctx,
            None,
            &mut clk,
        )
        .unwrap();
        assert_eq!(generated_group_order(&det_sym.generators, 2), 2);
    }
}

#[test]
fn multi_objective_levels_preserve_every_level_not_just_level_zero() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();

    b.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::AtLeast(1),
        tag(0),
    )
    .unwrap();
    // Level 0 and level 1 are completely symmetric on {x0, x1, x2}.
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 1), (x1, 1), (x2, 1)],
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .unwrap();
    b.add_level(
        problem::objective::Sense::Maximize,
        [(x0, 2), (x0, -1), (x1, 1), (x2, 1)],
        5_i64,
        problem::objective::HoldRule::absolute_i128(1).unwrap(),
    )
    .unwrap();
    // Level 2 breaks symmetry on x2 while keeping (x0, x1) symmetric.
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 3), (x1, 3), (x2, 4)],
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let ctx = graph::DetectionContext::default();
    let det = crate::detect_symmetries(
        &prob,
        policy::SymmetryPolicy::default(),
        ctx,
        None,
        &mut clk,
    )
    .unwrap();
    let v = verify::AutomorphismVerifier::from_problem(&prob, ctx, &mut clk).unwrap();
    assert!(verify_perm(&v, &swap_perm(x0, x1), &mut clk));
    assert!(!verify_perm(&v, &swap_perm(x0, x2), &mut clk));
    assert!(!verify_perm(&v, &swap_perm(x1, x2), &mut clk));
    assert_eq!(generated_group_order(&det.generators, 3), 2);
}

#[test]
fn verifier_rejects_unsorted_and_duplicate_key_permutation_support() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::Equal(1),
        tag(0),
    )
    .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let v = verify::AutomorphismVerifier::from_problem(
        &prob,
        graph::DetectionContext::default(),
        &mut clk,
    )
    .unwrap();

    assert!(verify_perm(&v, &swap_perm(x0, x1), &mut clk));
    assert!(!verify_perm(
        &v,
        &verify::Permutation {
            support: vec![(1, 0), (0, 1)],
        },
        &mut clk,
    ));
    assert!(!verify_perm(
        &v,
        &verify::Permutation {
            support: vec![(0, 1), (0, 2), (1, 0)],
        },
        &mut clk,
    ));
}

#[test]
fn nested_stabilizer_group_detection_and_orbital_edge_cases() {
    // K_4 packing gives full S_4 (order 24).
    let mut b = problem::builder::Builder::new();
    let x: Vec<_> = (0..4).map(|_| b.add_binary().unwrap()).collect();
    let mut t = 0_u32;
    for i in 0..4 {
        for j in (i + 1)..4 {
            b.add_linear_domain(
                vec![
                    (x.get(i).copied().unwrap(), 1),
                    (x.get(j).copied().unwrap(), 1),
                ],
                domain::Range::AtMost(1),
                tag(t),
            )
            .unwrap();
            t += 1;
        }
    }
    b.objective(x.iter().map(|&c| (c, 1_i64)).collect())
        .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let det = crate::detect_symmetries(
        &prob,
        policy::SymmetryPolicy::default(),
        graph::DetectionContext::default(),
        None,
        &mut clk,
    )
    .unwrap();
    assert_eq!(generated_group_order(&det.generators, 4), 24);

    // Regression: out-of-range branch column after a sibling-explored step must not
    // replay stale queue members into `stabilized_set`.
    let gens = vec![
        verify::Permutation {
            support: vec![(0, 1), (1, 0)],
        },
        verify::Permutation {
            support: vec![(1, 2), (2, 1)],
        },
        verify::Permutation {
            support: vec![(2, 3), (3, 2)],
        },
    ];
    let structure = factors::compile_structure(&prob, &gens, &mut clk);
    let group = structure.orbital_group.as_ref().unwrap();
    let mut bounds = vec![(0_i64, 1_i64); 4];
    let mut fixings = Vec::new();
    let path = [
        propagate::BranchDecision {
            column: problem::column::Id::new(0),
            branched_val: 0,
            sibling_explored: true,
        },
        propagate::BranchDecision {
            column: problem::column::Id::new(99),
            branched_val: 1,
            sibling_explored: true,
        },
    ];
    assert!(
        propagate::propagate_orbital_group(group, &mut bounds, &path, &mut fixings, &mut clk),
        "out-of-range decision column must not replay stale orbit queue with conflicting target_val"
    );

    // Regression: truncated `bounds` shorter than `num_cols` must disable generators
    // touching missing columns instead of equating `None == None`.
    let mut short_bounds = vec![(0_i64, 1_i64); 2];
    let mut short_fixings = Vec::new();
    let short_path = [propagate::BranchDecision {
        column: problem::column::Id::new(0),
        branched_val: 0,
        sibling_explored: true,
    }];
    assert!(propagate::propagate_orbital_group(
        group,
        &mut short_bounds,
        &short_path,
        &mut short_fixings,
        &mut clk,
    ));
    assert_eq!(short_bounds.first(), Some(&(0, 0)));
    assert_eq!(short_bounds.get(1), Some(&(0, 0)));
}

#[test]
fn extreme_i64_bounds_do_not_overflow_lex_or_orbitope_propagation() {
    let lex_up = factors::LexFactor {
        generators: vec![verify::Permutation {
            support: vec![(0, 1), (1, 0)],
        }],
        omega: vec![0, 1],
        omega_rank: vec![Some(0), Some(1)],
        tau_sign: factors::OrbitalDirection::Upper,
    };
    let mut clk = test_clock();
    let mut bounds_up = vec![(i64::MIN, i64::MAX - 1), (i64::MIN + 1, i64::MAX)];
    let mut fixings = Vec::new();
    assert!(propagate::tighten_lex_boxes(
        &lex_up,
        &mut bounds_up,
        &mut fixings,
        &mut clk,
    ));
    assert_eq!(bounds_up.first(), Some(&(i64::MIN + 1, i64::MAX - 1)));
    assert_eq!(bounds_up.get(1), Some(&(i64::MIN + 1, i64::MAX - 1)));

    let lex_down = factors::LexFactor {
        tau_sign: factors::OrbitalDirection::Lower,
        ..lex_up
    };
    let mut bounds_down = vec![(i64::MIN + 5, i64::MAX), (i64::MIN, i64::MAX - 5)];
    let mut fixings_down = Vec::new();
    assert!(propagate::tighten_lex_boxes(
        &lex_down,
        &mut bounds_down,
        &mut fixings_down,
        &mut clk,
    ));
    assert_eq!(bounds_down.first(), Some(&(i64::MIN + 5, i64::MAX - 5)));
    assert_eq!(bounds_down.get(1), Some(&(i64::MIN + 5, i64::MAX - 5)));

    // 3x3 mixed partitioning/packing/full orbitope staircase and backward forcing.
    let spec = orbitope::OrbitopalSpec {
        matrix: vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]],
        rows: 3,
        cols: 3,
        staircase_rows: 2,
        partitioning_rows: 1,
        kind: orbitope::OrbitopeKind::Full,
    };
    let mut obounds = vec![(0_i64, 1_i64); 9];
    // Fix row 1 col 1 to 1: backward forcing must fix row 0 col 0 to 1, and staircase
    // fixes upper triangle entries to 0.
    if let Some(cell) = obounds.get_mut(4) {
        *cell = (1, 1);
    }
    let mut ofixings = Vec::new();
    assert!(propagate::tighten_orbitope_boxes(
        &spec,
        &mut obounds,
        &mut ofixings,
        &mut clk,
    ));
    assert_eq!(obounds.first(), Some(&(1, 1)));
    assert_eq!(obounds.get(1), Some(&(0, 0)));
    assert_eq!(obounds.get(2), Some(&(0, 0)));
    assert_eq!(obounds.get(3), Some(&(0, 0)));
    assert_eq!(obounds.get(5), Some(&(0, 0)));
}

#[test]
fn det_clock_metering_and_cancel_checks_on_search_and_orbital_propagation() {
    // 2x2 symmetric pair with continuous shadow so `static_lex_pairs` stays empty?
    // Use 4-variable cyclic Z_4 so dynamic orbital runs with no orbitope and no static_lex_pairs.
    let mut b = problem::builder::Builder::new();
    let x: Vec<_> = (0..4).map(|_| b.add_binary().unwrap()).collect();
    for i in 0..4 {
        let a = x.get(i).copied().unwrap();
        let c = x.get((i + 1) % 4).copied().unwrap();
        b.add_linear_domain(
            vec![(a, 1), (c, 1)],
            domain::Range::AtMost(1),
            tag(u32::try_from(i).unwrap()),
        )
        .unwrap();
    }
    b.objective(x.iter().map(|&c| (c, 1_i64)).collect())
        .unwrap();
    let prob = b.build().unwrap();

    let ctx = graph::DetectionContext::default();
    let mut build_clk = test_clock();
    let sym_graph = graph::SymGraph::from_problem(&prob, ctx, &mut build_clk).unwrap();
    assert!(build_clk.spent_sub_ticks() > 0);
    let verifier = verify::AutomorphismVerifier::from_problem(&prob, ctx, &mut build_clk).unwrap();

    // Pre-cancelled token stops `discover_generators` immediately with `Cancelled`.
    let cancel = clock::CancelToken::new();
    cancel.cancel();
    let mut cancel_clk = test_clock();
    let cancelled = search::discover_generators(
        &sym_graph,
        &verifier,
        search::SearchLimits {
            max_nodes: 1_000,
            max_generators: 16,
            budget: clock::QuantizedCap::from_ticks(1_000_000),
        },
        Some(&cancel),
        &mut cancel_clk,
    );
    assert_eq!(cancelled.stop_reason, search::SearchStopReason::Cancelled);
    assert_eq!(cancelled.nodes_visited, 0);

    // Zero work budget stops cleanly with `WorkLimit`.
    let mut zero_clk = test_clock();
    let limited = search::discover_generators(
        &sym_graph,
        &verifier,
        search::SearchLimits {
            max_nodes: 1_000,
            max_generators: 16,
            budget: clock::QuantizedCap::from_ticks(0),
        },
        None,
        &mut zero_clk,
    );
    assert_eq!(limited.stop_reason, search::SearchStopReason::WorkLimit);

    // Pre-cancelled token stops `propagate_boxes` even when only dynamic orbital is enabled.
    let cyclic = verify::Permutation {
        support: vec![(0, 1), (1, 2), (2, 3), (3, 0)],
    };
    let mut prop_clk = test_clock();
    let mut prop = propagate::SymmetryPropagator::from_generators(&prob, &[cyclic], &mut prop_clk);
    assert!(prop_clk.spent_sub_ticks() > 0);
    let mut pol = policy::SymmetryPolicy::default();
    pol.orbitopal = policy::Switch::Off;
    pol.lex = policy::LexMode::Off;
    pol.orbital = policy::Switch::On;
    pol.orbital_gate = policy::SymmetryGate::Always;
    let mut boxes = vec![(0_i64, 1_i64); 4];
    let path = [propagate::BranchDecision {
        column: problem::column::Id::new(0),
        branched_val: 0,
        sibling_explored: true,
    }];
    let out = prop.propagate_boxes(
        &pol,
        &mut boxes,
        propagate::BoxSearchContext::new(&path, 1, 1),
        Some(&cancel),
        &mut prop_clk,
    );
    assert!(matches!(out, propagate::PropagationOutcome::Stopped { .. }));
}
