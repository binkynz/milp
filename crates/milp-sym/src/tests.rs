//! Regression tests for symmetry detection, verification, propagation, and ablation.

use std::collections::{BTreeSet, VecDeque};

use milp_core::{clock, domain, problem};
use milp_model::{ablation, policy};

use super::{apply_ablation_policy, detect_symmetries, factors, graph, propagate, search, verify};

fn test_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
}

fn tag(i: usize) -> problem::constraint::Origin {
    problem::constraint::Origin::Model(problem::constraint::Tag::new(u32::try_from(i).unwrap()))
}

fn generated_group_order(gens: &[verify::Permutation], num_cols: usize) -> usize {
    let id: Vec<u32> = (0..num_cols).map(|i| u32::try_from(i).unwrap()).collect();
    let dense_gens: Vec<Vec<u32>> = gens.iter().map(|g| g.to_dense(num_cols)).collect();
    let mut seen: BTreeSet<Vec<u32>> = BTreeSet::new();
    let mut queue: VecDeque<Vec<u32>> = VecDeque::new();
    seen.insert(id.clone());
    queue.push_back(id);
    while let Some(cur) = queue.pop_front() {
        for g in &dense_gens {
            let next: Vec<u32> = cur
                .iter()
                .map(|&x| g.get(x as usize).copied().unwrap())
                .collect();
            if seen.insert(next.clone()) {
                queue.push_back(next);
            }
        }
        assert!(seen.len() <= 256, "unexpected group blowup");
    }

    seen.len()
}

fn build_graph_packing_problem(num_verts: usize, edges: &[(usize, usize)]) -> problem::Problem {
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..num_verts).map(|_| b.add_binary().unwrap()).collect();
    for (idx, &(u, v)) in edges.iter().enumerate() {
        b.add_linear_domain(
            vec![
                (vars.get(u).copied().unwrap(), 1),
                (vars.get(v).copied().unwrap(), 1),
            ],
            domain::Range::AtMost(1),
            tag(idx),
        )
        .unwrap();
    }
    b.objective(vars.iter().map(|&v| (v, 1_i64)).collect())
        .unwrap();
    b.build().unwrap()
}

#[test]
fn covering_orbitope_stays_feasible_with_lex_enabled() {
    let mut b = problem::builder::Builder::new();
    let x00 = b.add_binary().unwrap();
    let x01 = b.add_binary().unwrap();
    let x02 = b.add_binary().unwrap();
    let x10 = b.add_binary().unwrap();
    let x11 = b.add_binary().unwrap();
    let x12 = b.add_binary().unwrap();

    // Row 0 is partitioning (`== 1`); row 1 and column couplings are covering (`>= 1`),
    // giving `lower_bias > upper_bias` and therefore `tau_sign = -1` on the lex factor.
    b.add_linear_domain(
        vec![(x00, 1), (x01, 1), (x02, 1)],
        domain::Range::Equal(1),
        tag(0),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x10, 1), (x11, 1), (x12, 1)],
        domain::Range::AtLeast(1),
        tag(1),
    )
    .unwrap();
    for (i, (a, c)) in [(x00, x10), (x01, x11), (x02, x12)].into_iter().enumerate() {
        b.add_linear_domain(vec![(a, 1), (c, 1)], domain::Range::AtLeast(1), tag(2 + i))
            .unwrap();
    }
    b.objective(vec![
        (x00, 1),
        (x01, 1),
        (x02, 1),
        (x10, 2),
        (x11, 2),
        (x12, 2),
    ])
    .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let mut det = detect_symmetries(
        &prob,
        policy::SymmetryPolicy::default(),
        graph::DetectionContext::default(),
        None,
        &mut clk,
    )
    .unwrap();

    assert_eq!(det.propagator.orbitopes.len(), 1);
    assert_eq!(
        det.propagator
            .structure
            .orbital_group
            .as_ref()
            .unwrap()
            .direction,
        factors::OrbitalDirection::Lower
    );
    assert!(
        det.propagator
            .structure
            .lex_factors
            .iter()
            .all(|f| f.tau_sign == -1)
    );

    let mut pol = policy::SymmetryPolicy::default();
    pol.orbitopal = policy::Switch::On;
    pol.lex = policy::Switch::On;
    let mut boxes = vec![(0_i64, 1_i64); 6];
    let out = det.propagator.propagate_boxes(
        &pol,
        &mut boxes,
        propagate::BoxSearchContext::root(),
        None,
        &mut clk,
    );
    assert!(matches!(
        out,
        propagate::PropagationOutcome::Propagated { .. }
    ));
    assert_eq!(boxes.get(x00.slot()).copied(), Some((1, 1)));
    assert_eq!(boxes.get(x01.slot()).copied(), Some((0, 0)));
    assert_eq!(boxes.get(x02.slot()).copied(), Some((0, 0)));

    // When orbitopal is disabled, static lex still runs independently without failing.
    let mut lex_only = policy::SymmetryPolicy::default();
    lex_only.orbitopal = policy::Switch::Off;
    lex_only.lex = policy::Switch::On;
    let mut boxes_lex = vec![(0_i64, 1_i64); 6];
    let out_lex = det.propagator.propagate_boxes(
        &lex_only,
        &mut boxes_lex,
        propagate::BoxSearchContext::root(),
        None,
        &mut clk,
    );
    assert!(matches!(
        out_lex,
        propagate::PropagationOutcome::Propagated { .. }
    ));
}

#[test]
fn search_preserves_valid_generators_across_subtrees() {
    let cases = [
        (
            "C_4",
            4_usize,
            &[(0_usize, 1_usize), (1, 2), (2, 3), (3, 0)][..],
            8_usize,
        ),
        (
            "2xK_3",
            6,
            &[(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)][..],
            72,
        ),
        (
            "Q_3",
            8,
            &[
                (0, 1),
                (0, 2),
                (0, 4),
                (1, 3),
                (1, 5),
                (2, 3),
                (2, 6),
                (3, 7),
                (4, 5),
                (4, 6),
                (5, 7),
                (6, 7),
            ][..],
            48,
        ),
    ];

    for (name, num_verts, edges, expected_order) in cases {
        let prob = build_graph_packing_problem(num_verts, edges);
        let mut clk = test_clock();
        let sym_graph =
            graph::SymGraph::from_problem(&prob, graph::DetectionContext::default(), &mut clk)
                .unwrap();
        let verifier = verify::AutomorphismVerifier::from_problem(
            &prob,
            graph::DetectionContext::default(),
            &mut clk,
        )
        .unwrap();
        let res = search::discover_generators(
            &sym_graph,
            &verifier,
            search::SearchLimits {
                max_nodes: 2_000,
                max_generators: 64,
                budget: clock::QuantizedCap::from_ticks(1_000_000),
            },
            None,
            &mut clk,
        );
        for g in &res.generators {
            assert!(verifier.verify(g, &mut clk), "{name}: invalid generator");
        }
        let order = generated_group_order(&res.generators, num_verts);
        assert_eq!(
            order, expected_order,
            "{name}: missed generators across subtrees"
        );
    }
}

#[test]
fn overflowing_duplicate_terms_return_error() {
    // 1. Direct helper check for linear row duplicate overflow (`i64::MAX + 1`).
    let x0 = problem::column::Id::new(0);
    let x1 = problem::column::Id::new(1);
    assert_eq!(
        verify::canonical_terms(&[(x0, i64::MAX), (x0, 1)], 2).unwrap_err(),
        graph::GraphError::CoefficientOverflow
    );
    assert_eq!(
        graph::accumulate_terms(&[(x0, i64::MAX), (x0, 1)]).unwrap_err(),
        graph::GraphError::CoefficientOverflow
    );
    assert_eq!(
        verify::canonical_terms(&[(x0, i64::MAX), (x0, 1), (x0, -1), (x1, 5)], 2).unwrap(),
        vec![(0, i64::MAX), (1, 5)]
    );

    // 2. Objective duplicate overflow end-to-end (`131_073 * 2^46 > i64::MAX`).
    {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().unwrap();
        let _x1 = b.add_binary().unwrap();
        let terms = vec![(x0, domain::COEFFICIENT_LIMIT); 131_073];
        b.objective(terms).unwrap();
        let prob = b.build().unwrap();
        let mut clk = test_clock();
        assert_eq!(
            graph::SymGraph::from_problem(&prob, graph::DetectionContext::default(), &mut clk)
                .unwrap_err(),
            graph::GraphError::CoefficientOverflow
        );
        assert_eq!(
            verify::AutomorphismVerifier::from_problem(
                &prob,
                graph::DetectionContext::default(),
                &mut clk
            )
            .unwrap_err(),
            graph::GraphError::CoefficientOverflow
        );
        assert_eq!(
            detect_symmetries(
                &prob,
                policy::SymmetryPolicy::default(),
                graph::DetectionContext::default(),
                None,
                &mut clk
            )
            .unwrap_err(),
            super::SymmetryError::Graph(graph::GraphError::CoefficientOverflow)
        );
    }

    // 3. Tie-coordinate duplicate overflow under TieAction::Permuting.
    {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().unwrap();
        let _x1 = b.add_binary().unwrap();
        b.tie(problem::metadata::TieEntry::new(
            problem::metadata::TieCoordinate::new(0),
            x0,
            i64::MAX,
        ))
        .unwrap();
        b.tie(problem::metadata::TieEntry::new(
            problem::metadata::TieCoordinate::new(0),
            x0,
            1,
        ))
        .unwrap();
        let prob = b.build().unwrap();
        let ctx = graph::DetectionContext {
            hold_lowering: None,
            tie_action: graph::TieAction::Permuting,
        };
        let mut clk = test_clock();
        assert_eq!(
            graph::SymGraph::from_problem(&prob, ctx, &mut clk).unwrap_err(),
            graph::GraphError::CoefficientOverflow
        );
        assert_eq!(
            verify::AutomorphismVerifier::from_problem(&prob, ctx, &mut clk).unwrap_err(),
            graph::GraphError::CoefficientOverflow
        );
    }

    // 4. Valid duplicate terms that cancel back into `i64` range still succeed.
    {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().unwrap();
        let x1 = b.add_binary().unwrap();
        let lim = domain::COEFFICIENT_LIMIT;
        b.objective(vec![(x0, lim), (x0, 1), (x0, -1), (x1, lim)])
            .unwrap();
        let prob = b.build().unwrap();
        let mut clk = test_clock();
        let verifier = verify::AutomorphismVerifier::from_problem(
            &prob,
            graph::DetectionContext::default(),
            &mut clk,
        )
        .unwrap();
        let swap = verify::Permutation {
            support: vec![(0, 1), (1, 0)],
        };
        assert!(verifier.verify(&swap, &mut clk));
    }
}

fn verify_work_with_unrelated_rows(num_unrelated_pairs: usize) -> u64 {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let y0 = b.add_binary().unwrap();
    let y1 = b.add_binary().unwrap();
    let mut unrelated = Vec::with_capacity(num_unrelated_pairs * 2);
    for _ in 0..(num_unrelated_pairs * 2) {
        unrelated.push(b.add_binary().unwrap());
    }
    for (i, pair) in unrelated.chunks_exact(2).enumerate() {
        let [a, c] = *pair else {
            continue;
        };
        b.add_linear_domain(vec![(a, 1), (c, 1)], domain::Range::AtMost(1), tag(i))
            .unwrap();
    }
    let base = num_unrelated_pairs + 10;
    b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtMost(1), tag(base))
        .unwrap();
    b.add_indicator_domain(
        x0,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(y0, 1)],
        domain::Range::AtMost(1),
        tag(base + 1),
    )
    .unwrap();
    b.add_indicator_domain(
        x1,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(y1, 1)],
        domain::Range::AtMost(1),
        tag(base + 2),
    )
    .unwrap();
    b.add_cardinality(
        vec![x0, y0],
        problem::constraint::CardinalitySense::AtMost,
        1,
        tag(base + 3),
    )
    .unwrap();
    b.add_cardinality(
        vec![x1, y1],
        problem::constraint::CardinalitySense::AtMost,
        1,
        tag(base + 4),
    )
    .unwrap();
    let prob = b.build().unwrap();

    let mut build_clk = test_clock();
    let verifier = verify::AutomorphismVerifier::from_problem(
        &prob,
        graph::DetectionContext::default(),
        &mut build_clk,
    )
    .unwrap();
    assert!(build_clk.spent_sub_ticks() > 0);

    let mut verify_clk = test_clock();
    let valid_swap = verify::Permutation {
        support: vec![(0, 1), (1, 0), (2, 3), (3, 2)],
    };
    assert!(verifier.verify(&valid_swap, &mut verify_clk));
    let bad_swap = verify::Permutation {
        support: vec![(0, 1), (1, 0)],
    };
    assert!(!verifier.verify(&bad_swap, &mut verify_clk));
    verify_clk.spent_sub_ticks()
}

#[test]
fn support_indexed_verifier_and_clock_metering() {
    let small = verify_work_with_unrelated_rows(2);
    let large = verify_work_with_unrelated_rows(80);
    assert!(small > 0);
    assert_eq!(
        small, large,
        "support-indexed verify work must not grow with unrelated rows"
    );
}

#[test]
fn ablation_overrides_disable_matching_symmetry_kinds() {
    let mut base = policy::SymmetryPolicy::default();
    base.orbitopal = policy::Switch::On;
    base.lex = policy::Switch::On;
    base.orbital = policy::Switch::On;
    assert!(base.orbitopal.is_on());
    assert!(base.lex.is_on());
    assert!(base.orbital.is_on());

    let mut ov = ablation::AblationOverrides::default();
    ov.disable(ablation::ComponentId::Symmetry(
        ablation::SymmetryKind::Orbitopal,
    ));
    let p1 = apply_ablation_policy(base, &ov);
    assert!(p1.orbitopal.is_off());
    assert!(p1.lex.is_on());
    assert!(p1.orbital.is_on());

    ov.set_scale(
        ablation::ComponentId::Symmetry(ablation::SymmetryKind::StaticLex),
        0,
    );
    let p2 = apply_ablation_policy(base, &ov);
    assert!(p2.orbitopal.is_off());
    assert!(p2.lex.is_off());
    assert!(p2.orbital.is_on());

    ov.disable(ablation::ComponentId::Symmetry(
        ablation::SymmetryKind::DynamicOrbital,
    ));
    let p3 = apply_ablation_policy(base, &ov);
    assert!(p3.orbitopal.is_off());
    assert!(p3.lex.is_off());
    assert!(p3.orbital.is_off());
}

#[test]
fn orbitope_with_disjoint_block_emits_decoupled_generators() {
    let mut b = problem::builder::Builder::new();
    let x00 = b.add_binary().unwrap();
    let x01 = b.add_binary().unwrap();
    let x10 = b.add_binary().unwrap();
    let x11 = b.add_binary().unwrap();
    b.add_linear_domain(vec![(x00, 1), (x01, 1)], domain::Range::Equal(1), tag(0))
        .unwrap();
    b.add_linear_domain(vec![(x10, 1), (x11, 1)], domain::Range::AtMost(1), tag(1))
        .unwrap();
    b.add_linear_domain(vec![(x00, 1), (x10, 1)], domain::Range::AtMost(1), tag(2))
        .unwrap();
    b.add_linear_domain(vec![(x01, 1), (x11, 1)], domain::Range::AtMost(1), tag(3))
        .unwrap();

    let y0 = b.add_binary().unwrap();
    let y1 = b.add_binary().unwrap();
    let f0 = b.add_binary().unwrap();
    let f1 = b.add_binary().unwrap();
    for (idx, (&y, &f)) in [y0, y1].iter().zip([f0, f1].iter()).enumerate() {
        b.add_linear_domain(
            vec![(f, 1), (y, -2)],
            domain::Range::AtMost(0),
            tag(10 + idx),
        )
        .unwrap();
    }
    b.add_linear_domain(vec![(f0, 1), (f1, 1)], domain::Range::AtLeast(1), tag(20))
        .unwrap();
    b.objective(vec![
        (x00, 1),
        (x01, 1),
        (x10, 2),
        (x11, 2),
        (y0, 3),
        (y1, 3),
        (f0, 1),
        (f1, 1),
    ])
    .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let det = detect_symmetries(
        &prob,
        policy::SymmetryPolicy::default(),
        graph::DetectionContext::default(),
        None,
        &mut clk,
    )
    .unwrap();
    // Both the 2x2 `x` matrix and the disjoint 2x2 `(y, f)` block are independent `S_2` orbitopes,
    // so full decoupling extracts 2 orbitopes with zero cross-block generators.
    assert_eq!(det.propagator.orbitopes.len(), 2);
    let x_slots = [x00.slot(), x01.slot(), x10.slot(), x11.slot()];
    let y_slots = [y0.slot(), y1.slot(), f0.slot(), f1.slot()];
    for g in &det.generators {
        let touches_x = g
            .support
            .iter()
            .any(|&(c, _)| x_slots.contains(&(c as usize)));
        let touches_y = g
            .support
            .iter()
            .any(|&(c, _)| y_slots.contains(&(c as usize)));
        assert!(
            !(touches_x && touches_y),
            "unexpected coupled direct-product generator: {g:?}"
        );
    }
}
