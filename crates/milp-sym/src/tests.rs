//! Regression tests for symmetry detection, verification, propagation, and ablation.

mod adversarial;
mod detection;

use std::collections::{BTreeSet, VecDeque};

use milp_core::{clock, domain, problem};
use milp_model::{ablation, policy};

use super::factors;
use super::graph;
use super::orbitope;
use super::propagate;
use super::search;
use super::verify;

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
    // giving `lower_bias > upper_bias` and therefore `OrbitalDirection::Lower` on the lex factor.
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
    let mut det = super::detect_symmetries(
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
            .all(|f| f.tau_sign == factors::OrbitalDirection::Lower)
    );

    let mut pol = policy::SymmetryPolicy::default();
    pol.orbitopal = policy::Switch::On;
    pol.lex = policy::LexMode::Full;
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
    lex_only.lex = policy::LexMode::Full;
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
            assert!(
                verify_perm(&verifier, g, &mut clk),
                "{name}: invalid generator"
            );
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
            super::detect_symmetries(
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
        assert!(verify_perm(&verifier, &swap, &mut clk));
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
    assert!(verify_perm(&verifier, &valid_swap, &mut verify_clk));
    let bad_swap = verify::Permutation {
        support: vec![(0, 1), (1, 0)],
    };
    assert!(!verify_perm(&verifier, &bad_swap, &mut verify_clk));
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
    base.lex = policy::LexMode::Full;
    base.orbital = policy::Switch::On;
    assert!(base.orbitopal.is_on());
    assert_eq!(base.lex, policy::LexMode::Full);
    assert!(base.orbital.is_on());

    let mut ov = ablation::AblationOverrides::default();
    ov.disable(ablation::ComponentId::Symmetry(
        ablation::SymmetryKind::Orbitopal,
    ));
    let p1 = super::apply_ablation_policy(base, &ov);
    assert!(p1.orbitopal.is_off());
    assert_eq!(p1.lex, policy::LexMode::Full);
    assert!(p1.orbital.is_on());

    ov.set_scale(
        ablation::ComponentId::Symmetry(ablation::SymmetryKind::StaticLex),
        0,
    );
    let p2 = super::apply_ablation_policy(base, &ov);
    assert!(p2.orbitopal.is_off());
    assert_eq!(p2.lex, policy::LexMode::Off);
    assert!(p2.orbital.is_on());

    ov.disable(ablation::ComponentId::Symmetry(
        ablation::SymmetryKind::DynamicOrbital,
    ));
    let p3 = super::apply_ablation_policy(base, &ov);
    assert!(p3.orbitopal.is_off());
    assert_eq!(p3.lex, policy::LexMode::Off);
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
    let det = super::detect_symmetries(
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

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = usize::try_from(self.next_u64() % u64::try_from(i + 1).unwrap()).unwrap();
            slice.swap(i, j);
        }
    }
}

fn eval_linear_terms(terms: &[(problem::column::Id, i64)], x: &[i64]) -> i128 {
    terms
        .iter()
        .map(|&(c, coeff)| i128::from(coeff) * i128::from(x.get(c.slot()).copied().unwrap()))
        .sum()
}

fn range_holds(val: i128, range: domain::Range) -> bool {
    let (lo, hi) = range.bounds();
    lo.is_none_or(|l| val >= i128::from(l)) && hi.is_none_or(|h| val <= i128::from(h))
}

fn is_feasible_binary(prob: &problem::Problem, x: &[i64]) -> bool {
    for (idx, (_, col)) in prob.columns().iter().enumerate() {
        let v = x.get(idx).copied().unwrap();
        if let Some(lo) = col.lower().finite()
            && v < lo
        {
            return false;
        }
        if let Some(hi) = col.upper().finite()
            && v > hi
        {
            return false;
        }
    }
    for (_, con) in prob.constraints().iter() {
        let ok = match con.kind() {
            problem::constraint::ConstraintKind::Linear(row) => {
                range_holds(eval_linear_terms(row.terms(), x), row.range())
            }
            problem::constraint::ConstraintKind::Indicator(ind) => {
                let lit = x.get(ind.literal().slot()).copied().unwrap();
                let active = match ind.active_on() {
                    problem::constraint::ActiveOn::Zero => lit == 0,
                    problem::constraint::ActiveOn::One => lit == 1,
                };
                let holds = range_holds(eval_linear_terms(ind.terms(), x), ind.range());
                match ind.mode() {
                    problem::constraint::IndicatorMode::If => !active || holds,
                    problem::constraint::IndicatorMode::OnlyIf => !holds || active,
                    problem::constraint::IndicatorMode::Iff => active == holds,
                    _ => false,
                }
            }
            problem::constraint::ConstraintKind::Cardinality(card) => {
                let sum: i128 = card
                    .columns()
                    .iter()
                    .map(|c| i128::from(x.get(c.slot()).copied().unwrap()))
                    .sum();
                let rhs = i128::from(card.rhs());
                match card.sense() {
                    problem::constraint::CardinalitySense::AtMost => sum <= rhs,
                    problem::constraint::CardinalitySense::AtLeast => sum >= rhs,
                    problem::constraint::CardinalitySense::Equal => sum == rhs,
                }
            }
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    true
}

fn eval_objectives(prob: &problem::Problem, x: &[i64]) -> Vec<i128> {
    prob.objectives()
        .objectives()
        .iter()
        .map(|obj| eval_linear_terms(obj.terms(), x))
        .collect()
}

fn permute_assignment(perm: &verify::Permutation, x: &[i64]) -> Vec<i64> {
    let mut px = vec![0_i64; x.len()];
    for (col, &val) in x.iter().enumerate() {
        let img = perm.image_of(u32::try_from(col).unwrap()) as usize;
        if let Some(slot) = px.get_mut(img) {
            *slot = val;
        }
    }
    px
}

fn assert_perm_preserves_feasible_and_obj(
    prob: &problem::Problem,
    perm: &verify::Permutation,
    label: &str,
) {
    let n = prob.columns().len();
    assert!(n <= 8, "exhaustive check expects <= 8 binary cols");
    for mask in 0..(1_usize << n) {
        let x: Vec<i64> = (0..n).map(|i| i64::from(((mask >> i) & 1) != 0)).collect();
        let px = permute_assignment(perm, &x);
        assert_eq!(
            is_feasible_binary(prob, &x),
            is_feasible_binary(prob, &px),
            "{label}: feasibility changed under {perm:?} for x={x:?}"
        );
        assert_eq!(
            eval_objectives(prob, &x),
            eval_objectives(prob, &px),
            "{label}: objective changed under {perm:?} for x={x:?}"
        );
    }
}

fn all_col_perms(k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut cur: Vec<usize> = (0..k).collect();
    fn recurse(k: usize, start: usize, cur: &mut [usize], out: &mut Vec<Vec<usize>>) {
        if start == k {
            out.push(cur.to_vec());
            return;
        }
        for i in start..k {
            cur.swap(start, i);
            recurse(k, start + 1, cur, out);
            cur.swap(start, i);
        }
    }
    recurse(k, 0, &mut cur, &mut out);
    out
}

#[test]
fn detected_generators_and_orbitope_actions_preserve_all_binary_assignments() {
    // 2x3 packing/partitioning orbitope + objective.
    let mut b = problem::builder::Builder::new();
    let cols: Vec<_> = (0..6).map(|_| b.add_binary().unwrap()).collect();
    let [c0, c1, c2, c3, c4, c5]: [_; 6] = cols.try_into().unwrap();
    b.add_linear_domain(
        vec![(c0, 1), (c1, 1), (c2, 1)],
        domain::Range::Equal(1),
        tag(0),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(c3, 1), (c4, 1), (c5, 1)],
        domain::Range::AtMost(1),
        tag(1),
    )
    .unwrap();
    for (c, (ca, cb)) in [(c0, c3), (c1, c4), (c2, c5)].into_iter().enumerate() {
        b.add_linear_domain(vec![(ca, 1), (cb, 1)], domain::Range::AtMost(1), tag(2 + c))
            .unwrap();
    }
    b.objective(vec![(c0, 2), (c1, 2), (c2, 2), (c3, 5), (c4, 5), (c5, 5)])
        .unwrap();
    let prob = b.build().unwrap();
    let mut clk = test_clock();
    let det = super::detect_symmetries(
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

    assert_eq!(det.propagator.orbitopes.len(), 1);
    let spec = det.propagator.orbitopes.first().unwrap();
    assert_eq!(spec.rows, 2);
    assert_eq!(spec.cols, 3);
    assert_eq!(spec.kind, orbitope::OrbitopeKind::Packing);
    assert_eq!(spec.partitioning_rows, 1);
    assert_eq!(spec.staircase_rows, 2);

    for g in &det.generators {
        assert!(verify_perm(&verifier, g, &mut clk));
        assert_perm_preserves_feasible_and_obj(&prob, g, "detected_gen");
    }

    // Every S_3 column permutation of the extracted orbitope matrix must be verified & sound.
    for col_perm in all_col_perms(spec.cols) {
        let mut dense: Vec<u32> = (0..prob.columns().len())
            .map(|i| u32::try_from(i).unwrap())
            .collect();
        for row in &spec.matrix {
            for (c_idx, &col) in row.iter().enumerate() {
                let src_idx = col_perm.get(c_idx).copied().unwrap();
                let img = row.get(src_idx).copied().unwrap();
                *dense.get_mut(col as usize).unwrap() = img;
            }
        }
        let perm = verify::Permutation::from_dense(&dense);
        assert!(
            verify_perm(&verifier, &perm, &mut clk),
            "orbitope perm rejected"
        );
        assert_perm_preserves_feasible_and_obj(&prob, &perm, "orbitope_col_perm");
    }

    // SplitMix64 random permutations: verifier must never accept a non-preserving permutation.
    let mut rng = SplitMix64::new(0x51A7_BEEF_1234_9876);
    for trial in 0..80 {
        let mut dense: Vec<u32> = (0..prob.columns().len())
            .map(|i| u32::try_from(i).unwrap())
            .collect();
        rng.shuffle(&mut dense);
        let perm = verify::Permutation::from_dense(&dense);
        if verify_perm(&verifier, &perm, &mut clk) {
            assert_perm_preserves_feasible_and_obj(&prob, &perm, &format!("rand_trial_{trial}"));
        }
    }
}

#[test]
fn verifier_rejects_malformed_and_non_preserving_permutations() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();
    let x3 = b.add_binary().unwrap();
    b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtMost(1), tag(0))
        .unwrap();
    b.add_indicator_domain(
        x0,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(x2, 1)],
        domain::Range::AtMost(0),
        tag(1),
    )
    .unwrap();
    b.add_indicator_domain(
        x1,
        problem::constraint::ActiveOn::Zero,
        problem::constraint::IndicatorMode::If,
        vec![(x3, 1)],
        domain::Range::AtMost(0),
        tag(2),
    )
    .unwrap();
    b.add_cardinality(
        vec![x0, x2],
        problem::constraint::CardinalitySense::AtMost,
        1,
        tag(3),
    )
    .unwrap();
    b.add_cardinality(
        vec![x1, x3],
        problem::constraint::CardinalitySense::AtLeast,
        1,
        tag(4),
    )
    .unwrap();
    b.objective(vec![(x0, 1), (x1, 2), (x2, 3), (x3, 3)])
        .unwrap();
    let prob = b.build().unwrap();
    let mut clk = test_clock();
    let verifier = verify::AutomorphismVerifier::from_problem(
        &prob,
        graph::DetectionContext::default(),
        &mut clk,
    )
    .unwrap();

    // Malformed supports.
    let malformed = [
        verify::Permutation {
            support: vec![(1, 0), (0, 1)], // unsorted
        },
        verify::Permutation {
            support: vec![(0, 1), (1, 1)], // duplicate image
        },
        verify::Permutation {
            support: vec![(0, 99), (99, 0)], // out of range
        },
        verify::Permutation {
            support: vec![(0, 1)], // non-closed support
        },
        verify::Permutation {
            support: vec![(0, 1), (1, 0)], // objective / indicator / cardinality mismatch
        },
        verify::Permutation {
            support: vec![(0, 1), (1, 0), (2, 3), (3, 2)], // active_on / card sense / obj mismatch
        },
    ];
    for bad in &malformed {
        assert!(
            !verify_perm(&verifier, bad, &mut clk),
            "must reject {bad:?}"
        );
    }

    // Tie coordinate mismatch under TieAction::Permuting.
    let mut tb = problem::builder::Builder::new();
    let t0 = tb.add_binary().unwrap();
    let t1 = tb.add_binary().unwrap();
    tb.add_linear_domain(vec![(t0, 1), (t1, 1)], domain::Range::Equal(1), tag(0))
        .unwrap();
    tb.tie(problem::metadata::TieEntry::new(
        problem::metadata::TieCoordinate::new(0),
        t0,
        1,
    ))
    .unwrap();
    tb.tie(problem::metadata::TieEntry::new(
        problem::metadata::TieCoordinate::new(0),
        t1,
        2,
    ))
    .unwrap();
    let tprob = tb.build().unwrap();
    let swap = verify::Permutation::from_dense(&[1, 0]);
    let v_perm = verify::AutomorphismVerifier::from_problem(
        &tprob,
        graph::DetectionContext {
            hold_lowering: None,
            tie_action: graph::TieAction::Permuting,
        },
        &mut clk,
    )
    .unwrap();
    assert!(!verify_perm(&v_perm, &swap, &mut clk));
    let v_ign = verify::AutomorphismVerifier::from_problem(
        &tprob,
        graph::DetectionContext {
            hold_lowering: None,
            tie_action: graph::TieAction::Ignore,
        },
        &mut clk,
    )
    .unwrap();
    assert!(verify_perm(&v_ign, &swap, &mut clk));
    let v_fix = verify::AutomorphismVerifier::from_problem(
        &tprob,
        graph::DetectionContext {
            hold_lowering: None,
            tie_action: graph::TieAction::Fixing,
        },
        &mut clk,
    )
    .unwrap();
    assert!(!verify_perm(&v_fix, &swap, &mut clk));
}

#[test]
fn verify_orbit_symmetric_action_distinguishes_full_symmetric_from_proper_subgroups() {
    let swap = |a: u32, b: u32| verify::Permutation {
        support: if a < b {
            vec![(a, b), (b, a)]
        } else {
            vec![(b, a), (a, b)]
        },
    };
    let cycle3 = |a: u32, b: u32, c: u32| verify::Permutation {
        support: {
            let mut s = vec![(a, b), (b, c), (c, a)];
            s.sort_unstable();
            s
        },
    };
    let cycle4 = verify::Permutation {
        support: vec![(0, 1), (1, 2), (2, 3), (3, 0)],
    };

    assert!(!orbitope::verify_orbit_symmetric_action(&[], &[0]));
    assert!(orbitope::verify_orbit_symmetric_action(
        &[swap(0, 1)],
        &[0, 1]
    ));
    assert!(!orbitope::verify_orbit_symmetric_action(&[], &[0, 1]));

    // S_3 via adjacent swaps and via single swap + 3-cycle.
    assert!(orbitope::verify_orbit_symmetric_action(
        &[swap(0, 1), swap(1, 2)],
        &[0, 1, 2]
    ));
    assert!(orbitope::verify_orbit_symmetric_action(
        &[swap(0, 1), cycle3(0, 1, 2)],
        &[0, 1, 2]
    ));
    // A_3 / C_3 has no transposition: must return false.
    assert!(!orbitope::verify_orbit_symmetric_action(
        &[cycle3(0, 1, 2)],
        &[0, 1, 2]
    ));

    // S_4 via swap + 4-cycle passes; C_4 and disconnected swaps fail.
    assert!(orbitope::verify_orbit_symmetric_action(
        &[swap(0, 1), cycle4.clone()],
        &[0, 1, 2, 3]
    ));
    assert!(!orbitope::verify_orbit_symmetric_action(
        &[cycle4],
        &[0, 1, 2, 3]
    ));
    assert!(!orbitope::verify_orbit_symmetric_action(
        &[swap(0, 1), swap(2, 3)],
        &[0, 1, 2, 3]
    ));
}

#[test]
fn lex_and_orbital_do_not_double_break_cyclic_generator() {
    let z4_gen = verify::Permutation {
        support: vec![(0, 1), (1, 2), (2, 3), (3, 0)],
    };

    for (range, expected_dir, first_branch, backtrack_branch, expected_first_box) in [
        (
            domain::Range::AtLeast(1),
            factors::OrbitalDirection::Lower,
            1_i64,
            0_i64,
            (1_i64, 1_i64),
        ),
        (
            domain::Range::AtMost(1),
            factors::OrbitalDirection::Upper,
            0_i64,
            1_i64,
            (0_i64, 0_i64),
        ),
    ] {
        let mut b = problem::builder::Builder::new();
        let x: Vec<_> = (0..4).map(|_| b.add_binary().unwrap()).collect();
        b.add_linear_domain(x.iter().map(|&c| (c, 1)).collect(), range, tag(0))
            .unwrap();
        b.objective(x.iter().map(|&c| (c, 1)).collect()).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut prop = propagate::SymmetryPropagator::from_generators(
            &prob,
            std::slice::from_ref(&z4_gen),
            &mut clk,
        );
        assert!(prop.orbitopes.is_empty());
        assert!(prop.static_lex_pairs().is_empty());
        assert_eq!(prop.structure.lex_factors.len(), 1);
        assert_eq!(
            prop.structure.orbital_group.as_ref().unwrap().direction,
            expected_dir
        );

        let mut pol = policy::SymmetryPolicy::default();
        pol.lex = policy::LexMode::Full;
        pol.orbital = policy::Switch::On;
        pol.orbital_gate = policy::SymmetryGate::Always;

        // First branch: static lex enforces ordering along the Z_4 generator.
        let mut first_boxes = vec![(0_i64, 1_i64); 4];
        if let Some(slot) = first_boxes.first_mut() {
            *slot = (first_branch, first_branch);
        }
        let first_path = [propagate::BranchDecision {
            column: problem::column::Id::new(0),
            branched_val: first_branch,
            sibling_explored: false,
        }];
        let out_first = prop.propagate_boxes(
            &pol,
            &mut first_boxes,
            propagate::BoxSearchContext::new(&first_path, 1, 1),
            None,
            &mut clk,
        );
        assert!(matches!(
            out_first,
            propagate::PropagationOutcome::Propagated {
                orbital_status: propagate::OrbitalStatus::Disabled,
                ..
            }
        ));
        assert_eq!(first_boxes, vec![expected_first_box; 4]);

        // Backtrack branch with sibling_explored=true: dynamic orbital must NOT also fire
        // on the same Z_4 generator, keeping optimal solutions (0,0,0,1) / (1,0,0,0) alive.
        let mut back_boxes = vec![(0_i64, 1_i64); 4];
        if let Some(slot) = back_boxes.first_mut() {
            *slot = (backtrack_branch, backtrack_branch);
        }
        let back_path = [propagate::BranchDecision {
            column: problem::column::Id::new(0),
            branched_val: backtrack_branch,
            sibling_explored: true,
        }];
        let out_back = prop.propagate_boxes(
            &pol,
            &mut back_boxes,
            propagate::BoxSearchContext::new(&back_path, 2, 1),
            None,
            &mut clk,
        );
        assert!(matches!(
            out_back,
            propagate::PropagationOutcome::Propagated {
                orbital_status: propagate::OrbitalStatus::Disabled,
                ..
            }
        ));
        assert_eq!(
            back_boxes,
            vec![(backtrack_branch, backtrack_branch), (0, 1), (0, 1), (0, 1)]
        );

        // With lex disabled, dynamic orbital still fires on the uncovered Z_4 generator.
        let mut orbital_only = pol;
        orbital_only.lex = policy::LexMode::Off;
        let mut orb_boxes = vec![(0_i64, 1_i64); 4];
        if let Some(slot) = orb_boxes.first_mut() {
            *slot = (backtrack_branch, backtrack_branch);
        }
        let out_orb = prop.propagate_boxes(
            &orbital_only,
            &mut orb_boxes,
            propagate::BoxSearchContext::new(&back_path, 2, 1),
            None,
            &mut clk,
        );
        assert!(matches!(
            out_orb,
            propagate::PropagationOutcome::Propagated {
                orbital_status: propagate::OrbitalStatus::Ran,
                ..
            }
        ));
        assert_eq!(orb_boxes, vec![(backtrack_branch, backtrack_branch); 4]);
    }
}
