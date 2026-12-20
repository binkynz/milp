//! Integration tests for exact colored bipartite symmetry detection, native
//! indicator/cardinality/tie automorphisms, `S_k` orbitopes, static `Omega`-lex,
//! dynamic orbital CSR fixing, smooth gates, cooldown backoff, and `DetClock` determinism.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use milp_core::{check, clock, domain, exec, problem, space};
use milp_model::policy;
use milp_search::search;
use milp_search::search::SolveDriver as _;
use milp_sym::symmetry;

fn test_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
}

fn model_origin(tag: u32) -> problem::constraint::Origin {
    problem::constraint::Origin::Model(problem::constraint::Tag::new(tag))
}

#[test]
fn native_indicator_polarity_and_mode_exact_distinction() {
    // Columns x0, x1 symmetric ONLY if their native indicators share BOTH ActiveOn & IndicatorMode;
    // column x2 uses ActiveOn::Zero and x3 uses IndicatorMode::Iff -> MUST remain distinct orbits!
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();
    let x3 = b.add_binary().unwrap();
    let y0 = b.add_integer(0, 10).unwrap();
    let y1 = b.add_integer(0, 10).unwrap();
    let y2 = b.add_integer(0, 10).unwrap();
    let y3 = b.add_integer(0, 10).unwrap();

    b.add_indicator_domain(
        x0,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(y0, 1)],
        domain::Range::AtMost(4),
        model_origin(0),
    )
    .unwrap();
    b.add_indicator_domain(
        x1,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(y1, 1)],
        domain::Range::AtMost(4),
        model_origin(1),
    )
    .unwrap();
    // Different trigger polarity (ActiveOn::Zero):
    b.add_indicator_domain(
        x2,
        problem::constraint::ActiveOn::Zero,
        problem::constraint::IndicatorMode::If,
        vec![(y2, 1)],
        domain::Range::AtMost(4),
        model_origin(2),
    )
    .unwrap();
    // Different indicator mode (IndicatorMode::Iff):
    b.add_indicator_domain(
        x3,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::Iff,
        vec![(y3, 1)],
        domain::Range::AtMost(4),
        model_origin(3),
    )
    .unwrap();

    b.add_linear_domain(
        vec![(y0, 1), (y1, 1), (y2, 1), (y3, 1)],
        domain::Range::AtLeast(5),
        model_origin(4),
    )
    .unwrap();
    b.objective(vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)])
        .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let det = symmetry::detect_symmetries(
        &prob,
        policy::SymmetryPolicy::default(),
        symmetry::graph::DetectionContext::default(),
        None,
        &mut clk,
    )
    .unwrap();

    assert!(!det.generators.is_empty());
    for g in &det.generators {
        // Every permutation must map x2 -> x2 and x3 -> x3 identically!
        assert_eq!(
            g.image_of(u32::try_from(x2.slot()).unwrap()),
            u32::try_from(x2.slot()).unwrap()
        );
        assert_eq!(
            g.image_of(u32::try_from(x3.slot()).unwrap()),
            u32::try_from(x3.slot()).unwrap()
        );
    }
    let swaps_x0_x1 = det.generators.iter().any(|g| {
        g.image_of(u32::try_from(x0.slot()).unwrap()) == u32::try_from(x1.slot()).unwrap()
    });
    assert!(
        swaps_x0_x1,
        "x0 and x1 must swap cleanly across identical indicators"
    );
}

#[test]
fn cardinality_symmetries_and_tie_action_policies() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();
    b.add_cardinality(
        vec![x0, x1, x2],
        problem::constraint::CardinalitySense::AtMost,
        2,
        model_origin(0),
    )
    .unwrap();
    b.objective(vec![(x0, 3), (x1, 3), (x2, 3)]).unwrap();
    // Add symmetric tie coordinate weighted evenly across x0 and x1 only (x2 absent -> x2 excluded).
    let coord = problem::metadata::TieCoordinate::new(0);
    b.tie(problem::metadata::TieEntry::new(coord, x0, 5))
        .unwrap();
    b.tie(problem::metadata::TieEntry::new(coord, x1, 5))
        .unwrap();
    let prob = b.build().unwrap();

    // 1. TieAction::Ignore allows full S_3 across {x0, x1, x2}.
    let mut clk = test_clock();
    let det_ignore = symmetry::detect_symmetries(
        &prob,
        policy::SymmetryPolicy::default(),
        symmetry::graph::DetectionContext {
            hold_lowering: None,
            tie_action: symmetry::graph::TieAction::Ignore,
        },
        None,
        &mut clk,
    )
    .unwrap();
    assert_eq!(det_ignore.propagator.orbitopes.len(), 1);
    assert_eq!(det_ignore.propagator.orbitopes.first().unwrap().cols, 3);

    // 2. TieAction::Permuting preserves tie coordinate {x0, x1} separately from x2.
    let mut clk2 = test_clock();
    let det_perm = symmetry::detect_symmetries(
        &prob,
        policy::SymmetryPolicy::default(),
        symmetry::graph::DetectionContext {
            hold_lowering: None,
            tie_action: symmetry::graph::TieAction::Permuting,
        },
        None,
        &mut clk2,
    )
    .unwrap();
    assert!(!det_perm.generators.is_empty());
    for g in &det_perm.generators {
        assert_eq!(
            g.image_of(u32::try_from(x2.slot()).unwrap()),
            u32::try_from(x2.slot()).unwrap()
        );
    }

    // 3. TieAction::Fixing freezes x0 and x1 completely, leaving zero symmetries.
    let mut clk3 = test_clock();
    let det_fix = symmetry::detect_symmetries(
        &prob,
        policy::SymmetryPolicy::default(),
        symmetry::graph::DetectionContext {
            hold_lowering: None,
            tie_action: symmetry::graph::TieAction::Fixing,
        },
        None,
        &mut clk3,
    )
    .unwrap();
    assert!(det_fix.generators.is_empty());
}

#[test]
fn non_equivariant_hold_lowering_freezes_column_support() {
    struct CustomHold {
        frozen: problem::column::Id,
    }
    impl space::hold::HoldLowering for CustomHold {
        fn hold(
            &self,
            _level: problem::objective::LevelId,
            _value: i128,
        ) -> Result<space::hold::Effect, milp_core::invariant::Error> {
            Ok(space::hold::Effect::new(vec![], vec![]))
        }
        fn cap(
            &self,
            _level: problem::objective::LevelId,
            _value: i128,
        ) -> Result<space::hold::Effect, milp_core::invariant::Error> {
            Ok(space::hold::Effect::new(vec![], vec![]))
        }
        fn support(
            &self,
            _level: problem::objective::LevelId,
        ) -> (Vec<problem::column::Id>, Vec<problem::constraint::Id>) {
            (vec![self.frozen], vec![])
        }
        fn is_equivariant(&self) -> bool {
            false
        }
    }

    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::Equal(2),
        model_origin(0),
    )
    .unwrap();
    b.objective(vec![(x0, 1), (x1, 1), (x2, 1)]).unwrap();
    let prob = b.build().unwrap();

    let hold = CustomHold { frozen: x0 };
    let mut clk = test_clock();
    let det = symmetry::detect_symmetries(
        &prob,
        policy::SymmetryPolicy::default(),
        symmetry::graph::DetectionContext {
            hold_lowering: Some(&hold),
            tie_action: symmetry::graph::TieAction::Ignore,
        },
        None,
        &mut clk,
    )
    .unwrap();

    for g in &det.generators {
        assert_eq!(g.image_of(0), 0, "frozen hold column x0 must remain fixed");
    }
    assert!(
        det.generators
            .iter()
            .any(|g| g.image_of(1) == 2 && g.image_of(2) == 1),
        "unfrozen columns x1, x2 should still permute"
    );
}

#[test]
fn orbitope_partitioning_staircase_forward_and_backward_fixing() {
    // Partitioning 3x4 orbitope: rows sum to == 1, cols coupled by unit packings so S_4 acts on cols!
    let mut b = problem::builder::Builder::new();
    let mut mat = Vec::with_capacity(3);
    for _ in 0..3 {
        let mut row = Vec::with_capacity(4);
        for _ in 0..4 {
            row.push(b.add_binary().unwrap());
        }
        mat.push(row);
    }
    let mut tag = 0_u32;
    for row in &mat {
        b.add_linear_domain(
            row.iter().map(|&col| (col, 1)).collect(),
            domain::Range::Equal(1),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;
    }
    // Couple same column across rows cleanly.
    let r0 = mat.first().unwrap();
    let r1 = mat.get(1).unwrap();
    let r2 = mat.get(2).unwrap();
    for c in 0..4 {
        b.add_linear_domain(
            vec![
                (*r0.get(c).unwrap(), 1),
                (*r1.get(c).unwrap(), 2),
                (*r2.get(c).unwrap(), 3),
            ],
            domain::Range::AtMost(4),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;
    }
    let mut obj = Vec::new();
    for (r, row) in mat.iter().enumerate() {
        for &col in row {
            obj.push((col, i64::try_from(r + 1).unwrap()));
        }
    }
    b.objective(obj).unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let mut det = symmetry::detect_symmetries(
        &prob,
        policy::SymmetryPolicy::default(),
        symmetry::graph::DetectionContext::default(),
        None,
        &mut clk,
    )
    .unwrap();
    assert_eq!(det.propagator.orbitopes.len(), 1);
    let orb = det.propagator.orbitopes.first().unwrap().clone();
    assert_eq!(orb.rows, 3);
    assert_eq!(orb.cols, 4);
    assert_eq!(orb.kind, symmetry::orbitope::OrbitopeKind::Partitioning);

    // Upper triangle r < c forced to 0; fixing M[1, 1] = 1 backward-forces M[0, 0] = 1!
    let mut boxes = vec![(0_i64, 1_i64); 12];
    let cell =
        |r: usize, c: usize| -> usize { *orb.matrix.get(r).unwrap().get(c).unwrap() as usize };
    let r1c1 = cell(1, 1);
    let r0c0 = cell(0, 0);
    if let Some(slot) = boxes.get_mut(r1c1) {
        *slot = (1, 1);
    }

    let out = det.propagator.propagate_boxes(
        &policy::SymmetryPolicy::default(),
        &mut boxes,
        symmetry::propagate::BoxSearchContext::root(),
        None,
        &mut clk,
    );
    assert!(matches!(
        out,
        symmetry::propagate::PropagationOutcome::Propagated { .. }
    ));
    assert_eq!(boxes.get(cell(0, 1)).copied(), Some((0, 0)));
    assert_eq!(boxes.get(cell(0, 2)).copied(), Some((0, 0)));
    assert_eq!(boxes.get(cell(1, 2)).copied(), Some((0, 0)));
    assert_eq!(
        boxes.get(r0c0).copied(),
        Some((1, 1)),
        "backward staircase forcing must fix M[0,0] = 1"
    );
}

#[test]
fn dynamic_orbital_fixing_csr_gate_and_exponential_backoff() {
    // S_4 on x0, x1, x2, x3 via cardinality constraint.
    let mut b = problem::builder::Builder::new();
    let x: Vec<_> = (0..4).map(|_| b.add_binary().unwrap()).collect();
    b.add_cardinality(
        x.clone(),
        problem::constraint::CardinalitySense::AtLeast,
        1,
        model_origin(0),
    )
    .unwrap();
    b.objective(x.iter().map(|&c| (c, 1)).collect()).unwrap();
    let prob = b.build().unwrap();

    let mut pol = policy::SymmetryPolicy::default();
    pol.orbitopal = policy::Switch::Off;
    pol.lex = policy::Switch::Off;
    pol.orbital = policy::Switch::On;
    pol.orbital_gate = policy::SymmetryGate::AnyOf {
        min_nodes: policy::BoundCount::const_new(10),
        min_depth: policy::BoundCount::const_new(3),
    };
    pol.backoff_trigger_rounds = policy::BoundCount::const_new(2);
    pol.backoff_base_calls = policy::BoundCount::const_new(2);
    pol.backoff_max_shift = policy::ShiftCap::const_clamped(2);

    let mut clk = test_clock();
    let mut det = symmetry::detect_symmetries(
        &prob,
        pol,
        symmetry::graph::DetectionContext::default(),
        None,
        &mut clk,
    )
    .unwrap();

    let mut boxes = vec![(0_i64, 1_i64); 4];
    // Below gate (nodes = 5 < 10, depth = 1 < 3) -> SkippedGateOrCooldown
    let gated = det.propagator.propagate_boxes(
        &pol,
        &mut boxes,
        symmetry::propagate::BoxSearchContext::new(
            &[symmetry::propagate::BranchDecision {
                column: 0,
                branched_val: 0,
                sibling_explored: true,
            }],
            5,
            1,
        ),
        None,
        &mut clk,
    );
    assert!(matches!(
        gated,
        symmetry::propagate::PropagationOutcome::SkippedGateOrCooldown
    ));

    // Past depth gate (depth = 3) with empty branch_path -> zero-yield twice triggers cooldown = 2!
    let depth_ctx = symmetry::propagate::BoxSearchContext::new(&[], 0, 3);
    let r1 = det
        .propagator
        .propagate_boxes(&pol, &mut boxes, depth_ctx, None, &mut clk);
    let r2 = det
        .propagator
        .propagate_boxes(&pol, &mut boxes, depth_ctx, None, &mut clk);
    let r3_cooldown = det
        .propagator
        .propagate_boxes(&pol, &mut boxes, depth_ctx, None, &mut clk);
    let r4_cooldown = det
        .propagator
        .propagate_boxes(&pol, &mut boxes, depth_ctx, None, &mut clk);
    let r5_resumed = det.propagator.propagate_boxes(
        &pol,
        &mut boxes,
        symmetry::propagate::BoxSearchContext::new(
            &[symmetry::propagate::BranchDecision {
                column: 0,
                branched_val: 0,
                sibling_explored: true,
            }],
            10,
            3,
        ),
        None,
        &mut clk,
    );
    assert!(matches!(
        r1,
        symmetry::propagate::PropagationOutcome::Propagated { .. }
    ));
    assert!(matches!(
        r2,
        symmetry::propagate::PropagationOutcome::Propagated { .. }
    ));
    assert!(matches!(
        r3_cooldown,
        symmetry::propagate::PropagationOutcome::SkippedGateOrCooldown
    ));
    assert!(matches!(
        r4_cooldown,
        symmetry::propagate::PropagationOutcome::SkippedGateOrCooldown
    ));
    assert!(matches!(
        r5_resumed,
        symmetry::propagate::PropagationOutcome::Propagated {
            orbital_status: symmetry::propagate::OrbitalStatus::Ran,
            ..
        }
    ));
    // All symmetric orbit members {0, 1, 2, 3} forced to 0 on explored sibling branch!
    assert_eq!(boxes, vec![(0, 0), (0, 0), (0, 0), (0, 0)]);
}

#[test]
fn static_omega_lex_and_clock_determinism() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_integer(0, 5).unwrap();
    let x1 = b.add_integer(0, 5).unwrap();
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::Equal(4),
        model_origin(0),
    )
    .unwrap();
    b.objective(vec![(x0, 1), (x1, 1)]).unwrap();
    let prob = b.build().unwrap();

    let mut pol = policy::SymmetryPolicy::default();
    pol.orbitopal = policy::Switch::Off;
    pol.lex = policy::Switch::On;
    pol.orbital = policy::Switch::Off;

    let mut c1 = test_clock();
    let mut c2 = test_clock();
    let mut d1 = symmetry::detect_symmetries(
        &prob,
        pol,
        symmetry::graph::DetectionContext::default(),
        None,
        &mut c1,
    )
    .unwrap();
    let d2 = symmetry::detect_symmetries(
        &prob,
        pol,
        symmetry::graph::DetectionContext::default(),
        None,
        &mut c2,
    )
    .unwrap();
    assert_eq!(c1.spent_sub_ticks(), c2.spent_sub_ticks());
    assert_eq!(d1.generators, d2.generators);

    // With x1 fixed at 3 and x0 >= x1 under Upper lex -> x0 must tighten lower bound to 3!
    let mut boxes = vec![(0_i64, 5_i64), (3_i64, 3_i64)];
    let out = d1.propagator.propagate_boxes(
        &pol,
        &mut boxes,
        symmetry::propagate::BoxSearchContext::root(),
        None,
        &mut c1,
    );
    assert!(matches!(
        out,
        symmetry::propagate::PropagationOutcome::Propagated { .. }
    ));
    assert_eq!(boxes.first().map(|b| b.0), Some(3));
}

#[test]
fn prefix_staircase_reorders_mixed_rows_supports_negated_packings_and_s2_across_k() {
    for k in [2_usize, 3, 4] {
        // Build a 3xK matrix where row creation order intentionally puts:
        // - row 0: general non-packing constraint (`other_rows`)
        // - row 1: negated packing constraint (`-sum x <= 0`, `-sum x >= -1`)
        // - row 2: partitioning constraint (`sum x == 1` for even k, `-sum x == -1` for odd k)
        let mut b = problem::builder::Builder::new();
        let mut mat: Vec<Vec<problem::column::Id>> = Vec::with_capacity(3);
        for _ in 0..3 {
            let mut row = Vec::with_capacity(k);
            for _ in 0..k {
                row.push(b.add_binary().unwrap());
            }
            mat.push(row);
        }
        let mut tag = 0_u32;
        let r_gen = mat.first().unwrap();
        let r_neg_pack = mat.get(1).unwrap();
        let r_part = mat.get(2).unwrap();

        // General row (sum <= k - 1, not a packing row).
        if k >= 2 {
            b.add_linear_domain(
                r_gen.iter().map(|&c| (c, 1)).collect(),
                domain::Range::AtMost(i64::try_from(k).unwrap()),
                model_origin(tag),
            )
            .unwrap();
            tag += 1;
        }
        // Negated packing row: -sum(x) in [-1, 0].
        b.add_linear_domain(
            r_neg_pack.iter().map(|&c| (c, -1)).collect(),
            domain::Range::between(-1, 0).unwrap(),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;
        // Partitioning row (alternating positive and negative unit encoding).
        if k % 2 == 0 {
            b.add_linear_domain(
                r_part.iter().map(|&c| (c, 1)).collect(),
                domain::Range::Equal(1),
                model_origin(tag),
            )
            .unwrap();
        } else {
            b.add_linear_domain(
                r_part.iter().map(|&c| (c, -1)).collect(),
                domain::Range::Equal(-1),
                model_origin(tag),
            )
            .unwrap();
        }
        tag += 1;

        // Couple column `c` across the 3 rows asymmetrically by row weight so only simultaneous S_k exists.
        for c in 0..k {
            b.add_linear_domain(
                vec![
                    (*r_gen.get(c).unwrap(), 1),
                    (*r_neg_pack.get(c).unwrap(), 2),
                    (*r_part.get(c).unwrap(), 3),
                ],
                domain::Range::AtMost(5),
                model_origin(tag),
            )
            .unwrap();
            tag += 1;
        }
        let mut obj = Vec::new();
        for (r, row) in mat.iter().enumerate() {
            for &col in row {
                obj.push((col, i64::try_from(r + 1).unwrap()));
            }
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut det = symmetry::detect_symmetries(
            &prob,
            policy::SymmetryPolicy::default(),
            symmetry::graph::DetectionContext::default(),
            None,
            &mut clk,
        )
        .unwrap();
        assert_eq!(det.propagator.orbitopes.len(), 1, "expected S_{k} orbitope");
        let orb = det.propagator.orbitopes.first().unwrap().clone();
        assert_eq!(orb.rows, 3);
        assert_eq!(orb.cols, k);
        assert_eq!(orb.partitioning_rows, 1);
        assert_eq!(orb.staircase_rows, 2);
        assert_eq!(orb.kind, symmetry::orbitope::OrbitopeKind::Full);

        // Reordered matrix must place [part_row, neg_pack_row, general_row].
        let expected_part: Vec<u32> = r_part
            .iter()
            .map(|c| u32::try_from(c.slot()).unwrap())
            .collect();
        let expected_pack: Vec<u32> = r_neg_pack
            .iter()
            .map(|c| u32::try_from(c.slot()).unwrap())
            .collect();
        let expected_gen: Vec<u32> = r_gen
            .iter()
            .map(|c| u32::try_from(c.slot()).unwrap())
            .collect();
        let mut r0_sorted = orb.matrix.first().unwrap().clone();
        r0_sorted.sort_unstable();
        let mut r1_sorted = orb.matrix.get(1).unwrap().clone();
        r1_sorted.sort_unstable();
        let mut r2_sorted = orb.matrix.get(2).unwrap().clone();
        r2_sorted.sort_unstable();
        assert_eq!(r0_sorted, expected_part);
        assert_eq!(r1_sorted, expected_pack);
        assert_eq!(r2_sorted, expected_gen);

        let mut boxes = vec![(0_i64, 1_i64); 3 * k];
        let out = det.propagator.propagate_boxes(
            &policy::SymmetryPolicy::default(),
            &mut boxes,
            symmetry::propagate::BoxSearchContext::root(),
            None,
            &mut clk,
        );
        assert!(matches!(
            out,
            symmetry::propagate::PropagationOutcome::Propagated {
                orbital_status: symmetry::propagate::OrbitalStatus::Disabled,
                ..
            }
        ));

        // Partitioning prefix row 0 fixes col 0 = 1 and cols 1..k = 0.
        let cell =
            |r: usize, c: usize| -> usize { *orb.matrix.get(r).unwrap().get(c).unwrap() as usize };
        assert_eq!(boxes.get(cell(0, 0)).copied(), Some((1, 1)));
        for c in 1..k {
            assert_eq!(boxes.get(cell(0, c)).copied(), Some((0, 0)));
        }
        // Packing prefix row 1 fixes cols 2..k = 0.
        for c in 2..k {
            assert_eq!(boxes.get(cell(1, c)).copied(), Some((0, 0)));
        }

        // Now test full-matrix adjacent-column lex falling through prefix into `other_rows`:
        // fix cols `c = 1` and `c = 2` (for k >= 3) or `c = 0, 1` on a packing+general S_2.
        if k >= 3 {
            let mut boxes_tie = vec![(0_i64, 1_i64); 3 * k];
            // Fix row 1 cols 1 and 2 to 0 so col 1 and col 2 tie on rows 0..2,
            // and fix row 2 col 1 to 0 -> general row 2 col 2 must be forced to 0!
            if let Some(slot) = boxes_tie.get_mut(cell(1, 1)) {
                *slot = (0, 0);
            }
            if let Some(slot) = boxes_tie.get_mut(cell(1, 2)) {
                *slot = (0, 0);
            }
            if let Some(slot) = boxes_tie.get_mut(cell(2, 1)) {
                *slot = (0, 0);
            }
            let out_tie = det.propagator.propagate_boxes(
                &policy::SymmetryPolicy::default(),
                &mut boxes_tie,
                symmetry::propagate::BoxSearchContext::root(),
                None,
                &mut clk,
            );
            assert!(matches!(
                out_tie,
                symmetry::propagate::PropagationOutcome::Propagated { .. }
            ));
            assert_eq!(boxes_tie.get(cell(2, 2)).copied(), Some((0, 0)));
        }
    }
}

#[test]
fn dynamic_orbital_isolation_non_branch_bounds_and_orbit_stabilized_set() {
    // 1. Orbitope-covered generators are excluded from orbital propagation when orbitopal is On,
    //    while disjoint non-orbitope C_3 generators still propagate dynamically.
    let mut b = problem::builder::Builder::new();
    // S_2 orbitope: 2x2 partitioning/packing matrix on x00, x01, x10, x11.
    let x00 = b.add_binary().unwrap();
    let x01 = b.add_binary().unwrap();
    let x10 = b.add_binary().unwrap();
    let x11 = b.add_binary().unwrap();
    b.add_linear_domain(
        vec![(x00, 1), (x01, 1)],
        domain::Range::AtMost(1),
        model_origin(0),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x10, 1), (x11, 1)],
        domain::Range::AtMost(1),
        model_origin(1),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x00, 1), (x10, 2)],
        domain::Range::AtMost(2),
        model_origin(2),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x01, 1), (x11, 2)],
        domain::Range::AtMost(2),
        model_origin(3),
    )
    .unwrap();

    // Cyclic C_3 symmetry (NOT S_3, so not an orbitope): y0, y1, y2.
    let y0 = b.add_binary().unwrap();
    let y1 = b.add_binary().unwrap();
    let y2 = b.add_binary().unwrap();
    b.add_linear_domain(
        vec![(y0, 2), (y1, 1)],
        domain::Range::AtMost(2),
        model_origin(4),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(y1, 2), (y2, 1)],
        domain::Range::AtMost(2),
        model_origin(5),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(y2, 2), (y0, 1)],
        domain::Range::AtMost(2),
        model_origin(6),
    )
    .unwrap();
    b.objective(vec![
        (x00, 1),
        (x01, 1),
        (x10, 2),
        (x11, 2),
        (y0, 1),
        (y1, 1),
        (y2, 1),
    ])
    .unwrap();
    let prob = b.build().unwrap();

    let mut pol = policy::SymmetryPolicy::default();
    pol.orbitopal = policy::Switch::On;
    pol.orbital = policy::Switch::On;
    pol.orbital_gate = policy::SymmetryGate::Always;

    let mut clk = test_clock();
    let mut det = symmetry::detect_symmetries(
        &prob,
        pol,
        symmetry::graph::DetectionContext::default(),
        None,
        &mut clk,
    )
    .unwrap();
    assert_eq!(det.propagator.orbitopes.len(), 1);
    assert_eq!(det.propagator.orbitopes.first().unwrap().cols, 2);
    assert_eq!(det.propagator.orbitopes.first().unwrap().rows, 2);

    // Branch x00 = 0 (sibling_explored = true) must NOT fire orbital fixing on x01 via excluded
    // orbitope generator (orbitope staircase already fixed x01 = 0, and if x00 = 0 is fixed,
    // lex fixes x11 <= x10), while branching y0 = 0 (sibling_explored = true) fixes {y0, y1, y2} = 0!
    let mut boxes = vec![(0_i64, 1_i64); 7];
    let out = det.propagator.propagate_boxes(
        &pol,
        &mut boxes,
        symmetry::propagate::BoxSearchContext::new(
            &[symmetry::propagate::BranchDecision {
                column: u32::try_from(y0.slot()).unwrap(),
                branched_val: 0,
                sibling_explored: true,
            }],
            1,
            1,
        ),
        None,
        &mut clk,
    );
    assert!(matches!(
        out,
        symmetry::propagate::PropagationOutcome::Propagated {
            orbital_status: symmetry::propagate::OrbitalStatus::Ran,
            ..
        }
    ));
    assert_eq!(boxes.get(y0.slot()).copied(), Some((0, 0)));
    assert_eq!(boxes.get(y1.slot()).copied(), Some((0, 0)));
    assert_eq!(boxes.get(y2.slot()).copied(), Some((0, 0)));

    // 2. Non-branch-path bounds mismatch (`bounds[src] != bounds[dst]`):
    // Coupled generators moving `(a0 <-> a1, b0 <-> b1)` where b0 and b1 have unequal non-branch bounds.
    let mut b2 = problem::builder::Builder::new();
    let a0 = b2.add_binary().unwrap();
    let a1 = b2.add_binary().unwrap();
    let b0 = b2.add_binary().unwrap();
    let b1 = b2.add_binary().unwrap();
    b2.add_linear_domain(
        vec![(a0, 1), (b0, 1)],
        domain::Range::AtLeast(1),
        model_origin(0),
    )
    .unwrap();
    b2.add_linear_domain(
        vec![(a1, 1), (b1, 1)],
        domain::Range::AtLeast(1),
        model_origin(1),
    )
    .unwrap();
    b2.objective(vec![(a0, 1), (a1, 1), (b0, 2), (b1, 2)])
        .unwrap();
    let prob2 = b2.build().unwrap();
    let mut clk2 = test_clock();
    let det2 = symmetry::detect_symmetries(
        &prob2,
        pol,
        symmetry::graph::DetectionContext::default(),
        None,
        &mut clk2,
    )
    .unwrap();
    let orb_group2 = det2.propagator.structure.orbital_group.as_ref().unwrap();
    let mut boxes2 = vec![(0_i64, 1_i64); 4];
    // Asymmetric non-branch-path bounds on b0 vs b1 invalidate `(a0 <-> a1, b0 <-> b1)`.
    if let Some(slot) = boxes2.get_mut(b0.slot()) {
        *slot = (0, 0);
    }
    let mut fixings2 = Vec::new();
    assert!(symmetry::propagate::propagate_orbital_group(
        orb_group2,
        &mut boxes2,
        &[symmetry::propagate::BranchDecision {
            column: u32::try_from(a0.slot()).unwrap(),
            branched_val: 0,
            sibling_explored: true,
        }],
        &mut fixings2,
        &mut clk2,
    ));
    assert_eq!(
        boxes2.get(a1.slot()).copied(),
        Some((0, 1)),
        "generator violating non-branch-path bounds[src] == bounds[dst] must not fix a1"
    );

    // 3. Orbit-fixed members inserted into `stabilized_set`:
    // Generators `g1 = (u0 u1)` and `g2 = (u0 u1)(v0 v1)`.
    // Step 0 (`u0 = 0`, sibling_explored = true) fixes `{u0, u1}` to `0`; inserting BOTH `u0`
    // and `u1` into `stabilized_set` keeps `g2` in the stabilizer so Step 1 (`v0 = 0`,
    // sibling_explored = true) fixes `v1 = 0`.
    let g1 = symmetry::verify::Permutation {
        support: vec![(0, 1), (1, 0)],
    };
    let g2 = symmetry::verify::Permutation {
        support: vec![(0, 1), (1, 0), (2, 3), (3, 2)],
    };
    let mut b3 = problem::builder::Builder::new();
    for _ in 0..4 {
        b3.add_binary().unwrap();
    }
    b3.objective(vec![
        (problem::column::Id::new(0), 1),
        (problem::column::Id::new(1), 1),
        (problem::column::Id::new(2), 1),
        (problem::column::Id::new(3), 1),
    ])
    .unwrap();
    let prob3 = b3.build().unwrap();
    let mut clk3 = test_clock();
    let structure3 = symmetry::factors::compile_structure(&prob3, &[g1, g2], &mut clk3);
    let orb_group3 = structure3.orbital_group.as_ref().unwrap();
    let mut boxes3 = vec![(0_i64, 1_i64); 4];
    let mut fixings3 = Vec::new();
    assert!(symmetry::propagate::propagate_orbital_group(
        orb_group3,
        &mut boxes3,
        &[
            symmetry::propagate::BranchDecision {
                column: 0,
                branched_val: 0,
                sibling_explored: true,
            },
            symmetry::propagate::BranchDecision {
                column: 2,
                branched_val: 0,
                sibling_explored: true,
            },
        ],
        &mut fixings3,
        &mut clk3,
    ));
    assert_eq!(boxes3, vec![(0, 0), (0, 0), (0, 0), (0, 0)]);
}

#[test]
fn end_to_end_mixed_s2_and_s3_orbitope_plus_non_orbitope_soundness() {
    #[derive(Default)]
    struct NoopObserver;
    impl search::SearchObserver for NoopObserver {
        fn on_event(&mut self, _event: &search::SearchEvent) {}
    }

    for k in [2_usize, 3] {
        // Mixed problem:
        // - 3xK orbitope (general row + negated packing row + partitioning row)
        // - Asymmetric cost inside column coupling (different rows cost differently) so optimum
        //   is nontrivial and symmetric across all K columns!
        // - Plus an extra C_3 non-orbitope component coupled weakly via a global linking row.
        let mut b = problem::builder::Builder::new();
        let mut mat: Vec<Vec<problem::column::Id>> = Vec::with_capacity(3);
        for _ in 0..3 {
            let mut row = Vec::with_capacity(k);
            for _ in 0..k {
                row.push(b.add_binary().unwrap());
            }
            mat.push(row);
        }
        let mut tag = 0_u32;
        let r_gen = mat.first().unwrap();
        let r_neg_pack = mat.get(1).unwrap();
        let r_part = mat.get(2).unwrap();

        // General row: at least k - 1 selected across columns (not packing!).
        b.add_linear_domain(
            r_gen.iter().map(|&c| (c, 1)).collect(),
            domain::Range::AtLeast(i64::try_from(k.saturating_sub(1)).unwrap()),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;
        // Negated packing row: -sum <= 0, -sum >= -1.
        b.add_linear_domain(
            r_neg_pack.iter().map(|&c| (c, -1)).collect(),
            domain::Range::between(-1, 0).unwrap(),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;
        // Partitioning row: sum == 1.
        b.add_linear_domain(
            r_part.iter().map(|&c| (c, 1)).collect(),
            domain::Range::Equal(1),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;

        // Column coupling: in each column c, r_gen[c] + r_neg_pack[c] + r_part[c] <= 2,
        // and r_gen[c] + 2*r_neg_pack[c] >= 1 (forces either r_gen[c]=1 or r_neg_pack[c]=1).
        for c in 0..k {
            let cg = *r_gen.get(c).unwrap();
            let cp = *r_neg_pack.get(c).unwrap();
            let cq = *r_part.get(c).unwrap();
            b.add_linear_domain(
                vec![(cg, 1), (cp, 1), (cq, 1)],
                domain::Range::AtMost(2),
                model_origin(tag),
            )
            .unwrap();
            tag += 1;
            b.add_linear_domain(
                vec![(cg, 1), (cp, 2)],
                domain::Range::AtLeast(1),
                model_origin(tag),
            )
            .unwrap();
            tag += 1;
        }

        // Cyclic C_3 component z0, z1, z2 with asymmetric cycle constraints and z0 + z1 + z2 >= 1.
        let z0 = b.add_binary().unwrap();
        let z1 = b.add_binary().unwrap();
        let z2 = b.add_binary().unwrap();
        b.add_linear_domain(
            vec![(z0, 1), (z1, 1), (z2, 1)],
            domain::Range::AtLeast(1),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;
        b.add_linear_domain(
            vec![(z0, 2), (z1, 1)],
            domain::Range::AtMost(2),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;
        b.add_linear_domain(
            vec![(z1, 2), (z2, 1)],
            domain::Range::AtMost(2),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;
        b.add_linear_domain(
            vec![(z2, 2), (z0, 1)],
            domain::Range::AtMost(2),
            model_origin(tag),
        )
        .unwrap();

        let mut obj = Vec::new();
        for &c in r_gen {
            obj.push((c, 5));
        }
        for &c in r_neg_pack {
            obj.push((c, 3));
        }
        for &c in r_part {
            obj.push((c, 7));
        }
        obj.push((z0, 4));
        obj.push((z1, 4));
        obj.push((z2, 4));
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let prob = b.build().unwrap();

        let mut pol_sym = policy::MipPolicy::default();
        pol_sym.symmetry.trigger = policy::SymmetryTrigger::Root;
        pol_sym.symmetry.orbital_gate = policy::SymmetryGate::Always;
        let mut pol_off = pol_sym;
        pol_off.symmetry.enabled = policy::Switch::Off;

        let mut d_sym = search::KernelSearchDriver::new();
        let mut obs_sym = NoopObserver;
        let out_sym = d_sym
            .solve(
                search::SearchRequest::new(&prob, &pol_sym, exec::Execution::Inline),
                &mut obs_sym,
            )
            .unwrap();

        let mut d_off = search::KernelSearchDriver::new();
        let mut obs_off = NoopObserver;
        let out_off = d_off
            .solve(
                search::SearchRequest::new(&prob, &pol_off, exec::Execution::Inline),
                &mut obs_off,
            )
            .unwrap();

        assert_eq!(out_sym.status, search::SolveStatus::Optimal);
        assert_eq!(out_off.status, search::SolveStatus::Optimal);
        let inc_sym = out_sym.incumbent.unwrap();
        let inc_off = out_off.incumbent.unwrap();
        assert_eq!(inc_sym.point.objective, inc_off.point.objective);
        assert!(
            check::check_problem(&prob, &inc_sym.point.values, check::CheckMode::Integral).is_ok(),
            "symmetry solution must be primal feasible"
        );
    }
}
