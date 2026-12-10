//! Integration tests for exact colored bipartite symmetry detection, native
//! indicator/cardinality/tie automorphisms, `S_k` orbitopes, static `Omega`-lex,
//! dynamic orbital CSR fixing, smooth gates, cooldown backoff, and `DetClock` determinism.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use milp_core::{clock, domain, problem, space};
use milp_mip::{policy, symmetry};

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
