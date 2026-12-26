//! Unit and continuity tests for dynamic cut compaction, basis columns, and exact vertex reconstruction.

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{builder, column, constraint, objective};
use milp_core::row_origin;

use crate::kernel::model;
use crate::lp_bridge::{basis, session};
use crate::policy;

#[test]
fn deactivate_unrepresentable_dynamic_cut_compacts_cleanly() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 1_i64 << 40).expect("x0");
    let x1 = mb.add_integer(0, 10).expect("x1");
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .expect("base_row");
    mb.add_level(
        objective::Sense::Minimize,
        [(x0, 1), (x1, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = mb.build().expect("prob");
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).expect("lp");
    let req = session::LpRequest::from_policy(&lp_pol);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    // Dynamic cut with implied box activity (1 << 20) * (1 << 40) = 2^60 > 2^53 (Bounds::LIMIT):
    // simplex::deactivate returns DeactivationError::Unrepresentable, so both dynamic-cut
    // deactivation entrypoints must fall back to compact_dynamic_cuts and stay solvable.
    let big_terms = [(x0, 1_i64 << 20), (x1, 1)];
    let mark_before = lp.dynamic_cut_mark();
    let ids = lp
        .append_integer_rows(&[(&big_terms, domain::Range::AtMost(1_i64 << 30))])
        .expect("append");
    let cut_id = ids.into_iter().flatten().next().expect("cut_id");
    let by_id = lp
        .deactivate_dynamic_cuts(&[cut_id])
        .expect("deactivate_dynamic_cuts must compact unrepresentable row cleanly");
    let emptied = session::DeactivateOutcome::Compacted { surviving: 0 };
    assert_eq!(by_id, emptied);
    assert_eq!(lp.dynamic_cut_count(), 0);
    assert_eq!(lp.dynamic_cut_mark(), mark_before);

    let ids2 = lp
        .append_integer_rows(&[(&big_terms, domain::Range::AtMost(1_i64 << 30))])
        .expect("append2");
    assert!(ids2.into_iter().flatten().next().is_some());
    let by_mark = lp
        .deactivate_dynamic_cuts_since(mark_before)
        .expect("deactivate_dynamic_cuts_since must compact unrepresentable row cleanly");
    assert_eq!(by_mark, emptied);
    assert_eq!(lp.dynamic_cut_count(), 0);
    assert_eq!(lp.dynamic_cut_mark(), mark_before);

    match lp.solve(req, None, &mut clk).expect("solve") {
        session::LpOutcome::Optimal { safe_bound, .. } => {
            assert_eq!(safe_bound.unwrap().value().floor(), Some(1));
        }
        other => panic!("expected Optimal after compaction, got {other:?}"),
    }
}

#[test]
fn deactivate_unrepresentable_dynamic_cut_resets_bounds_and_preserves_surviving_cuts() {
    for (extra_cols, n_surviving) in [(0_usize, 1_usize), (2, 2), (5, 3)] {
        let run_case = || {
            let mut mb = builder::Builder::new();
            let x0 = mb.add_integer(0, 1_i64 << 40).expect("x0");
            let x1 = mb.add_integer(0, 20).expect("x1");
            let mut extras = Vec::with_capacity(extra_cols);
            for _ in 0..extra_cols {
                extras.push(mb.add_integer(0, 10).expect("extra"));
            }
            mb.add_linear_domain(
                vec![(x0, 1), (x1, 1)],
                domain::Range::Between(domain::Between::new(1, 200).expect("between")),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
            for &ex in &extras {
                mb.add_linear_domain(
                    vec![(ex, 1), (x1, 1)],
                    domain::Range::AtLeast(1),
                    constraint::Origin::Model(constraint::Tag::new(1)),
                )
                .expect("extra_row");
            }
            let mut obj_terms = vec![(x0, 2), (x1, 1)];
            for &ex in &extras {
                obj_terms.push((ex, 1));
            }
            mb.add_level(
                objective::Sense::Minimize,
                obj_terms,
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = mb.build().expect("prob");

            let lp_pol = policy::LpBridgePolicy::default();
            let mut lp = session::LpSession::from_problem(&prob, lp_pol).expect("lp");
            let req =
                session::LpRequest::from_policy(&lp_pol).with_reduced_costs(policy::Switch::On);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

            // Tighten column bound (x0 <= 0) and restrict linear row 0 (<= 50), simulating an
            // active worker node before compaction.
            let _ = lp
                .tighten_column(x0, domain::Side::Upper, 0)
                .expect("tighten_lo");
            let _ = lp
                .restrict_linear_row(0, domain::Side::Upper, 50)
                .expect("restrict");
            let old_trail_mark = lp.mark();

            // Append surviving Global + NodeLocal cuts with distinct RowRefs.
            let mut surviving_ids = Vec::with_capacity(n_surviving);
            let mut expected_refs = Vec::with_capacity(n_surviving);
            for k in 0..n_surviving {
                let terms = [(x0, 1_i64), (x1, 1)];
                let rhs = domain::Range::AtLeast(4 + i64::try_from(k).expect("k"));
                let dyn_id = if k == 0 {
                    lp.append_global_integer_row(&terms, rhs).expect("global")
                } else {
                    lp.append_integer_row(&terms, rhs).expect("local")
                };
                let rref = row_origin::RowRef::Pool(row_origin::PoolRef::new(
                    u32::try_from(100 + k).expect("k"),
                ));
                lp.set_dynamic_cut_ref(dyn_id, row_origin::StampedPoolRef::new(rref, 7));
                surviving_ids.push(dyn_id);
                expected_refs.push(Some(rref));
            }

            // Solve before adding/deactivating unrepresentable cut to populate basis/reduced costs,
            // then capture a basis hold so pending copy debt is non-zero before compaction.
            let pre = lp.solve(req, None, &mut clk).expect("pre_solve");
            assert!(matches!(pre, session::LpOutcome::Optimal { .. }));
            assert!(lp.last_reduced_costs().is_some());
            let _hold = lp.hold();

            // Add a representable interior node-local cut + an unrepresentable cut.
            let rep_cut = lp
                .append_integer_row(&[(x0, 1), (x1, 2)], domain::Range::AtLeast(5))
                .expect("rep");
            let big_terms = [(x0, 1_i64 << 20), (x1, 1)];
            let unrep_cut = lp
                .append_integer_row(&big_terms, domain::Range::AtMost(1_i64 << 30))
                .expect("unrep");

            // Mixed batch deactivation triggers compaction: resets bounds to LoweredModel while
            // preserving surviving cuts and pool RowRefs.
            let spent_before_compact = clk.spent_sub_ticks();
            let mixed = lp
                .deactivate_dynamic_cuts(&[rep_cut, unrep_cut])
                .expect("mixed deactivation must compact cleanly");
            let compacted = session::DeactivateOutcome::Compacted {
                surviving: n_surviving,
            };
            assert_eq!(mixed, compacted);
            assert_eq!(lp.dynamic_cut_count(), n_surviving);
            assert_eq!(lp.active_dynamic_cut_refs(), expected_refs);
            assert!(
                lp.active_dynamic_cut_rows()
                    .iter()
                    .all(|row| row.stamped.is_some_and(|stamped| stamped.generation == 7))
            );
            assert!(lp.last_reduced_costs().is_none());
            assert!(lp.undo(old_trail_mark).is_err());

            // LoweredModel bounds restored so sibling branch `x0 <= 1` never fails with Widens.
            let b_x0 = lp.column_bounds(x0).expect("x0_bounds");
            assert_eq!(
                (b_x0.lower(), b_x0.upper()),
                (0, 1_i64 << 40),
                "extra_cols={extra_cols} n_surviving={n_surviving}"
            );
            let b_r0 = lp.linear_row_bounds(0).expect("r0_bounds");
            assert_eq!(
                b_r0.upper(),
                200,
                "extra_cols={extra_cols} n_surviving={n_surviving}"
            );
            let _ = lp
                .tighten_column(x0, domain::Side::Upper, 1)
                .expect("sibling upper=1 must succeed after compaction reset");
            let _ = lp
                .tighten_column(x0, domain::Side::Lower, 1)
                .expect("sibling lower=1 must succeed");

            // Also verify deactivate_dynamic_cuts_since on an unrepresentable cut after mark.
            let mark_before_unrep2 = lp.dynamic_cut_mark();
            let unrep_2 = lp
                .append_integer_row(&big_terms, domain::Range::AtMost(1_i64 << 30))
                .expect("unrep_2");
            assert_ne!(Some(unrep_2), surviving_ids.first().copied());
            let since = lp
                .deactivate_dynamic_cuts_since(mark_before_unrep2)
                .expect("since deactivation must compact cleanly");
            assert_eq!(since, compacted);
            assert_eq!(lp.dynamic_cut_count(), n_surviving);
            assert_eq!(lp.active_dynamic_cut_refs(), expected_refs);
            assert_eq!(lp.column_bounds(x0).expect("x0_b2").upper(), 1_i64 << 40);
            assert_eq!(lp.linear_row_bounds(0).expect("r0_b2").upper(), 200);

            // Re-apply node bound and solve; check dynamic_row_statuses + DetClock accounting.
            let _ = lp
                .tighten_column(x0, domain::Side::Lower, 3)
                .expect("reapply x0 >= 3");
            let post = lp.solve(req, None, &mut clk).expect("post_solve");
            assert_eq!(lp.dynamic_row_statuses().len(), n_surviving);
            let spent_after_solve = clk.spent_sub_ticks();
            assert!(
                spent_after_solve > spent_before_compact,
                "compaction + solve must advance DetClock"
            );
            let bound_val = match post {
                session::LpOutcome::Optimal { safe_bound, .. } => safe_bound
                    .expect("safe_bound")
                    .value()
                    .floor()
                    .expect("floor"),
                other => panic!("expected Optimal post-compaction, got {other:?}"),
            };
            assert!(
                bound_val >= 7,
                "post bound {bound_val} violated x0 >= 3 and surviving cuts"
            );
            (bound_val, spent_after_solve)
        };

        let first = run_case();
        let second = run_case();
        assert_eq!(first, second, "compaction path must be bit-deterministic");
    }
}

#[test]
fn basic_mip_columns_matches_optimal_tableau_across_width_ladder() {
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::{clock, domain};

    for cols in [4_usize, 16, 64] {
        let mut mb = builder::Builder::new();
        let mut vars = Vec::with_capacity(cols);
        for _ in 0..cols {
            vars.push(
                mb.add_column(
                    column::Column::bounded(0, 10, column::Integrality::Integer).unwrap(),
                )
                .unwrap(),
            );
        }
        let t0: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1)))
            .collect();
        let t1: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(cols - i).unwrap_or(1)))
            .collect();
        mb.add_linear_domain(
            t0,
            domain::Range::AtLeast(10),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            t1,
            domain::Range::AtMost(25),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from((i % 5) + 1).unwrap_or(1)))
            .collect();
        mb.add_level(
            objective::Sense::Minimize,
            obj,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let req = session::LpRequest::from_policy(&lp_pol);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        assert!(matches!(
            lp.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));

        assert_eq!(lp.basic_row_count(), 2);
        let mut expected: Vec<u32> = lp
            .tableau(&prob)
            .unwrap()
            .col_statuses()
            .iter()
            .enumerate()
            .filter(|&(_, &st)| st == Some(crate::lp_bridge::basis::BasisStatus::Basic))
            .map(|(i, _)| u32::try_from(i).unwrap())
            .collect();
        expected.sort_unstable();
        let mut got: Vec<u32> = lp.basic_mip_columns().map(|c| c.get()).collect();
        got.sort_unstable();
        assert_eq!(got, expected, "cols={cols}");
    }
}

#[test]
fn exact_primal_vertex_matches_bounds_and_equations_across_width_ladder() {
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::{clock, domain};
    use milp_exact::{linear, number};

    for cols in [4_usize, 16, 64] {
        let mut mb = builder::Builder::new();
        let int_v = mb.add_binary().unwrap();
        let mut cont_vars = Vec::with_capacity(cols);
        for _ in 0..cols {
            cont_vars.push(
                mb.add_column(
                    column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                )
                .unwrap(),
            );
        }
        let mut t0 = vec![(int_v, 3_i64)];
        for (i, &c) in cont_vars.iter().enumerate() {
            t0.push((c, i64::try_from((i % 4) + 1).unwrap_or(1)));
        }
        mb.add_linear_domain(
            t0.clone(),
            domain::Range::AtLeast(15),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let mut t1 = vec![(int_v, 1_i64)];
        for (i, &c) in cont_vars.iter().enumerate() {
            t1.push((c, i64::try_from(((i + 2) % 3) + 1).unwrap_or(1)));
        }
        mb.add_linear_domain(
            t1.clone(),
            domain::Range::AtMost(20),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        let obj: Vec<_> = cont_vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from((i % 5) + 1).unwrap_or(1)))
            .collect();
        mb.add_level(
            objective::Sense::Minimize,
            obj,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let req = session::LpRequest::from_policy(&lp_pol);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        assert!(matches!(
            lp.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));

        let vertex = lp
            .exact_primal_vertex(&km, linear::Limit::Steps(20_000), None, &mut clk)
            .unwrap();
        assert_eq!(vertex.len(), 1 + cols);

        let act0: number::Rational = t0
            .iter()
            .map(|&(c, a)| vertex.get(c.slot()).unwrap() * &number::Rational::from(i128::from(a)))
            .fold(number::Rational::zero(), |acc, x| acc + x);
        assert!(act0 >= number::Rational::from(15_i128), "cols={cols}");
        let act1: number::Rational = t1
            .iter()
            .map(|&(c, a)| vertex.get(c.slot()).unwrap() * &number::Rational::from(i128::from(a)))
            .fold(number::Rational::zero(), |acc, x| acc + x);
        assert!(act1 <= number::Rational::from(20_i128), "cols={cols}");
    }
}

#[test]
fn node_lp_fast_probe_and_basis_epoch_carry_continuity() {
    for depth in [1_usize, 4, 16] {
        let blocks = depth.saturating_add(6);
        let mut mb = builder::Builder::new();
        let z = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let mut xs = Vec::with_capacity(blocks);
        let mut obj_terms = vec![(z, 1_i64)];
        for b in 0..blocks {
            let x = mb
                .add_column(
                    column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                )
                .unwrap();
            let y = mb
                .add_column(
                    column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                )
                .unwrap();
            mb.add_linear_domain(
                vec![(x, 2), (y, 1)],
                domain::Range::AtLeast(2),
                constraint::Origin::Model(constraint::Tag::new(u32::try_from(b).unwrap_or(0))),
            )
            .unwrap();
            obj_terms.push((x, 1));
            obj_terms.push((y, 3));
            xs.push(x);
        }
        mb.add_level(
            objective::Sense::Minimize,
            obj_terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let req = session::LpRequest::from_policy(&lp_pol);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        assert!(matches!(
            lp.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        let root_basis = lp.capture_basis(basis::CaptureWeights::Include);
        assert!(lp.has_loaded_basis());

        // Simulate plunging `depth` steps along tight bounds (`x_d >= 1`).
        for d in 0..depth {
            let Some(&x_d) = xs.get(d) else {
                break;
            };
            let _ = lp.tighten_column(x_d, domain::Side::Lower, 1).unwrap();
        }
        let depth_mark = lp.mark();
        let depth_hold = lp.hold();

        // 1. Zero-pivot warm solve preserves basis epoch and keeps `loaded_basis`.
        let epoch_0 = lp.basis_epoch();
        let _ = lp.tighten_column(z, domain::Side::Upper, 5).unwrap();
        assert!(matches!(
            lp.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        assert_eq!(lp.last_solve_pivots(), 0, "depth={depth}");
        assert_eq!(lp.basis_epoch(), epoch_0, "depth={depth}");
        assert!(lp.has_loaded_basis(), "depth={depth}");
        lp.undo(depth_mark).unwrap();

        // 2. Single dual pivot warm probe succeeds cleanly, preserves basis epoch, and marks
        //    cached alignment diverged until a fresh snapshot/load.
        let Some(&x_one) = xs.get(depth) else {
            panic!("missing block at index {depth}");
        };
        let _ = lp.tighten_column(x_one, domain::Side::Upper, 0).unwrap();
        assert!(matches!(
            lp.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        assert_eq!(lp.last_solve_pivots(), 1, "depth={depth}");
        assert_eq!(lp.basis_epoch(), epoch_0, "depth={depth}");
        assert!(!lp.has_loaded_basis(), "depth={depth}");
        lp.undo(depth_mark).unwrap();
        lp.resume(&depth_hold).unwrap();
        assert!(lp.has_loaded_basis(), "depth={depth}");

        // 3. Multi-pivot warm re-solve (>= 5 pivots) reaches optimality cleanly while keeping
        //    basis epoch stable, and subsequent `load_basis` restores parent rather than eliding.
        for offset in 0..5_usize {
            if let Some(&x_b) = xs.get(depth.saturating_add(offset)) {
                let _ = lp.tighten_column(x_b, domain::Side::Upper, 0).unwrap();
            }
        }
        assert!(matches!(
            lp.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        assert!(lp.last_solve_pivots() >= 5, "depth={depth}");
        assert_eq!(lp.basis_epoch(), epoch_0, "depth={depth}");
        assert!(!lp.has_loaded_basis(), "depth={depth}");
        lp.undo(depth_mark).unwrap();
        lp.resume(&depth_hold).unwrap();

        // 4. Direct bound contradiction (`Tightened::Empty`) reports emptiness without LU
        //    refactors/pivots, and nested mark/undo unwinds preserve outer domain bounds cleanly.
        let factors_before = lp.counters().touched.linear.factor;
        let pivots_before = lp.counters().pivots;
        assert_eq!(
            lp.tighten_column(z, domain::Side::Upper, 1).unwrap(),
            milp_simplex::bound::Tightened::Applied
        );
        let outer_mark = lp.mark();
        assert_eq!(
            lp.tighten_column(z, domain::Side::Lower, 2).unwrap(),
            milp_simplex::bound::Tightened::Empty
        );
        let inner_mark = lp.mark();
        lp.undo(inner_mark).unwrap();
        assert_eq!(lp.column_bounds(z).unwrap().upper(), 1);
        assert_eq!(lp.column_bounds(z).unwrap().lower(), 0);
        assert_eq!(
            lp.counters().touched.linear.factor,
            factors_before,
            "depth={depth}"
        );
        assert_eq!(lp.counters().pivots, pivots_before, "depth={depth}");
        lp.undo(outer_mark).unwrap();
        lp.undo(depth_mark).unwrap();

        // 5. Cut insertion invalidates `loaded_basis` and advances `structure_epoch`.
        lp.load_basis_or_adapt(&root_basis).unwrap();
        assert!(lp.has_loaded_basis());
        let struct_before = lp.structure_epoch();
        let _ = lp
            .append_integer_row(&[(z, 1)], domain::Range::AtLeast(1))
            .unwrap();
        assert!(lp.structure_epoch() > struct_before, "depth={depth}");
        assert!(!lp.has_loaded_basis(), "depth={depth}");
    }
}
