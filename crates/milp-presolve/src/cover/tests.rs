use milp_core::problem::{builder, constraint, objective};
use milp_core::{check, clock, domain, space};
use milp_exact::number;
use milp_model::kernel;
use milp_model::policy;

use crate::{cover, emit, postsolve, record, replay, working};

#[test]
fn probe_cost_declines_units_projected_past_the_frame_budget() {
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let mut cost = cover::ProbeCost::default();
    assert!(cost.fits(1_000_000, &clk));
    cost.record(10);
    cost.record(30);
    // No budget frame open: nothing to project against.
    assert!(cost.fits(1_000_000, &clk));
    for remaining in [20_u64, 200, 2_000] {
        let mut frame = clk.push_frame_sub_ticks(remaining);
        let per_probe = 20_usize;
        let max_fit = usize::try_from(remaining).unwrap() / per_probe;
        assert!(cost.fits(max_fit, frame.clock_mut()));
        assert!(!cost.fits(max_fit + 1, frame.clock_mut()));
        let _ = frame.finish();
    }
}

#[test]
fn compute_cover_margins_uses_weakest_len_minus_k_bound_not_kth() {
    // Reproduce the 4-switch K=3 case for `x_95 - x_43 <= -1` (super::margins::SideGoal::AtMost(-1)):
    // When `y_s == 0`, switches 0..2 enforce (x_43 <= 17, x_95 >= 5) and switches 2..4 enforce
    // (x_43 <= 6, x_95 >= 10). Since at most K=3 switches equal 1, at least 1 switch MUST
    // equal 0; the adversary sets switches 1,2,3 to 1 and only switch 0 to 0, giving
    // min(x_95) = 5 and max(x_43) = 17 -> reachable min(x_95 - x_43) = -12 <= -1 (FEASIBLE).
    let mut mb = builder::Builder::new();
    let x43 = mb.add_integer(0, 17).unwrap();
    let x95 = mb.add_integer(0, 20).unwrap();
    let tag = constraint::Tag::new(0);
    mb.add_linear_domain(
        vec![(x43, -1), (x95, 1)],
        domain::Range::AtMost(-1),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x43, 1), (x95, -1)],
        domain::Range::AtLeast(1),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x43, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();

    let active_switches = vec![(0, 10, 0), (1, 11, 0), (2, 12, 0), (3, 13, 0)];
    let make_map = |x43_hi: i64, x95_lo: i64| -> super::SortedBounds {
        super::sorted_bounds_from_iter([(0, (0, x43_hi)), (1, (x95_lo, 20))])
    };
    let off_maps = vec![
        make_map(17, 5),
        make_map(17, 5),
        make_map(6, 10),
        make_map(6, 10),
    ];
    let on_maps = vec![Vec::new(); 4];
    let table = super::margins::CoverSwitchTable {
        budget_k: 3,
        active_switches: &active_switches,
        off_maps: &off_maps,
        on_maps: &on_maps,
        cover_source: None,
    };

    let at_most = super::margins::compute_cover_margins(
        &ws,
        ws.form.rows.first().unwrap(),
        &table,
        None,
        super::margins::SideGoal::AtMost(-1),
    )
    .expect("summary");
    assert_eq!(at_most.overall_reachable, -12);
    assert!(at_most.overall_reachable <= -1);

    // Symmetric AtLeast case: `-x_95 + x_43 >= 1`: adversary makes x_95 - x_43 >= -12 <=>
    // -x_95 + x_43 <= 12 >= 1 (also FEASIBLE, NOT refuted!).
    let at_least = super::margins::compute_cover_margins(
        &ws,
        ws.form.rows.get(1).unwrap(),
        &table,
        None,
        super::margins::SideGoal::AtLeast(1),
    )
    .expect("rev summary");
    assert_eq!(at_least.overall_reachable, 12);
    assert!(at_least.overall_reachable >= 1);
}

#[test]
fn exactly_one_disjunctive_bounds_parametric_and_replay_sound() {
    for k in [3_usize, 4, 5] {
        for use_linear_eq in [false, true] {
            for use_exactly_one in [true, false] {
                if use_linear_eq && !use_exactly_one {
                    continue;
                }
                let mut mb = builder::Builder::new();
                let tag = constraint::Tag::new(0);
                let mut ys = Vec::with_capacity(k);
                for _ in 0..k {
                    ys.push(mb.add_binary().unwrap());
                }
                let z = mb.add_integer(0, 100).unwrap();
                let partial_z = mb.add_integer(0, 100).unwrap();

                if use_linear_eq {
                    // `-y0 + y1 + ... + y_{k-1} == 0` -> `(1 - y0) + sum_{s>=1} y_s == 1`.
                    let terms: Vec<_> = ys
                        .iter()
                        .enumerate()
                        .map(|(i, &y)| (y, if i == 0 { -1_i64 } else { 1_i64 }))
                        .collect();
                    mb.add_linear_domain(
                        terms,
                        domain::Range::Equal(0),
                        constraint::Origin::Model(tag),
                    )
                    .unwrap();
                } else {
                    let sense = if use_exactly_one {
                        constraint::CardinalitySense::Equal
                    } else {
                        constraint::CardinalitySense::AtMost
                    };
                    mb.add_cardinality(ys.clone(), sense, 1, constraint::Origin::Model(tag))
                        .unwrap();
                }

                // Each active branch constrains `z`:
                // branch s: z >= 10 + s and z <= 80 - s -> global intersection [10, 80].
                // `partial_z` is only tightened on switches 1..k, leaving switch 0 untightened.
                for (s, &y) in ys.iter().enumerate() {
                    let lo_s = 10_i64 + i64::try_from(s).unwrap();
                    let hi_s = 80_i64 - i64::try_from(s).unwrap();
                    let trig_is_zero = use_linear_eq && s == 0;
                    if trig_is_zero {
                        // Active when y == 0: z + lo_s * y >= lo_s; z - (100 - hi_s) * y <= hi_s.
                        mb.add_linear_domain(
                            vec![(z, 1), (y, lo_s)],
                            domain::Range::AtLeast(lo_s),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                        mb.add_linear_domain(
                            vec![(z, 1), (y, -(100 - hi_s))],
                            domain::Range::AtMost(hi_s),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                    } else {
                        mb.add_linear_domain(
                            vec![(z, 1), (y, -lo_s)],
                            domain::Range::AtLeast(0),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                        mb.add_linear_domain(
                            vec![(z, 1), (y, 100 - hi_s)],
                            domain::Range::AtMost(100),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                        if s > 0 {
                            mb.add_linear_domain(
                                vec![(partial_z, 1), (y, -25)],
                                domain::Range::AtLeast(0),
                                constraint::Origin::Model(tag),
                            )
                            .unwrap();
                        }
                    }
                }

                mb.add_level(
                    objective::Sense::Minimize,
                    vec![(z, 1), (partial_z, 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
                let prob = mb.build().unwrap();
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
                let imp = kernel::structure::ImplicationTable::new();
                let groups = cover::extract::extract_covering_groups(&ws, &mut clk);
                assert_eq!(groups.len(), 1);
                let expected_sense = if use_exactly_one {
                    cover::GroupSense::ExactlyOne
                } else {
                    cover::GroupSense::AtMost
                };
                assert_eq!(groups.first().map(|g| g.sense), Some(expected_sense));

                let mut cost = cover::ProbeCost::default();
                let progressed = cover::refute::run_cardinality_covering_refutations(
                    &mut ws,
                    &imp,
                    &groups,
                    &mut cost,
                    policy::Switch::On,
                    None,
                    &mut clk,
                )
                .unwrap();

                let z_box = *ws.cols.boxes.get(z.slot()).unwrap();
                let p_box = *ws.cols.boxes.get(partial_z.slot()).unwrap();
                if use_exactly_one {
                    assert!(progressed, "k={k} linear={use_linear_eq}");
                    assert_eq!((z_box.lower(), z_box.upper()), (10, 80));
                    assert_eq!((p_box.lower(), p_box.upper()), (0, 100));
                    let mut rclk = clock::DetClock::new(
                        clock::WorkerId::MAIN,
                        clock::FamilyWeights::uniform(),
                    );
                    let rep = replay::verify_replay(&prob, &ws.log.records, None, &mut rclk)
                        .expect("replay verify");
                    assert_eq!(rep.records_checked, ws.log.records.len());
                } else {
                    assert!(!progressed);
                    assert_eq!((z_box.lower(), z_box.upper()), (0, 100));
                }
            }
        }
    }
}

#[test]
fn exactly_one_sole_survivor_and_all_infeasible_parametric() {
    for k in [3_usize, 4, 5] {
        for survive_idx in [None, Some(0), Some(k - 1)] {
            let mut mb = builder::Builder::new();
            let tag = constraint::Tag::new(0);
            let mut ys = Vec::with_capacity(k);
            for _ in 0..k {
                ys.push(mb.add_binary().unwrap());
            }
            let conflict_z = mb.add_integer(0, 10).unwrap();
            let payload_z = mb.add_integer(0, 100).unwrap();

            mb.add_cardinality(
                ys.clone(),
                constraint::CardinalitySense::Equal,
                1,
                constraint::Origin::Model(tag),
            )
            .unwrap();

            for (s, &y) in ys.iter().enumerate() {
                if survive_idx == Some(s) {
                    // Sole survivor sets payload_z in [17, 42].
                    mb.add_linear_domain(
                        vec![(payload_z, 1), (y, -17)],
                        domain::Range::AtLeast(0),
                        constraint::Origin::Model(tag),
                    )
                    .unwrap();
                    mb.add_linear_domain(
                        vec![(payload_z, 1), (y, 58)],
                        domain::Range::AtMost(100),
                        constraint::Origin::Model(tag),
                    )
                    .unwrap();
                } else {
                    // When y == 1: conflict_z >= 6 and conflict_z <= 3 -> infeasible.
                    mb.add_linear_domain(
                        vec![(conflict_z, 1), (y, -6)],
                        domain::Range::AtLeast(0),
                        constraint::Origin::Model(tag),
                    )
                    .unwrap();
                    mb.add_linear_domain(
                        vec![(conflict_z, 1), (y, 7)],
                        domain::Range::AtMost(10),
                        constraint::Origin::Model(tag),
                    )
                    .unwrap();
                }
            }

            mb.add_level(
                objective::Sense::Minimize,
                vec![(payload_z, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
            let imp = kernel::structure::ImplicationTable::new();
            let groups = cover::extract::extract_covering_groups(&ws, &mut clk);
            assert_eq!(groups.len(), 1);
            assert_eq!(
                groups.first().map(|g| g.sense),
                Some(cover::GroupSense::ExactlyOne)
            );

            let mut cost = cover::ProbeCost::default();
            let res = cover::refute::run_cardinality_covering_refutations(
                &mut ws,
                &imp,
                &groups,
                &mut cost,
                policy::Switch::On,
                None,
                &mut clk,
            );

            let mut rclk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            if let Some(winner) = survive_idx {
                assert!(res.unwrap());
                for (s, &y) in ys.iter().enumerate() {
                    assert_eq!(
                        ws.fixed_value(u32::try_from(y.slot()).unwrap()),
                        Some(i64::from(s == winner))
                    );
                }
                let pz = *ws.cols.boxes.get(payload_z.slot()).unwrap();
                assert_eq!((pz.lower(), pz.upper()), (17, 42));
                let rep = replay::verify_replay(&prob, &ws.log.records, None, &mut rclk)
                    .expect("sole survivor replay");
                assert_eq!(rep.records_checked, ws.log.records.len());
            } else {
                let err = res.expect_err("all switches infeasible must refute ExactlyOne");
                assert!(matches!(
                    err,
                    record::Contradiction::ProbeBothInfeasible { .. }
                        | record::Contradiction::DisjunctiveCover {
                            budget_k: 1,
                            reachable_bound: 0,
                            ..
                        }
                ));
                let rep = replay::verify_replay(&prob, &ws.log.records, Some(&err), &mut rclk)
                    .expect("all-infeasible replay");
                assert!(rep.contradiction_confirmed);

                // Also exercise the direct `active_switches.is_empty()` `DisjunctiveCover` branch.
                let mut clk2 =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let mut ws2 = working::Working::from_problem(&prob, None, &mut clk2).unwrap();
                let groups2 = cover::extract::extract_covering_groups(&ws2, &mut clk2);
                for &y in &ys {
                    let _ = ws2.fix_column(
                        u32::try_from(y.slot()).unwrap(),
                        0,
                        record::Fixing::Probed,
                        None,
                    );
                }
                let mut cost2 = cover::ProbeCost::default();
                let err2 = cover::refute::run_cardinality_covering_refutations(
                    &mut ws2,
                    &imp,
                    &groups2,
                    &mut cost2,
                    policy::Switch::On,
                    None,
                    &mut clk2,
                )
                .expect_err("all switches fixed off must emit DisjunctiveCover");
                assert!(matches!(
                    err2,
                    record::Contradiction::DisjunctiveCover {
                        budget_k: 1,
                        reachable_bound: 0,
                        ..
                    }
                ));
                let mut rclk2 =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let rep2 = replay::verify_replay(&prob, &ws2.log.records, Some(&err2), &mut rclk2)
                    .expect("direct DisjunctiveCover replay");
                assert!(rep2.contradiction_confirmed);
            }
        }
    }
}

#[test]
fn exactly_one_does_not_misclassify_prefixed_one_or_incomplete_budget() {
    // Case 1: y0 is forced to 1 (y0 = 0 infeasible), so remaining switches have budget 0
    // and must NOT be treated as an infeasible ExactlyOne when active_switches is empty.
    let mut mb = builder::Builder::new();
    let tag = constraint::Tag::new(0);
    let y0 = mb.add_binary().unwrap();
    let y1 = mb.add_binary().unwrap();
    let y2 = mb.add_binary().unwrap();
    let aux = mb.add_integer(0, 10).unwrap();
    mb.add_cardinality(
        [y0, y1, y2],
        constraint::CardinalitySense::Equal,
        1,
        constraint::Origin::Model(tag),
    )
    .unwrap();
    // Force y0 = 0 infeasible: aux >= 6 - 6*y0 and aux <= 3 + 7*y0.
    mb.add_linear_domain(
        vec![(aux, 1), (y0, 6)],
        domain::Range::AtLeast(6),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(aux, 1), (y0, -7)],
        domain::Range::AtMost(3),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(y0, 1), (y1, 1), (y2, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
    let imp = kernel::structure::ImplicationTable::new();
    let groups = cover::extract::extract_covering_groups(&ws, &mut clk);
    let mut cost = cover::ProbeCost::default();
    let progressed = cover::refute::run_cardinality_covering_refutations(
        &mut ws,
        &imp,
        &groups,
        &mut cost,
        policy::Switch::On,
        None,
        &mut clk,
    )
    .expect("forced y0 = 1 must stay feasible");
    assert!(progressed);
    assert_eq!(ws.fixed_value(u32::try_from(y0.slot()).unwrap()), Some(1));
    assert_eq!(ws.fixed_value(u32::try_from(y1.slot()).unwrap()), Some(0));
    assert_eq!(ws.fixed_value(u32::try_from(y2.slot()).unwrap()), Some(0));

    // Case 2: tight budget abandons mid-group (`!complete`) -> must NOT falsely refute.
    let mut clk_tight =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let mut ws_tight = working::Working::from_problem(&prob, None, &mut clk_tight).unwrap();
    let mut cost_tight = cover::ProbeCost::default();
    cost_tight.record(100);
    let mut frame = clk_tight.push_frame_sub_ticks(150);
    let res = cover::refute::run_cardinality_covering_refutations(
        &mut ws_tight,
        &imp,
        &groups,
        &mut cost_tight,
        policy::Switch::On,
        None,
        frame.clock_mut(),
    )
    .expect("tight budget must skip cleanly");
    let _ = frame.finish();
    assert!(!res);
}

#[test]
fn at_least_cardinality_and_linear_complemented_covering_parametric_and_replay_sound() {
    #[derive(Clone, Copy)]
    enum Variant {
        NativeCard,
        LinearAtLeast,
        LinearMixedSign,
        LinearRangedLooseUpper,
    }

    for k in [3_usize, 4, 5] {
        for variant in [
            Variant::NativeCard,
            Variant::LinearAtLeast,
            Variant::LinearMixedSign,
            Variant::LinearRangedLooseUpper,
        ] {
            let mut mb = builder::Builder::new();
            let tag = constraint::Tag::new(0);
            let n_vars = k + 1;
            let mut xs = Vec::with_capacity(n_vars);
            for _ in 0..n_vars {
                xs.push(mb.add_binary().unwrap());
            }

            // `n_vars = k + 1` binaries with `rhs = k - 1` => complemented `budget_k = 2` (`<= 2`):
            // `sum_{s=0..n_vars} y_s <= 2` where `y_s == 1` iff `x_s == trig_s`.
            // With `budget_k = 2`, fixing any single switch never forces another switch in
            // `SwitchProber`, so forcing `y_0 == 1` exercises `evaluate_cover_side` directly.
            let mixed_flipped = matches!(variant, Variant::LinearMixedSign);
            match variant {
                Variant::NativeCard => {
                    mb.add_cardinality(
                        xs.clone(),
                        constraint::CardinalitySense::AtLeast,
                        u32::try_from(k - 1).unwrap(),
                        constraint::Origin::Model(tag),
                    )
                    .unwrap();
                }
                Variant::LinearAtLeast => {
                    let terms: Vec<_> = xs.iter().map(|&x| (x, 1_i64)).collect();
                    mb.add_linear_domain(
                        terms,
                        domain::Range::AtLeast(i64::try_from(k - 1).unwrap()),
                        constraint::Origin::Model(tag),
                    )
                    .unwrap();
                }
                Variant::LinearMixedSign => {
                    let terms: Vec<_> = xs
                        .iter()
                        .enumerate()
                        .map(|(i, &x)| (x, if i == 1 { -1_i64 } else { 1_i64 }))
                        .collect();
                    mb.add_linear_domain(
                        terms,
                        domain::Range::AtLeast(i64::try_from(k - 2).unwrap()),
                        constraint::Origin::Model(tag),
                    )
                    .unwrap();
                }
                Variant::LinearRangedLooseUpper => {
                    let terms: Vec<_> = xs.iter().map(|&x| (x, 1_i64)).collect();
                    mb.add_linear_domain(
                        terms,
                        domain::Range::Between(
                            domain::Between::new(
                                i64::try_from(k - 1).unwrap(),
                                i64::try_from(n_vars + 2).unwrap(),
                            )
                            .unwrap(),
                        ),
                        constraint::Origin::Model(tag),
                    )
                    .unwrap();
                }
            }

            // Couple `x_s` to `zs`:
            // `y_0 == 0` -> `z_0 >= 10` (`on`: `z_0 >= 0`, delta = 10);
            // `y_s == 0` (`s >= 1`) -> `z_s >= 10` (`on`: `z_s >= 4`, delta = 6).
            // With `sum zs <= 10*(k - 1) + 7`:
            // - If `y_0 == 0`, top-2 deltas among `s >= 1` give `6 + 6 = 12`, so min reachable
            //   sum is `10*(k + 1) - 12 = 10*(k - 1) + 8 > 10*(k - 1) + 7` -> forces `y_0 == 1`.
            // - With `y_0 == 1` and `y_1 == 1`, sum is `10*(k - 1) + 4 <= 10*(k - 1) + 7`.
            let mut zs = Vec::with_capacity(n_vars);
            let mut sum_terms = Vec::with_capacity(n_vars);
            for (s, &x) in xs.iter().enumerate() {
                let zs_col = mb.add_integer(0, 10).unwrap();
                zs.push(zs_col);
                sum_terms.push((zs_col, 1_i64));
                let off_is_one = !(mixed_flipped && s == 1);
                let on_floor = if s == 0 { 0_i64 } else { 4_i64 };
                if off_is_one {
                    mb.add_linear_domain(
                        vec![(zs_col, 1), (x, -(10 - on_floor))],
                        domain::Range::AtLeast(on_floor),
                        constraint::Origin::Model(tag),
                    )
                    .unwrap();
                } else {
                    mb.add_linear_domain(
                        vec![(zs_col, 1), (x, 10 - on_floor)],
                        domain::Range::AtLeast(10),
                        constraint::Origin::Model(tag),
                    )
                    .unwrap();
                }
            }
            mb.add_linear_domain(
                sum_terms,
                domain::Range::AtMost(i64::try_from(10 * (k - 1) + 7).unwrap()),
                constraint::Origin::Model(tag),
            )
            .unwrap();

            let obj_terms: Vec<_> = xs.iter().map(|&x| (x, 1_i64)).collect();
            mb.add_level(
                objective::Sense::Minimize,
                obj_terms,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();

            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
            let imp = kernel::structure::ImplicationTable::new();
            let groups = cover::extract::extract_covering_groups(&ws, &mut clk);
            assert_eq!(groups.len(), 1);
            let g = groups.first().unwrap();
            assert_eq!(g.budget_k, 2);
            assert_eq!(g.sense, cover::GroupSense::AtMost);
            for (i, &(_, trig)) in g.literals.iter().enumerate() {
                let expected_trig = i64::from(mixed_flipped && i == 1);
                assert_eq!(trig, expected_trig);
            }

            let mut cost = cover::ProbeCost::default();
            let progressed = cover::refute::run_cardinality_covering_refutations(
                &mut ws,
                &imp,
                &groups,
                &mut cost,
                policy::Switch::On,
                None,
                &mut clk,
            )
            .unwrap();
            let x0 = *xs.first().unwrap();
            assert!(progressed);
            assert_eq!(ws.fixed_value(u32::try_from(x0.slot()).unwrap()), Some(0));

            // Verify replay soundness and Postsolve emission/uncrushing.
            let mut rclk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let rep = replay::verify_replay(&prob, &ws.log.records, None, &mut rclk)
                .expect("replay verify");
            assert_eq!(rep.records_checked, ws.log.records.len());

            let mut eclk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let emitted = emit::emit_reduced(&ws, &prob, None, &mut eclk).expect("emit");
            let fates = emitted.postsolve.column_fates().unwrap();
            let mut red_vals = vec![0_i64; emitted.problem.columns().len()];
            match fates.get(x0.slot()) {
                Some(postsolve::Fate::Fixed { value: 0, .. }) => {}
                Some(postsolve::Fate::Kept(rc)) => {
                    let col = emitted.problem.columns().get(rc.id()).unwrap();
                    assert_eq!((col.bounds().lower(), col.bounds().upper()), (0, 0));
                    if let Some(slot) = red_vals.get_mut(rc.slot()) {
                        *slot = 0;
                    }
                }
                other => panic!("unexpected fate for x0: {other:?}"),
            }
            for (s, (&x_s, &z_s)) in xs.iter().zip(zs.iter()).enumerate().skip(1) {
                let off_val = i64::from(!(mixed_flipped && s == 1));
                let on_val = 1 - off_val;
                // Set `y_1 == 1` (`s == 1` active) and `y_s == 0` for `s >= 2` so `sum x >= k - 1`
                // and `sum zs = 10*(k - 1) + 4 <= 10*(k - 1) + 7`.
                let x_val = if s == 1 { on_val } else { off_val };
                let z_val = if s == 1 { 4 } else { 10 };
                if let Some(postsolve::Fate::Kept(rc)) = fates.get(x_s.slot())
                    && let Some(slot) = red_vals.get_mut(rc.slot())
                {
                    *slot = x_val;
                }
                if let Some(postsolve::Fate::Kept(rc)) = fates.get(z_s.slot())
                    && let Some(slot) = red_vals.get_mut(rc.slot())
                {
                    *slot = z_val;
                }
            }
            if let Some(&z0) = zs.first()
                && let Some(postsolve::Fate::Kept(rc)) = fates.get(z0.slot())
                && let Some(slot) = red_vals.get_mut(rc.slot())
            {
                *slot = 0;
            }
            let red_pt = space::Point::new(red_vals);
            let orig_pt = emitted.postsolve.try_uncrush(&red_pt).expect("uncrush");
            assert_eq!(orig_pt.values().get(x0.slot()).copied(), Some(0));
            let rats: Vec<number::Rational> = orig_pt
                .values()
                .iter()
                .map(|&v| number::Rational::from(v))
                .collect();
            check::check_problem(&prob, &rats, check::CheckMode::Integral).unwrap();
        }
    }
}

#[test]
fn at_least_cardinality_accounts_for_prefixed_ones_and_complemented_budget_k_gt_1() {
    for k in [3_usize, 4, 5] {
        // `x0 + ... + x_{k} >= k - 1` with `x_{k}` pre-fixed to 1 reduces to
        // `x0 + ... + x_{k-1} >= k - 2` => `sum_{i=0..k} (1 - x_i) <= 2`.
        let mut mb = builder::Builder::new();
        let tag = constraint::Tag::new(0);
        let mut xs = Vec::with_capacity(k + 1);
        for _ in 0..=k {
            xs.push(mb.add_binary().unwrap());
        }
        mb.add_cardinality(
            xs.clone(),
            constraint::CardinalitySense::AtLeast,
            u32::try_from(k - 1).unwrap(),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        let x0 = *xs.first().unwrap();
        let xk = *xs.last().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let _ = ws.fix_column(
            u32::try_from(xk.slot()).unwrap(),
            1,
            record::Fixing::Probed,
            None,
        );

        let groups = cover::extract::extract_covering_groups(&ws, &mut clk);
        assert_eq!(groups.len(), 1);
        let g = groups.first().unwrap();
        assert_eq!(g.literals.len(), k);
        assert_eq!(g.budget_k, 2);
        assert_eq!(g.sense, cover::GroupSense::AtMost);
        assert!(g.literals.iter().all(|&(_, trig)| trig == 0));
    }
}

#[test]
fn conditional_linear_at_least_and_ranged_covering_refutation_parametric() {
    for k in [3_usize, 4, 5] {
        for use_ranged in [false, true] {
            let mut mb = builder::Builder::new();
            let tag = constraint::Tag::new(0);
            let trigger = mb.add_binary().unwrap();
            let gate = mb.add_integer(0, 5).unwrap();
            let mut xs = Vec::with_capacity(k);
            let mut zs = Vec::with_capacity(k);
            for _ in 0..k {
                xs.push(mb.add_binary().unwrap());
                zs.push(mb.add_integer(0, 10).unwrap());
            }

            // When `trigger == 1`, `gate == 0` is implied; otherwise `gate in [0, 5]` keeps
            // the row non-binary so unconditional extraction returns `None`.
            mb.add_linear_domain(
                vec![(gate, 1), (trigger, 5)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(tag),
            )
            .unwrap();

            let mut row_terms: Vec<_> = xs.iter().map(|&x| (x, 1_i64)).collect();
            row_terms.push((gate, 1_i64));
            let range = if use_ranged {
                domain::Range::Between(
                    domain::Between::new(
                        i64::try_from(k - 1).unwrap(),
                        i64::try_from(k + 5).unwrap(),
                    )
                    .unwrap(),
                )
            } else {
                domain::Range::AtLeast(i64::try_from(k - 1).unwrap())
            };
            mb.add_linear_domain(row_terms, range, constraint::Origin::Model(tag))
                .unwrap();

            // Under `gate == 0`: `sum_{s=0..k} (1 - x_s) <= 1`, so at least `k - 1` of `x_s`
            // must equal `1`. Each `x_s == 1` forces `z_s >= 10`, contradicting `sum z_s <= 10*(k-1)-1`.
            let mut sum_terms = Vec::with_capacity(k);
            for (&x_s, &z_s) in xs.iter().zip(zs.iter()) {
                mb.add_linear_domain(
                    vec![(z_s, 1), (x_s, -10)],
                    domain::Range::AtLeast(0),
                    constraint::Origin::Model(tag),
                )
                .unwrap();
                sum_terms.push((z_s, 1_i64));
            }
            mb.add_linear_domain(
                sum_terms,
                domain::Range::AtMost(i64::try_from(10 * (k - 1) - 1).unwrap()),
                constraint::Origin::Model(tag),
            )
            .unwrap();

            mb.add_level(
                objective::Sense::Minimize,
                vec![(trigger, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();

            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
            assert!(cover::extract::extract_covering_groups(&ws, &mut clk).is_empty());

            let imp = kernel::structure::ImplicationTable::new();
            let mut eng = crate::disjunctive::SparseBranchEngine::new(&ws, &mut clk);
            let t_slot = u32::try_from(trigger.slot()).unwrap();
            let out = eng.probe_branch(&ws, &imp, t_slot, 1, None, &mut clk);
            let crate::disjunctive::BranchOutcome::Feasible { changes } = out else {
                panic!("expected feasible probe before conditional covering refutation");
            };
            let ref_res = cover::conditional::check_conditional_covering_refutation(
                &ws,
                &mut eng,
                &imp,
                cover::conditional::ProbeRefutationContext {
                    probe_col: t_slot,
                    probe_val: 1,
                    changes: &changes,
                },
                None,
                &mut clk,
            )
            .expect("cond cover ok");
            assert!(
                ref_res.is_some(),
                "expected conditional covering refutation for k={k} use_ranged={use_ranged}"
            );
        }
    }
}

#[test]
fn cover_margins_return_none_on_i128_overflow_instead_of_wrapping_or_saturating() {
    let half_plus_one = i128::MAX / 2 + 1;
    let mut scratch = super::margins::MarginScratch {
        switch_deltas: vec![half_plus_one, half_plus_one],
        ..Default::default()
    };
    assert!(
        super::margins::summarize_cover_margins_into(
            0,
            2,
            super::margins::SideGoal::AtLeast(0),
            &mut scratch,
        )
        .is_none()
    );
    scratch.switch_deltas = vec![10];
    assert!(
        super::margins::summarize_cover_margins_into(
            i128::MAX,
            1,
            super::margins::SideGoal::AtLeast(0),
            &mut scratch,
        )
        .is_none()
    );
    scratch.switch_deltas = vec![10];
    assert!(
        super::margins::summarize_cover_margins_into(
            i128::MIN,
            1,
            super::margins::SideGoal::AtMost(0),
            &mut scratch,
        )
        .is_none()
    );
    assert!(
        super::margins::beneficial_delta(
            i128::MIN,
            i128::MAX,
            super::margins::SideGoal::AtLeast(0),
        )
        .is_none()
    );
}

#[test]
fn extract_covering_groups_preserves_fixed_linear_and_native_cardinality_residuals() {
    let tag = constraint::Tag::new(1);
    let make_clk = || clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

    // 1. Linear row y1 + y2 + y3 + y4 <= 2 with y1 = 1 fixed -> 3-lit group, budget_k = 1.
    {
        let mut mb = builder::Builder::new();
        let ys: Vec<_> = (0..4).map(|_| mb.add_binary().unwrap()).collect();
        mb.add_linear_domain(
            ys.iter().map(|&y| (y, 1_i64)).collect(),
            domain::Range::AtMost(2),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.objective(vec![(ys.first().copied().unwrap(), 1)])
            .unwrap();
        let prob = mb.build().unwrap();
        let mut clk = make_clk();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let _ = ws.fix_column(
            u32::try_from(ys.first().unwrap().slot()).unwrap(),
            1,
            record::Fixing::Probed,
            None,
        );
        let groups = cover::extract::extract_covering_groups(&ws, &mut clk);
        assert_eq!(groups.len(), 1);
        let g = groups.first().unwrap();
        assert_eq!(g.literals.len(), 3);
        assert_eq!(g.budget_k, 1);
        assert_eq!(g.sense, cover::GroupSense::AtMost);
    }

    // 2. Linear row y1 + y2 + y3 == 1 with y1 = 0 fixed -> 2-lit residual ExactlyOne, budget_k = 1.
    {
        let mut mb = builder::Builder::new();
        let ys: Vec<_> = (0..3).map(|_| mb.add_binary().unwrap()).collect();
        mb.add_linear_domain(
            ys.iter().map(|&y| (y, 1_i64)).collect(),
            domain::Range::Equal(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.objective(vec![(ys.first().copied().unwrap(), 1)])
            .unwrap();
        let prob = mb.build().unwrap();
        let mut clk = make_clk();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let _ = ws.fix_column(
            u32::try_from(ys.first().unwrap().slot()).unwrap(),
            0,
            record::Fixing::Probed,
            None,
        );
        let groups = cover::extract::extract_covering_groups(&ws, &mut clk);
        assert_eq!(groups.len(), 1);
        let g = groups.first().unwrap();
        assert_eq!(g.literals.len(), 2);
        assert_eq!(g.budget_k, 1);
        assert_eq!(g.sense, cover::GroupSense::ExactlyOne);
    }

    // 3. Native AtMost y1 + y2 + y3 + y4 <= 2 with y1 = 1 fixed -> 3-lit group, budget_k = 1.
    {
        let mut mb = builder::Builder::new();
        let ys: Vec<_> = (0..4).map(|_| mb.add_binary().unwrap()).collect();
        mb.add_cardinality(
            ys.clone(),
            constraint::CardinalitySense::AtMost,
            2,
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.objective(vec![(ys.first().copied().unwrap(), 1)])
            .unwrap();
        let prob = mb.build().unwrap();
        let mut clk = make_clk();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let _ = ws.fix_column(
            u32::try_from(ys.first().unwrap().slot()).unwrap(),
            1,
            record::Fixing::Probed,
            None,
        );
        let groups = cover::extract::extract_covering_groups(&ws, &mut clk);
        assert_eq!(groups.len(), 1);
        let g = groups.first().unwrap();
        assert_eq!(g.literals.len(), 3);
        assert_eq!(g.budget_k, 1);
        assert_eq!(g.sense, cover::GroupSense::AtMost);
    }

    // 4. Native Equal y1 + y2 + y3 == 2 with y1 = 1 fixed -> 2-lit residual ExactlyOne, budget_k = 1.
    {
        let mut mb = builder::Builder::new();
        let ys: Vec<_> = (0..3).map(|_| mb.add_binary().unwrap()).collect();
        mb.add_cardinality(
            ys.clone(),
            constraint::CardinalitySense::Equal,
            2,
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.objective(vec![(ys.first().copied().unwrap(), 1)])
            .unwrap();
        let prob = mb.build().unwrap();
        let mut clk = make_clk();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let _ = ws.fix_column(
            u32::try_from(ys.first().unwrap().slot()).unwrap(),
            1,
            record::Fixing::Probed,
            None,
        );
        let groups = cover::extract::extract_covering_groups(&ws, &mut clk);
        assert_eq!(groups.len(), 1);
        let g = groups.first().unwrap();
        assert_eq!(g.literals.len(), 2);
        assert_eq!(g.budget_k, 1);
        assert_eq!(g.sense, cover::GroupSense::ExactlyOne);
    }

    // 5. Native AtMost with non-{0,1} fixed member must be rejected.
    {
        let mut mb = builder::Builder::new();
        let ys: Vec<_> = (0..3).map(|_| mb.add_binary().unwrap()).collect();
        let z = mb.add_binary().unwrap();
        let mut cols = ys.clone();
        cols.push(z);
        mb.add_cardinality(
            cols,
            constraint::CardinalitySense::AtMost,
            2,
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.objective(vec![(ys.first().copied().unwrap(), 1)])
            .unwrap();
        let prob = mb.build().unwrap();
        let mut clk = make_clk();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        if let Some(bx) = ws.cols.boxes.get_mut(z.slot()) {
            *bx = domain::Bounds::new(2, 2).unwrap();
        }
        assert!(cover::extract::extract_covering_groups(&ws, &mut clk).is_empty());
    }

    // 6. Native AtLeast y1 + y2 + y3 >= 2 with y1 = 1 fixed -> 2-lit residual, budget_k = 1.
    {
        let mut mb = builder::Builder::new();
        let ys: Vec<_> = (0..3).map(|_| mb.add_binary().unwrap()).collect();
        mb.add_cardinality(
            ys.clone(),
            constraint::CardinalitySense::AtLeast,
            2,
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.objective(vec![(ys.first().copied().unwrap(), 1)])
            .unwrap();
        let prob = mb.build().unwrap();
        let mut clk = make_clk();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let _ = ws.fix_column(
            u32::try_from(ys.first().unwrap().slot()).unwrap(),
            1,
            record::Fixing::Probed,
            None,
        );
        let groups = cover::extract::extract_covering_groups(&ws, &mut clk);
        assert_eq!(groups.len(), 1);
        let g = groups.first().unwrap();
        assert_eq!(g.literals.len(), 2);
        assert_eq!(g.budget_k, 1);
        assert_eq!(g.sense, cover::GroupSense::AtMost);
    }

    // 6b. Native AtLeast y1 + y2 + y3 >= 1 with y1 = 0 fixed -> 2-lit residual, budget_k = 1.
    {
        let mut mb = builder::Builder::new();
        let ys: Vec<_> = (0..3).map(|_| mb.add_binary().unwrap()).collect();
        mb.add_cardinality(
            ys.clone(),
            constraint::CardinalitySense::AtLeast,
            1,
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.objective(vec![(ys.first().copied().unwrap(), 1)])
            .unwrap();
        let prob = mb.build().unwrap();
        let mut clk = make_clk();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let _ = ws.fix_column(
            u32::try_from(ys.first().unwrap().slot()).unwrap(),
            0,
            record::Fixing::Probed,
            None,
        );
        let groups = cover::extract::extract_covering_groups(&ws, &mut clk);
        assert_eq!(groups.len(), 1);
        let g = groups.first().unwrap();
        assert_eq!(g.literals.len(), 2);
        assert_eq!(g.budget_k, 1);
        assert_eq!(g.sense, cover::GroupSense::AtMost);
    }

    // 7. End-to-end replay: both linear covering row and native AtMost cardinality confirm
    // DisjunctiveCover after ColumnFixed decrements budget_k from 3 -> 2.
    for use_native in [false, true] {
        let mut mb = builder::Builder::new();
        let y0 = mb.add_binary().unwrap();
        let ys: Vec<_> = (0..5).map(|_| mb.add_binary().unwrap()).collect();
        let zs: Vec<_> = (0..5).map(|_| mb.add_integer(0, 10).unwrap()).collect();
        let mut all_y = vec![y0];
        all_y.extend_from_slice(&ys);
        if use_native {
            mb.add_cardinality(
                all_y,
                constraint::CardinalitySense::AtMost,
                3,
                constraint::Origin::Model(tag),
            )
            .unwrap();
        } else {
            mb.add_linear_domain(
                all_y.into_iter().map(|y| (y, 1_i64)).collect(),
                domain::Range::AtMost(3),
                constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        // Each y_i = 1 forces z_i = 10 and y_i = 0 forces z_i = 0, so with budget_k = 2
        // (after y0 = 1), sum_{i=1..5} z_i <= 20 < 21 while every single branch stays feasible.
        for (&yi, &zi) in ys.iter().zip(zs.iter()) {
            mb.add_linear_domain(
                vec![(zi, 1), (yi, -10)],
                domain::Range::Equal(0),
                constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        let target = mb
            .add_linear_domain(
                zs.into_iter().map(|z| (z, 1_i64)).collect(),
                domain::Range::AtLeast(21),
                constraint::Origin::Model(tag),
            )
            .unwrap();
        mb.objective(vec![(y0, 1)]).unwrap();
        let prob = mb.build().unwrap();

        let recs = [record::Record::ColumnFixed {
            column: y0,
            value: 1,
            fixing: record::Fixing::Probed,
            witness: None,
        }];
        let witness = record::Contradiction::DisjunctiveCover {
            row: target,
            budget_k: 2,
            reachable_bound: 20,
        };
        let mut clk = make_clk();
        let rep = replay::verify_replay(&prob, &recs, Some(&witness), &mut clk)
            .expect("verify_replay must confirm DisjunctiveCover after ColumnFixed");
        assert!(rep.contradiction_confirmed);
    }
}

#[test]
fn switch_prober_dirty_flag_survives_early_returns_and_invalidates_stale_spans() {
    let tag = constraint::Tag::new(0);
    let mut mb = builder::Builder::new();
    let v = mb.add_binary().unwrap();
    let excess = mb.add_integer(0, 2).unwrap();
    let u0 = mb.add_binary().unwrap();
    let u1 = mb.add_binary().unwrap();
    let u2 = mb.add_binary().unwrap();
    let x = mb.add_integer(0, 10).unwrap();
    // Conditional cover revealed when excess is fixed to 0: u0 + u1 + u2 <= 1.
    mb.add_linear_domain(
        vec![(u0, 1), (u1, 1), (u2, 1), (excess, -1)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    // Linear row whose cached base span changes when x's upper bound is tightened.
    mb.add_linear_domain(
        vec![(x, 1), (u0, 1)],
        domain::Range::AtMost(11),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.objective(vec![(v, 1)]).unwrap();
    let prob = mb.build().unwrap();

    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
    let imp = kernel::structure::ImplicationTable::new();
    let mut engine = crate::disjunctive::SparseBranchEngine::new(&ws, &mut clk);

    // 1. Prime cached base span for row 1 with x in [0, 10] -> most = 11.
    let mut sp = super::prober::SwitchProber::new(&ws);
    sp.begin_branch();
    let old_span = sp.ensure_row_span(&ws, 1, &mut clk).expect("old span");
    assert_eq!(old_span.most, 11);

    // 2. Mutate ws (tighten x <= 3) and mark the reused SwitchProber dirty.
    let x_slot = u32::try_from(x.slot()).unwrap();
    let v_slot = u32::try_from(v.slot()).unwrap();
    let excess_slot = u32::try_from(excess.slot()).unwrap();
    assert!(matches!(
        ws.tighten_bound(x_slot, domain::Side::Upper, 3, record::Fixing::Probed, None),
        working::BoundUpdate::Updated
    ));
    sp.mark_dirty();
    let mut prober_slot = Some(sp);

    // 3a. Early return via empty candidate_rows must NOT clear dirty flag.
    let empty_res = super::conditional::check_conditional_covering_refutation_with_prober(
        &ws,
        &mut engine,
        &imp,
        super::conditional::ProbeRefutationContext {
            probe_col: v_slot,
            probe_val: 0,
            changes: &[],
        },
        &mut prober_slot,
        None,
        &mut clk,
    )
    .unwrap();
    assert!(empty_res.is_none());

    // 3b. Early return via cancellation before any group extraction must NOT clear dirty flag.
    let cancel = clock::CancelToken::new();
    cancel.cancel();
    let cancel_changes = [crate::disjunctive::BranchChange {
        col: excess_slot,
        lower: 0,
        upper: 0,
    }];
    let cancel_res = super::conditional::check_conditional_covering_refutation_with_prober(
        &ws,
        &mut engine,
        &imp,
        super::conditional::ProbeRefutationContext {
            probe_col: v_slot,
            probe_val: 0,
            changes: &cancel_changes,
        },
        &mut prober_slot,
        Some(&cancel),
        &mut clk,
    )
    .unwrap();
    assert!(cancel_res.is_none());

    // 4. Subsequent active call extracts the conditional covering group, syncs, and refreshes
    //    the stale base_row_span from 11 down to 4 (matching a brand-new SwitchProber).
    let active_res = super::conditional::check_conditional_covering_refutation_with_prober(
        &ws,
        &mut engine,
        &imp,
        super::conditional::ProbeRefutationContext {
            probe_col: v_slot,
            probe_val: 0,
            changes: &cancel_changes,
        },
        &mut prober_slot,
        None,
        &mut clk,
    )
    .unwrap();
    assert!(active_res.is_none());

    let mut sp = prober_slot.expect("prober retained");
    // Step 4 must have synced and replaced the stale cached span (11) with the fresh one (4).
    assert_eq!(
        sp.base_row_spans
            .get(1)
            .copied()
            .flatten()
            .flatten()
            .map(|s| s.most),
        Some(4)
    );
    sp.begin_branch();
    let refreshed_span = sp
        .ensure_row_span(&ws, 1, &mut clk)
        .expect("refreshed span");
    let mut fresh = super::prober::SwitchProber::new(&ws);
    fresh.begin_branch();
    let fresh_span = fresh.ensure_row_span(&ws, 1, &mut clk).expect("fresh span");
    assert_eq!(refreshed_span.most, 4);
    assert_eq!(refreshed_span, fresh_span);
}

#[test]
fn cover_margins_indexed_matches_unindexed_across_cases() {
    let tag = constraint::Tag::new(0);
    let mut mb = builder::Builder::new();
    let s0 = mb.add_binary().unwrap();
    let s1 = mb.add_binary().unwrap();
    let s2 = mb.add_binary().unwrap();
    let s3 = mb.add_binary().unwrap();
    let c_untouched = mb.add_integer(1, 5).unwrap();
    let c_single = mb.add_integer(0, 10).unwrap();
    let c_multi_over = mb.add_integer(0, 12).unwrap();
    let c_multi_under = mb.add_integer(0, 8).unwrap();

    // Row 0 mixes untouched, single-switch, multi-switch (> budget_k), and multi-switch (<= budget_k).
    mb.add_linear_domain(
        vec![
            (c_untouched, 2),
            (c_single, 3),
            (c_multi_over, -4),
            (c_multi_under, 5),
        ],
        domain::Range::between(0, 40).unwrap(),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.objective(vec![(s0, 1)]).unwrap();
    let prob = mb.build().unwrap();

    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
    let row = ws.form.rows.first().expect("row 0");

    let active_switches = vec![
        (0_usize, u32::try_from(s0.slot()).unwrap(), 1_i64),
        (1_usize, u32::try_from(s1.slot()).unwrap(), 1_i64),
        (2_usize, u32::try_from(s2.slot()).unwrap(), 1_i64),
        (3_usize, u32::try_from(s3.slot()).unwrap(), 1_i64),
    ];
    let c_single_slot = u32::try_from(c_single.slot()).unwrap();
    let c_multi_over_slot = u32::try_from(c_multi_over.slot()).unwrap();
    let c_multi_under_slot = u32::try_from(c_multi_under.slot()).unwrap();

    let off_maps: Vec<super::SortedBounds> = vec![
        super::sorted_bounds_from_iter([
            (c_single_slot, (0, 2)),
            (c_multi_over_slot, (3, 12)),
            (c_multi_under_slot, (0, 3)),
        ]),
        super::sorted_bounds_from_iter([
            (c_multi_over_slot, (5, 12)),
            (c_multi_under_slot, (0, 5)),
        ]),
        super::sorted_bounds_from_iter([(c_multi_over_slot, (2, 9))]),
        super::sorted_bounds_from_iter([]),
    ];
    let on_maps: Vec<super::SortedBounds> = vec![
        super::sorted_bounds_from_iter([
            (c_single_slot, (0, 9)),
            (c_multi_over_slot, (1, 10)),
            (c_multi_under_slot, (0, 7)),
        ]),
        super::sorted_bounds_from_iter([(c_multi_over_slot, (0, 6))]),
        super::sorted_bounds_from_iter([(c_multi_over_slot, (4, 12))]),
        super::sorted_bounds_from_iter([(c_single_slot, (1, 10))]),
    ];

    let (col_effects, _, _) =
        super::margins_cached::build_col_switch_effects(&ws, &active_switches, &off_maps, &on_maps);
    let surviving_pos: Vec<Option<usize>> = (0..active_switches.len()).map(Some).collect();
    let indexed = super::margins::IndexedSwitchEffects {
        col_effects: &col_effects,
        surviving_pos: &surviving_pos,
    };

    for budget_k in [1_usize, 2, 3] {
        let table = super::margins::CoverSwitchTable {
            budget_k,
            active_switches: &active_switches,
            off_maps: &off_maps,
            on_maps: &on_maps,
            cover_source: None,
        };
        for goal in [
            super::margins::SideGoal::AtLeast(15),
            super::margins::SideGoal::AtMost(10),
        ] {
            let mut s_plain = super::margins::MarginScratch::default();
            let mut s_idx = super::margins::MarginScratch::default();
            let plain_stats = super::margins::compute_cover_margins_into(
                &ws,
                row,
                &table,
                None,
                None,
                goal,
                &mut s_plain,
            )
            .expect("plain stats");
            let idx_stats = super::margins::compute_cover_margins_into(
                &ws,
                row,
                &table,
                Some(indexed),
                None,
                goal,
                &mut s_idx,
            )
            .expect("indexed stats");

            assert_eq!(idx_stats.base_bound, plain_stats.base_bound);
            assert_eq!(idx_stats.top_k_sum, plain_stats.top_k_sum);
            assert_eq!(idx_stats.top_k_minus_1, plain_stats.top_k_minus_1);
            assert_eq!(idx_stats.k1th_delta, plain_stats.k1th_delta);
            assert_eq!(idx_stats.overall_reachable, plain_stats.overall_reachable);
            assert_eq!(s_idx.switch_deltas, s_plain.switch_deltas);
            assert_eq!(s_idx.ranked, s_plain.ranked);

            s_plain.fill_rank_of_pos(active_switches.len());
            s_idx.fill_rank_of_pos(active_switches.len());
            assert_eq!(s_idx.rank_of_pos, s_plain.rank_of_pos);
            for pos in 0..active_switches.len() {
                assert_eq!(
                    idx_stats.check_switch_forcing_bounds(&s_idx, pos, budget_k, goal),
                    plain_stats.check_switch_forcing_bounds(&s_plain, pos, budget_k, goal),
                );
            }
        }
    }
}

#[test]
fn switch_prober_reused_preserves_exact_scan_clock_metering_across_calls() {
    let tag = constraint::Tag::new(0);
    let mut mb = builder::Builder::new();
    let v = mb.add_binary().expect("v");
    let excess = mb.add_integer(0, 2).expect("excess");
    let u0 = mb.add_binary().expect("u0");
    let u1 = mb.add_binary().expect("u1");
    let u2 = mb.add_binary().expect("u2");
    let x = mb.add_integer(0, 10).expect("x");
    // Conditional cover revealed when excess is fixed to 0: u0 + u1 + u2 <= 1.
    mb.add_linear_domain(
        vec![(u0, 1), (u1, 1), (u2, 1), (excess, -1)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(tag),
    )
    .expect("cover row");
    // Linear row touched during switch probing whose base span is cached in SwitchProber.
    mb.add_linear_domain(
        vec![(x, 1), (u0, 1)],
        domain::Range::AtMost(11),
        constraint::Origin::Model(tag),
    )
    .expect("span row");
    mb.objective(vec![(v, 1)]).expect("obj");
    let prob = mb.build().expect("prob");

    let mut init_clk =
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let ws = working::Working::from_problem(&prob, None, &mut init_clk).expect("ws");
    let imp = kernel::structure::ImplicationTable::new();
    let mut engine = crate::disjunctive::SparseBranchEngine::new(&ws, &mut init_clk);

    let v_slot = u32::try_from(v.slot()).expect("v_slot");
    let excess_slot = u32::try_from(excess.slot()).expect("excess_slot");
    let changes = [crate::disjunctive::BranchChange {
        col: excess_slot,
        lower: 0,
        upper: 0,
    }];
    let ctx = super::conditional::ProbeRefutationContext {
        probe_col: v_slot,
        probe_val: 0,
        changes: &changes,
    };

    // Call 1 warms base_row_spans on the reused SwitchProber.
    let mut prober_slot: Option<super::prober::SwitchProber> = None;
    let mut clk_warm =
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let _res1 = super::conditional::check_conditional_covering_refutation_with_prober(
        &ws,
        &mut engine,
        &imp,
        ctx,
        &mut prober_slot,
        None,
        &mut clk_warm,
    )
    .expect("call 1");
    assert!(
        prober_slot
            .as_ref()
            .and_then(|sp| sp.base_row_spans.get(1).copied())
            .flatten()
            .flatten()
            .is_some(),
        "row 1 base span must be cached after call 1"
    );

    // Call 2 reuses the warm SwitchProber and must match a fresh SwitchProber's DetClock exactly.
    let mut clk_reused =
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let res_reused = super::conditional::check_conditional_covering_refutation_with_prober(
        &ws,
        &mut engine,
        &imp,
        ctx,
        &mut prober_slot,
        None,
        &mut clk_reused,
    )
    .expect("call 2 reused");

    let mut clk_fresh =
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let res_fresh = super::conditional::check_conditional_covering_refutation(
        &ws,
        &mut engine,
        &imp,
        ctx,
        None,
        &mut clk_fresh,
    )
    .expect("call 2 fresh");

    assert_eq!(res_reused, res_fresh);
    assert_eq!(clk_reused.spent_sub_ticks(), clk_fresh.spent_sub_ticks());

    // Within a single call, touching the same row twice charges Scan only once;
    // invalidating base spans resets the scan stamp so the next touch charges once again.
    let mut sp = prober_slot.expect("retained prober");
    sp.sync_for_working(&ws);
    sp.begin_branch();
    let mut clk_span =
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let _s1 = sp.ensure_row_span(&ws, 1, &mut clk_span).expect("s1");
    let after_first = clk_span.spent_sub_ticks();
    assert!(after_first > 0);
    sp.begin_branch();
    let _s2 = sp.ensure_row_span(&ws, 1, &mut clk_span).expect("s2");
    assert_eq!(clk_span.spent_sub_ticks(), after_first);
    sp.invalidate_base_spans(&ws);
    sp.begin_branch();
    let _s3 = sp.ensure_row_span(&ws, 1, &mut clk_span).expect("s3");
    assert_eq!(clk_span.spent_sub_ticks(), after_first.saturating_mul(2));
}

#[test]
fn extract_covering_groups_meters_detection_and_respects_frame_expiry() {
    let tag = constraint::Tag::new(901);
    let mut mb = builder::Builder::new();
    let xs: Vec<_> = (0..15).map(|_| mb.add_binary().unwrap()).collect();
    // 2-term row is skipped before scanning/charging.
    let (&x0, &x1) = (xs.first().unwrap(), xs.get(1).unwrap());
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    for chunk in xs.chunks_exact(3) {
        mb.add_linear_domain(
            chunk.iter().map(|&x| (x, 1)).collect(),
            domain::Range::AtMost(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
    }
    mb.objective(vec![(x0, 1)]).unwrap();
    let prob = mb.build().unwrap();

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();

    let before = clk.spent_sub_ticks();
    let groups = cover::extract::extract_covering_groups(&ws, &mut clk);
    let spent = clk.spent_sub_ticks().saturating_sub(before);
    let unit = u64::from(clk.weights().rate(clock::CounterFamily::Detection));
    assert_eq!(groups.len(), 5);
    assert_eq!(spent, 5 * unit);

    // Frame budget allowing only the first scanned row returns partial valid groups.
    let mut frame = clk.push_frame_sub_ticks(unit);
    let partial = cover::extract::extract_covering_groups(&ws, frame.clock_mut());
    let _ = frame.finish();
    assert_eq!(partial.len(), 1);
}

#[test]
fn verify_disjunctive_cover_prioritizes_target_and_skips_unrelated_without_live_row() {
    let tag = constraint::Tag::new(902);
    let mut mb = builder::Builder::new();
    let u0 = mb.add_binary().unwrap();
    let u1 = mb.add_binary().unwrap();
    let u2 = mb.add_binary().unwrap();
    let v0 = mb.add_binary().unwrap();
    let v1 = mb.add_binary().unwrap();
    let v2 = mb.add_binary().unwrap();
    let v3 = mb.add_binary().unwrap();
    let v4 = mb.add_binary().unwrap();
    let z0 = mb.add_integer(0, 10).unwrap();
    let z1 = mb.add_integer(0, 10).unwrap();
    let z2 = mb.add_integer(0, 10).unwrap();
    let z3 = mb.add_integer(0, 10).unwrap();
    let z4 = mb.add_integer(0, 10).unwrap();

    // Unrelated group: smaller budget_k = 1, 3 literals.
    let _unrelated = mb
        .add_linear_domain(
            vec![(u0, 1), (u1, 1), (u2, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
    // Cross-group covering constraint: budget_k = 2, 5 literals, implies z_i = 10 * v_i.
    // Fixing any single v_i = 0 leaves 4 free variables (max sum z_j = 40 >= 21, no tightening),
    // so all 5 switches stay BothFeasible and refutation happens strictly in `check_rows`.
    let _cross_group = mb
        .add_linear_domain(
            vec![(v0, 1), (v1, 1), (v2, 1), (v3, 1), (v4, 1)],
            domain::Range::AtMost(2),
            constraint::Origin::Model(tag),
        )
        .unwrap();
    for (vi, zi) in [(v0, z0), (v1, z1), (v2, z2), (v3, z3), (v4, z4)] {
        mb.add_linear_domain(
            vec![(zi, 1), (vi, -10)],
            domain::Range::Equal(0),
            constraint::Origin::Model(tag),
        )
        .unwrap();
    }
    // Live linear target row refuted by `cross_group` (max sum z_i = 20 < 21 under budget 2).
    let target_row = mb
        .add_linear_domain(
            vec![(z0, 1), (z1, 1), (z2, 1), (z3, 1), (z4, 1)],
            domain::Range::AtLeast(21),
            constraint::Origin::Model(tag),
        )
        .unwrap();
    // Native cardinality with no live linear row of the same id.
    let a = mb.add_binary().unwrap();
    let b = mb.add_binary().unwrap();
    let c = mb.add_binary().unwrap();
    let _card_target = mb
        .add_cardinality(
            vec![a, b, c],
            constraint::CardinalitySense::AtMost,
            1,
            constraint::Origin::Model(tag),
        )
        .unwrap();
    mb.objective(vec![(u0, 1)]).unwrap();
    let prob = mb.build().unwrap();

    let make_clk = || clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let empty_imp = milp_model::kernel::structure::ImplicationTable::new();
    let mut clk = make_clk();
    let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();

    // 1. Cross-group witness still confirms `target_row` even with `unrelated` present.
    assert!(cover::refute::verify_disjunctive_cover(
        &ws, &empty_imp, target_row, 2, &mut clk,
    ));

    // 2. When `target_row` is removed from live linear rows, `cross_group` cannot confirm it.
    let row_pos = ws
        .form
        .rows
        .iter()
        .position(|r| r.orig_id == Some(target_row))
        .unwrap();
    ws.form.rows.get_mut(row_pos).unwrap().live = false;

    let mut clk_extract = make_clk();
    let extract_before = clk_extract.spent_sub_ticks();
    let _ = cover::extract::extract_covering_groups(&ws, &mut clk_extract);
    let extract_cost = clk_extract.spent_sub_ticks().saturating_sub(extract_before);

    let mut clk_missing = make_clk();
    let miss_before = clk_missing.spent_sub_ticks();
    assert!(!cover::refute::verify_disjunctive_cover(
        &ws,
        &empty_imp,
        target_row,
        2,
        &mut clk_missing,
    ));
    assert_eq!(
        clk_missing.spent_sub_ticks().saturating_sub(miss_before),
        extract_cost
    );

    // 3. Direct `group.source == Some(target)` witness confirms when `target` is a live group.
    // Force two members of `card_target` to 1 indirectly via linear rows so probing refutes `card_target`.
    let mut mb2 = builder::Builder::new();
    let x0 = mb2.add_binary().unwrap();
    let x1 = mb2.add_binary().unwrap();
    let x2 = mb2.add_binary().unwrap();
    let y0 = mb2.add_binary().unwrap();
    let y1 = mb2.add_binary().unwrap();
    let y2 = mb2.add_binary().unwrap();
    let aux0 = mb2.add_binary().unwrap();
    let aux1 = mb2.add_binary().unwrap();
    let _other = mb2
        .add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
    let card_target = mb2
        .add_cardinality(
            vec![y0, y1, y2],
            constraint::CardinalitySense::AtMost,
            1,
            constraint::Origin::Model(tag),
        )
        .unwrap();
    for (y, aux) in [(y0, aux0), (y1, aux1)] {
        mb2.add_linear_domain(
            vec![(y, 1), (aux, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb2.add_linear_domain(
            vec![(y, 1), (aux, -1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
    }
    mb2.objective(vec![(x0, 1)]).unwrap();
    let prob2 = mb2.build().unwrap();
    let mut clk2 = make_clk();
    let ws2 = working::Working::from_problem(&prob2, None, &mut clk2).unwrap();
    assert!(cover::refute::verify_disjunctive_cover(
        &ws2,
        &empty_imp,
        card_target,
        1,
        &mut clk2,
    ));
}

#[test]
fn on_infeasible_applies_off_changes_for_at_most_and_exactly_one() {
    let tag = constraint::Tag::new(0);
    for (card_sense, rhs, expected_sense) in [
        (
            constraint::CardinalitySense::AtMost,
            2,
            cover::GroupSense::AtMost,
        ),
        (
            constraint::CardinalitySense::Equal,
            1,
            cover::GroupSense::ExactlyOne,
        ),
    ] {
        let mut mb = builder::Builder::new();
        let ys: Vec<_> = (0..3).map(|_| mb.add_binary().unwrap()).collect();
        let aux = mb.add_integer(0, 10).unwrap();
        let payload = mb.add_integer(0, 10).unwrap();
        let y0 = ys.first().copied().unwrap();
        mb.add_cardinality(ys, card_sense, rhs, constraint::Origin::Model(tag))
            .unwrap();
        // Force y0 = 1 (on) infeasible: y0 = 1 => aux >= 6 and aux <= 3.
        mb.add_linear_domain(
            vec![(aux, 1), (y0, -6)],
            domain::Range::AtLeast(0),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(aux, 1), (y0, 7)],
            domain::Range::AtMost(10),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        // Bounds on payload hold only when y0 = 0 (off): payload in [4, 7].
        mb.add_linear_domain(
            vec![(payload, 1), (y0, 4)],
            domain::Range::AtLeast(4),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(payload, 1), (y0, -3)],
            domain::Range::AtMost(7),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.objective(vec![(payload, 1)]).unwrap();
        let prob = mb.build().unwrap();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let imp = kernel::structure::ImplicationTable::new();
        let groups = cover::extract::extract_covering_groups(&ws, &mut clk);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups.first().map(|g| g.sense), Some(expected_sense));

        let mut cost = cover::ProbeCost::default();
        let progressed = cover::refute::run_cardinality_covering_refutations(
            &mut ws,
            &imp,
            &groups,
            &mut cost,
            policy::Switch::On,
            None,
            &mut clk,
        )
        .unwrap();
        assert!(progressed);
        assert_eq!(ws.fixed_value(u32::try_from(y0.slot()).unwrap()), Some(0));
        let pz = ws.cols.boxes.get(payload.slot()).copied().unwrap();
        assert_eq!((pz.lower(), pz.upper()), (4, 7));

        let mut rclk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let rep = replay::verify_replay(&prob, &ws.log.records, None, &mut rclk)
            .expect("on-infeasible off_changes replay");
        assert_eq!(rep.records_checked, ws.log.records.len());
    }
}

#[test]
fn off_infeasible_applies_on_changes_for_at_most_and_at_most_one() {
    let tag = constraint::Tag::new(0);
    for rhs in [1, 2] {
        let mut mb = builder::Builder::new();
        let ys: Vec<_> = (0..3).map(|_| mb.add_binary().unwrap()).collect();
        let aux = mb.add_integer(0, 10).unwrap();
        let payload = mb.add_integer(0, 10).unwrap();
        let y0 = ys.first().copied().unwrap();
        mb.add_cardinality(
            ys,
            constraint::CardinalitySense::AtMost,
            rhs,
            constraint::Origin::Model(tag),
        )
        .unwrap();
        // Force y0 = 0 (off) infeasible: y0 = 0 => aux >= 6 and aux <= 3.
        mb.add_linear_domain(
            vec![(aux, 1), (y0, 6)],
            domain::Range::AtLeast(6),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(aux, 1), (y0, -7)],
            domain::Range::AtMost(3),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        // Bounds on payload hold only when y0 = 1 (on): payload in [4, 7].
        mb.add_linear_domain(
            vec![(payload, 1), (y0, -4)],
            domain::Range::AtLeast(0),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(payload, 1), (y0, 3)],
            domain::Range::AtMost(10),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.objective(vec![(payload, 1)]).unwrap();
        let prob = mb.build().unwrap();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let imp = kernel::structure::ImplicationTable::new();
        let groups = cover::extract::extract_covering_groups(&ws, &mut clk);
        assert_eq!(groups.len(), 1);
        assert_eq!(
            groups.first().map(|g| g.sense),
            Some(cover::GroupSense::AtMost)
        );

        let mut cost = cover::ProbeCost::default();
        let progressed = cover::refute::run_cardinality_covering_refutations(
            &mut ws,
            &imp,
            &groups,
            &mut cost,
            policy::Switch::On,
            None,
            &mut clk,
        )
        .unwrap();
        assert!(progressed);
        assert_eq!(ws.fixed_value(u32::try_from(y0.slot()).unwrap()), Some(1));
        let pz = ws.cols.boxes.get(payload.slot()).copied().unwrap();
        assert_eq!((pz.lower(), pz.upper()), (4, 7));

        let mut rclk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let rep = replay::verify_replay(&prob, &ws.log.records, None, &mut rclk)
            .expect("off-infeasible on_changes replay");
        assert_eq!(rep.records_checked, ws.log.records.len());
    }
}

fn build_active_literal_problem(
    test_on_infeasible: bool,
) -> (
    milp_core::problem::Problem,
    Vec<milp_core::problem::column::Id>,
    constraint::Id,
) {
    let tag = constraint::Tag::new(0);
    let mut mb = builder::Builder::new();
    // Use 6 free switches with AtMost(4) and RHS 31 so single-switch probes stay feasible:
    // fixing 2 literals active yields true budget_k = 2 (top_2 = 20 < 31) vs stale 3 (30 < 31).
    let n = if test_on_infeasible { 9 } else { 8 };
    let ys: Vec<_> = (0..n).map(|_| mb.add_binary().unwrap()).collect();
    let y0 = ys.first().copied().unwrap();
    let y1 = ys.get(1).copied().unwrap();
    let free_start = if test_on_infeasible { 3 } else { 2 };
    let free_ys: Vec<_> = ys.iter().skip(free_start).copied().collect();
    let zs: Vec<_> = (0..free_ys.len())
        .map(|_| mb.add_integer(0, 10).unwrap())
        .collect();
    let aux0 = mb.add_integer(0, 10).unwrap();
    mb.add_cardinality(
        ys.clone(),
        constraint::CardinalitySense::AtMost,
        4,
        constraint::Origin::Model(tag),
    )
    .unwrap();
    if test_on_infeasible {
        let y2 = ys.get(2).copied().unwrap();
        let aux2 = mb.add_integer(0, 10).unwrap();
        // Force y0 = 1 infeasible and imply y1 = 1 when y0 = 0.
        for (terms, range) in [
            (vec![(aux0, 1), (y0, -6)], domain::Range::AtLeast(0)),
            (vec![(aux0, 1), (y0, 7)], domain::Range::AtMost(10)),
            (vec![(y1, 1), (y0, 1)], domain::Range::AtLeast(1)),
            // Force y2 = 0 infeasible so y2 = 1 leaves free_ys summing to at most 2.
            (vec![(aux2, 1), (y2, 6)], domain::Range::AtLeast(6)),
            (vec![(aux2, 1), (y2, -7)], domain::Range::AtMost(3)),
        ] {
            mb.add_linear_domain(terms, range, constraint::Origin::Model(tag))
                .unwrap();
        }
    } else {
        // Force y0 = 0 infeasible and imply y1 = 1 when y0 = 1.
        for (terms, range) in [
            (vec![(aux0, 1), (y0, 6)], domain::Range::AtLeast(6)),
            (vec![(aux0, 1), (y0, -7)], domain::Range::AtMost(3)),
            (vec![(y1, 1), (y0, -1)], domain::Range::AtLeast(0)),
        ] {
            mb.add_linear_domain(terms, range, constraint::Origin::Model(tag))
                .unwrap();
        }
    }
    for (&yi, &zi) in free_ys.iter().zip(zs.iter()) {
        mb.add_linear_domain(
            vec![(zi, 1), (yi, -10)],
            domain::Range::Equal(0),
            constraint::Origin::Model(tag),
        )
        .unwrap();
    }
    let target = mb
        .add_linear_domain(
            zs.into_iter().map(|z| (z, 1_i64)).collect(),
            domain::Range::AtLeast(31),
            constraint::Origin::Model(tag),
        )
        .unwrap();
    mb.objective(vec![(y0, 1)]).unwrap();
    (mb.build().unwrap(), ys, target)
}

fn assert_two_round_cover_refutation(
    prob: &milp_core::problem::Problem,
    expected_fixed: &[(milp_core::problem::column::Id, i64)],
    round1_groups: usize,
    round2_expected: (usize, u32, constraint::Id, i128),
) {
    let (r2_lits, r2_budget, target, r2_bound) = round2_expected;
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let mut ws = working::Working::from_problem(prob, None, &mut clk).unwrap();
    let imp = kernel::structure::ImplicationTable::new();
    let groups1 = cover::extract::extract_covering_groups(&ws, &mut clk);
    assert_eq!(groups1.len(), round1_groups);

    let mut cost = cover::ProbeCost::default();
    let progressed = cover::refute::run_cardinality_covering_refutations(
        &mut ws,
        &imp,
        &groups1,
        &mut cost,
        policy::Switch::On,
        None,
        &mut clk,
    )
    .expect("round 1 must skip stale-budget refutation");
    assert!(progressed);
    for &(col, val) in expected_fixed {
        assert_eq!(
            ws.fixed_value(u32::try_from(col.slot()).unwrap()),
            Some(val)
        );
    }
    let mut rclk1 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let rep1 =
        replay::verify_replay(prob, &ws.log.records, None, &mut rclk1).expect("round 1 replay");
    assert_eq!(rep1.records_checked, ws.log.records.len());

    let groups2 = cover::extract::extract_covering_groups(&ws, &mut clk);
    let last_group = groups2.last().unwrap();
    assert_eq!(last_group.literals.len(), r2_lits);
    assert_eq!(last_group.budget_k, r2_budget);
    let err = cover::refute::run_cardinality_covering_refutations(
        &mut ws,
        &imp,
        &groups2,
        &mut cost,
        policy::Switch::On,
        None,
        &mut clk,
    )
    .expect_err("round 2 must refute with re-extracted group");
    assert!(matches!(
        err,
        record::Contradiction::DisjunctiveCover {
            row,
            budget_k,
            reachable_bound,
        } if row == target && budget_k == r2_budget && reachable_bound == r2_bound
    ));
    let mut rclk2 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let rep2 = replay::verify_replay(prob, &ws.log.records, Some(&err), &mut rclk2)
        .expect("round 2 DisjunctiveCover replay");
    assert!(rep2.contradiction_confirmed);
}

#[test]
fn active_group_literal_from_implied_bound_marks_probe_incomplete_for_replay() {
    // Test both OffInfeasible (y0 = 1 => y1 = 1) and OnInfeasible (y0 = 0 => y1 = 1, y2 = 1).
    // Without marking probe.complete = false, AtMost skips y1 without spending budget and emits
    // DisjunctiveCover with stale budget_k = 3 while replay re-extracts budget_k = 2.
    for test_on_infeasible in [false, true] {
        let (prob, ys, target) = build_active_literal_problem(test_on_infeasible);
        let y0 = ys.first().copied().unwrap();
        let y1 = ys.get(1).copied().unwrap();
        let mut expected = vec![(y0, i64::from(!test_on_infeasible)), (y1, 1)];
        if test_on_infeasible {
            expected.push((ys.get(2).copied().unwrap(), 1));
        }
        assert_two_round_cover_refutation(&prob, &expected, 1, (6, 2, target, 20));
    }
}

#[test]
fn earlier_group_fixing_literal_in_later_group_skips_stale_refutation() {
    let tag = constraint::Tag::new(0);
    let mut mb = builder::Builder::new();
    let xs: Vec<_> = (0..3).map(|_| mb.add_binary().unwrap()).collect();
    let x0 = xs.first().copied().unwrap();
    let ys: Vec<_> = (0..8).map(|_| mb.add_binary().unwrap()).collect();
    let y0 = ys.first().copied().unwrap();
    let y1 = ys.get(1).copied().unwrap();
    let free_ys: Vec<_> = ys.iter().skip(2).copied().collect();
    let zs: Vec<_> = (0..free_ys.len())
        .map(|_| mb.add_integer(0, 10).unwrap())
        .collect();
    let aux_x = mb.add_integer(0, 10).unwrap();
    let aux_y = mb.add_integer(0, 10).unwrap();
    // Group 1 (extracted first: budget_k = 2, len = 3): x0 = 1 implies y0 = 1 in group 2.
    mb.add_cardinality(
        xs,
        constraint::CardinalitySense::AtMost,
        2,
        constraint::Origin::Model(tag),
    )
    .unwrap();
    // Group 2 (budget_k = 4, len = 8): y0 fixed by group 1 + y1 fixed here leaves budget_k = 2.
    mb.add_cardinality(
        ys,
        constraint::CardinalitySense::AtMost,
        4,
        constraint::Origin::Model(tag),
    )
    .unwrap();
    for (terms, range) in [
        (vec![(aux_x, 1), (x0, 6)], domain::Range::AtLeast(6)),
        (vec![(aux_x, 1), (x0, -7)], domain::Range::AtMost(3)),
        (vec![(y0, 1), (x0, -1)], domain::Range::AtLeast(0)),
        (vec![(aux_y, 1), (y1, 6)], domain::Range::AtLeast(6)),
        (vec![(aux_y, 1), (y1, -7)], domain::Range::AtMost(3)),
    ] {
        mb.add_linear_domain(terms, range, constraint::Origin::Model(tag))
            .unwrap();
    }
    for (&yi, &zi) in free_ys.iter().zip(zs.iter()) {
        mb.add_linear_domain(
            vec![(zi, 1), (yi, -10)],
            domain::Range::Equal(0),
            constraint::Origin::Model(tag),
        )
        .unwrap();
    }
    let target = mb
        .add_linear_domain(
            zs.into_iter().map(|z| (z, 1_i64)).collect(),
            domain::Range::AtLeast(31),
            constraint::Origin::Model(tag),
        )
        .unwrap();
    mb.objective(vec![(x0, 1)]).unwrap();
    let prob = mb.build().unwrap();
    assert_two_round_cover_refutation(&prob, &[(x0, 1), (y0, 1), (y1, 1)], 2, (6, 2, target, 20));
}

#[test]
fn earlier_probed_literal_fixed_inactive_marks_probe_incomplete() {
    let tag = constraint::Tag::new(0);
    let mut mb = builder::Builder::new();
    // y0 is probed BothFeasible first (y1, y2 both still free). Then y1 (OffInfeasible) fixes
    // y1 = 1, and y2 (OnInfeasible) fixes y2 = 0 which together with y1 = 1 forces y0 = 0
    // (inactive) via 2*y0 + 2*y1 - 2*y2 <= 2 (coeff 2 keeps it out of covering extraction).
    let ys: Vec<_> = (0..8).map(|_| mb.add_binary().unwrap()).collect();
    let y0 = ys.first().copied().unwrap();
    let y1 = ys.get(1).copied().unwrap();
    let y2 = ys.get(2).copied().unwrap();
    let free_ys: Vec<_> = ys.iter().skip(3).copied().collect();
    let aux1 = mb.add_integer(0, 10).unwrap();
    let aux2 = mb.add_integer(0, 10).unwrap();
    let z0 = mb.add_integer(0, 10).unwrap();
    let zs: Vec<_> = (0..free_ys.len())
        .map(|_| mb.add_integer(0, 10).unwrap())
        .collect();
    mb.add_cardinality(
        ys,
        constraint::CardinalitySense::AtMost,
        3,
        constraint::Origin::Model(tag),
    )
    .unwrap();
    for (terms, range) in [
        // Force y1 = 0 infeasible (so y1 = 1).
        (vec![(aux1, 1), (y1, 6)], domain::Range::AtLeast(6)),
        (vec![(aux1, 1), (y1, -7)], domain::Range::AtMost(3)),
        // Force y2 = 1 infeasible (so y2 = 0).
        (vec![(aux2, 1), (y2, -6)], domain::Range::AtLeast(0)),
        (vec![(aux2, 1), (y2, 7)], domain::Range::AtMost(10)),
        // Once y1 = 1 is fixed, probing y2 = 0 forces y0 = 0 (inactive).
        (vec![(y0, 2), (y1, 2), (y2, -2)], domain::Range::AtMost(2)),
        (vec![(z0, 1), (y0, -10)], domain::Range::Equal(0)),
    ] {
        mb.add_linear_domain(terms, range, constraint::Origin::Model(tag))
            .unwrap();
    }
    for (&yi, &zi) in free_ys.iter().zip(zs.iter()) {
        mb.add_linear_domain(
            vec![(zi, 1), (yi, -10)],
            domain::Range::Equal(0),
            constraint::Origin::Model(tag),
        )
        .unwrap();
    }
    let mut target_terms = vec![(z0, 1_i64)];
    target_terms.extend(zs.into_iter().map(|z| (z, 1_i64)));
    let target = mb
        .add_linear_domain(
            target_terms,
            domain::Range::AtLeast(21),
            constraint::Origin::Model(tag),
        )
        .unwrap();
    mb.objective(vec![(y0, 1)]).unwrap();
    let prob = mb.build().unwrap();
    assert_two_round_cover_refutation(&prob, &[(y0, 0), (y1, 1), (y2, 0)], 1, (5, 2, target, 20));
}
