fn run_set_cover(
    km: &milp_model::kernel::model::Model,
    st_opt: Option<&milp_model::kernel::structure::Structure>,
    relaxation: Option<&milp_core::space::Relaxed>,
    lp_policy: &milp_model::policy::LpBridgePolicy,
    cancel: Option<&milp_core::clock::CancelToken>,
    clock: &mut milp_core::clock::DetClock,
) -> Result<Option<crate::PrimalCandidate>, crate::HeurError> {
    let opts = super::SetCoverSuiteOpts {
        shared_model: None,
        local_boxes: None,
        defer_completion: false,
        active_slot: 0,
        row_duals: None,
    };
    match super::run_set_cover_in_suite(km, st_opt, relaxation, lp_policy, opts, cancel, clock)? {
        crate::verify::completion_stage::RuleOutcome::Candidate(c) => Ok(Some(c)),
        crate::verify::completion_stage::RuleOutcome::PendingSkeletons(_)
        | crate::verify::completion_stage::RuleOutcome::None => Ok(None),
    }
}
use milp_core::{clock, problem};
use milp_exact::number;
use milp_model::kernel::{model, structure};
use milp_model::policy;

#[test]
fn set_cover_solves_weighted_set_covering_instance() {
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
    let sets: &[&[usize]] = &[&[0, 1, 2], &[1, 3, 4], &[2, 4, 5], &[0, 3, 5]];
    for (idx, members) in sets.iter().enumerate() {
        let terms: Vec<_> = members
            .iter()
            .filter_map(|&m| vars.get(m).map(|&col| (col, 1_i64)))
            .collect();
        b.add_linear(
            terms,
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(
                u32::try_from(idx).unwrap_or(0),
            )),
        )
        .expect("cover row");
    }
    let obj: Vec<_> = vars
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1)))
        .collect();
    b.add_level(
        problem::objective::Sense::Minimize,
        obj,
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("level");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let res = run_set_cover(
        &km,
        None,
        None,
        &policy::LpBridgePolicy::default(),
        None,
        frame.clock_mut(),
    )
    .expect("ok");
    let _ = frame.finish();
    assert!(res.is_some());
}

#[test]
fn set_cover_projects_capacitated_vub_facility_network_and_completes_flows() {
    // Facility / network design model: 3 binary switches y_0..y_2, 6 continuous flows
    // x_{f, d} >= 0 serving 2 demands (d0 >= 5, d1 >= 4) through single-binary capacity
    // rows x_{f, d0} + x_{f, d1} <= 6 * y_f (no 2-var VUBs).
    let mut b = problem::builder::Builder::new();
    let y: Vec<_> = (0..3).map(|_| b.add_binary().expect("y")).collect();
    let x0: Vec<_> = (0..3)
        .map(|_| b.add_continuous(0_i64, 10_i64).expect("x0"))
        .collect();
    let x1: Vec<_> = (0..3)
        .map(|_| b.add_continuous(0_i64, 10_i64).expect("x1"))
        .collect();

    // Demand rows: sum_f x0[f] >= 5, sum_f x1[f] >= 4.
    b.add_linear(
        x0.iter().map(|&c| (c, 1_i64)),
        problem::scalar::LinearRange::ge(5_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("d0");
    b.add_linear(
        x1.iter().map(|&c| (c, 1_i64)),
        problem::scalar::LinearRange::ge(4_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("d1");
    // Single-binary capacity rows: x0[f] + x1[f] - 6 * y[f] <= 0.
    for f in 0..3 {
        if let (Some(&xf0), Some(&xf1), Some(&yf)) = (x0.get(f), x1.get(f), y.get(f)) {
            b.add_linear(
                [(xf0, 1_i64), (xf1, 1_i64), (yf, -6_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(f + 2).unwrap_or(2),
                )),
            )
            .expect("cap");
        }
    }
    let mut obj = Vec::new();
    for (f, &yf) in y.iter().enumerate() {
        obj.push((yf, i64::try_from((f + 1) * 10).unwrap_or(10)));
    }
    for &xf in x0.iter().chain(x1.iter()) {
        obj.push((xf, 1_i64));
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        obj,
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let cand = run_set_cover(
        &km,
        None,
        None,
        &policy::LpBridgePolicy::default(),
        None,
        frame.clock_mut(),
    )
    .expect("ok")
    .expect("SetCover must solve capacitated single-binary facility network");
    let _ = frame.finish();
    // Cheapest valid choice opens y[0] and y[1] (cost 10 + 20 = 30) plus 9 units of flow (9) = 39.
    assert_eq!(cand.objective, number::Rational::from(39_i64));
}

#[test]
fn set_cover_one_drop_pruning_resolves_set_partitioning_and_redundant_columns() {
    // Set-partitioning instance: rows 0..3 require == 1, row 4 requires >= 1.
    // Expensive hub column x4 covers multiple rows, while cheap columns x0..x3 partition
    // cleanly without violating equality rows.
    let mut b = problem::builder::Builder::new();
    let x: Vec<_> = (0..5).map(|_| b.add_binary().expect("x")).collect();
    let (x0, x1, x2, x3, x4) = (
        x.first().copied().expect("x0"),
        x.get(1).copied().expect("x1"),
        x.get(2).copied().expect("x2"),
        x.get(3).copied().expect("x3"),
        x.get(4).copied().expect("x4"),
    );
    b.add_linear(
        [(x0, 1_i64), (x4, 1_i64)],
        problem::scalar::LinearRange::eq(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("p0");
    b.add_linear(
        [(x1, 1_i64), (x4, 1_i64)],
        problem::scalar::LinearRange::eq(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("p1");
    b.add_linear(
        [(x2, 1_i64), (x3, 1_i64)],
        problem::scalar::LinearRange::eq(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
    )
    .expect("p2");
    b.add_level(
        problem::objective::Sense::Minimize,
        [
            (x0, 2_i64),
            (x1, 3_i64),
            (x2, 4_i64),
            (x3, 100_i64),
            (x4, 50_i64),
        ],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let cand = run_set_cover(
        &km,
        None,
        None,
        &policy::LpBridgePolicy::default(),
        None,
        frame.clock_mut(),
    )
    .expect("ok")
    .expect("SetCover must solve set-partitioning instance");
    let _ = frame.finish();
    // Optimal partition: x0=1, x1=1, x2=1 => 2 + 3 + 4 = 9.
    assert_eq!(cand.objective, number::Rational::from(9_i64));
}

#[test]
fn set_cover_uses_lp_row_duals_to_guide_selection_weights() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("r0");
    b.add_linear(
        [(x1, 1_i64), (x2, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("r1");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 5_i64), (x1, 6_i64), (x2, 5_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let duals = [4.0_f64, 4.0_f64];
    let out = super::run_set_cover_in_suite(
        &km,
        None,
        None,
        &policy::LpBridgePolicy::default(),
        super::SetCoverSuiteOpts {
            shared_model: None,
            local_boxes: None,
            defer_completion: false,
            active_slot: 0,
            row_duals: Some(&duals),
        },
        None,
        frame.clock_mut(),
    )
    .expect("ok");
    let _ = frame.finish();
    let crate::verify::completion_stage::RuleOutcome::Candidate(cand) = out else {
        panic!("expected Candidate from dual-guided set cover, got {out:?}");
    };
    assert_eq!(cand.objective, number::Rational::from(6_i64));
}

#[test]
fn set_cover_solves_binary_vub_facility_cardinality_with_epigraph() {
    // 4 facilities u[0..4] with sum u <= 2, 4 clients assigned via x[c, f],
    // VUB x[c, f] - u[f] <= 0, and continuous epigraph z >= sum_f cost * x[c, f].
    // u[2], u[3] have cheaper facility/assignment costs on client 0..1, tempting greedy
    // to open u[0]..u[1] first (hitting sum u <= 2) or mix closed u[f] without VUB awareness.
    let mut b = problem::builder::Builder::new();
    let u: Vec<_> = (0..4).map(|_| b.add_binary().expect("u")).collect();
    let mut x = Vec::new();
    for _c in 0..4 {
        let row: Vec<_> = (0..4).map(|_| b.add_binary().expect("x")).collect();
        x.push(row);
    }
    let z = b.add_continuous(0_i64, 1_000_i64).expect("z");
    let tag = problem::constraint::Tag::new(0);

    b.add_linear(
        u.iter().map(|&col| (col, 1_i64)),
        problem::scalar::LinearRange::le(2_i64),
        problem::constraint::Origin::Model(tag),
    )
    .expect("card");
    for (c_idx, row) in x.iter().enumerate() {
        b.add_linear(
            row.iter().map(|&col| (col, 1_i64)),
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("assign");
        for (f_idx, &xcf) in row.iter().enumerate() {
            if let Some(&uf) = u.get(f_idx) {
                b.add_linear(
                    [(xcf, 1_i64), (uf, -1_i64)],
                    problem::scalar::LinearRange::le(0_i64),
                    problem::constraint::Origin::Model(tag),
                )
                .expect("vub");
            }
        }
        let mut epi: Vec<_> = row
            .iter()
            .enumerate()
            .map(|(f_idx, &xcf)| {
                let cost = i64::try_from((c_idx + 1) * (f_idx + 1)).unwrap_or(1);
                (xcf, -cost)
            })
            .collect();
        epi.push((z, 1_i64));
        b.add_linear(
            epi,
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("epigraph");
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        [(z, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let cand = run_set_cover(
        &km,
        None,
        None,
        &policy::LpBridgePolicy::default(),
        None,
        frame.clock_mut(),
    )
    .expect("ok")
    .expect("SetCover must solve binary VUB facility cardinality with epigraph");
    let _ = frame.finish();
    assert!(cand.objective >= number::Rational::from(1_i64));
}

#[test]
fn finalize_ranked_solutions_scales_across_one_to_four_without_repair_limit_cliff() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    let x3 = b.add_binary().expect("x3");
    let tag = problem::constraint::Tag::new(0);
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64), (x3, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(tag),
    )
    .expect("cover");
    b.add_linear(
        [(x2, 1_i64), (x3, 1_i64)],
        problem::scalar::LinearRange::eq(1_i64),
        problem::constraint::Origin::Model(tag),
    )
    .expect("choose_23");
    b.add_linear(
        [(x0, 1_i64), (x1, -1_i64)],
        problem::scalar::LinearRange::eq(0_i64),
        problem::constraint::Origin::Model(tag),
    )
    .expect("tie_01");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(2_i64),
        problem::constraint::Origin::Model(tag),
    )
    .expect("both_01");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 1_i64), (x1, 1_i64), (x2, 10_i64), (x3, 2_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let st = structure::Structure::extract_from_model(&km, frame.clock_mut());
    let cover = super::cover_model::CoverModel::extract(&km, &st, None, 0, None, &mut frame, None)
        .expect("cover model extracted");
    let obj_coeffs = crate::verify::objective_coeffs_i64_at(&km, 0);
    let relaxed = crate::verify::relaxation_values(&km, None);
    let lp_pol = policy::LpBridgePolicy::default();
    let fctx = super::finalize::FinalizeCoverContext {
        km: &km,
        shared_model: None,
        st: &st,
        cover: &cover,
        obj_coeffs: &obj_coeffs,
        relaxed: &relaxed,
        has_relaxation: false,
        local_boxes: None,
        lp_policy: &lp_pol,
        target: crate::verify::completion_stage::CompletionTarget::new(
            crate::CandidateSource::Rounding,
            Some(crate::RuleFamily::SetCover),
            false,
            0,
        ),
        cancel: None,
    };

    let make_selected = |bits: [bool; 4]| -> Vec<bool> {
        let mut sel = vec![false; cover.cover_cols.len()];
        for (orig, bit) in bits.into_iter().enumerate() {
            if let Some(Some(local)) = cover.col_to_local.get(orig).copied()
                && let Some(slot) = sel.get_mut(local)
            {
                *slot = bit;
            }
        }
        sel
    };
    let ranked = [
        super::greedy::CoverSolution {
            selected: make_selected([false, false, true, false]),
            cover_violations: 1,
            pack_violations: 0,
            orig_obj: 10.0,
        },
        super::greedy::CoverSolution {
            selected: make_selected([false, false, false, true]),
            cover_violations: 1,
            pack_violations: 0,
            orig_obj: 2.0,
        },
        super::greedy::CoverSolution {
            selected: make_selected([true, true, true, false]),
            cover_violations: 1,
            pack_violations: 0,
            orig_obj: 12.0,
        },
        super::greedy::CoverSolution {
            selected: make_selected([true, true, false, true]),
            cover_violations: 1,
            pack_violations: 0,
            orig_obj: 4.0,
        },
    ];

    for k in 1..=4_usize {
        let prefix = ranked.get(..k).unwrap_or(&[]).to_vec();
        let out =
            super::finalize::finalize_ranked_solutions(&fctx, prefix, 0, None, frame.clock_mut())
                .expect("finalize ok");
        match k {
            1 | 2 => assert!(
                matches!(out, crate::verify::completion_stage::RuleOutcome::None),
                "first two non-repairable solutions should yield None at k={k}"
            ),
            3 => {
                let crate::verify::completion_stage::RuleOutcome::Candidate(cand) = out else {
                    panic!("k=3 must reach 3rd ranked solution without repair_limit=2 cliff");
                };
                assert_eq!(cand.objective, number::Rational::from(12_i64));
            }
            4 => {
                let crate::verify::completion_stage::RuleOutcome::Candidate(cand) = out else {
                    panic!("k=4 must reach 4th ranked solution and pick better objective");
                };
                assert_eq!(cand.objective, number::Rational::from(4_i64));
            }
            _ => {}
        }
    }
    let _ = frame.finish();
}

#[test]
fn mixed_sign_binary_row_avoids_i64_saturation_above_i64_max() {
    use super::cover_model;
    let w = 5_000_000_000_000_000_000_i64;
    // x1 - 5e18*y1 - 5e18*y2 >= -5e18 => sum of complemented weights is 10e18 > i64::MAX,
    // while shifted RHS = -5e18 + 10e18 = 5e18 fits in i64.
    let cm = cover_model::CoverModel {
        cover_cols: vec![0, 1, 2],
        col_to_local: vec![Some(0), Some(1), Some(2)],
        costs: vec![10.0, 1.0, 100.0],
        cover_rows: vec![cover_model::CoverRow {
            terms: vec![
                cover_model::CoverTerm {
                    col: 0,
                    sense_one: true,
                    weight: 1,
                },
                cover_model::CoverTerm {
                    col: 1,
                    sense_one: false,
                    weight: w,
                },
                cover_model::CoverTerm {
                    col: 2,
                    sense_one: false,
                    weight: w,
                },
            ],
            rhs: w,
        }],
        pack_rows: Vec::new(),
        cover_row_duals: vec![0.0],
        pack_row_duals: Vec::new(),
        col_cover_rows: vec![
            vec![cover_model::CoverColOcc {
                row: 0,
                sense_one: true,
                weight: 1,
            }],
            vec![cover_model::CoverColOcc {
                row: 0,
                sense_one: false,
                weight: w,
            }],
            vec![cover_model::CoverColOcc {
                row: 0,
                sense_one: false,
                weight: w,
            }],
        ],
        col_pack_rows: vec![Vec::new(), Vec::new(), Vec::new()],
    };
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let sol = super::greedy::run_greedy_and_prune(&cm, &[10.0, 1.0, 100.0], None, &mut frame, None);
    let _ = frame.finish();
    // Selecting y1=1 alone keeps cov_sum = 5e18 >= rhs (5e18), and y1=1 is strictly optimal or
    // empty selection leaves cov_sum = 10e18 >= 5e18 (cost 0, feasible!).
    assert_eq!(sol.cover_violations, 0);
    assert_eq!(sol.pack_violations, 0);
    // Also verify `breaks_blocked_complement` does not falsely fire when selecting y1=1.
    assert!(!super::greedy::breaks_blocked_complement(
        &cm,
        1,
        &[i128::from(w) * 2],
        &[0],
    ));
}
