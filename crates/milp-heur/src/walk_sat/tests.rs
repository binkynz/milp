use milp_core::{clock, domain, problem, util};
use milp_model::kernel::{model, structure};
use milp_model::policy;

use super::breakout;
use super::guard;
use super::pass;
use super::rows;
use super::scoring;
use crate::budget_contract_tests;
use crate::{row_eval, verify};

fn run_walk_sat(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&milp_core::space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    cfg: super::WalkSatConfig,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<crate::PrimalCandidate>, crate::HeurError> {
    let opts = super::WalkSatSuiteOpts {
        cfg,
        local_boxes: None,
        defer_completion: false,
        active_slot: 0,
        pre_lp_seed: None,
    };
    match super::run_walk_sat_in_suite(km, st_opt, relaxation, lp_policy, opts, cancel, clock)? {
        super::verify::completion_stage::RuleOutcome::Candidate(c) => Ok(Some(c)),
        super::verify::completion_stage::RuleOutcome::PendingSkeletons(_)
        | super::verify::completion_stage::RuleOutcome::None => Ok(None),
    }
}

fn run_walk_sat_pass(
    ctx: &pass::WalkPassContext<'_>,
    seed_vals: Vec<i64>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<Vec<i64>> {
    let mut memo = guard::RunMemo::default();
    let ended =
        pass::run_walk_sat_pass_with_completion(ctx, seed_vals, None, &mut memo, cancel, clock)
            .expect("pass ok");
    match ended.into_partial() {
        Some(pass::WalkPassOutcome::Skeleton(vals)) => Some(vals),
        Some(pass::WalkPassOutcome::Candidate(_) | pass::WalkPassOutcome::None) | None => None,
    }
}

#[test]
fn walk_sat_feasibility_and_cutoff_find_improving_solutions() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    let x3 = b.add_binary().expect("x3");

    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64), (x3, 1_i64)],
        problem::scalar::LinearRange::eq(2_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("sum eq 2");
    b.add_linear(
        [(x0, 1_i64), (x3, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("cover");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 10_i64), (x1, 1_i64), (x2, 2_i64), (x3, 3_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("level");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let res = run_walk_sat(
        &km,
        None,
        None,
        &policy::LpBridgePolicy::default(),
        super::WalkSatConfig {
            mode: super::WalkSatMode::Cutoff {
                target_objective: 6,
            },
            ..Default::default()
        },
        None,
        frame.clock_mut(),
    )
    .expect("ok");
    let _ = frame.finish();
    assert!(res.is_some());
}

#[test]
fn piecewise_sweep_matches_brute_force_landing_scores() {
    let mut b = problem::builder::Builder::new();
    let x = b.add_integer(-5_i64, 7_i64).expect("x");
    let y = b.add_integer(0_i64, 4_i64).expect("y");
    b.add_linear(
        [(x, 3_i64), (y, 1_i64)],
        problem::scalar::LinearRange::between(4_i64, 11_i64).expect("rng1"),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("r1");
    b.add_linear(
        [(x, -2_i64), (y, 2_i64)],
        problem::scalar::LinearRange::ge(-3_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("r2");
    b.add_linear(
        [(x, 5_i64)],
        problem::scalar::LinearRange::le(17_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
    )
    .expect("r3");
    b.add_linear(
        [(x, -4_i64)],
        problem::scalar::LinearRange::le(9_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(3)),
    )
    .expect("r4");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let weights = [3_u64, 5_u64, 2_u64, 7_u64];

    for x_cur in -5_i64..=7_i64 {
        for y_cur in 0_i64..=4_i64 {
            let vals = [x_cur, y_cur];
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut f = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
            let inc = row_eval::IncrementalRows::from_model_widened_continuous(&km, &vals, &mut f)
                .expect("inc");
            let _ = f.finish();
            let obj = vec![0_i64; 2];
            let view = rows::ScoreView {
                km: &km,
                inc: &inc,
                lin_weights: &weights,
                obj_coeffs: &obj,
                cutoff: None,
            };
            let cbox = milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(-5),
                upper: domain::Endpoint::Finite(7),
                integrality: problem::column::Integrality::Integer,
            };
            let mut jump_scratch = rows::JumpScratch::default();
            let (got_shift, got_score, got_work) = scoring::compute_best_jump_with_flag(
                &view,
                0,
                x_cur,
                &cbox,
                false,
                &mut jump_scratch,
            );
            // Four incidences priced by the sorted sweep: `3 * deg + 1`.
            assert_eq!(got_work, 13, "x={x_cur}, y={y_cur}");
            let mut expected: Option<(i128, i128)> = None;
            for x_cand in -5_i64..=7_i64 {
                if x_cand == x_cur {
                    continue;
                }
                let shift = i128::from(x_cand) - i128::from(x_cur);
                let saving = -inc.delta_weighted_violation(&km, 0, x_cur, x_cand, &weights);
                if expected.is_none_or(|(es, et)| {
                    saving > es
                        || (saving == es
                            && (shift.abs() < et.abs() || (shift.abs() == et.abs() && shift < et)))
                }) {
                    expected = Some((saving, shift));
                }
            }
            let (exp_score, exp_shift) = expected.expect("has move");
            assert_eq!(got_shift, Some(exp_shift), "x={x_cur}, y={y_cur}");
            assert_eq!(got_score, exp_score, "x={x_cur}, y={y_cur}");
        }
    }
}

#[test]
fn walk_sat_two_var_guard_escape_solves_zero_obj_coupled_vub_card_across_permutations() {
    for &(items, groups, k_cap) in &[(30_usize, 15_usize, 2_usize), (60, 25, 2), (100, 30, 3)] {
        for perm_mode in [0_usize, 1, 2] {
            let mut group_covers: Vec<Vec<usize>> = Vec::with_capacity(groups);
            for g in 0..groups {
                let mut covered = Vec::new();
                for p in 0..items {
                    let miss_a = (g.saturating_mul(3).saturating_add(1)) % items;
                    let miss_b = (g.saturating_mul(5).saturating_add(7)) % items;
                    let skip = if g < k_cap {
                        p % k_cap != g && (p == miss_a || p == miss_b)
                    } else {
                        p == miss_a || p == miss_b
                    };
                    if !skip {
                        covered.push(p);
                    }
                }
                group_covers.push(covered);
            }

            let mut x_specs = Vec::new();
            for (g, cov) in group_covers.iter().enumerate() {
                for &p in cov {
                    x_specs.push((g, p));
                }
            }
            let n_base = groups + 1;
            let total = n_base + x_specs.len();
            let mut order: Vec<usize> = (0..total).collect();
            match perm_mode {
                1 => order.reverse(),
                2 => order.sort_by_key(|&i| (i.wrapping_mul(2_654_435_761)) % 1_000_003),
                _ => {}
            }

            let mut b = problem::builder::Builder::new();
            let mut logical_to_col = vec![problem::column::Id::new(0); total];
            for &log_idx in &order {
                let cid = if log_idx == groups {
                    b.add_integer(0, i64::try_from(items.saturating_mul(24)).unwrap_or(100))
                        .expect("tmax")
                } else {
                    b.add_binary().expect("bin")
                };
                if let Some(slot) = logical_to_col.get_mut(log_idx) {
                    *slot = cid;
                }
            }

            let u_cols: Vec<_> = (0..groups)
                .filter_map(|g| logical_to_col.get(g).copied())
                .collect();
            let t_max = logical_to_col.get(groups).copied().expect("tmax");
            let tag = problem::constraint::Tag::new(0);

            b.add_linear(
                u_cols.iter().map(|&u| (u, 1_i64)),
                problem::scalar::LinearRange::le(i64::try_from(k_cap).unwrap_or(2)),
                problem::constraint::Origin::Model(tag),
            )
            .expect("u_cap");

            let mut item_rows: Vec<Vec<(problem::column::Id, i64)>> = vec![Vec::new(); items];
            let mut epi_rows: Vec<Vec<(problem::column::Id, i64)>> =
                vec![vec![(t_max, -1_i64)]; groups];

            for (x_idx, &(g, p)) in x_specs.iter().enumerate() {
                let x_col = logical_to_col.get(n_base + x_idx).copied().expect("x");
                let u_g = u_cols.get(g).copied().expect("u_g");
                b.add_linear(
                    [(x_col, 1_i64), (u_g, -1_i64)],
                    problem::scalar::LinearRange::le(0_i64),
                    problem::constraint::Origin::Model(tag),
                )
                .expect("vub");
                if let Some(ir) = item_rows.get_mut(p) {
                    ir.push((x_col, 1_i64));
                }
                if let Some(er) = epi_rows.get_mut(g) {
                    let dur = i64::try_from(((g + p) % 17) + 4).unwrap_or(5);
                    er.push((x_col, dur));
                }
            }

            if perm_mode == 1 {
                item_rows.reverse();
                epi_rows.reverse();
            }
            for er in epi_rows {
                b.add_linear(
                    er,
                    problem::scalar::LinearRange::le(0_i64),
                    problem::constraint::Origin::Model(tag),
                )
                .expect("epi");
            }
            for ir in item_rows {
                b.add_linear(
                    ir,
                    problem::scalar::LinearRange::eq(1_i64),
                    problem::constraint::Origin::Model(tag),
                )
                .expect("item");
            }

            b.add_level(
                problem::objective::Sense::Minimize,
                Vec::<(problem::column::Id, i64)>::new(),
                1_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("l0");

            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
            let cand = run_walk_sat(
                &km,
                None,
                None,
                &policy::LpBridgePolicy::default(),
                super::WalkSatConfig::default(),
                None,
                frame.clock_mut(),
            )
            .expect("ok");
            let _ = frame.finish();
            assert!(
                cand.is_some(),
                "walk_sat failed for ({items}x{groups}, K={k_cap}, perm={perm_mode})"
            );
        }
    }
}

#[test]
fn walk_sat_charges_ticks_on_unmovable_broken_rows_and_skips_infeasible_lp_completion() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let z = b.add_continuous(0_i64, 10_i64).expect("z");
    // Individually feasible rows forming a jointly pure-integer infeasible system plus mixed epigraph row.
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("infeas_ge");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::le(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("infeas_le");
    b.add_linear(
        [(x0, 1_i64), (z, -1_i64)],
        problem::scalar::LinearRange::le(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
    )
    .expect("epi");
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
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let cand = run_walk_sat(
        &km,
        None,
        None,
        &policy::LpBridgePolicy::default(),
        super::WalkSatConfig::default(),
        None,
        frame.clock_mut(),
    )
    .expect("ok");
    let spent = frame.finish();
    assert!(cand.is_none());
    assert!(spent > 0);
    assert!(clk.family_count(clock::CounterFamily::Polish) > 0);
    // Pure-integer violation prevents spawning continuous LP completion.
    assert_eq!(clk.family_count(clock::CounterFamily::Engine), 0);
}

#[test]
fn walk_sat_reserves_completion_budget_on_mixed_integer_cutoff_search() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let z = b.add_continuous(0_i64, 10_i64).expect("z");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cov");
    b.add_linear(
        [(x0, 2_i64), (x1, 3_i64), (z, -1_i64)],
        problem::scalar::LinearRange::le(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("epi");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(z, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");

    let wu = clock::DetClock::work_units_to_sub_ticks;
    let budget = wu(24_576);
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
    let cand = run_walk_sat(
        &km,
        None,
        None,
        &policy::LpBridgePolicy::default(),
        super::WalkSatConfig {
            mode: super::WalkSatMode::Cutoff {
                target_objective: 0,
            },
            ..Default::default()
        }
        .with_frame_budget(Some(budget)),
        None,
        frame.clock_mut(),
    )
    .expect("ok");
    let _ = frame.finish();
    assert!(
        cand.is_some(),
        "CutoffJump with local frame budget reserve must complete continuous columns"
    );
}

#[test]
fn walk_sat_mixed_fallbacks_solve_unwidened_coupled_and_pure_integer_core_models() {
    // 1. Coupled mixed model where widened continuous bounds make WidenedContinuous think
    //    everything is already satisfied at seed (x=0, y=0) or stalled on coupled tension,
    //    while UnwidenedAllColumns steps continuous flow c along with binary y to feasibility.
    let mut b1 = problem::builder::Builder::new();
    let y0 = b1.add_binary().expect("y0");
    let y1 = b1.add_binary().expect("y1");
    let c0 = b1.add_continuous(0_i64, 10_i64).expect("c0");
    let c1 = b1.add_continuous(0_i64, 10_i64).expect("c1");
    // VUB capacity: c0 <= 5*y0, c1 <= 5*y1; Demand: c0 + c1 >= 4; Coupling: y0 + y1 == 1.
    b1.add_linear(
        [(c0, 1_i64), (y0, -5_i64)],
        problem::scalar::LinearRange::le(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("vub0");
    b1.add_linear(
        [(c1, 1_i64), (y1, -5_i64)],
        problem::scalar::LinearRange::le(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("vub1");
    b1.add_linear(
        [(c0, 1_i64), (c1, 1_i64)],
        problem::scalar::LinearRange::ge(4_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
    )
    .expect("dem");
    b1.add_linear(
        [(y0, 1_i64), (y1, 1_i64)],
        problem::scalar::LinearRange::eq(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(3)),
    )
    .expect("eq");
    b1.add_level(
        problem::objective::Sense::Minimize,
        [(y0, 2_i64), (y1, 3_i64), (c0, 1_i64), (c1, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let p1 = b1.build().expect("p1");
    let km1 = model::Model::from_problem(&p1).expect("km1");
    let mut clk1 = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let budget1 = clock::DetClock::work_units_to_sub_ticks(131_072);
    let mut f1 = clk1.push_frame(clock::QuantizedCap::from_sub_ticks(budget1));
    let st1 = structure::Structure::extract_from_model(&km1, f1.clock_mut());
    let pass1_ctx = pass::WalkPassContext {
        km: &km1,
        st: &st1,
        active_slot: 0,
        boxes: &[
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(1),
                integrality: problem::column::Integrality::Integer,
            },
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(1),
                integrality: problem::column::Integrality::Integer,
            },
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(10),
                integrality: problem::column::Integrality::Continuous,
            },
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(10),
                integrality: problem::column::Integrality::Continuous,
            },
        ],
        obj_coeffs: &[2, 3, 1, 1],
        cfg: super::WalkSatConfig::default(),
        row_mode: row_eval::RowFilterMode::AllColumns,
        pass_cap_sub_ticks: budget1,
        has_completion_reserve: false,
        rng_salt: 1,
        on_failed_completion: pass::FailedCompletion::Perturb,
    };
    let uw_vals = run_walk_sat_pass(&pass1_ctx, vec![0, 0, 0, 0], None, f1.clock_mut())
        .expect("UnwidenedAllColumns must find feasible coupled point from zero seed");
    let _ = f1.finish();
    assert_eq!(
        uw_vals.first().copied().unwrap_or(0) + uw_vals.get(1).copied().unwrap_or(0),
        1
    );

    // 2. Model requiring fractional continuous value (2*z == x0) alongside pure-integer
    //    covering rows: UnwidenedAllColumns (integer steps) cannot satisfy 2*z == 1, while
    //    PureIntegerRows solves the pure-integer core and LP completion sets z = 0.5.
    let mut b2 = problem::builder::Builder::new();
    let x0 = b2.add_binary().expect("x0");
    let x1 = b2.add_binary().expect("x1");
    let z = b2.add_continuous(0_i64, 5_i64).expect("z");
    b2.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::eq(2_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("pure_eq");
    b2.add_linear(
        [(x0, 1_i64), (z, -2_i64)],
        problem::scalar::LinearRange::eq(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("frac_cont");
    b2.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 2_i64), (x1, 3_i64), (z, 2_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let p2 = b2.build().expect("p2");
    let km2 = model::Model::from_problem(&p2).expect("km2");
    let mut clk2 = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let budget2 = clock::DetClock::work_units_to_sub_ticks(131_072);
    let mut f2 = clk2.push_frame(clock::QuantizedCap::from_sub_ticks(budget2));
    let pure_res = run_walk_sat(
        &km2,
        None,
        None,
        &policy::LpBridgePolicy::default(),
        super::WalkSatConfig::default().with_frame_budget(Some(budget2)),
        None,
        f2.clock_mut(),
    )
    .expect("ok")
    .expect("run_walk_sat must solve mixed model with fractional continuous equality");
    let _ = f2.finish();
    assert_eq!(
        pure_res.objective,
        milp_exact::number::Rational::from(6_i64)
    );
}

#[test]
fn walk_sat_deferred_mixed_feas_yields_to_fallbacks() {
    // Coupled mixed model where `x0 + x1 == 2` and `x0 - 2*z == 0` requires
    // PureIntegerRows (or UnwidenedAllColumns) + LP completion, and running via
    // `run_walk_sat_in_suite` with `defer_completion: true` must roll the budget the
    // widened pass leaves forward and return a valid pending skeleton that completes to
    // obj == 6.
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let z = b.add_continuous(0_i64, 5_i64).expect("z");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::eq(2_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("pure_eq");
    b.add_linear(
        [(x0, 1_i64), (z, -2_i64)],
        problem::scalar::LinearRange::eq(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("frac_cont");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 2_i64), (x1, 3_i64), (z, 2_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");

    let budget = clock::DetClock::work_units_to_sub_ticks(65_536);
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame_sub_ticks(budget);
    let lp_pol = policy::LpBridgePolicy::default();
    let out = super::run_walk_sat_in_suite(
        &km,
        None,
        None,
        &lp_pol,
        super::WalkSatSuiteOpts {
            cfg: super::WalkSatConfig::default().with_frame_budget(Some(budget)),
            local_boxes: None,
            defer_completion: true,
            active_slot: 0,
            pre_lp_seed: None,
        },
        None,
        frame.clock_mut(),
    )
    .expect("walk_sat_in_suite ok");
    let _ = frame.finish();

    let crate::verify::completion_stage::RuleOutcome::PendingSkeletons(skeletons) = out else {
        panic!("expected PendingSkeletons when defer_completion=true, got {out:?}");
    };
    let first = skeletons.first().expect("non-empty pending skeletons");
    let mut comp_frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let cand = crate::verify::completion_stage::skeleton::complete_pending_skeleton(
        &km,
        first,
        crate::verify::completion_stage::skeleton::SkeletonCompletionCtx {
            lp_policy: &lp_pol,
            live_lp: None,
            warm: None,
            work_cap: clock::QuantizedCap::from_ticks(1_000),
            cancel: None,
        },
        comp_frame.clock_mut(),
    )
    .expect("complete ok")
    .candidate
    .expect("completed candidate");
    let _ = comp_frame.finish();
    assert_eq!(cand.objective, milp_exact::number::Rational::from(6_i64));
}

#[test]
fn relaxed_pass_reserve_preserves_lp_free_fallback_with_pre_lp_seed() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64)],
        problem::scalar::LinearRange::eq(2_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("sum");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 1_i64), (x1, 2_i64), (x2, 3_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let relaxation = milp_core::space::Relaxed::new(vec![0.5_f64, 0.5_f64, 0.5_f64]);
    let seed = [1_i64, 1_i64, 0_i64];
    let lp_pol = policy::LpBridgePolicy::default();
    let budget = clock::DetClock::work_units_to_sub_ticks(32_768);

    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame_sub_ticks(budget);
    let out = super::run_walk_sat_in_suite(
        &km,
        None,
        Some(&relaxation),
        &lp_pol,
        super::WalkSatSuiteOpts {
            cfg: super::WalkSatConfig::default()
                .with_frame_budget(Some(budget))
                .with_relaxed_reserve(super::RelaxedPassReserve::ReserveLpFree),
            local_boxes: None,
            defer_completion: false,
            active_slot: 0,
            pre_lp_seed: Some(&seed),
        },
        None,
        frame.clock_mut(),
    )
    .expect("walk_sat_in_suite ok");
    let _ = frame.finish();
    assert!(matches!(
        out,
        crate::verify::completion_stage::RuleOutcome::Candidate(_)
    ));
}

#[test]
fn walk_sat_continues_past_lp_infeasible_pure_integer_skeleton_when_not_deferred() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let z = b.add_continuous(0_i64, 10_i64).expect("z");
    // Pure-integer row holds at [1, 0], [0, 1], [1, 1]; yet [1, 0] forces 5 <= z <= 2 (LP infeasible).
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cover");
    b.add_linear(
        [(z, 1_i64), (x0, -5_i64)],
        problem::scalar::LinearRange::ge(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("lb_z");
    b.add_linear(
        [(z, 1_i64), (x1, -10_i64)],
        problem::scalar::LinearRange::le(2_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
    )
    .expect("ub_z");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 1_i64), (x1, 100_i64), (z, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");

    let boxes = vec![
        milp_model::kernel::trail::ColBox {
            lower: domain::Endpoint::Finite(0),
            upper: domain::Endpoint::Finite(1),
            integrality: problem::column::Integrality::Integer,
        },
        milp_model::kernel::trail::ColBox {
            lower: domain::Endpoint::Finite(0),
            upper: domain::Endpoint::Finite(1),
            integrality: problem::column::Integrality::Integer,
        },
        milp_model::kernel::trail::ColBox {
            lower: domain::Endpoint::Finite(0),
            upper: domain::Endpoint::Finite(10),
            integrality: problem::column::Integrality::Continuous,
        },
    ];
    let obj_coeffs = [1_i64, 100_i64, 1_i64];
    let lp_pol = policy::LpBridgePolicy::default();
    let budget = clock::DetClock::work_units_to_sub_ticks(131_072);
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame_sub_ticks(budget);
    let st = structure::Structure::extract_from_model(&km, frame.clock_mut());
    let pass_ctx = pass::WalkPassContext {
        km: &km,
        st: &st,
        active_slot: 0,
        boxes: &boxes,
        obj_coeffs: &obj_coeffs,
        cfg: super::WalkSatConfig::default().with_frame_budget(Some(budget)),
        row_mode: row_eval::RowFilterMode::PureIntegerRows,
        pass_cap_sub_ticks: budget,
        has_completion_reserve: false,
        rng_salt: 7,
        on_failed_completion: pass::FailedCompletion::Perturb,
    };
    let comp = pass::InLoopCompletion {
        lp_policy: &lp_pol,
        source: crate::CandidateSource::Rounding,
        rule: Some(crate::RuleFamily::FeasibilityJump),
        active_slot: 0,
    };
    // Seed [1, 0, 0] satisfies pure-integer row x0+x1>=1, fails continuous LP, and must perturb & solve.
    let out = pass::run_walk_sat_pass_with_completion(
        &pass_ctx,
        vec![1, 0, 0],
        Some(comp),
        &mut guard::RunMemo::default(),
        None,
        frame.clock_mut(),
    )
    .expect("pass ok");
    let _ = frame.finish();
    let clock::Budgeted::Complete(pass::WalkPassOutcome::Candidate(cand)) = out else {
        panic!("expected WalkPassOutcome::Candidate after escaping LP-infeasible skeleton");
    };
    assert_eq!(
        cand.values.get(1).cloned(),
        Some(milp_exact::number::Rational::one())
    );
}

#[test]
fn breakout_repair_recovers_feasible_point_and_polishes_objective() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64)],
        problem::scalar::LinearRange::ge(2_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cov");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 10_i64), (x1, 1_i64), (x2, 2_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let boxes = vec![
        milp_model::kernel::trail::ColBox {
            lower: domain::Endpoint::Finite(0),
            upper: domain::Endpoint::Finite(1),
            integrality: problem::column::Integrality::Integer,
        };
        3
    ];
    let obj = [10_i64, 1_i64, 2_i64];
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let cap = clock::DetClock::work_units_to_sub_ticks(16_384);
    let target = breakout::BreakoutTarget {
        km: &km,
        boxes: &boxes,
        obj_coeffs: &obj,
        idle_sweeps: super::JUMP_IDLE_SWEEPS,
        cancel: None,
    };
    let repaired = breakout::run_breakout_repair(&target, &[0, 0, 0], cap, &mut clk)
        .expect("breakout must repair [0, 0, 0]");
    assert_eq!(repaired.iter().sum::<i64>(), 2);
}

#[test]
fn dense_row_above_4096_cols_receives_score_updates_and_scaled_completion_cap() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let big_cap = wu(4_194_304);
    assert_eq!(
        pass::walk_sat_completion_cap_sub(100, 20, big_cap, Some(wu(10_000))),
        wu(65_536)
    );
    assert_eq!(
        pass::walk_sat_completion_cap_sub(100, 20, big_cap, Some(wu(100_000))),
        wu(400_000)
    );
    assert_eq!(
        pass::walk_sat_completion_cap_sub(100, 20, big_cap, Some(wu(1_000_000))),
        wu(4_000_000)
    );
    assert_eq!(
        pass::walk_sat_completion_cap_sub(100, 20, wu(32_768), Some(wu(100_000))),
        wu(32_768)
    );
    assert_eq!(
        pass::walk_sat_completion_cap_sub(100, 20, big_cap, None),
        wu(8_192)
    );
    assert_eq!(
        pass::walk_sat_completion_cap_sub(2_000, 500, big_cap, None),
        wu(64_000)
    );

    let n = 4_500_usize;
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
    b.add_linear(
        vars.iter().map(|&c| (c, 1_i64)),
        problem::scalar::LinearRange::ge(2_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("wide cover");
    b.add_level(
        problem::objective::Sense::Minimize,
        vars.iter().map(|&c| (c, 1_i64)),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let boxes = vec![
        milp_model::kernel::trail::ColBox {
            lower: domain::Endpoint::Finite(0),
            upper: domain::Endpoint::Finite(1),
            integrality: problem::column::Integrality::Integer,
        };
        n
    ];
    let obj = vec![1_i64; n];
    let vals = vec![0_i64; n];
    let inc = row_eval::IncrementalRows::from_model_with_mode(
        &km,
        &vals,
        row_eval::RowFilterMode::WidenedContinuous,
        &mut frame,
    )
    .expect("inc");
    let mut scores = rows::JumpScores::new(&km, &boxes, false, &mut frame);
    let init_view = rows::ScoreView {
        km: &km,
        inc: &inc,
        lin_weights: &[1_u64],
        obj_coeffs: &obj,
        cutoff: None,
    };
    for c in 0..n {
        if let Some(bx) = boxes.get(c) {
            let _ = scores.reland(&init_view, c, 0, bx);
        }
    }
    let guard = guard::GuardGraph::empty(n);
    let mut state = super::WalkSatState {
        prob: super::WalkProblem {
            km: &km,
            active_slot: 0,
            boxes: &boxes,
            obj_coeffs: &obj,
            guard: &guard,
        },
        vals,
        inc,
        penalty: super::WalkPenalty {
            lin_weights: vec![1_u64],
            cutoff: None,
            scores,
        },
        scratch: super::WalkScratch {
            eq_zeros: None,
            hub_cover: rows::HubCover::new(n),
            visited: rows::StampSet::new(n),
            skipped_ind_card: Vec::new(),
            skipped_cut: Vec::new(),
            ind_card_neighbors: Vec::new(),
        },
    };
    let moved = state.apply_jump_move(0, &mut frame);
    let _ = frame.finish();
    assert!(moved);
    // Column 4499 (beyond old 4096 cutoff) must have its neighbor score updated from 1 to 1 (still saving 1, not stale)
    // when moving col 0 reduced violation from 2 to 1; and after moving col 1 too, violation hits 0.
    assert_eq!(state.total_violated(), 1);
}

#[test]
fn breakout_repair_terminates_cleanly_on_continuous_zero_cost_and_untracked_overflow_rows() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let huge_cap = wu(10_000_000);

    // 1) Continuous-only violated constraint with zero-cost fixed integers: no movable column
    // exists, so breakout_repair exits cleanly in well under huge_cap without spinning.
    {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let z = b.add_continuous(0_i64, 1_i64).expect("z");
        b.add_linear(
            [(x0, 2_i64), (z, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("mixed_ge2");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 0_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let boxes = vec![
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(0),
                integrality: problem::column::Integrality::Integer,
            },
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(1),
                integrality: problem::column::Integrality::Continuous,
            },
        ];
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let target = breakout::BreakoutTarget {
            km: &km,
            boxes: &boxes,
            obj_coeffs: &[0, 1],
            idle_sweeps: super::JUMP_IDLE_SWEEPS,
            cancel: None,
        };
        let res = breakout::run_breakout_repair(&target, &[0, 0], huge_cap, &mut clk);
        assert!(res.is_none());
        assert!(
            clk.spent_sub_ticks() < wu(4_096),
            "continuous-only infeasible breakout must exit immediately without spinning (spent {})",
            clk.spent_sub_ticks()
        );
    }

    // 2) Overflowed linear row (`linear_activity == None`) with zero-cost movable integers:
    // breakout_repair skips `linear_activity == None` rows and exits cleanly without spinning.
    {
        let mut b = problem::builder::Builder::new();
        let xs: Vec<_> = (0..8).map(|_| b.add_integer(0, 10).expect("x")).collect();
        let terms: Vec<_> = xs.iter().map(|&c| (c, 1_i64)).collect();
        b.add_linear(
            terms,
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("overflow_row");
        b.add_level(
            problem::objective::Sense::Minimize,
            Vec::<(problem::column::Id, i64)>::new(),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let boxes = vec![
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(10),
                integrality: problem::column::Integrality::Integer,
            };
            8
        ];
        let obj = vec![0_i64; 8];
        let mut values = vec![10_i64; 8];
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame_sub_ticks(huge_cap);
        let mut inc = crate::row_eval::IncrementalRows::from_model_widened_continuous(
            &km, &values, &mut frame,
        )
        .expect("inc");
        if let Some(o) = inc.linear.overflowed.get_mut(0) {
            *o = true;
            inc.linear.violated.insert(0);
        }
        let target = breakout::BreakoutTarget {
            km: &km,
            boxes: &boxes,
            obj_coeffs: &obj,
            idle_sweeps: super::JUMP_IDLE_SWEEPS,
            cancel: None,
        };
        let res =
            breakout::run_breakout_repair_with_rows(&target, &mut values, &mut inc, &mut frame);
        let _ = frame.finish();
        assert!(res.is_none());
        assert!(
            clk.spent_sub_ticks() < wu(4_096),
            "overflowed linear_activity==None breakout must exit cleanly without spinning (spent {})",
            clk.spent_sub_ticks()
        );
    }
}

#[test]
fn dense_scan_charge_is_one_scan_op_per_eight_entries_across_lengths() {
    for &(len, expected) in &[
        (0_usize, 1_u64),
        (1, 1),
        (7, 1),
        (8, 1),
        (9, 2),
        (1_000, 125),
        (65_537, 8_193),
    ] {
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
        scoring::charge_dense_scan(&mut frame, len);
        let _ = frame.finish();
        assert_eq!(
            clk.family_count(clock::CounterFamily::Scan),
            expected,
            "len={len}"
        );
    }
}

#[test]
fn scan_backlog_charges_whole_ops_and_carries_remainder_across_lengths() {
    for &(len, whole, rem) in &[
        (0_usize, 0_u64, 0_usize),
        (7, 0, 7),
        (8, 1, 0),
        (9, 1, 1),
        (1_023, 127, 7),
        (65_537, 8_192, 1),
    ] {
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
        let mut backlog = len;
        let expired = scoring::charge_scan_backlog(&mut frame, &mut backlog);
        let _ = frame.finish();
        assert!(!expired, "len={len}");
        assert_eq!(backlog, rem, "len={len}");
        assert_eq!(
            clk.family_count(clock::CounterFamily::Scan),
            whole,
            "len={len}"
        );
    }
}

#[test]
fn reland_work_scales_with_column_incidences_and_cutoff_term() {
    for &k in &[1_usize, 2, 3, 8] {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0_i64, 10_i64).expect("x");
        let ys: Vec<_> = (0..k).map(|_| b.add_binary().expect("y")).collect();
        for &y in &ys {
            b.add_linear(
                [(x, 1_i64), (y, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("row");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let ncols = k + 1;
        let mut boxes = vec![
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(1),
                integrality: problem::column::Integrality::Integer,
            };
            ncols
        ];
        if let Some(bx) = boxes.first_mut() {
            bx.upper = domain::Endpoint::Finite(10);
        }
        let mut obj = vec![0_i64; ncols];
        if let Some(o) = obj.first_mut() {
            *o = 1;
        }
        let vals = vec![0_i64; ncols];
        let weights = vec![1_u64; k];
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let inc = row_eval::IncrementalRows::from_model_with_mode(
            &km,
            &vals,
            row_eval::RowFilterMode::WidenedContinuous,
            &mut frame,
        )
        .expect("inc");
        let mut scores = rows::JumpScores::new(&km, &boxes, false, &mut frame);
        let k_u64 = u64::try_from(k).expect("k");
        let x_box = boxes.first().copied().expect("x box");
        let y_box = boxes.get(1).copied().expect("y box");

        let plain = rows::ScoreView {
            km: &km,
            inc: &inc,
            lin_weights: &weights,
            obj_coeffs: &obj,
            cutoff: None,
        };
        assert_eq!(scores.reland(&plain, 0, 0, &x_box), 3 * k_u64 + 1, "k={k}");
        assert_eq!(scores.reland(&plain, 1, 0, &y_box), 4, "k={k}");

        let with_cutoff = rows::ScoreView {
            km: &km,
            inc: &inc,
            lin_weights: &weights,
            obj_coeffs: &obj,
            cutoff: Some(rows::CutoffRow::new(5, &obj, &vals)),
        };
        // The objective cutoff adds one priced incidence only to columns with nonzero cost.
        assert_eq!(
            scores.reland(&with_cutoff, 0, 0, &x_box),
            3 * (k_u64 + 1) + 1,
            "k={k}"
        );
        assert_eq!(scores.reland(&with_cutoff, 1, 0, &y_box), 4, "k={k}");
        let _ = frame.finish();
    }
}

#[test]
fn cutoff_pass_stops_at_first_feasible_point_with_linear_charged_work_across_scales() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    for &n in &[64_usize, 256, 1_024] {
        let mut b = problem::builder::Builder::new();
        let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        for pair in xs.chunks_exact(2) {
            b.add_linear(
                pair.iter().map(|&c| (c, 1_i64)),
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("pair cover");
        }
        let first = xs.first().copied().expect("x0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(first, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let boxes = vec![
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(1),
                integrality: problem::column::Integrality::Integer,
            };
            n
        ];
        let mut obj = vec![0_i64; n];
        if let Some(o) = obj.first_mut() {
            *o = 1;
        }

        // Pass cap and idle limit far above the real work, so only the pass's own
        // termination rule (stop once every row and the cutoff hold) can end it early.
        let huge = wu(1_u64 << 30);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut f = clk.push_frame_sub_ticks(huge);
        let st = structure::Structure::extract_from_model(&km, f.clock_mut());
        let ctx = pass::WalkPassContext {
            km: &km,
            st: &st,
            active_slot: 0,
            boxes: &boxes,
            obj_coeffs: &obj,
            cfg: super::WalkSatConfig {
                mode: super::WalkSatMode::Cutoff {
                    target_objective: 1,
                },
                ..Default::default()
            },
            row_mode: row_eval::RowFilterMode::WidenedContinuous,
            pass_cap_sub_ticks: huge,
            has_completion_reserve: false,
            rng_salt: 0,
            on_failed_completion: pass::FailedCompletion::Perturb,
        };
        let before = f.elapsed_sub_ticks();
        let vals = run_walk_sat_pass(&ctx, vec![0_i64; n], None, f.clock_mut())
            .expect("pair covers with a loose cutoff must be repaired");
        let spent = f.elapsed_sub_ticks().saturating_sub(before);
        let _ = f.finish();

        assert_eq!(vals.len(), n);
        for pair in vals.chunks_exact(2) {
            assert!(pair.iter().sum::<i64>() >= 1, "n={n}: uncovered pair");
        }
        assert!(
            scoring::evaluate_i64_obj(&obj, &vals) <= 1,
            "n={n}: cutoff violated"
        );
        // Repairing n/2 two-column rows costs O(n) priced operations. Continuing to iterate
        // after the point is feasible would add at least one priced op (80 sub-ticks) per
        // idle iteration over `192 * n` iterations, i.e. more than 15 work units per column.
        let n_u64 = u64::try_from(n).expect("n");
        assert!(spent > 0, "n={n}");
        assert!(
            spent <= wu(4).saturating_mul(n_u64),
            "n={n}: pass charged {spent} sub-ticks, expected O(n) work"
        );
        assert!(spent < huge, "n={n}");
    }
}

/// Builds `n` VUB blocks `c_i <= 5 y_i` (binary `y_i`, continuous `c_i` in `[0, 10]`) with
/// a demand row `sum c_i >= 3`, minimizing `sum (y_i + c_i)`.
fn vub_demand_model(n: usize) -> model::Model {
    let mut b = problem::builder::Builder::new();
    let mut ys = Vec::with_capacity(n);
    let mut cs = Vec::with_capacity(n);
    for i in 0..n {
        let y = b.add_binary().expect("y");
        let c = b.add_continuous(0_i64, 10_i64).expect("c");
        b.add_linear(
            [(c, 1_i64), (y, -5_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(
                u32::try_from(i).unwrap_or(0),
            )),
        )
        .expect("vub");
        ys.push(y);
        cs.push(c);
    }
    b.add_linear(
        cs.iter().map(|&c| (c, 1_i64)),
        problem::scalar::LinearRange::ge(3_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(
            u32::try_from(n).unwrap_or(0),
        )),
    )
    .expect("demand");
    b.add_level(
        problem::objective::Sense::Minimize,
        ys.iter().chain(cs.iter()).map(|&c| (c, 1_i64)),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");

    model::Model::from_problem(&prob).expect("km")
}

#[test]
fn hub_cover_matches_violated_long_rows_reached_through_partners_across_ladder() {
    for &n in &[2_usize, 5, 17, 60] {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let ys: Vec<_> = (0..n).map(|_| b.add_binary().expect("y")).collect();
        let mut xs = Vec::new();
        for (k, &y) in ys.iter().enumerate() {
            // Hub `k` has `1 + k % 3` clique partners, so some columns are not hubs.
            for _ in 0..=(k % 3) {
                let x = b.add_binary().expect("x");
                b.add_linear(
                    [(x, 1_i64), (y, 1_i64)],
                    problem::scalar::LinearRange::le(1_i64),
                    tag,
                )
                .expect("pair");
                xs.push(x);
            }
        }
        // Long rows over consecutive triples, all violated at zero; one violated short row.
        for t in xs.chunks_exact(3) {
            b.add_linear(
                t.iter().map(|&x| (x, 1_i64)),
                problem::scalar::LinearRange::ge(2_i64),
                tag,
            )
            .expect("long");
        }
        let (Some(&x0), Some(&x1)) = (xs.first(), xs.get(1)) else {
            continue;
        };
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            tag,
        )
        .expect("short");
        b.add_level(
            problem::objective::Sense::Minimize,
            ys.iter().map(|&y| (y, 0_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let ncols = km.num_cols();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000_000));
        let boxes: Vec<_> = km
            .columns()
            .iter()
            .map(|c| milp_model::kernel::trail::ColBox {
                lower: c.lower,
                upper: c.upper,
                integrality: c.integrality,
            })
            .collect();
        let obj = vec![0_i64; ncols];
        let vals = vec![0_i64; ncols];
        let inc = row_eval::IncrementalRows::from_model_with_mode(
            &km,
            &vals,
            row_eval::RowFilterMode::WidenedContinuous,
            &mut frame,
        )
        .expect("inc");
        let scores = rows::JumpScores::new(&km, &boxes, false, &mut frame);
        let guard = guard::build_guard_graph_and_prios(&km, &st, &scores, &mut frame);
        let lin_weights: Vec<u64> = (0..km.num_linear()).map(|r| 1 + (r as u64 % 4)).collect();
        let mut state = super::WalkSatState {
            prob: super::WalkProblem {
                km: &km,
                active_slot: 0,
                boxes: &boxes,
                obj_coeffs: &obj,
                guard: &guard,
            },
            vals,
            inc,
            penalty: super::WalkPenalty {
                lin_weights,
                cutoff: None,
                scores,
            },
            scratch: super::WalkScratch {
                eq_zeros: None,
                hub_cover: rows::HubCover::new(ncols),
                visited: rows::StampSet::new(ncols),
                skipped_ind_card: Vec::new(),
                skipped_cut: Vec::new(),
                ind_card_neighbors: Vec::new(),
            },
        };
        for round in 0..2_u64 {
            state.refresh_hub_cover(&mut frame);
            let long_violated: Vec<usize> = state
                .inc
                .violated_linear_rows()
                .iter()
                .copied()
                .filter(|&r| km.linear_terms(r).len() > 2)
                .collect();
            let in_long = |x: usize| {
                (0..km.num_linear()).any(|r| {
                    km.linear_terms(r).len() > 2
                        && km.linear_terms(r).iter().any(|t| t.column.slot() == x)
                })
            };
            let mut hubs = 0;
            for (p, edges) in guard.edges.iter().enumerate() {
                let hub = edges.len() >= 2 && edges.iter().any(|e| in_long(e.partner));
                assert_eq!(guard.is_hub.get(p).copied(), Some(hub), "n={n} p={p}");
                let expect: u64 = if hub {
                    long_violated
                        .iter()
                        .filter(|&&r| {
                            km.linear_terms(r)
                                .iter()
                                .any(|t| edges.iter().any(|e| e.partner == t.column.slot()))
                        })
                        .map(|&r| state.penalty.lin_weights.get(r).copied().unwrap_or(1))
                        .sum()
                } else {
                    0
                };
                assert_eq!(
                    state.scratch.hub_cover.get(p),
                    expect,
                    "n={n} p={p} round={round}"
                );
                hubs += usize::from(expect > 0);
            }
            assert!(hubs > 0, "n={n}: no hub reaches a violated long row");
            // A weight change must be reflected after the next refresh.
            if let Some(w) = state.penalty.lin_weights.iter_mut().rev().find(|w| **w > 0) {
                *w += 7;
            }
        }
        let _ = frame.finish();
    }
}

#[test]
fn full_point_screen_rejects_any_violated_row_and_certifies_feasible_points() {
    for &n in &[1_usize, 4, 33] {
        let km = vub_demand_model(n);
        let target = verify::completion_stage::CompletionTarget::new(
            crate::CandidateSource::Rounding,
            Some(crate::RuleFamily::FeasibilityJump),
            false,
            0,
        );
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        // Every y at 1 and three units of demand on the continuous columns: feasible.
        let mut feasible = vec![0_i64; 2 * n];
        for i in 0..n {
            if let Some(y) = feasible.get_mut(2 * i) {
                *y = 1;
            }
        }
        let mut left = 3_i64;
        for i in 0..n {
            if let Some(c) = feasible.get_mut(2 * i + 1) {
                *c = left.min(5);
                left -= *c;
            }
        }
        let ok = verify::check::verify_full_i64_point_at(&km, &feasible, target, &mut clk);
        assert_eq!(ok.expect("verify").is_some(), left == 0, "n={n}");
        // Breaking the demand row, or a single VUB row, is rejected by the screen.
        let mut short = feasible.clone();
        short.iter_mut().skip(1).step_by(2).for_each(|c| *c = 0);
        assert!(
            verify::check::verify_full_i64_point_at(&km, &short, target, &mut clk)
                .expect("verify")
                .is_none()
        );
        let mut vub_broken = feasible.clone();
        if let Some(y) = vub_broken.first_mut() {
            *y = 0;
        }
        if vub_broken.get(1).copied().unwrap_or(0) > 0 {
            assert!(
                verify::check::verify_full_i64_point_at(&km, &vub_broken, target, &mut clk)
                    .expect("verify")
                    .is_none()
            );
        }
    }
}

#[test]
fn first_try_admits_each_integer_assignment_once_per_run_across_ladder() {
    for &n in &[1_usize, 4, 33] {
        let km = vub_demand_model(n);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut memo = guard::RunMemo::default();
        let mut vals = vec![0_i64; 2 * n];
        assert!(super::first_try(
            &km,
            &vals,
            &mut memo.tried_int_hashes,
            &mut clk
        ));
        // Same integer part, different continuous values: already tried.
        if let Some(c) = vals.get_mut(1) {
            *c = 3;
        }
        assert!(!super::first_try(
            &km,
            &vals,
            &mut memo.tried_int_hashes,
            &mut clk
        ));
        if let Some(y) = vals.first_mut() {
            *y = 1;
        }
        assert!(super::first_try(
            &km,
            &vals,
            &mut memo.tried_int_hashes,
            &mut clk
        ));
        assert_eq!(memo.tried_int_hashes.len(), 2, "n={n}");
    }
}

#[test]
fn idle_rule_counts_sweeps_of_movable_columns_or_rows_across_ladder() {
    for &movable in &[1_usize, 7, 64, 1_000, 100_000] {
        for &rows in &[1_usize, 36, 5_000, 1_000_000] {
            for &sweeps in &[1_u64, 2, 4, 9] {
                let rule = rows::IdleRule::with_sweeps(
                    movable,
                    rows,
                    sweeps,
                    super::JUMP_BREAKOUT_PATIENCE,
                );
                let horizon = u64::try_from(super::JUMP_BREAKOUT_PATIENCE * 2).unwrap_or(0);
                let sweep = util::sat_u64(movable.min(rows));
                let steps = sweep * sweeps + horizon;
                assert_eq!(rule.idle_steps, steps, "movable={movable} rows={rows}");
                // Step clause: idle exactly after `sweeps` sweeps without progress.
                assert!(!rule.is_idle(steps, steps - 1, 0, 0));
                assert!(rule.is_idle(steps, steps, 0, 0));
                // Completion clause: at a measured mean step cost `c`, completion work
                // worth the missing steps also ends the pass.
                for &cost in &[1_u64, 13, 4_096] {
                    let step = 2 * steps;
                    let walk_work = step * cost;
                    assert!(rule.is_idle(step, 0, steps * cost, walk_work));
                    assert!(!rule.is_idle(step, 0, steps * cost - 1, walk_work));
                    let half = steps / 2;
                    assert!(rule.is_idle(step, half, (steps - half) * cost, walk_work));
                    assert!(!rule.is_idle(step, steps - 1, 0, walk_work));
                }
            }
        }
    }
    // A zero idle-sweep setting or an empty model still stops after one step per sweep.
    assert_eq!(rows::IdleRule::with_sweeps(5, 9, 0, 0).idle_steps, 5);
    assert_eq!(rows::IdleRule::with_sweeps(5, 0, 0, 0).idle_steps, 1);
    assert_eq!(
        rows::IdleRule::new(5, 9).idle_steps,
        5 * super::JUMP_IDLE_SWEEPS + u64::try_from(super::JUMP_BREAKOUT_PATIENCE * 2).unwrap_or(0)
    );
}

/// `rows` rows over the same `len` binaries, alternating `sum = 1` and `sum = 2`, so no
/// point is feasible and every row has length `len`.
fn infeasible_long_rows_model(rows: usize, len: usize) -> model::Model {
    let mut b = problem::builder::Builder::new();
    let xs: Vec<_> = (0..len).map(|_| b.add_binary().expect("x")).collect();
    for r in 0..rows {
        let rhs = 1 + i64::try_from(r % 2).expect("rhs");
        b.add_linear(
            xs.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::eq(rhs),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(
                u32::try_from(r).expect("tag"),
            )),
        )
        .expect("row");
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        Vec::<(problem::column::Id, i64)>::new(),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");

    model::Model::from_problem(&prob).expect("km")
}

#[test]
fn long_row_walk_idle_work_per_nonzero_is_flat_across_row_length_ladder() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let huge = wu(1_u64 << 40);
    for &rows in &[2_usize, 4, 8] {
        let mut per_nnz = Vec::new();
        for &len in &[64_usize, 512, 4_096] {
            let km = infeasible_long_rows_model(rows, len);
            let boxes = model_boxes(&km);
            let obj = vec![0_i64; len];
            let run = || {
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
                let mut f = clk.push_frame_sub_ticks(huge);
                let st = structure::Structure::extract_from_model(&km, f.clock_mut());
                let ctx = pass::WalkPassContext {
                    km: &km,
                    st: &st,
                    active_slot: 0,
                    boxes: &boxes,
                    obj_coeffs: &obj,
                    cfg: super::WalkSatConfig::default(),
                    row_mode: row_eval::RowFilterMode::WidenedContinuous,
                    pass_cap_sub_ticks: huge,
                    has_completion_reserve: false,
                    rng_salt: 0,
                    on_failed_completion: pass::FailedCompletion::Perturb,
                };
                let before = f.elapsed_sub_ticks();
                let out = run_walk_sat_pass(&ctx, vec![0_i64; len], None, f.clock_mut());
                (out, f.elapsed_sub_ticks() - before)
            };
            let (out, spent) = run();
            assert!(out.is_none(), "rows={rows} len={len}: model is infeasible");
            assert_eq!(run().1, spent, "rows={rows} len={len}: deterministic work");
            let nnz = u64::try_from(rows * len).expect("nnz");
            per_nnz.push(spent / nnz);
        }
        // A sweep is one step per row here, and a step costs about twice the row length
        // per row, so the idle pass's work per nonzero stays flat in the row length.
        let lo = per_nnz.iter().copied().min().expect("lo").max(1);
        let hi = per_nnz.iter().copied().max().expect("hi");
        assert!(
            hi <= 4 * lo,
            "rows={rows}: work per nnz {per_nnz:?} not flat"
        );
    }
}

#[test]
fn breakout_idle_is_independent_of_remaining_cap_across_ladder() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    for &(rows, len) in &[(2_usize, 16_usize), (4, 128), (8, 1_024)] {
        let km = infeasible_long_rows_model(rows, len);
        let boxes = model_boxes(&km);
        let obj = vec![0_i64; len];
        let target = breakout::BreakoutTarget {
            km: &km,
            boxes: &boxes,
            obj_coeffs: &obj,
            idle_sweeps: super::JUMP_IDLE_SWEEPS,
            cancel: None,
        };
        let mut spent = Vec::new();
        for &mult in &[1_u64, 4, 16] {
            let cap = wu(1_u64 << 30).saturating_mul(mult);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let out = breakout::run_breakout_repair(&target, &vec![0_i64; len], cap, &mut clk);
            assert!(out.is_none(), "rows={rows} len={len}");
            assert!(clk.spent_sub_ticks() < cap / 4, "rows={rows} len={len}");
            spent.push(clk.spent_sub_ticks());
        }
        assert!(
            spent.windows(2).all(|w| w.first() == w.last()),
            "rows={rows} len={len}: breakout work {spent:?} depends on the cap"
        );
    }
}

#[test]
fn walk_completion_reserve_is_one_priced_completion_bounded_by_half_frame() {
    let lp_pol = policy::LpBridgePolicy::default();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    for &n in &[1_usize, 4, 32, 256] {
        let km = vub_demand_model(n);
        let one = pass::walk_sat_completion_cap_sub(
            km.total_nnz(),
            km.num_cols(),
            lp_pol.node_work_cap.sub_ticks(),
            None,
        );
        for &total in &[wu(1), wu(1_024), wu(1 << 20), wu(1 << 30)] {
            let cfg = super::WalkSatConfig::default().with_frame_budget(Some(total));
            let reserve =
                super::walk_completion_reserve_sub(&km, &lp_pol, cfg).expect("mixed model");
            assert_eq!(reserve, one.min(total / 2).max(1), "n={n} total={total}");
            assert!(reserve <= total.max(2) / 2 + 1);
            // A measured LP cost replaces the size estimate.
            let hinted = cfg.with_lp_cost_hint(Some(wu(100)));
            let hinted_one = pass::walk_sat_completion_cap_sub(
                km.total_nnz(),
                km.num_cols(),
                lp_pol.node_work_cap.sub_ticks(),
                Some(wu(100)),
            );
            assert_eq!(
                super::walk_completion_reserve_sub(&km, &lp_pol, hinted),
                Some(hinted_one.min(total / 2).max(1))
            );
        }
        assert_eq!(
            super::walk_completion_reserve_sub(&km, &lp_pol, super::WalkSatConfig::default()),
            None,
            "no frame budget, nothing held back"
        );
    }
}

#[test]
fn zero_violation_point_is_certified_directly_and_lp_completion_only_improves_it() {
    let lp_pol = policy::LpBridgePolicy::default();
    for &n in &[1_usize, 2, 3, 8] {
        let km = vub_demand_model(n);
        // Integral walk point: y_0 = 1, c_0 = 4 (feasible; LP completion lowers c_0 to 3).
        let mut vals = vec![0_i64; km.num_cols()];
        if let Some(v) = vals.get_mut(0) {
            *v = 1;
        }
        if let Some(v) = vals.get_mut(1) {
            *v = 4;
        }
        let target = crate::verify::completion_stage::CompletionTarget::new(
            crate::CandidateSource::Rounding,
            Some(crate::RuleFamily::FeasibilityJump),
            false,
            0,
        );

        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut f = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
        let improved = match pass::verify_then_complete_outcome(
            &km,
            &vals,
            &lp_pol,
            target,
            None,
            f.clock_mut(),
        )
        .expect("ok")
        {
            crate::verify::CompletionOutcome::Candidate(c) => c,
            other => panic!("expected feasible point, got {other:?}"),
        };
        let _ = f.finish();
        assert_eq!(
            improved.objective,
            milp_exact::number::Rational::from(4_i64)
        );

        // A frame too small for any LP completion still returns the certified point.
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut f = clk.push_frame_sub_ticks(1);
        let direct = match pass::verify_then_complete_outcome(
            &km,
            &vals,
            &lp_pol,
            target,
            None,
            f.clock_mut(),
        )
        .expect("ok")
        {
            crate::verify::CompletionOutcome::Candidate(c) => c,
            other => panic!("expected certified without completion, got {other:?}"),
        };
        let _ = f.finish();
        assert_eq!(direct.objective, milp_exact::number::Rational::from(5_i64));
        assert_eq!(clk.family_count(clock::CounterFamily::Engine), 0, "n={n}");

        // An infeasible full point (demand unmet) still falls back to the LP completion.
        let mut short = vals.clone();
        if let Some(v) = short.get_mut(1) {
            *v = 0;
        }
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut f = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
        let completed = match pass::verify_then_complete_outcome(
            &km,
            &short,
            &lp_pol,
            target,
            None,
            f.clock_mut(),
        )
        .expect("ok")
        {
            crate::verify::CompletionOutcome::Candidate(c) => c,
            other => panic!("expected LP completion repair, got {other:?}"),
        };
        let _ = f.finish();
        assert_eq!(
            completed.objective,
            milp_exact::number::Rational::from(4_i64)
        );
    }
}

#[test]
fn mixed_walk_rolls_budget_forward_to_fallback_passes_across_ladder() {
    // The widened pass from the zero seed sees every VUB row relaxed and cannot satisfy the
    // demand row through integer moves alone; the later passes inherit what it leaves.
    for &n in &[1_usize, 2, 4, 16] {
        let km = vub_demand_model(n);
        let budget = clock::DetClock::work_units_to_sub_ticks(262_144);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut f = clk.push_frame_sub_ticks(budget);
        let cand = run_walk_sat(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::WalkSatConfig::default().with_frame_budget(Some(budget)),
            None,
            f.clock_mut(),
        )
        .expect("ok")
        .unwrap_or_else(|| panic!("n={n}: mixed VUB/demand model is solved within the frame"));
        let spent = f.finish();
        assert!(spent <= budget, "n={n}");
        assert!(
            cand.objective >= milp_exact::number::Rational::from(4_i64),
            "n={n}: at least one open VUB plus 3 units of flow"
        );
    }
}

fn model_boxes(km: &model::Model) -> Vec<milp_model::kernel::trail::ColBox> {
    km.columns()
        .iter()
        .map(|c| milp_model::kernel::trail::ColBox {
            lower: c.lower,
            upper: c.upper,
            integrality: c.integrality,
        })
        .collect()
}

#[test]
fn value_moves_keep_every_landed_score_exact_across_ladder() {
    // Covering triples and packing pairs over binaries; flips applied one or two at a time
    // (as jumps and compound escapes do) must leave each column's score equal to the
    // weighted saving of its landing, recomputed from scratch.
    for &n in &[3_usize, 8, 31, 90] {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        for (i, w) in xs.windows(3).enumerate() {
            b.add_linear(
                w.iter().map(|&x| (x, 1_i64)),
                problem::scalar::LinearRange::ge(1 + i64::from(i % 2 == 0)),
                tag,
            )
            .expect("cover");
        }
        for w in xs.windows(2).step_by(2) {
            b.add_linear(
                w.iter().map(|&x| (x, 1_i64)),
                problem::scalar::LinearRange::le(1_i64),
                tag,
            )
            .expect("pack");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            xs.iter().map(|&x| (x, 0_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let ncols = km.num_cols();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000_000));
        let boxes = model_boxes(&km);
        let obj = vec![0_i64; ncols];
        let vals = vec![0_i64; ncols];
        let inc = row_eval::IncrementalRows::from_model_with_mode(
            &km,
            &vals,
            row_eval::RowFilterMode::WidenedContinuous,
            &mut frame,
        )
        .expect("inc");
        let mut scores = rows::JumpScores::new(&km, &boxes, false, &mut frame);
        let lin_weights: Vec<u64> = (0..km.num_linear()).map(|r| 1 + (r as u64 % 4)).collect();
        {
            let view = rows::ScoreView {
                km: &km,
                inc: &inc,
                lin_weights: &lin_weights,
                obj_coeffs: &obj,
                cutoff: None,
            };
            for (c, cbox) in boxes.iter().enumerate() {
                let _ = scores.reland(&view, c, 0, cbox);
            }
        }
        let guard = guard::build_guard_graph_and_prios(&km, &st, &scores, &mut frame);
        let mut state = super::WalkSatState {
            prob: super::WalkProblem {
                km: &km,
                active_slot: 0,
                boxes: &boxes,
                obj_coeffs: &obj,
                guard: &guard,
            },
            vals,
            inc,
            penalty: super::WalkPenalty {
                lin_weights,
                cutoff: None,
                scores,
            },
            scratch: super::WalkScratch {
                eq_zeros: None,
                hub_cover: rows::HubCover::new(ncols),
                visited: rows::StampSet::new(ncols),
                skipped_ind_card: Vec::new(),
                skipped_cut: Vec::new(),
                ind_card_neighbors: Vec::new(),
            },
        };
        let check = |state: &super::WalkSatState<'_>, step: usize| {
            for (c, spec) in km.columns().iter().enumerate() {
                let Some(shift) = state.penalty.scores.landings.get(c).copied().flatten() else {
                    continue;
                };
                let expect: i128 = km
                    .col_linear_entries(spec.id)
                    .iter()
                    .map(|e| {
                        let act = state.inc.linear_activity(e.row_slot).unwrap_or(0);
                        let w = state
                            .penalty
                            .lin_weights
                            .get(e.row_slot)
                            .copied()
                            .unwrap_or(1);
                        let range = state.inc.linear_range(e.row_slot);
                        scoring::RowSavingCache::new(range, w, act)
                            .saving_for_delta(scoring::term_delta_sat(e.coeff, shift))
                    })
                    .sum();
                let got = state.penalty.scores.scores.get(c).copied().unwrap_or(0);
                assert_eq!(got, expect, "n={n} step={step} c={c}");
                let pooled = state
                    .penalty
                    .scores
                    .good_pos
                    .get(c)
                    .copied()
                    .flatten()
                    .is_some();
                assert_eq!(pooled, got > 0, "n={n} step={step} c={c}");
            }
        };
        check(&state, 0);
        for step in 1..=(2 * n) {
            // A single flip on odd steps, a compound pair flip on even steps.
            let picks = [(step * 7) % n, (step * 13 + 1) % n];
            let take = if step % 2 == 1 { 1 } else { 2 };
            for &c in picks.iter().take(take) {
                let cur = state.vals.get(c).copied().unwrap_or(0);
                let _ = state.apply_value_move(c, cur, 1 - cur, &mut frame);
            }
            check(&state, step);
        }
        let _ = frame.finish();
    }
}

#[test]
fn failed_completion_policy_ends_or_continues_the_pass_across_ladder() {
    // At the zero seed every relaxed VUB row and the widened demand row hold, but no VUB
    // is open, so the LP completion fails. `EndPass` stops there; `Perturb` walks on to an
    // open VUB that completes.
    for &n in &[1_usize, 2, 4, 16] {
        let km = vub_demand_model(n);
        let boxes = model_boxes(&km);
        // A zero walk objective, or polishing would close the opened VUB again.
        let obj = vec![0_i64; km.num_cols()];
        let lp_policy = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let budget = clock::DetClock::work_units_to_sub_ticks(262_144);
        let mut run = |policy: pass::FailedCompletion| {
            let ctx = pass::WalkPassContext {
                km: &km,
                st: &st,
                active_slot: 0,
                boxes: &boxes,
                obj_coeffs: &obj,
                cfg: super::WalkSatConfig::default(),
                row_mode: row_eval::RowFilterMode::WidenedContinuous,
                pass_cap_sub_ticks: budget,
                has_completion_reserve: false,
                rng_salt: 0,
                on_failed_completion: policy,
            };
            let completion = pass::InLoopCompletion {
                lp_policy: &lp_policy,
                source: crate::CandidateSource::Rounding,
                rule: Some(crate::RuleFamily::FeasibilityJump),
                active_slot: 0,
            };
            let mut memo = guard::RunMemo::default();
            let outcome = pass::run_walk_sat_pass_with_completion(
                &ctx,
                vec![0_i64; km.num_cols()],
                Some(completion),
                &mut memo,
                None,
                &mut clk,
            );
            (
                matches!(
                    outcome,
                    Ok(clock::Budgeted::Complete(pass::WalkPassOutcome::Candidate(
                        _
                    )))
                ),
                memo.tried_int_hashes.len(),
            )
        };
        assert_eq!(run(pass::FailedCompletion::EndPass), (false, 1), "n={n}");
        // The memo records failed completions only: the zero seed, then the success.
        assert_eq!(run(pass::FailedCompletion::Perturb), (true, 1), "n={n}");
    }
}

#[test]
fn budget_expired_mixed_integer_skeleton_is_not_blacklisted() {
    let n = 64_usize;
    let mut b = problem::builder::Builder::new();
    let y = b.add_binary().expect("y");
    let cs: Vec<_> = (0..n)
        .map(|_| b.add_continuous(0_i64, 1_000_i64).expect("c"))
        .collect();
    // Coupled continuous chain anchored by y=1 so the reduced LP requires simplex pivots.
    for i in 0..n {
        if let (Some(&ci), Some(&cn)) = (cs.get(i), cs.get((i + 1) % n)) {
            let rhs = if i + 1 == n { -((n as i64) - 1) } else { 1_i64 };
            b.add_linear(
                [(ci, 1_i64), (cn, -1_i64), (y, -rhs)],
                problem::scalar::LinearRange::ge(0_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(i).unwrap_or(0),
                )),
            )
            .expect("chain");
        }
    }
    if let Some(&last) = cs.last() {
        b.add_linear(
            [(last, 1_i64), (y, -1_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1_000)),
        )
        .expect("anchor");
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        cs.iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1))),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
    let boxes = model_boxes(&km);
    let obj = vec![0_i64; km.num_cols()];
    // y = 1, all continuous columns = 0: pure-integer rows hold, full point is infeasible,
    // and completing the continuous chain requires far more than 1 tick.
    let mut seed = vec![0_i64; km.num_cols()];
    if let Some(y0) = seed.first_mut() {
        *y0 = 1;
    }
    let mut tight_lp_pol = policy::LpBridgePolicy::default();
    tight_lp_pol.node_work_cap = policy::DetBudget::from_ticks(1);
    tight_lp_pol.max_node_pivots =
        policy::PositiveCount::new(1, "max_node_pivots").expect("1 pivot");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let ctx = pass::WalkPassContext {
        km: &km,
        st: &st,
        active_slot: 0,
        boxes: &boxes,
        obj_coeffs: &obj,
        cfg: super::WalkSatConfig::default(),
        row_mode: row_eval::RowFilterMode::WidenedContinuous,
        pass_cap_sub_ticks: clock::DetClock::work_units_to_sub_ticks(1_048_576),
        has_completion_reserve: true,
        rng_salt: 0,
        on_failed_completion: pass::FailedCompletion::EndPass,
    };
    let completion = pass::InLoopCompletion {
        lp_policy: &tight_lp_pol,
        source: crate::CandidateSource::Rounding,
        rule: Some(crate::RuleFamily::FeasibilityJump),
        active_slot: 0,
    };
    let mut memo = guard::RunMemo::default();
    let outcome = pass::run_walk_sat_pass_with_completion(
        &ctx,
        seed.clone(),
        Some(completion),
        &mut memo,
        None,
        &mut clk,
    )
    .expect("pass ok");
    let skel_hash = crate::verify::check::hash_int_columns(&km, &seed);
    assert!(
        !memo.tried_int_hashes.contains(&skel_hash),
        "budget-expired skeleton must not be blacklisted in tried_int_hashes"
    );
    assert!(memo.deferred_int_hashes.contains(&skel_hash));
    assert_eq!(memo.deferred_skeletons.len(), 1);
    assert!(matches!(
        outcome.into_partial(),
        Some(pass::WalkPassOutcome::Skeleton(_))
    ));
    assert!(super::first_try(
        &km,
        &seed,
        &mut memo.tried_int_hashes,
        &mut clk
    ));
}

#[test]
fn failed_guard_searches_cost_at_most_the_walk_moves() {
    for &unit in &[1_u64, 64, 1_024, 1 << 20] {
        let mut work = pass::EscapeWork::default();
        assert!(work.guard_affordable());
        work.add_failed_guard(unit);
        assert!(!work.guard_affordable(), "unit={unit}");
        work.add_moves(unit - 1);
        assert!(!work.guard_affordable(), "unit={unit}");
        work.add_moves(1);
        assert!(work.guard_affordable(), "unit={unit}");
        work.add_failed_guard(u64::MAX);
        work.add_moves(u64::MAX);
        assert!(work.guard_affordable(), "saturates without wrapping");
    }
}

#[test]
fn exact_interval_floor_and_ceil_match_euclid_reference() {
    let nums = [
        0_i128,
        1,
        -1,
        2,
        -2,
        7,
        -7,
        17,
        -17,
        i128::from(i64::MIN),
        i128::from(i64::MIN) + 1,
        i128::from(i64::MAX),
        i128::from(i64::MIN) - 5,
        i128::from(i64::MAX) + 5,
    ];
    let dens = [
        1_i128,
        2,
        3,
        5,
        16,
        i128::from(i64::MAX),
        i128::from(i64::MAX) + 7,
    ];
    for &n in &nums {
        for &d in &dens {
            let ref_floor = n.div_euclid(d);
            let ref_ceil = if n.rem_euclid(d) == 0 {
                ref_floor
            } else {
                ref_floor + 1
            };
            assert_eq!(
                scoring::exact_interval_floor(n, d),
                Some(ref_floor),
                "floor {n}/{d}"
            );
            assert_eq!(
                scoring::exact_interval_ceil(n, d),
                Some(ref_ceil),
                "ceil {n}/{d}"
            );
        }
        assert_eq!(scoring::exact_interval_floor(n, 0), None);
        assert_eq!(scoring::exact_interval_ceil(n, 0), None);
        assert_eq!(scoring::exact_interval_floor(n, -1), None);
        assert_eq!(scoring::exact_interval_ceil(n, -1), None);
    }
}

#[test]
fn push_linear_interval_events_sets_skipped_on_overflow_and_bad_denom() {
    let run = |range, act, coeff, least, most| {
        let mut events = Vec::new();
        let mut candidates = Vec::new();
        let mut accum = scoring::SweepAccum {
            start: 0,
            slope: 0,
            events: &mut events,
            candidates: &mut candidates,
        };
        let skipped =
            scoring::push_linear_interval_events(range, act, coeff, 1, least, most, &mut accum);
        (skipped, events.len(), candidates.len())
    };

    // checked_sub returning None in all four branches sets skipped = true.
    assert_eq!(run((Some(i128::MIN), None), 1, 2, -10, 10), (true, 0, 0));
    assert_eq!(run((None, Some(i128::MAX)), -1, 2, -10, 10), (true, 0, 0));
    assert_eq!(run((None, Some(i128::MIN)), 1, -2, -10, 10), (true, 0, 0));
    assert_eq!(run((Some(i128::MIN), None), 1, -2, -10, 10), (true, 0, 0));

    // exact_interval_ceil / exact_interval_floor returning None (denom == 0) sets skipped = true.
    assert_eq!(run((None, Some(0)), 5, 0, -10, 10), (true, 0, 0));
    assert_eq!(run((Some(0), None), 5, 0, -10, 10), (true, 0, 0));

    // gap == i128::MIN must not panic in debug or wrap in release (unsigned_abs > JUMP_LARGEST_VIOL).
    assert_eq!(run((Some(i128::MIN), None), 0, 2, -10, 10), (true, 0, 0));
    assert_eq!(run((None, Some(i128::MIN)), 0, 2, -10, 10), (true, 0, 0));
    assert_eq!(run((None, Some(0)), i128::MIN, -2, -10, 10), (true, 0, 0));
    assert_eq!(run((Some(0), None), i128::MIN, -2, -10, 10), (true, 0, 0));

    // Normal gap within limit does not skip and records events and candidates.
    let (skipped_pos, ev_pos, cand_pos) = run((Some(2), Some(6)), 0, 2, -5, 5);
    assert!(!skipped_pos);
    assert!(ev_pos > 0 && cand_pos > 0);
    let (skipped_neg, ev_neg, cand_neg) = run((Some(2), Some(6)), 8, -2, -5, 5);
    assert!(!skipped_neg);
    assert!(ev_neg > 0 && cand_neg > 0);
}

fn build_walk_state<'a>(
    km: &'a model::Model,
    boxes: &'a [milp_model::kernel::trail::ColBox],
    obj_coeffs: &'a [i64],
    guard: &'a guard::GuardGraph,
    cutoff: Option<super::rows::CutoffRow>,
    clk: &mut clock::DetClock,
) -> super::WalkSatState<'a> {
    let ncols = km.num_cols();
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000_000));
    let vals = vec![0_i64; ncols];
    let inc = row_eval::IncrementalRows::from_model_with_mode(
        km,
        &vals,
        row_eval::RowFilterMode::AllColumns,
        &mut frame,
    )
    .expect("inc");
    let mut scores = rows::JumpScores::new(km, boxes, false, &mut frame);
    let lin_weights = vec![1_u64; km.num_linear()];
    {
        let view = rows::ScoreView {
            km,
            inc: &inc,
            lin_weights: &lin_weights,
            obj_coeffs,
            cutoff,
        };
        for (c, cbox) in boxes.iter().enumerate() {
            let _ = scores.reland(&view, c, 0, cbox);
        }
    }
    let _ = frame.finish();
    super::WalkSatState {
        prob: super::WalkProblem {
            km,
            active_slot: 0,
            boxes,
            obj_coeffs,
            guard,
        },
        vals,
        inc,
        penalty: super::WalkPenalty {
            lin_weights,
            cutoff,
            scores,
        },
        scratch: super::WalkScratch {
            eq_zeros: None,
            hub_cover: rows::HubCover::new(ncols),
            visited: rows::StampSet::new(ncols),
            skipped_ind_card: Vec::new(),
            skipped_cut: Vec::new(),
            ind_card_neighbors: Vec::new(),
        },
    }
}

#[test]
fn skipped_and_neighbor_reland_loops_flush_and_expire() {
    let m = 256_usize;
    let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));

    // 1. skipped_ind_card loop in apply_value_move.
    {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().expect("z");
        let xs: Vec<_> = (0..m).map(|_| b.add_binary().expect("x")).collect();
        b.add_linear(
            xs.iter().map(|&x| (x, 1_i64)),
            problem::scalar::LinearRange::le(1_i64),
            tag,
        )
        .expect("lin");
        b.add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            xs.iter().map(|&x| (x, 1_i64)).collect(),
            domain::Range::AtLeast(1),
            tag,
        )
        .expect("ind");
        b.add_level(
            problem::objective::Sense::Minimize,
            xs.iter().map(|&x| (x, 0_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let boxes = model_boxes(&km);
        let obj = vec![0_i64; km.num_cols()];
        let guard = guard::GuardGraph::empty(km.num_cols());

        let run = |cap_ops: u64| {
            let weights = clock::FamilyWeights::default();
            let polish_rate = u64::from(weights.rate(clock::CounterFamily::Polish));
            let mut clk = clock::DetClock::new(clock::WorkerId::new(0), weights);
            let mut state = build_walk_state(&km, &boxes, &obj, &guard, None, &mut clk);
            let before = clk.family_count(clock::CounterFamily::Polish);
            let mut f = clk.push_frame_sub_ticks(cap_ops.saturating_mul(polish_rate));
            let _ = state.apply_value_move(1, 0, 1, &mut f);
            let expired = f.is_expired();
            let _ = f.finish();
            (
                clk.family_count(clock::CounterFamily::Polish) - before,
                expired,
            )
        };
        let (full_ops, full_expired) = run(1_000_000);
        let (tight_ops, tight_expired) = run(1_000);
        assert!(!full_expired);
        assert!(full_ops > 2_000, "full_ops={full_ops}");
        assert!(tight_expired);
        assert!(
            tight_ops >= 1_024 && tight_ops < full_ops,
            "tight_ops={tight_ops} full_ops={full_ops}"
        );
    }

    // 2. skipped_cut loop in apply_value_move (no linear row on moved col, active cutoff).
    {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().expect("z");
        let xs: Vec<_> = (0..m).map(|_| b.add_binary().expect("x")).collect();
        b.add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            xs.iter().map(|&x| (x, 1_i64)).collect(),
            domain::Range::AtLeast(1),
            tag,
        )
        .expect("ind");
        b.add_level(
            problem::objective::Sense::Minimize,
            xs.iter().map(|&x| (x, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let boxes = model_boxes(&km);
        let mut obj = vec![0_i64; km.num_cols()];
        for v in obj.iter_mut().skip(1) {
            *v = 1;
        }
        let guard = guard::GuardGraph::empty(km.num_cols());
        let cutoff = Some(super::rows::CutoffRow {
            target: 0,
            act: 2,
            weight: 1,
        });

        let run = |cap_ops: u64| {
            let weights = clock::FamilyWeights::default();
            let polish_rate = u64::from(weights.rate(clock::CounterFamily::Polish));
            let mut clk = clock::DetClock::new(clock::WorkerId::new(0), weights);
            let mut state = build_walk_state(&km, &boxes, &obj, &guard, cutoff, &mut clk);
            let before = clk.family_count(clock::CounterFamily::Polish);
            let mut f = clk.push_frame_sub_ticks(cap_ops.saturating_mul(polish_rate));
            let _ = state.apply_value_move(1, 0, 1, &mut f);
            let expired = f.is_expired();
            let _ = f.finish();
            (
                clk.family_count(clock::CounterFamily::Polish) - before,
                expired,
            )
        };
        let (full_ops, full_expired) = run(1_000_000);
        let (tight_ops, tight_expired) = run(1_000);
        assert!(!full_expired);
        assert!(full_ops > 2_000, "full_ops={full_ops}");
        assert!(tight_expired);
        assert!(
            tight_ops >= 1_024 && tight_ops < full_ops,
            "tight_ops={tight_ops} full_ops={full_ops}"
        );
    }

    // 3. ind_card_neighbors loop in reland_after_move.
    {
        let mut b = problem::builder::Builder::new();
        let xs: Vec<_> = (0..(m * 2)).map(|_| b.add_binary().expect("x")).collect();
        b.add_cardinality(
            xs.clone(),
            problem::constraint::CardinalitySense::AtMost,
            1,
            tag,
        )
        .expect("card");
        b.add_level(
            problem::objective::Sense::Minimize,
            xs.iter().map(|&x| (x, 0_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let boxes = model_boxes(&km);
        let obj = vec![0_i64; km.num_cols()];
        let guard = guard::GuardGraph::empty(km.num_cols());

        let run = |cap_ops: u64| {
            let weights = clock::FamilyWeights::default();
            let polish_rate = u64::from(weights.rate(clock::CounterFamily::Polish));
            let mut clk = clock::DetClock::new(clock::WorkerId::new(0), weights);
            let mut state = build_walk_state(&km, &boxes, &obj, &guard, None, &mut clk);
            let before = clk.family_count(clock::CounterFamily::Polish);
            let mut f = clk.push_frame_sub_ticks(cap_ops.saturating_mul(polish_rate));
            state.reland_after_move(0, &mut f);
            let expired = f.is_expired();
            let _ = f.finish();
            (
                clk.family_count(clock::CounterFamily::Polish) - before,
                expired,
            )
        };
        let (full_ops, full_expired) = run(1_000_000);
        let (tight_ops, tight_expired) = run(1_000);
        assert!(!full_expired);
        assert!(full_ops > 1_500, "full_ops={full_ops}");
        assert!(tight_expired);
        assert!(
            tight_ops >= 1_024 && tight_ops < full_ops,
            "tight_ops={tight_ops} full_ops={full_ops}"
        );
    }
}

#[test]
fn choose_best_seed_and_lp_free_pass_respect_local_boxes() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let c = b.add_continuous(0_i64, 10_i64).expect("c");
    // With local c in [0, 2], x0 + c >= 3 requires x0 = 1 (whereas root c in [0, 10] allows x0 = 0).
    b.add_linear(
        [(x0, 1_i64), (c, 1_i64)],
        problem::scalar::LinearRange::ge(3_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cov");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::eq(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("eq");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 10_i64), (x1, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let obj = [10_i64, 1_i64, 0_i64];

    let x0_fixed_box = milp_model::kernel::trail::ColBox {
        lower: domain::Endpoint::Finite(1),
        upper: domain::Endpoint::Finite(1),
        integrality: problem::column::Integrality::Integer,
    };
    let x1_box = milp_model::kernel::trail::ColBox {
        lower: domain::Endpoint::Finite(0),
        upper: domain::Endpoint::Finite(1),
        integrality: problem::column::Integrality::Integer,
    };
    let c_local_box = milp_model::kernel::trail::ColBox {
        lower: domain::Endpoint::Finite(0),
        upper: domain::Endpoint::Finite(2),
        integrality: problem::column::Integrality::Continuous,
    };
    let local_boxes = [x0_fixed_box, x1_box, c_local_box];

    // Even with relaxation = [0.0, 1.0, 0.0], locally fixed x0 in [1, 1] must seed to 1.
    let mut f1 = clk.push_frame(clock::QuantizedCap::from_ticks(10_000));
    let seed_rel = super::seed::choose_best_seed(
        &km,
        &st,
        &local_boxes,
        &obj,
        &[0.0, 1.0, 0.0],
        true,
        &mut f1,
    );
    let _ = f1.finish();
    assert_eq!(seed_rel.first().copied(), Some(1));

    // Continuous widening must use local c in [0, 2] even when x0 is free in [0, 1]:
    // with relaxed = [0, 1, 0] and obj = [-1, 10, 0], seed_primary = [0, 1, 0] has 0
    // violations under root c in [0, 10] but violates x0 + c >= 3 under local c in [0, 2],
    // so choose_best_seed must select seed_cost = [1, 0, 0].
    let obj_cont = [-1_i64, 10_i64, 0_i64];
    let local_cont_only = [x1_box, x1_box, c_local_box];
    let mut f2 = clk.push_frame(clock::QuantizedCap::from_ticks(10_000));
    let seed_cont = super::seed::choose_best_seed(
        &km,
        &st,
        &local_cont_only,
        &obj_cont,
        &[0.0, 1.0, 0.0],
        true,
        &mut f2,
    );
    let _ = f2.finish();
    assert_eq!(seed_cont.first().copied(), Some(1));

    // Out-of-box pre_lp_seed must be clamped to local_boxes in PassSeed::LpFree.
    let pre_lp_seed = [0_i64, 0_i64, 5_i64];
    let mut f3 = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let lp_free_seed = super::seed::select_lp_free_seed(
        &super::seed::LpFreeSeedCtx {
            km: &km,
            st: &st,
            boxes: &local_boxes,
            obj_coeffs: &obj,
            seed_vals: &[0_i64, 1_i64, 0_i64],
            pre_lp_seed: Some(&pre_lp_seed),
            rem_search: clock::DetClock::work_units_to_sub_ticks(100_000),
        },
        f3.clock_mut(),
    );
    let _ = f3.finish();
    assert_eq!(lp_free_seed, Some(vec![1_i64, 0_i64, 2_i64]));
    // When clamped pre_lp_seed and LP-free seed both match seed_vals, no duplicate pass runs.
    let mut f4 = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let lp_free_dup = super::seed::select_lp_free_seed(
        &super::seed::LpFreeSeedCtx {
            km: &km,
            st: &st,
            boxes: &local_boxes,
            obj_coeffs: &obj,
            seed_vals: &[1_i64, 0_i64, 2_i64],
            pre_lp_seed: Some(&pre_lp_seed),
            rem_search: clock::DetClock::work_units_to_sub_ticks(100_000),
        },
        f4.clock_mut(),
    );
    let _ = f4.finish();
    assert_eq!(lp_free_dup, None);
}

#[test]
fn run_memo_caps_and_deduplicates_deferred_skeletons() {
    let mut memo = guard::RunMemo::default();
    let total = guard::MAX_DEFERRED_SKELETONS.saturating_add(10);
    for i in 0..total {
        let h = u64::try_from(i).unwrap_or(0);
        assert!(guard::record_deferred(
            &mut memo.deferred_int_hashes,
            &mut memo.deferred_skeletons,
            h,
            vec![i64::try_from(i).unwrap_or(0)],
        ));
        assert!(!guard::record_deferred(
            &mut memo.deferred_int_hashes,
            &mut memo.deferred_skeletons,
            h,
            vec![-1],
        ));
    }
    assert_eq!(memo.deferred_int_hashes.len(), total);
    assert_eq!(memo.deferred_skeletons.len(), guard::MAX_DEFERRED_SKELETONS);
    assert_eq!(memo.deferred_skeletons.first(), Some(&(0, vec![0])));
    let last_idx = guard::MAX_DEFERRED_SKELETONS.saturating_sub(1);
    assert_eq!(
        memo.deferred_skeletons.last(),
        Some(&(
            u64::try_from(last_idx).unwrap_or(0),
            vec![i64::try_from(last_idx).unwrap_or(0)],
        ))
    );
}

#[test]
fn record_skeleton_outcome_removes_undecided_hash_from_tried_set() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let c0 = b.add_continuous(0_i64, 10_i64).expect("c0");
    b.add_linear(
        [(x0, 1_i64), (c0, -1_i64)],
        problem::scalar::LinearRange::le(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("r0");
    let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
    let vals = vec![1_i64, 0_i64];
    let skel_hash = verify::check::hash_int_columns(&km, &vals);
    let mut memo = guard::RunMemo::default();
    memo.tried_int_hashes.insert(skel_hash);
    let mut pending = Vec::new();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let target = verify::completion_stage::CompletionTarget::new(
        crate::CandidateSource::Rounding,
        Some(crate::RuleFamily::FeasibilityJump),
        false,
        0,
    );

    let cand = pass::record_skeleton_outcome(
        &km,
        vals.clone(),
        target,
        (verify::completion_stage::RuleOutcome::None, true),
        &mut memo,
        &mut pending,
        &mut clk,
    );
    assert!(cand.is_none());
    assert!(!memo.tried_int_hashes.contains(&skel_hash));
    assert!(memo.deferred_int_hashes.contains(&skel_hash));
    assert!(memo.deferred_skeletons.is_empty());
    assert_eq!(pending.len(), 1);
    assert_eq!(
        pending.first().map(|s| s.values.as_slice()),
        Some(&vals[..])
    );

    // Repeating the same undecided hash must not duplicate the pending skeleton entry.
    let dup = pass::record_skeleton_outcome(
        &km,
        vals,
        target,
        (verify::completion_stage::RuleOutcome::None, true),
        &mut memo,
        &mut pending,
        &mut clk,
    );
    assert!(dup.is_none());
    assert_eq!(memo.deferred_int_hashes.len(), 1);
    assert!(memo.deferred_skeletons.is_empty());
    assert_eq!(pending.len(), 1);
}

#[test]
fn run_walk_sat_inner_promotes_deferred_skeletons_when_pass_ends_idle() {
    let n = 64_usize;
    let mut b = problem::builder::Builder::new();
    let y0 = b.add_binary().expect("y0");
    let y1 = b.add_binary().expect("y1");
    let cs: Vec<_> = (0..n)
        .map(|_| b.add_continuous(0_i64, 1_000_i64).expect("c"))
        .collect();
    b.add_linear(
        [(y0, 1_i64), (y1, 1_i64)],
        problem::scalar::LinearRange::eq(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(999)),
    )
    .expect("eq");
    // Coupled continuous chain anchored by y0 + y1 so every integer-feasible (y0, y1)
    // requires many simplex pivots and expires under a 1-tick LP completion cap.
    for i in 0..n {
        if let (Some(&ci), Some(&cn)) = (cs.get(i), cs.get((i + 1) % n)) {
            let rhs = if i + 1 == n { -((n as i64) - 1) } else { 1_i64 };
            b.add_linear(
                [(ci, 1_i64), (cn, -1_i64), (y0, -rhs), (y1, -rhs)],
                problem::scalar::LinearRange::ge(0_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(i).unwrap_or(0),
                )),
            )
            .expect("chain");
        }
    }
    if let Some(&last) = cs.last() {
        b.add_linear(
            [(last, 1_i64), (y0, -1_i64), (y1, -1_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1_000)),
        )
        .expect("anchor");
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        cs.iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1))),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
    let mut seed = vec![0_i64; km.num_cols()];
    if let Some(slot) = seed.first_mut() {
        *slot = 1;
    }
    let mut tight_lp_pol = policy::LpBridgePolicy::default();
    tight_lp_pol.node_work_cap = policy::DetBudget::from_ticks(1);
    tight_lp_pol.max_node_pivots =
        policy::PositiveCount::new(1, "max_node_pivots").expect("1 pivot");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let opts = super::WalkSatSuiteOpts {
        cfg: super::WalkSatConfig {
            mode: super::WalkSatMode::Cutoff {
                target_objective: 1_000_000,
            },
            ..Default::default()
        },
        local_boxes: None,
        defer_completion: false,
        active_slot: 0,
        pre_lp_seed: None,
    };
    let out = super::run_walk_sat_inner(
        &km,
        None,
        super::WalkSatSeed::Explicit(seed.clone()),
        &tight_lp_pol,
        opts,
        None,
        &mut clk,
    )
    .expect("run_walk_sat_inner ok");
    let verify::completion_stage::RuleOutcome::PendingSkeletons(skels) = out else {
        panic!("expected promoted PendingSkeletons from deferred_skeletons, got {out:?}");
    };
    assert!(!skels.is_empty());
    assert!(skels.len() <= guard::MAX_DEFERRED_SKELETONS);
    let mut seen_hashes = std::collections::BTreeSet::new();
    for s in &skels {
        assert_eq!(s.values.len(), km.num_cols());
        assert_eq!(s.active_slot, 0);
        assert_eq!(
            s.values.first().copied().unwrap_or(0) + s.values.get(1).copied().unwrap_or(0),
            1
        );
        assert!(seen_hashes.insert(verify::check::hash_int_columns(&km, &s.values)));
    }

    // Replaying with the same seed and clock yields identical promoted skeletons.
    let mut clk2 = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let out2 = super::run_walk_sat_inner(
        &km,
        None,
        super::WalkSatSeed::Explicit(seed),
        &tight_lp_pol,
        super::WalkSatSuiteOpts {
            cfg: super::WalkSatConfig {
                mode: super::WalkSatMode::Cutoff {
                    target_objective: 1_000_000,
                },
                ..Default::default()
            },
            local_boxes: None,
            defer_completion: false,
            active_slot: 0,
            pre_lp_seed: None,
        },
        None,
        &mut clk2,
    )
    .expect("replay ok");
    let verify::completion_stage::RuleOutcome::PendingSkeletons(skels2) = out2 else {
        panic!("expected identical PendingSkeletons on replay, got {out2:?}");
    };
    assert_eq!(skels2, skels);
}

#[test]
fn term_delta_sat_and_mul_weight_i128_boundary_values() {
    assert_eq!(scoring::term_delta_sat(i64::MIN, 1), i128::from(i64::MIN));
    assert_eq!(scoring::term_delta_sat(i64::MIN, -1), -i128::from(i64::MIN));
    assert_eq!(
        scoring::term_delta_sat(i64::MIN, i128::from(i64::MIN)),
        i128::from(i64::MIN) * i128::from(i64::MIN)
    );
    assert_eq!(
        scoring::term_delta_sat(i64::MAX, i128::from(i64::MAX) + 1),
        i128::from(i64::MAX).saturating_mul(i128::from(i64::MAX) + 1)
    );
    assert_eq!(scoring::term_delta_sat(3, i128::MAX), i128::MAX);
    assert_eq!(scoring::term_delta_sat(-3, i128::MAX), i128::MIN);

    assert_eq!(scoring::mul_weight_i128(1, i128::MIN), i128::MIN);
    assert_eq!(scoring::mul_weight_i128(1, i128::MAX), i128::MAX);
    let half = 1_u64 << 63;
    assert_eq!(
        scoring::mul_weight_i128(half, i128::from(i64::MIN)),
        i128::from(half) * i128::from(i64::MIN)
    );
    assert_eq!(
        scoring::mul_weight_i128(half, i128::from(i64::MAX)),
        i128::from(half) * i128::from(i64::MAX)
    );
    assert_eq!(
        scoring::mul_weight_i128(half + 1, i128::from(i64::MIN)),
        i128::from(half + 1).saturating_mul(i128::from(i64::MIN))
    );
    assert_eq!(
        scoring::mul_weight_i128(u64::MAX, i128::from(i64::MAX) + 1),
        i128::from(u64::MAX).saturating_mul(i128::from(i64::MAX) + 1)
    );
    assert_eq!(scoring::mul_weight_i128(u64::MAX, i128::MAX), i128::MAX);
}

#[test]
fn add_score_known_landing_tracks_sign_crossings_and_saturation() {
    let mut scores = rows::JumpScores {
        movable: vec![true, true],
        movable_count: 2,
        touches_ind_or_card: vec![false, false],
        landings: vec![Some(1), Some(-1)],
        scores: vec![0, 0],
        good_cols: Vec::new(),
        good_pos: vec![None, None],
        scratch: rows::JumpScratch::default(),
    };
    let in_pool = |s: &rows::JumpScores, c: usize| {
        s.good_pos.get(c).copied().flatten().is_some() && s.good_cols.contains(&c)
    };

    let add_score = |s: &mut rows::JumpScores, c: usize, delta: i128| {
        rows::JumpScores::add_score_fields(
            &mut s.scores,
            &mut s.good_cols,
            &mut s.good_pos,
            c,
            delta,
        );
    };

    // 0 -> -
    add_score(&mut scores, 0, -5);
    assert_eq!(scores.scores.first().copied(), Some(-5));
    assert!(!in_pool(&scores, 0));

    // - -> -
    add_score(&mut scores, 0, -2);
    assert_eq!(scores.scores.first().copied(), Some(-7));
    assert!(!in_pool(&scores, 0));

    // - -> +
    add_score(&mut scores, 0, 10);
    assert_eq!(scores.scores.first().copied(), Some(3));
    assert!(in_pool(&scores, 0));

    // + -> + (also add second col so swap_remove exercises moving slot)
    add_score(&mut scores, 0, 4);
    add_score(&mut scores, 1, 9);
    assert_eq!(scores.scores.first().copied(), Some(7));
    assert!(in_pool(&scores, 0));
    assert!(in_pool(&scores, 1));

    // + -> 0
    add_score(&mut scores, 0, -7);
    assert_eq!(scores.scores.first().copied(), Some(0));
    assert!(!in_pool(&scores, 0));
    assert!(in_pool(&scores, 1));

    // 0 -> + and + -> -
    add_score(&mut scores, 0, 2);
    assert!(in_pool(&scores, 0));
    add_score(&mut scores, 0, -5);
    assert!(!in_pool(&scores, 0));

    // Saturation near i128::MAX / i128::MIN
    scores.set_score(0, Some(1), i128::MAX - 1);
    assert!(in_pool(&scores, 0));
    add_score(&mut scores, 0, 10);
    assert_eq!(scores.scores.first().copied(), Some(i128::MAX));
    assert!(in_pool(&scores, 0));

    scores.set_score(1, Some(-1), i128::MIN + 1);
    assert!(!in_pool(&scores, 1));
    add_score(&mut scores, 1, -10);
    assert_eq!(scores.scores.get(1).copied(), Some(i128::MIN));
    assert!(!in_pool(&scores, 1));
}

#[test]
fn binary_unit_shift_matches_sweep_and_fallback_across_edge_cases() {
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));

    let sweep_ref = |entries: &[(usize, i64)],
                     inc: &row_eval::IncrementalRows,
                     weights: &[u64],
                     cut: Option<rows::CutoffRow>,
                     col_oc: i64,
                     shift: i128| {
        let mut events = Vec::new();
        let mut candidates = Vec::new();
        let mut accum = scoring::SweepAccum {
            start: 0,
            slope: 0,
            events: &mut events,
            candidates: &mut candidates,
        };
        let (least, most) = if shift > 0 { (0, 1) } else { (-1, 0) };
        let mut cur_viol_sum = 0_i128;
        let mut skipped = false;
        for &(_, coeff_i64) in entries {
            let r = 0_usize;
            if let Some(&act) = inc.linear.acts.get(r) {
                let range = inc.linear.ranges.get(r).copied().unwrap_or((None, None));
                let v0 = row_eval::range_exact_violation_i128(range, act);
                let w = i128::from(weights.get(r).copied().unwrap_or(1));
                cur_viol_sum = cur_viol_sum.saturating_add(w.saturating_mul(v0 as i128));
                skipped |= scoring::push_linear_interval_events(
                    range,
                    act,
                    i128::from(coeff_i64),
                    w,
                    least,
                    most,
                    &mut accum,
                );
            }
        }
        if let Some(c) = cut
            && col_oc != 0
        {
            let v0 = c.violation_at(c.act);
            let w = i128::from(c.weight);
            cur_viol_sum = cur_viol_sum.saturating_add(w.saturating_mul(v0 as i128));
            skipped |= scoring::push_linear_interval_events(
                (None, Some(c.target)),
                c.act,
                i128::from(col_oc),
                w,
                least,
                most,
                &mut accum,
            );
        }
        assert!(!skipped, "sweep reference should not skip");
        let (mut start, mut slope) = (accum.start, accum.slope);
        events.sort_unstable();
        for &(at, ds, dl) in &events {
            if at <= shift {
                start = start.saturating_add(ds);
                slope = slope.saturating_add(dl);
            }
        }
        let summed = start.saturating_add(slope.saturating_mul(shift));
        cur_viol_sum.saturating_sub(summed)
    };

    let cbox = milp_model::kernel::trail::ColBox {
        lower: domain::Endpoint::Finite(0),
        upper: domain::Endpoint::Finite(1),
        integrality: problem::column::Integrality::Integer,
    };

    // (a) Act within coeff of i128::MAX and i128::MIN must match the sweep exactly (not saturate to 0).
    for (range, act, coeff, cur_val, expected_saving) in [
        (
            (None, Some(i128::MAX)),
            i128::MAX - 10,
            100_i64,
            0_i64,
            -90_i128,
        ),
        (
            (Some(i128::MIN), None),
            i128::MIN + 10,
            100_i64,
            1_i64,
            -90_i128,
        ),
        (
            (None, Some(i128::MAX)),
            i128::MAX - 10,
            -100_i64,
            1_i64,
            -90_i128,
        ),
        (
            (Some(i128::MIN), None),
            i128::MIN + 10,
            -100_i64,
            0_i64,
            -90_i128,
        ),
    ] {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        b.add_linear(
            [(x, coeff), (y, 1_i64)],
            problem::scalar::LinearRange::le(0),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("lin");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let vals = [cur_val, 0];
        let mut inc = row_eval::IncrementalRows::from_model(&km, &vals, &mut frame).expect("inc");
        if let Some(r_ref) = inc.linear.ranges.first_mut() {
            *r_ref = range;
        }
        if let Some(a_ref) = inc.linear.acts.first_mut() {
            *a_ref = act;
        }
        let weights = [1_u64];
        let obj = [0_i64, 0_i64];
        let shift = if cur_val == 0 { 1_i128 } else { -1_i128 };
        let ref_saving = sweep_ref(&[(0, coeff)], &inc, &weights, None, 0, shift);
        assert_eq!(ref_saving, expected_saving);
        let view = rows::ScoreView {
            km: &km,
            inc: &inc,
            lin_weights: &weights,
            obj_coeffs: &obj,
            cutoff: None,
        };
        let mut scratch = rows::JumpScratch::default();
        let (got_shift, got_saving, got_work) =
            scoring::compute_best_jump_with_flag(&view, 0, cur_val, &cbox, false, &mut scratch);
        assert_eq!(got_shift, Some(shift));
        assert_eq!(got_saving, ref_saving);
        assert_eq!(got_work, 4);
    }

    // (b) Cutoff near i128::MAX must match sweep without saturating.
    {
        let mut b = problem::builder::Builder::new();
        let _x = b.add_binary().expect("x");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(_x, 100_i64)],
            0,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let inc = row_eval::IncrementalRows::from_model(&km, &[0], &mut frame).expect("inc");
        let cut = rows::CutoffRow {
            target: i128::MAX,
            act: i128::MAX - 10,
            weight: 3,
        };
        let weights = Vec::<u64>::new();
        let obj = [100_i64];
        let ref_saving = sweep_ref(&[], &inc, &weights, Some(cut), 100, 1);
        assert_eq!(ref_saving, -270);
        let view = rows::ScoreView {
            km: &km,
            inc: &inc,
            lin_weights: &weights,
            obj_coeffs: &obj,
            cutoff: Some(cut),
        };
        let mut scratch = rows::JumpScratch::default();
        let (got_shift, got_saving, got_work) =
            scoring::compute_best_jump_with_flag(&view, 0, 0, &cbox, false, &mut scratch);
        assert_eq!(got_shift, Some(1));
        assert_eq!(got_saving, ref_saving, "cutoff near i128::MAX");
        assert_eq!(got_work, 4);
    }

    // (c) Inverted, overflowed, |coeff| > JUMP_LARGEST_COEFF, v0 > JUMP_LARGEST_VIOL, and touches_ind_card.
    let exact_ref = |km: &model::Model,
                     inc: &row_eval::IncrementalRows,
                     weights: &[u64],
                     obj: &[i64],
                     cut: Option<rows::CutoffRow>,
                     cur_val: i64| {
        let next_v = if cur_val == 0 { 1 } else { 0 };
        let exact_shift = i128::from(next_v) - i128::from(cur_val);
        let mut saving = -inc.delta_weighted_violation(km, 0, cur_val, next_v, weights);
        if let Some(c) = cut {
            let oc = obj.first().copied().unwrap_or(0);
            if oc != 0 {
                saving = saving.saturating_add(c.saving_for_move(oc, exact_shift));
            }
        }
        (Some(exact_shift), saving)
    };

    for (name, range, act, coeff, overflowed, touches_ind) in [
        ("inverted", (Some(5), Some(1)), 3, 2_i64, false, false),
        ("overflowed", (None, Some(10)), 0, 2_i64, true, false),
        (
            "large_coeff",
            (None, Some(10)),
            0,
            (super::JUMP_LARGEST_COEFF + 1) as i64,
            false,
            false,
        ),
        (
            "large_viol",
            (None, Some(0)),
            super::JUMP_LARGEST_VIOL + 5,
            2_i64,
            false,
            false,
        ),
        ("touches_ind", (None, Some(10)), 9, 4_i64, false, true),
    ] {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        b.add_linear(
            [(x, coeff), (y, 1_i64)],
            problem::scalar::LinearRange::le(10),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("lin");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut inc = row_eval::IncrementalRows::from_model(&km, &[0, 0], &mut frame).expect("inc");
        if let Some(r_ref) = inc.linear.ranges.first_mut() {
            *r_ref = range;
        }
        if let Some(a_ref) = inc.linear.acts.first_mut() {
            *a_ref = act;
        }
        if let Some(o_ref) = inc.linear.overflowed.first_mut() {
            *o_ref = overflowed;
        }
        let weights = [2_u64];
        let obj = [5_i64, 0_i64];
        let cut = Some(rows::CutoffRow {
            target: 2,
            act: 0,
            weight: 1,
        });
        let (exp_shift, exp_saving) = exact_ref(&km, &inc, &weights, &obj, cut, 0);
        let view = rows::ScoreView {
            km: &km,
            inc: &inc,
            lin_weights: &weights,
            obj_coeffs: &obj,
            cutoff: cut,
        };
        let mut scratch = rows::JumpScratch::default();
        let (got_shift, got_saving, got_work) =
            scoring::compute_best_jump_with_flag(&view, 0, 0, &cbox, touches_ind, &mut scratch);
        assert_eq!(got_shift, exp_shift, "{name}");
        assert_eq!(got_saving, exp_saving, "{name}");
        let expected_work = 7 + scoring::column_touches(&km, 0) + 1;
        assert_eq!(got_work, expected_work, "{name}");
    }

    let _ = frame.finish();
}

#[test]
fn cutoff_move_i64_safe_matches_i128_fallback() {
    let make_state = |target: i128, act_offset: i128, obj_c: [i64; 3], shift_b: i128| {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_integer(0, 10).expect("x2");
        let [o0, o1, o2] = obj_c;
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, o0), (x1, o1), (x2, o2)],
            0,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let boxes = vec![
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(1),
                integrality: problem::column::Integrality::Integer,
            },
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(1),
                integrality: problem::column::Integrality::Integer,
            },
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(10),
                integrality: problem::column::Integrality::Integer,
            },
        ];
        let mut scores = rows::JumpScores {
            movable: vec![true, true, true],
            movable_count: 3,
            touches_ind_or_card: vec![false, false, false],
            landings: vec![Some(1), Some(shift_b), Some(2)],
            scores: vec![0, 0, 0],
            good_cols: Vec::new(),
            good_pos: vec![None, None, None],
            scratch: rows::JumpScratch::default(),
        };
        let cut = rows::CutoffRow {
            target,
            act: target.saturating_add(act_offset),
            weight: 3,
        };
        scores.set_score(0, Some(1), 10);
        scores.set_score(1, Some(shift_b), 20);
        scores.set_score(2, Some(2), 30);
        (km, boxes, scores, cut)
    };

    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));

    // Exercise both i64_safe (small target/act, unit shifts) and else fallback (huge target/act or coeff >= 2^61).
    for (target, act_offset, obj_c, shift_b) in [
        (10_i128, -3_i128, [5_i64, 4, 6], 1_i128),
        (10_i128, 2_i128, [5_i64, -7, 6], -1_i128),
        (1_i128 << 62, -3_i128, [5_i64, 4, 6], 1_i128),
        (10_i128, -3_i128, [5_i64, -(1_i64 << 45), 6], 1_i128),
        (10_i128, -3_i128, [5_i64, 4, 6], 2_i128),
    ] {
        let (km, boxes, scores, cut) = make_state(target, act_offset, obj_c, shift_b);
        let obj_slice = obj_c.to_vec();
        let guard = guard::GuardGraph::empty(3);
        let inc = row_eval::IncrementalRows::from_model(&km, &[0, 0, 0], &mut frame).expect("inc");
        let before_cut = cut;
        let [o0, _, _] = obj_c;
        let after_cut = rows::CutoffRow {
            act: cut.act.saturating_add(i128::from(o0)),
            ..cut
        };
        let expected_scores: Vec<i128> = (0..3)
            .map(|c| {
                let base = scores.scores.get(c).copied().unwrap_or(0);
                if c == 0 {
                    return base;
                }
                let oc = obj_c.get(c).copied().unwrap_or(0);
                let o_shift = scores.landings.get(c).copied().flatten().unwrap_or(0);
                let s_b = before_cut.saving_for_move(oc, o_shift);
                let s_a = after_cut.saving_for_move(oc, o_shift);
                base.saturating_add(s_a.saturating_sub(s_b))
            })
            .collect();
        let mut state = super::WalkSatState {
            prob: super::WalkProblem {
                km: &km,
                active_slot: 0,
                boxes: &boxes,
                obj_coeffs: &obj_slice,
                guard: &guard,
            },
            vals: vec![0, 0, 0],
            inc,
            penalty: super::WalkPenalty {
                lin_weights: Vec::new(),
                cutoff: Some(cut),
                scores,
            },
            scratch: super::WalkScratch {
                eq_zeros: None,
                hub_cover: rows::HubCover::new(3),
                visited: rows::StampSet::new(3),
                skipped_ind_card: Vec::new(),
                skipped_cut: Vec::new(),
                ind_card_neighbors: Vec::new(),
            },
        };
        assert!(state.apply_value_move(0, 0, 1, &mut frame));
        assert_eq!(state.penalty.cutoff.map(|c| c.act), Some(after_cut.act));
        for c in 1..3 {
            assert_eq!(
                state.penalty.scores.scores.get(c).copied(),
                expected_scores.get(c).copied(),
                "target={target} obj_c={obj_c:?} shift_b={shift_b} c={c}"
            );
            let in_pool = state
                .penalty
                .scores
                .good_pos
                .get(c)
                .copied()
                .flatten()
                .is_some();
            assert_eq!(
                in_pool,
                expected_scores.get(c).copied().unwrap_or(0) > 0,
                "target={target} c={c}"
            );
        }
    }
    let _ = frame.finish();
}

#[test]
fn linear_delta_mode_matches_reference_across_senses_and_fallbacks() {
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));

    let ranges: [(Option<i128>, Option<i128>); 5] = [
        (Some(5), None),
        (None, Some(5)),
        (Some(5), Some(5)),
        (Some(2), Some(8)),
        (Some(10), Some(3)), // inverted => General fallback
    ];
    let big_act = 1_i128 << 62;
    let weights = [1_u64, 7_u64, (1_u64 << 63) + 5];
    let coeffs = [0_i64, 1, -3, 1_i64 << 40];
    let shifts = [1_i128, -1, 4, -(1_i128 << 25)];

    for &range in &ranges {
        for &w in &weights {
            for &(before, after) in &[(0_i128, 3_i128), (5, 2), (9, 6), (big_act, big_act + 1)] {
                let bc = scoring::RowSavingCache::new(range, w, before);
                let ac = scoring::RowSavingCache::new(range, w, after);
                for &coeff in &coeffs {
                    for &shift in &shifts {
                        let expected = if !bc.is_valid() && !ac.is_valid() {
                            0
                        } else {
                            let d = scoring::term_delta_sat(coeff, shift);
                            ac.saving_for_delta(d)
                                .saturating_sub(bc.saving_for_delta(d))
                        };
                        let mut b = problem::builder::Builder::new();
                        let x0 = b.add_integer(0, 100).unwrap();
                        let x1 = b.add_integer(0, 100).unwrap();
                        b.add_linear(
                            [(x0, 1_i64), (x1, coeff)],
                            problem::scalar::LinearRange::ge(0_i64),
                            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                        )
                        .unwrap();
                        let km = model::Model::from_problem(&b.build().unwrap()).unwrap();
                        let boxes = vec![
                            milp_model::kernel::trail::ColBox {
                                lower: domain::Endpoint::Finite(0),
                                upper: domain::Endpoint::Finite(100),
                                integrality: problem::column::Integrality::Integer,
                            };
                            2
                        ];
                        let obj_coeffs = [0_i64; 2];
                        let guard = guard::GuardGraph::empty(2);
                        let mut inc =
                            row_eval::IncrementalRows::from_model(&km, &[0, 0], &mut frame)
                                .expect("inc");
                        if let Some(a) = inc.linear.acts.first_mut() {
                            *a = before;
                        }
                        if let Some(r) = inc.linear.ranges.first_mut() {
                            *r = range;
                        }
                        let scores = rows::JumpScores {
                            movable: vec![true, true],
                            movable_count: 2,
                            touches_ind_or_card: vec![false, false],
                            landings: vec![Some(1), Some(shift)],
                            scores: vec![0, 10],
                            good_cols: vec![1],
                            good_pos: vec![None, Some(0)],
                            scratch: rows::JumpScratch::default(),
                        };
                        let delta_val = (after - before) as i64;
                        let mut state = super::WalkSatState {
                            prob: super::WalkProblem {
                                km: &km,
                                active_slot: 0,
                                boxes: &boxes,
                                obj_coeffs: &obj_coeffs,
                                guard: &guard,
                            },
                            vals: vec![0, 0],
                            inc,
                            penalty: super::WalkPenalty {
                                lin_weights: vec![w],
                                cutoff: None,
                                scores,
                            },
                            scratch: super::WalkScratch {
                                eq_zeros: None,
                                hub_cover: rows::HubCover::new(2),
                                visited: rows::StampSet::new(2),
                                skipped_ind_card: Vec::new(),
                                skipped_cut: Vec::new(),
                                ind_card_neighbors: Vec::new(),
                            },
                        };
                        assert!(state.apply_value_move(0, 0, delta_val, &mut frame));
                        assert_eq!(
                            state.penalty.scores.scores.get(1).copied(),
                            Some(10_i128.saturating_add(expected)),
                            "range={range:?} w={w} before={before} after={after} coeff={coeff} shift={shift}"
                        );
                    }
                }
            }
        }
    }
    let _ = frame.finish();
}

#[test]
fn apply_cutoff_deltas_same_sign_margin_boundaries_match_reference() {
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));

    // Exercise exact margin boundary (|d64| == margin), margin + 1, opposite signs crossing 0,
    // both positive/negative bands, and i64_safe == false (target > 2^61).
    let cases: [(i128, i128, [i64; 3], i128, u64); 7] = [
        (0, 10, [2, -10, 11], 1, 1), // b_gap=10, a_gap=12, margin=10: -10 hits exact boundary, +11 crosses
        (0, 10, [2, 10, -11], 1, 3), // positive band, exact boundary & crossing
        (0, -10, [-2, 10, -11], 1, 1), // negative band (both < 0), margin=10
        (0, 1, [-2, 1, 2], 1, 5),    // crosses zero (b_gap=+1, a_gap=-1, margin=0)
        (0, 0, [5, -5, 6], 1, 2),    // starts on boundary
        (1_i128 << 62, (1_i128 << 62) + 10, [3, -10, 12], 1, 1), // i64_safe == false fallback
        (0, 10, [2, -10, 11], 1, (1_u64 << 63) + 7), // w > 2^63 fallback
    ];

    for (target, act_offset, obj_c, shift_b, cut_w) in cases {
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..3).map(|_| b.add_integer(0, 100).unwrap()).collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            cols.iter().copied().zip(obj_c.iter().copied()),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let km = model::Model::from_problem(&b.build().unwrap()).unwrap();
        let norm_obj_c = verify::objective_coeffs_i64_at(&km, 0);
        let boxes = vec![
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(100),
                integrality: problem::column::Integrality::Integer,
            };
            3
        ];
        let cut = rows::CutoffRow {
            target,
            act: act_offset,
            weight: cut_w,
        };
        let after_cut = rows::CutoffRow {
            act: act_offset.saturating_add(i128::from(norm_obj_c.first().copied().unwrap_or(0))),
            ..cut
        };
        let expected: Vec<i128> = (1..3)
            .map(|c| {
                let oc = norm_obj_c.get(c).copied().unwrap_or(0);
                let s_b = cut.saving_for_move(oc, shift_b);
                let s_a = after_cut.saving_for_move(oc, shift_b);
                s_a.saturating_sub(s_b)
            })
            .collect();
        let inc = row_eval::IncrementalRows::from_model(&km, &[0, 0, 0], &mut frame).expect("inc");
        let guard = guard::GuardGraph::empty(3);
        let mut state = super::WalkSatState {
            prob: super::WalkProblem {
                km: &km,
                active_slot: 0,
                boxes: &boxes,
                obj_coeffs: &norm_obj_c,
                guard: &guard,
            },
            vals: vec![0, 0, 0],
            inc,
            penalty: super::WalkPenalty {
                lin_weights: Vec::new(),
                cutoff: Some(cut),
                scores: rows::JumpScores {
                    movable: vec![true, true, true],
                    movable_count: 3,
                    touches_ind_or_card: vec![false; 3],
                    landings: vec![Some(1), Some(shift_b), Some(shift_b)],
                    scores: vec![0; 3],
                    good_cols: Vec::new(),
                    good_pos: vec![None; 3],
                    scratch: rows::JumpScratch::default(),
                },
            },
            scratch: super::WalkScratch {
                eq_zeros: None,
                hub_cover: rows::HubCover::new(3),
                visited: rows::StampSet::new(3),
                skipped_ind_card: Vec::new(),
                skipped_cut: Vec::new(),
                ind_card_neighbors: Vec::new(),
            },
        };
        assert!(state.apply_value_move(0, 0, 1, &mut frame));
        for (i, &exp) in expected.iter().enumerate() {
            assert_eq!(
                state.penalty.scores.scores.get(i + 1).copied(),
                Some(exp),
                "target={target} act={act_offset} obj_c={obj_c:?} cut_w={cut_w} col={}",
                i + 1
            );
        }
    }
    let _ = frame.finish();
}

#[test]
fn apply_unit_row_bump_matches_reference_and_skips_invalid_cache() {
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));

    let make_model = |range: problem::scalar::LinearRange<i64>, coeffs: [i64; 3]| {
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..3).map(|_| b.add_integer(0, 100).unwrap()).collect();
        b.add_linear(
            cols.iter().copied().zip(coeffs.iter().copied()),
            range,
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .unwrap();
        model::Model::from_problem(&b.build().unwrap()).unwrap()
    };

    for (range, act, coeffs) in [
        (problem::scalar::LinearRange::ge(5), 2_i128, [0_i64, 3, -2]),
        (problem::scalar::LinearRange::le(5), 9_i128, [0_i64, -4, 3]),
        (problem::scalar::LinearRange::eq(5), 9_i128, [2_i64, -4, 3]),
        (
            problem::scalar::LinearRange::ge(0),
            -(1_i128 << 55), // invalid RowSavingCache (> JUMP_LARGEST_VIOL)
            [1_i64, 2, 3],
        ),
    ] {
        let km = make_model(range, coeffs);
        let boxes = vec![
            milp_model::kernel::trail::ColBox {
                lower: domain::Endpoint::Finite(0),
                upper: domain::Endpoint::Finite(100),
                integrality: problem::column::Integrality::Integer,
            };
            3
        ];
        let obj_coeffs = [0_i64; 3];
        let guard = guard::GuardGraph::empty(3);
        let mut inc = row_eval::IncrementalRows::from_model(&km, &[0, 0, 0], &mut frame).unwrap();
        if let Some(a) = inc.linear.acts.first_mut() {
            *a = act;
        }
        inc.linear.violated.insert(0);
        let eff_range = inc.linear_range(0);
        let cache = scoring::RowSavingCache::new(eff_range, 1, act);
        let shifts = [1_i128, 2, -1];
        let expected: Vec<i128> = coeffs
            .iter()
            .zip(shifts.iter())
            .map(|(&c, &s)| cache.saving_for_delta(scoring::term_delta_sat(c, s)))
            .collect();
        let mut state = super::WalkSatState {
            prob: super::WalkProblem {
                km: &km,
                active_slot: 0,
                boxes: &boxes,
                obj_coeffs: &obj_coeffs,
                guard: &guard,
            },
            vals: vec![0; 3],
            inc,
            penalty: super::WalkPenalty {
                lin_weights: vec![1],
                cutoff: None,
                scores: rows::JumpScores {
                    movable: vec![true; 3],
                    movable_count: 3,
                    touches_ind_or_card: vec![false; 3],
                    landings: shifts.into_iter().map(Some).collect(),
                    scores: vec![0; 3],
                    good_cols: Vec::new(),
                    good_pos: vec![None; 3],
                    scratch: rows::JumpScratch::default(),
                },
            },
            scratch: super::WalkScratch {
                eq_zeros: None,
                hub_cover: rows::HubCover::new(3),
                visited: rows::StampSet::new(3),
                skipped_ind_card: Vec::new(),
                skipped_cut: Vec::new(),
                ind_card_neighbors: Vec::new(),
            },
        };
        let before_spent = frame.elapsed_sub_ticks();
        state.bump_violated_weights(&mut frame);
        assert!(frame.elapsed_sub_ticks() > before_spent);
        assert_eq!(state.penalty.scores.scores, expected);
    }
    let _ = frame.finish();
}

#[test]
fn eval_unit_shift_row_falls_back_on_inverted_range_and_gap_limit() {
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    b.add_linear(
        [(x0, 3_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .unwrap();
    let km = model::Model::from_problem(&b.build().unwrap()).unwrap();
    let cbox = milp_model::kernel::trail::ColBox {
        lower: domain::Endpoint::Finite(0),
        upper: domain::Endpoint::Finite(1),
        integrality: problem::column::Integrality::Integer,
    };
    let weights = [1_u64];
    let obj_coeffs = [0_i64];
    let mut scratch = rows::JumpScratch::default();
    let base_work = 4_u64;
    let fallback_work = base_work + scoring::column_touches(&km, 0) + 1;

    // Inverted range (lo > hi) must fall back to exact evaluation.
    let mut inc_inv = row_eval::IncrementalRows::from_model(&km, &[0], &mut frame).unwrap();
    if let Some(r) = inc_inv.linear.ranges.first_mut() {
        *r = (Some(10), Some(2));
    }
    let view_inv = rows::ScoreView {
        km: &km,
        inc: &inc_inv,
        lin_weights: &weights,
        obj_coeffs: &obj_coeffs,
        cutoff: None,
    };
    let (sh_inv, sc_inv, wk_inv) =
        scoring::compute_best_jump_with_flag(&view_inv, 0, 0, &cbox, false, &mut scratch);
    assert_eq!(sh_inv, Some(1));
    assert_eq!(sc_inv, 3); // violation drops from 10 to 7
    assert_eq!(wk_inv, fallback_work);

    // Gap exceeding JUMP_LARGEST_VIOL must fall back to exact evaluation.
    let mut inc_gap = row_eval::IncrementalRows::from_model(&km, &[0], &mut frame).unwrap();
    if let Some(r) = inc_gap.linear.ranges.first_mut() {
        *r = (Some(super::JUMP_LARGEST_VIOL + 10), None);
    }
    let view_gap = rows::ScoreView {
        km: &km,
        inc: &inc_gap,
        lin_weights: &weights,
        obj_coeffs: &obj_coeffs,
        cutoff: None,
    };
    let (sh_gap, sc_gap, wk_gap) =
        scoring::compute_best_jump_with_flag(&view_gap, 0, 0, &cbox, false, &mut scratch);
    assert_eq!(sh_gap, Some(1));
    assert_eq!(sc_gap, 3);
    assert_eq!(wk_gap, fallback_work);
    let _ = frame.finish();
}

#[test]
fn partial_chunk_carries_work_into_ind_card_relands_without_early_expiry() {
    // 100 linear terms = 200 Polish ops (< 1_024 flush threshold).
    // With Polish weight=1 and frame budget = 150 sub-ticks:
    // - Flushing the partial chunk before the reland loop would expire the frame immediately and
    //   skip `reland_col(ind_col)`.
    // - Carrying `chunk_work = 200` into the reland loop preserves original semantics: `reland_col`
    //   still executes before the combined flush expires the frame.
    let mut b = problem::builder::Builder::new();
    let ncols = 100_usize;
    let cols: Vec<_> = (0..ncols).map(|_| b.add_binary().unwrap()).collect();
    b.add_linear(
        cols.iter().map(|&c| (c, 1_i64)),
        problem::scalar::LinearRange::ge(5_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .unwrap();
    if let Some(&ind_lit) = cols.get(1)
        && let Some(&ind_pay) = cols.get(2)
    {
        b.add_indicator(
            ind_lit,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            [(ind_pay, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .unwrap();
    }
    let km = model::Model::from_problem(&b.build().unwrap()).unwrap();
    let boxes = vec![
        milp_model::kernel::trail::ColBox {
            lower: domain::Endpoint::Finite(0),
            upper: domain::Endpoint::Finite(1),
            integrality: problem::column::Integrality::Integer,
        };
        ncols
    ];
    let obj_coeffs = vec![0_i64; ncols];
    let guard = guard::GuardGraph::empty(ncols);
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut setup_frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let vals = vec![0_i64; ncols];
    let inc = row_eval::IncrementalRows::from_model(&km, &vals, &mut setup_frame).unwrap();
    let _ = setup_frame.finish();

    let mut touches = vec![false; ncols];
    if let Some(t) = touches.get_mut(1) {
        *t = true;
    }
    let mut scores = rows::JumpScores {
        movable: vec![true; ncols],
        movable_count: ncols,
        touches_ind_or_card: touches,
        landings: vec![Some(1); ncols],
        scores: vec![0; ncols],
        good_cols: Vec::new(),
        good_pos: vec![None; ncols],
        scratch: rows::JumpScratch::default(),
    };
    // Deliberately stale sentinel score on indicator column 1 so we observe whether `reland_col(1)` ran.
    if let Some(s) = scores.scores.get_mut(1) {
        *s = -999;
    }
    let mut state = super::WalkSatState {
        prob: super::WalkProblem {
            km: &km,
            active_slot: 0,
            boxes: &boxes,
            obj_coeffs: &obj_coeffs,
            guard: &guard,
        },
        vals,
        inc,
        penalty: super::WalkPenalty {
            lin_weights: vec![1],
            cutoff: None,
            scores,
        },
        scratch: super::WalkScratch {
            eq_zeros: None,
            hub_cover: rows::HubCover::new(ncols),
            visited: rows::StampSet::new(ncols),
            skipped_ind_card: Vec::new(),
            skipped_cut: Vec::new(),
            ind_card_neighbors: Vec::new(),
        },
    };
    // 150 sub-ticks < 200 (the 100-term partial chunk work).
    let mut tight_frame = clk.push_frame_sub_ticks(150);
    assert!(state.apply_value_move(0, 0, 1, &mut tight_frame));
    let _ = tight_frame.finish();
    assert_ne!(
        state.penalty.scores.scores.get(1).copied(),
        Some(-999),
        "partial chunk work must carry into skipped_ind_card reland loop before flushing"
    );

    // Same parity check for cutoff partial chunk (< 1_024 objective terms = 100 ops < 150? Use 150 obj cols and 100 sub-tick budget).
    let mut bc = problem::builder::Builder::new();
    let o_ncols = 150_usize;
    let o_cols: Vec<_> = (0..o_ncols).map(|_| bc.add_binary().unwrap()).collect();
    if let Some(&ind_lit) = o_cols.get(1)
        && let Some(&ind_pay) = o_cols.get(2)
    {
        bc.add_indicator(
            ind_lit,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            [(ind_pay, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .unwrap();
    }
    let o_coeffs: Vec<i64> = vec![1_i64; o_ncols];
    bc.add_level(
        problem::objective::Sense::Minimize,
        o_cols.iter().copied().zip(o_coeffs.iter().copied()),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    let o_km = model::Model::from_problem(&bc.build().unwrap()).unwrap();
    let o_boxes = vec![
        milp_model::kernel::trail::ColBox {
            lower: domain::Endpoint::Finite(0),
            upper: domain::Endpoint::Finite(1),
            integrality: problem::column::Integrality::Integer,
        };
        o_ncols
    ];
    let o_guard = guard::GuardGraph::empty(o_ncols);
    let mut o_setup = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let o_vals = vec![0_i64; o_ncols];
    let o_inc = row_eval::IncrementalRows::from_model(&o_km, &o_vals, &mut o_setup).unwrap();
    let _ = o_setup.finish();
    let mut o_touches = vec![false; o_ncols];
    if let Some(t) = o_touches.get_mut(1) {
        *t = true;
    }
    let mut o_scores = rows::JumpScores {
        movable: vec![true; o_ncols],
        movable_count: o_ncols,
        touches_ind_or_card: o_touches,
        landings: vec![Some(1); o_ncols],
        scores: vec![0; o_ncols],
        good_cols: Vec::new(),
        good_pos: vec![None; o_ncols],
        scratch: rows::JumpScratch::default(),
    };
    if let Some(s) = o_scores.scores.get_mut(1) {
        *s = -777;
    }
    let mut o_state = super::WalkSatState {
        prob: super::WalkProblem {
            km: &o_km,
            active_slot: 0,
            boxes: &o_boxes,
            obj_coeffs: &o_coeffs,
            guard: &o_guard,
        },
        vals: o_vals,
        inc: o_inc,
        penalty: super::WalkPenalty {
            lin_weights: Vec::new(),
            cutoff: Some(rows::CutoffRow {
                target: 0,
                act: 0,
                weight: 1,
            }),
            scores: o_scores,
        },
        scratch: super::WalkScratch {
            eq_zeros: None,
            hub_cover: rows::HubCover::new(o_ncols),
            visited: rows::StampSet::new(o_ncols),
            skipped_ind_card: Vec::new(),
            skipped_cut: Vec::new(),
            ind_card_neighbors: Vec::new(),
        },
    };
    let mut o_tight = clk.push_frame_sub_ticks(100);
    assert!(o_state.apply_value_move(0, 0, 1, &mut o_tight));
    let _ = o_tight.finish();
    assert_ne!(
        o_state.penalty.scores.scores.get(1).copied(),
        Some(-777),
        "partial cutoff chunk work must carry into skipped_cut reland loop before flushing"
    );
}

#[test]
fn pure_integer_point_repaired_by_the_closing_sweep_survives_pass_expiry() {
    // Cover chain over binaries: the all-zero seed violates every row.
    let mut b = problem::builder::Builder::new();
    let cols: Vec<_> = (0..6).map(|_| b.add_binary().expect("x")).collect();
    for (tag, pair) in cols.windows(2).enumerate() {
        b.add_linear(
            pair.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(
                u32::try_from(tag).expect("tag"),
            )),
        )
        .expect("cover");
    }
    let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
    let new_clock =
        || clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut setup = new_clock();
    let st = structure::Structure::extract_from_model(&km, &mut setup);
    let boxes = vec![
        milp_model::kernel::trail::ColBox {
            lower: domain::Endpoint::Finite(0),
            upper: domain::Endpoint::Finite(1),
            integrality: problem::column::Integrality::Integer,
        };
        cols.len()
    ];
    // A cancelled token stops the walk before its first move, so only the closing sweep repairs.
    let cancel = clock::CancelToken::new();
    cancel.cancel();
    let step = clock::FamilyWeights::default().charge_for(clock::CounterFamily::Polish, 1);
    let (cap, spent, vals) = (1..100_000_u64)
        .find_map(|k| {
            let cap = k.saturating_mul(step);
            let ctx = pass::WalkPassContext {
                km: &km,
                st: &st,
                active_slot: 0,
                boxes: &boxes,
                obj_coeffs: &[0; 6],
                cfg: super::WalkSatConfig::default(),
                row_mode: row_eval::RowFilterMode::WidenedContinuous,
                pass_cap_sub_ticks: cap,
                has_completion_reserve: false,
                rng_salt: 0,
                on_failed_completion: pass::FailedCompletion::Perturb,
            };
            let mut clk = new_clock();
            run_walk_sat_pass(&ctx, vec![0; 6], Some(&cancel), &mut clk)
                .map(|vals| (cap, clk.spent_sub_ticks(), vals))
        })
        .expect("a large enough pass repairs the seed");

    assert!(
        spent >= cap,
        "the smallest pass that repairs the seed ends expired: spent {spent} of {cap}"
    );
    assert!(verify::pure_integer_rows_satisfied(
        &km,
        &vals,
        &mut new_clock()
    ));
}

#[test]
fn budget_sweep_never_drops_a_walk_point_or_blacklists_an_undecided_skeleton() {
    // The zero seed of the mixed model has no completion; its other seed has one.
    for (prob, seed) in [
        (
            budget_contract_tests::pure_integer_problem(),
            vec![0_i64; 8],
        ),
        (
            budget_contract_tests::mixed_integer_problem(),
            vec![0_i64; 7],
        ),
        (
            budget_contract_tests::mixed_integer_problem(),
            vec![1, 1, 0, 1, 0, 0, 0],
        ),
    ] {
        let km = model::Model::from_problem(&prob).expect("km");
        let mixed = crate::verify::has_continuous_columns(&km);
        let mut setup =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut setup);
        let boxes = model_boxes(&km);
        // Polishing would walk a mixed point to integers without a completion.
        let obj = if mixed {
            vec![0_i64; km.num_cols()]
        } else {
            crate::verify::objective_coeffs_i64_at(&km, 0)
        };
        let lp_policy = policy::LpBridgePolicy::default();
        let target = crate::verify::completion_stage::CompletionTarget::new(
            crate::CandidateSource::Rounding,
            Some(crate::RuleFamily::FeasibilityJump),
            false,
            0,
        );
        // Hashes of the integer assignments that no continuous completion makes feasible.
        let mut refuted = std::collections::BTreeSet::new();
        if mixed {
            for code in 0..32_i64 {
                let mut vals = vec![0_i64; km.num_cols()];
                for (slot, val) in vals.iter_mut().take(3).enumerate() {
                    *val = code >> slot & 1;
                }
                if let Some(k) = vals.get_mut(3) {
                    *k = code >> 3;
                }
                let done = pass::verify_then_complete_outcome(
                    &km, &vals, &lp_policy, target, None, &mut setup,
                );
                if matches!(done, Ok(crate::verify::CompletionOutcome::Infeasible)) {
                    refuted.insert(crate::verify::check::hash_int_columns(&km, &vals));
                }
            }
            assert!(!refuted.is_empty());
        }
        let completable = !refuted.contains(&crate::verify::check::hash_int_columns(&km, &seed));

        let blacklisted = core::cell::Cell::new(0_usize);
        let deferred = core::cell::Cell::new(0_usize);
        let pass_until = |stop: u64| {
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let mut frame = clk.push_stop_frame_sub_ticks(stop);
            let ctx = pass::WalkPassContext {
                km: &km,
                st: &st,
                active_slot: 0,
                boxes: &boxes,
                obj_coeffs: &obj,
                cfg: super::WalkSatConfig::default(),
                row_mode: if mixed {
                    row_eval::RowFilterMode::WidenedContinuous
                } else {
                    row_eval::RowFilterMode::AllColumns
                },
                pass_cap_sub_ticks: u64::MAX / 4,
                has_completion_reserve: false,
                rng_salt: 0,
                on_failed_completion: pass::FailedCompletion::Perturb,
            };
            let completion = pass::InLoopCompletion {
                lp_policy: &lp_policy,
                source: crate::CandidateSource::Rounding,
                rule: Some(crate::RuleFamily::FeasibilityJump),
                active_slot: 0,
            };
            let mut memo = guard::RunMemo::default();
            let ended = pass::run_walk_sat_pass_with_completion(
                &ctx,
                seed.clone(),
                mixed.then_some(completion),
                &mut memo,
                None,
                frame.clock_mut(),
            )
            .expect("pass");
            let spent_sub_ticks = frame.finish();
            assert!(
                memo.tried_int_hashes.is_subset(&refuted),
                "stop {stop}: blacklisted a skeleton that nothing refuted"
            );
            blacklisted.set(blacklisted.get().max(memo.tried_int_hashes.len()));
            deferred.set(deferred.get().max(memo.deferred_skeletons.len()));
            let complete = ended.is_complete();
            let point = match ended.into_partial() {
                Some(pass::WalkPassOutcome::Candidate(cand)) => Some(cand.values),
                Some(pass::WalkPassOutcome::Skeleton(vals)) if !mixed => {
                    Some(budget_contract_tests::rational_point(&vals))
                }
                _ => None,
            };
            budget_contract_tests::Held {
                complete,
                point,
                spent_sub_ticks,
            }
        };
        assert!(budget_contract_tests::sweep_stop_caps(&prob, pass_until) > 0);
        // Stops between two scans of one completion attempt fall inside a single work unit.
        for stop in (0..32_768).step_by(16) {
            let held = pass_until(stop);
            assert!(held.spent_sub_ticks < stop || !held.complete, "stop {stop}");
        }
        assert_eq!(blacklisted.get() > 0, !completable);
        assert_eq!(
            deferred.get() > 0,
            mixed,
            "no completion was cut short: {seed:?}"
        );
    }
}
