#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Integration tests covering all 9 exact cutting-plane families, exact soundness regressions,
//! generation-stamped `CutPool` delta synchronization, smooth `DetClock`/ROI adaptation across row
//! counts, and parallel VIPR 1.0 proof DAG stitching + eviction independence.

use std::sync::Arc;

#[cfg(feature = "vipr")]
use milp_cert::{self as cert, dag, leaf as cert_leaf};
use milp_core::problem::{self, builder, column, constraint, objective};
#[cfg(feature = "vipr")]
use milp_core::space::node as space_node;
use milp_core::space::validity;
use milp_core::{check, clock, domain, row_origin};
use milp_cuts::control as scheduler;
use milp_cuts::control::round;
use milp_cuts::env as separate;
use milp_cuts::exact;
use milp_cuts::pool;
use milp_cuts::settings;
use milp_cuts::test_support;
use milp_exact::number;
#[cfg(feature = "vipr")]
use milp_format::vipr as format_vipr;
use milp_model::kernel::{cut, cut_proof, model as kernel_model, structure};
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;

fn make_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform())
}

fn problem_satisfied_exactly(prob: &problem::Problem, point_i64: &[i64]) -> bool {
    let point_rat: Vec<number::Rational> = point_i64
        .iter()
        .map(|&v| number::Rational::new(i128::from(v), 1).unwrap())
        .collect();
    let mode = check::CheckMode::Integral;

    check::check_problem(prob, &point_rat, mode).is_ok()
}

fn verify_cuts_exact(
    family: &str,
    prob: &problem::Problem,
    cuts: &[cut::Cut],
    lp_point: &[f64],
    feasible_points: &[Vec<i64>],
) {
    assert!(
        !cuts.is_empty(),
        "{family}: expected at least one separated cut"
    );
    assert!(
        !feasible_points.is_empty(),
        "{family}: must supply feasible reference points"
    );
    for pt in feasible_points {
        assert!(
            problem_satisfied_exactly(prob, pt),
            "test witness point {pt:?} must satisfy problem constraints exactly"
        );
    }

    for cut_obj in cuts {
        let meta = cut_obj.vipr_metadata();
        assert_eq!(meta.terms, cut_obj.terms());
        assert_eq!(meta.upper, cut_obj.upper());

        let lhs_lp = cut_obj.activity(lp_point);
        assert!(
            lhs_lp > f64::from(i32::try_from(cut_obj.upper()).unwrap_or(0)) + 1e-6
                || cut_obj.efficacy(lp_point) > 1e-6,
            "emitted cut {:?} <= {} was not violated at {lp_point:?} (lhs={lhs_lp})",
            cut_obj.terms(),
            cut_obj.upper()
        );

        for pt in feasible_points {
            let lhs: i128 = cut_obj
                .terms()
                .iter()
                .map(|&(col, coeff)| {
                    let x = i128::from(pt.get(col.slot()).copied().unwrap_or(0));
                    i128::from(coeff) * x
                })
                .sum();
            assert!(
                lhs <= i128::from(cut_obj.upper()),
                "cut {:?} <= {} violated feasible point {pt:?} with lhs={lhs}",
                cut_obj.terms(),
                cut_obj.upper()
            );
        }
    }
}

fn build_bases_and_sides(
    prob: &problem::Problem,
) -> (
    structure::Structure,
    Vec<exact::BoundSides>,
    Vec<exact::BoundSides>,
    Vec<separate::BaseInequality>,
) {
    let km = Arc::new(kernel_model::Model::from_problem(prob).unwrap());
    let mut clk = make_clock();
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let col_sides = exact::read_col_bound_sides(prob);
    let row_sides = exact::read_row_bound_sides(prob);
    let val = structure::global_validity();
    let bases = separate::collect_base_inequalities(prob, &row_sides, val);
    (st, col_sides, row_sides, bases)
}

#[test]
fn all_nine_families_separate_valid_inequalities_with_vipr_metadata() {
    let mut dummy_clk = make_clock();
    let _guard = dummy_clk.enter_dummy();
    let lvl = objective::LevelId::new(0);
    let val = structure::global_validity();
    let scope = separate::SeparationScope::root(val, lvl);

    // 1. Knapsack cover: 4 x0 + 4 x1 + 4 x2 <= 9 at x = (0.75, 0.75, 0.75).
    {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 4), (x1, 4), (x2, 4)],
            domain::Range::AtMost(9),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
        let lp = [0.75, 0.75, 0.75];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &lp),
            scope,
        );
        let res = test_support::separate_family(cut::SeparatorSlot::Knapsack, &env, &bases);
        verify_cuts_exact(
            "knapsack",
            &prob,
            &res.cuts,
            &lp,
            &[vec![1, 1, 0], vec![1, 0, 1], vec![0, 1, 1], vec![0, 0, 0]],
        );
        assert!(res.cuts.iter().all(|c| c.vipr_metadata().is_rank_one));
    }

    // 2. Complemented MIR: 5 x0 + 5 x1 <= 12 at x = (1.2, 1.2) -> x0 + x1 <= 2.
    {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 5).unwrap();
        let x1 = mb.add_integer(0, 5).unwrap();
        mb.add_linear_domain(
            vec![(x0, 5), (x1, 5)],
            domain::Range::AtMost(12),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
        let lp = [1.2, 1.2];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &lp),
            scope,
        );
        let res = test_support::separate_family(cut::SeparatorSlot::Mir, &env, &bases);
        verify_cuts_exact(
            "mir",
            &prob,
            &res.cuts,
            &lp,
            &[vec![2, 0], vec![1, 1], vec![0, 2]],
        );
    }

    // 3. Clique: x0+x1 <= 1, x1+x2 <= 1, x0+x2 <= 1 at x = (0.5, 0.5, 0.5) -> x0+x1+x2 <= 1.
    {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x1, 1), (x2, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x2, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
        let lp = [0.5, 0.5, 0.5];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &lp),
            scope,
        );
        let res = test_support::separate_family(cut::SeparatorSlot::Clique, &env, &bases);
        verify_cuts_exact(
            "clique",
            &prob,
            &res.cuts,
            &lp,
            &[vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 1], vec![0, 0, 0]],
        );
    }

    // 4. Zero-Half: x0+x1<=1, x1+x2<=1, x0+x2<=1 at x = (0.5, 0.5, 0.5) -> x0+x1+x2 <= 1.
    {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x1, 1), (x2, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x2, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
        let lp = [0.5, 0.5, 0.5];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &lp),
            scope,
        );
        let res = test_support::separate_family(cut::SeparatorSlot::ZeroHalf, &env, &bases);
        verify_cuts_exact(
            "zerohalf",
            &prob,
            &res.cuts,
            &lp,
            &[vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 1], vec![0, 0, 0]],
        );
    }

    // 5. Simple generalized flow cover: y0 + y1 <= 5 with VUBs y0 <= 4 x0, y1 <= 4 x1.
    {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let y0 = mb.add_integer(0, 4).unwrap();
        let y1 = mb.add_integer(0, 4).unwrap();
        mb.add_linear_domain(
            vec![(y0, 1), (y1, 1)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(y0, 1), (x0, -4)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(y1, 1), (x1, -4)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
        let lp = [0.75, 0.5, 3.0, 2.0];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &lp),
            scope,
        );
        let res = test_support::separate_family(cut::SeparatorSlot::Flow, &env, &bases);
        verify_cuts_exact(
            "flow",
            &prob,
            &res.cuts,
            &lp,
            &[
                vec![1, 0, 4, 0],
                vec![1, 1, 3, 2],
                vec![0, 1, 0, 4],
                vec![0, 0, 0, 0],
            ],
        );
    }

    // 6. Strong CG rank-1: 3 x0 + 3 x1 <= 7 at x = (7/6, 7/6).
    {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 4).unwrap();
        let x1 = mb.add_integer(0, 4).unwrap();
        mb.add_linear_domain(
            vec![(x0, 3), (x1, 3)],
            domain::Range::AtMost(7),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
        let lp = [7.0 / 6.0, 7.0 / 6.0];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &lp),
            scope,
        );
        let res = test_support::separate_family(cut::SeparatorSlot::StrongCg, &env, &bases);
        verify_cuts_exact(
            "strong_cg",
            &prob,
            &res.cuts,
            &lp,
            &[vec![2, 0], vec![1, 1], vec![0, 2]],
        );
    }

    // 7. Gomory session + explicit tableau separation: min x0+x1 s.t. 2 x0 + 2 x1 >= 3.
    {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 5).unwrap();
        let x1 = mb.add_integer(0, 5).unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let (st, col_sides, row_sides, _) = build_bases_and_sides(&prob);
        let km = kernel_model::Model::from_problem(&prob).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk = make_clock();
        let mut sess = session::LpSession::from_kernel_model(&km, lp_pol).unwrap();
        let req = session::LpRequest::from_policy(&lp_pol)
            .with_budget(
                policy::PositiveCount::const_new(200),
                policy::DetBudget::from_ticks(8),
            )
            .with_bound_mode(policy::BoundEvalMode::Direct);
        let outcome = sess.solve(req, None, &mut clk).unwrap();
        let lp = match outcome {
            session::LpOutcome::Optimal { primal, .. } => primal,
            other => panic!("expected LP optimum for Gomory test, got {other:?}"),
        };
        let mapping = milp_cuts::TableauRowMapping::empty();
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &lp),
            scope,
        );
        let res = test_support::separate_gomory_session(&mut sess, &mapping, &env);
        verify_cuts_exact(
            "gomory",
            &prob,
            &res.cuts,
            &lp,
            &[vec![1, 1], vec![2, 0], vec![0, 2]],
        );

        // Explicit tableau path with manual fractional basic variable x0 + rho:
        let cid0 = km.linear_rows().first().unwrap().id;
        let row_origin = milp_cuts::TableauRowOrigin::Problem(cid0);
        let basic = milp_cuts::TableauVar::Column(x0);
        let explicit_cut = test_support::separate_explicit_gomory_row(
            &env,
            basic,
            &[(row_origin, 0.5)],
            &[
                Some(basis::BasisStatus::Basic),
                Some(basis::BasisStatus::Lower),
            ],
            &[Some(basis::BasisStatus::Lower)],
            &[],
        );
        if let Some(ecut) = explicit_cut {
            assert_eq!(ecut.slot(), cut::SeparatorSlot::Gomory);
        }
    }

    // 8. GUB-clique implied bound: x0 + x1 <= 1, z + 7 x0 <= 10, z + 6 x1 <= 10 at (0.5, 0.5, 6.5).
    {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let z = mb.add_integer(0, 10).unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(z, 1), (x0, 7)],
            domain::Range::AtMost(10),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(z, 1), (x1, 6)],
            domain::Range::AtMost(10),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
        let lp = [0.5, 0.5, 6.5];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &lp),
            scope,
        );
        let res = test_support::separate_family(cut::SeparatorSlot::Implied, &env, &bases);
        verify_cuts_exact(
            "implied",
            &prob,
            &res.cuts,
            &lp,
            &[vec![0, 0, 10], vec![1, 0, 3], vec![0, 1, 4]],
        );
    }

    // 9. Localized CGLP disjunctive split: 2 x0 + x1 >= 2 and -2 x0 + x1 >= 0 -> x1 >= 1.
    {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_integer(0, 5).unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x0, -2), (x1, 1)],
            domain::Range::AtLeast(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
        let lp = [0.5, 1.0];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &lp),
            scope,
        );
        let res = test_support::separate_family(cut::SeparatorSlot::Cglp, &env, &bases);
        verify_cuts_exact(
            "cglp",
            &prob,
            &res.cuts,
            &lp,
            &[vec![0, 2], vec![1, 2], vec![0, 5]],
        );
        assert!(res.cuts.iter().any(|c| matches!(
            c.vipr_metadata().kind,
            cut_proof::ViprDerivationKind::DisjunctiveUnsplit { .. }
        )));
    }
}

#[test]
fn knapsack_lifting_work_tracks_reachable_table_not_configured_cap() {
    // Equal-weight knapsacks `10 * sum x <= 10 n - 5` with `n - 2` columns at one and two at
    // 0.75: the fixed-at-one lifting path must price its table by the lifted range it reaches,
    // so raising the configured table cap changes neither the cuts nor the charged work.
    let mut dummy_clk = make_clock();
    let _guard = dummy_clk.enter_dummy();
    let lvl = objective::LevelId::new(0);
    let scope = separate::SeparationScope::root(structure::global_validity(), lvl);
    for n in [4_usize, 8, 16, 32] {
        let mut mb = builder::Builder::new();
        let cols: Vec<column::Id> = (0..n).map(|_| mb.add_binary().unwrap()).collect();
        let cap = 10 * i64::try_from(n).unwrap() - 5;
        mb.add_linear_domain(
            cols.iter().map(|&c| (c, 10)).collect(),
            domain::Range::AtMost(cap),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
        let lp: Vec<f64> = (0..n).map(|i| if i + 2 < n { 1.0 } else { 0.75 }).collect();
        let run = |dp_cap: u32| {
            let mut cfg = settings::CutSettings::default();
            cfg.knapsack.max_dp_rhs = policy::PositiveCount::const_new(dp_cap);
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &lp),
                scope,
            )
            .with_control(separate::PassControl::new(cfg, u64::MAX, None));
            test_support::separate_family(cut::SeparatorSlot::Knapsack, &env, &bases)
        };
        let base = run(256);
        let wide = run(65_536);
        let feasible: Vec<Vec<i64>> = (0..n)
            .map(|skip| (0..n).map(|i| i64::from(i != skip)).collect())
            .collect();
        verify_cuts_exact("knapsack", &prob, &base.cuts, &lp, &feasible);
        let terms = |r: &separate::SeparationResult| -> Vec<(Vec<(column::Id, i64)>, i64)> {
            r.cuts
                .iter()
                .map(|c| (c.terms().to_vec(), c.upper()))
                .collect()
        };
        assert_eq!(
            terms(&base),
            terms(&wide),
            "n={n}: cuts depend on the table cap"
        );
        assert_eq!(base.work, wide.work, "n={n}: work depends on the table cap");
    }
}

#[test]
fn zerohalf_overlapping_slacks_recompute_mod2_soundly() {
    let lvl = objective::LevelId::new(0);
    let val = structure::global_validity();
    let scope = separate::SeparationScope::root(val, lvl);

    // Build overlapping pairs sharing odd-coefficient variables whose naive sum would miscount mod-2 slacks.
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x2, 2)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x3, 2)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x2, 1), (x3, 1)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(constraint::Tag::new(2)),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
    let lp = [0.5, 0.5, 0.0, 0.0];
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &lp),
        scope,
    );
    let res = test_support::separate_family(cut::SeparatorSlot::ZeroHalf, &env, &bases);

    let mut feasible = Vec::new();
    for b0 in 0..=1_i64 {
        for b1 in 0..=1_i64 {
            for b2 in 0..=1_i64 {
                for b3 in 0..=1_i64 {
                    let pt = vec![b0, b1, b2, b3];
                    if problem_satisfied_exactly(&prob, &pt) {
                        feasible.push(pt);
                    }
                }
            }
        }
    }

    for cut_obj in &res.cuts {
        for pt in &feasible {
            let lhs: i128 = cut_obj
                .terms()
                .iter()
                .map(|&(col, coeff)| {
                    i128::from(coeff) * i128::from(pt.get(col.slot()).copied().unwrap_or(0))
                })
                .sum();
            assert!(
                lhs <= i128::from(cut_obj.upper()),
                "overlapping zerohalf cut {:?} <= {} violated feasible point {pt:?}",
                cut_obj.terms(),
                cut_obj.upper()
            );
        }
    }
}

#[test]
fn flow_sign_aware_outflow_respects_upper_bounded_non_vub_vars() {
    let lvl = objective::LevelId::new(0);
    let val = structure::global_validity();
    let scope = separate::SeparationScope::root(val, lvl);

    // Outflow z has (None, Some(hi)) without a VUB (no lower bound 0, free down to -3, upper 2).
    // Sign-aware flow must never treat z >= 0 as valid or underestimate z's outflow contribution.
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let y0 = mb.add_integer(0, 4).unwrap();
    let z = mb.add_integer(-3, 2).unwrap();
    mb.add_linear_domain(
        vec![(y0, 1), (z, -1)],
        domain::Range::AtMost(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(y0, 1), (x0, -4)],
        domain::Range::AtMost(0),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(constraint::Tag::new(2)),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
    let lp = [0.75, 0.25, 3.0, 0.0];
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &lp),
        scope,
    );
    let res = test_support::separate_family(cut::SeparatorSlot::Flow, &env, &bases);

    let mut feasible = Vec::new();
    for b0 in 0..=1_i64 {
        for b1 in 0..=1_i64 {
            for yv in 0..=4_i64 {
                for zv in -3..=2_i64 {
                    let pt = vec![b0, b1, yv, zv];
                    if problem_satisfied_exactly(&prob, &pt) {
                        feasible.push(pt);
                    }
                }
            }
        }
    }

    for cut_obj in &res.cuts {
        for pt in &feasible {
            let lhs: i128 = cut_obj
                .terms()
                .iter()
                .map(|&(col, coeff)| {
                    i128::from(coeff) * i128::from(pt.get(col.slot()).copied().unwrap_or(0))
                })
                .sum();
            assert!(
                lhs <= i128::from(cut_obj.upper()),
                "flow cut {:?} <= {} violated feasible point {pt:?} (lhs={lhs})",
                cut_obj.terms(),
                cut_obj.upper()
            );
        }
    }
}

#[test]
fn mir_candidate_divisors_preserve_largest_before_truncation() {
    let coeffs = [900_000_i128, 700_000, -3, 120_000, 2, -50_000, 7, 1_000_000];
    let divisors = test_support::collect_mir_candidate_divisors(&coeffs, 4);
    assert_eq!(divisors, vec![1_000_000, 900_000, 700_000, 120_000]);
}

#[test]
fn collect_cut_bases_rejects_missing_proof_cuts_and_keeps_rank_one() {
    let lvl = objective::LevelId::new(0);
    let val = structure::global_validity();
    let scope = separate::SeparationScope::root(val, lvl);

    let cid = constraint::Id::new(0);
    let c0 = column::Id::new(0);
    let proof_rank1 = cut_proof::CutProof::combined(
        validity::ValidityGuard::from_authorized(val, false),
        cut_proof::CombinedProof::new(
            vec![(
                cut_proof::RowPremise::problem(cid, domain::Side::Upper, 1, 2),
                1,
            )],
            Vec::new(),
            1,
            cut_proof::RoundMode::Exact,
        ),
    );
    let cut_with_proof = cut::Cut::new(
        cut::SeparatorSlot::Mir,
        vec![(c0, 1)],
        2,
        proof_rank1.clone(),
    )
    .unwrap();
    let cut_without_proof =
        cut::Cut::new(cut::SeparatorSlot::Mir, vec![(c0, 2)], 3, proof_rank1).unwrap();

    let rank2_proof = cut_proof::CutProof::combined(
        validity::ValidityGuard::from_authorized(val, false),
        cut_proof::CombinedProof::new(
            vec![(
                cut_proof::RowPremise::cut(
                    row_origin::RowRef::Pool(row_origin::PoolRef::new(0)),
                    2,
                ),
                1,
            )],
            Vec::new(),
            1,
            cut_proof::RoundMode::Exact,
        ),
    );

    let snaps = [
        separate::ActiveCutSnapshot::new(
            row_origin::RowRef::Pool(row_origin::PoolRef::new(0)),
            Some(&cut_without_proof),
            None,
            val,
        ),
        separate::ActiveCutSnapshot::new(
            row_origin::RowRef::Pool(row_origin::PoolRef::new(1)),
            Some(&cut_with_proof),
            Some(cut_with_proof.proof()),
            val,
        ),
        separate::ActiveCutSnapshot::new(
            row_origin::RowRef::Pool(row_origin::PoolRef::new(2)),
            Some(&cut_with_proof),
            Some(&rank2_proof),
            val,
        ),
    ];

    let collected = separate::collect_cut_bases(&snaps, scope);
    assert_eq!(collected.len(), 1);
    assert_eq!(collected.first().unwrap().derivation.upper(), 2);
}

#[test]
fn cut_pool_delta_sync_forgets_deactivated_and_catches_generation_mismatch() {
    let lvl = objective::LevelId::new(0);
    let val = structure::global_validity();
    let c0 = column::Id::new(0);
    let c1 = column::Id::new(1);
    let cid = constraint::Id::new(0);

    let make_cut = |col: column::Id, rhs: i64| {
        cut::Cut::new(
            cut::SeparatorSlot::Knapsack,
            vec![(col, 1)],
            rhs,
            cut_proof::CutProof::combined(
                validity::ValidityGuard::from_authorized(val, false),
                cut_proof::CombinedProof::new(
                    vec![(
                        cut_proof::RowPremise::problem(cid, domain::Side::Upper, 1, rhs),
                        1,
                    )],
                    Vec::new(),
                    1,
                    cut_proof::RoundMode::Exact,
                ),
            ),
        )
        .unwrap()
    };

    let mut cut_pool = pool::CutPool::with_capacity(8);
    let r0 = cut_pool.insert(make_cut(c0, 5)).unwrap();
    let r1 = cut_pool.insert(make_cut(c1, 7)).unwrap();
    assert_eq!(r0.generation, 1);
    assert_eq!(r1.generation, 2);

    let mut worker_cuts = Vec::new();
    let delta1 = round::sync_worker_pool_cuts(&cut_pool, &mut worker_cuts, lvl, None);
    assert_eq!(delta1.added.len(), 2);
    assert!(delta1.forgotten.is_empty());

    // Mark r1 as deactivated in worker's local LP, then remove BOTH r0 and r1 from global pool.
    *worker_cuts.get_mut(1).unwrap() = pool::WorkerCutRecord::inactive(r1);
    assert!(cut_pool.remove(r0.row_ref).is_some());
    assert!(cut_pool.remove(r1.row_ref).is_some());

    let delta2 = round::sync_worker_pool_cuts(&cut_pool, &mut worker_cuts, lvl, None);
    assert_eq!(delta2.forgotten.len(), 2);
    assert!(
        worker_cuts.is_empty(),
        "both active and deactivated net_removed cuts must be forgotten on delta sync"
    );

    // Re-insert into freed slot -> free list is LIFO so r1's slot is reused with strictly newer generation.
    let reused = cut_pool.insert(make_cut(c0, 4)).unwrap();
    assert_eq!(reused.row_ref, r1.row_ref);
    assert!(reused.generation > r1.generation);

    // Stale worker record pointing to old generation on same slot forces generation mismatch.
    let mut stale = vec![pool::WorkerCutRecord::active(r1)];
    let desired = cut_pool.valid_stamped_refs(lvl, None);
    let sync_delta = cut_pool.sync_worker_delta(&mut stale, &desired);
    assert!(sync_delta.generation_mismatch_detected);
    assert_eq!(sync_delta.added.len(), 1);
    assert_eq!(stale.first().unwrap().stamped, reused);

    // Also verify update_in_place bumps generation and triggers mismatch against old handle.
    let bumped = cut_pool
        .update_in_place(reused.row_ref, make_cut(c0, 3))
        .unwrap();
    assert!(bumped.generation > reused.generation);
    let desired2 = cut_pool.valid_stamped_refs(lvl, None);
    let delta_after_update = cut_pool.sync_worker_delta(&mut stale, &desired2);
    assert!(delta_after_update.generation_mismatch_detected);
}

#[test]
fn smooth_roi_adaptation_and_single_increment_zero_rounds() {
    let roi_500 = scheduler::smooth_row_roi_ppm(500);
    let roi_1500 = scheduler::smooth_row_roi_ppm(1_500);
    let roi_3000 = scheduler::smooth_row_roi_ppm(3_000);
    assert!(roi_500 >= roi_1500 && roi_1500 >= roi_3000);

    // Verify continuity across legacy cliff thresholds (zero abrupt step jumps at 1_850 or 2_500).
    let diff_1850 = scheduler::smooth_row_roi_ppm(1_849) - scheduler::smooth_row_roi_ppm(1_851);
    let diff_2500 = scheduler::smooth_row_roi_ppm(2_499) - scheduler::smooth_row_roi_ppm(2_501);
    assert!(
        diff_1850 < 1_000,
        "cliff detected around 1_850: {diff_1850}"
    );
    assert!(
        diff_2500 < 1_000,
        "cliff detected around 2_500: {diff_2500}"
    );

    // Verify deterministic family floor allocation reserves budget for active downstream families.
    let ctrl = scheduler::CutLoopController::new(
        policy::CutsPolicy::default(),
        scheduler::ContextMode::Root,
        500,
        10,
        1_000,
        None,
    );
    let mask = settings::FamilyMask::ALL;
    let budgets =
        ctrl.allocate_family_budgets(mask, clock::DetClock::work_units_to_sub_ticks(20_000));
    assert!(
        budgets.iter().copied().flatten().count() >= 2,
        "multiple families should be active at root"
    );
    for budget in budgets.into_iter().flatten() {
        assert!(budget >= scheduler::MIN_FAMILY_FLOOR_WORK);
    }

    // Merging 4 simultaneous zero-cut worker epoch summaries increments zero_rounds once per epoch.
    let zero_batch = vec![
        scheduler::WorkerRoundSummary::new(0, 0, 10, 1),
        scheduler::WorkerRoundSummary::new(0, 0, 15, 1),
        scheduler::WorkerRoundSummary::new(0, 0, 12, 1),
        scheduler::WorkerRoundSummary::new(0, 0, 8, 1),
    ];
    let mut shared_state = scheduler::CutSchedulerState::new(policy::CutStrategy::Balanced);
    scheduler::CutLoopController::merge_workers(&mut shared_state, &zero_batch);
    assert_eq!(shared_state.zero_rounds(), 1);

    // Across 500, 1_500, and 3_000 row counts, zero-improvement passes conclude smoothly in Stop.
    for row_count in [500_usize, 1_500, 3_000] {
        let mut loop_ctrl = scheduler::CutLoopController::new(
            policy::CutsPolicy::default(),
            scheduler::ContextMode::Root,
            row_count,
            10,
            1_000,
            None,
        );
        let initial_bound = number::Rational::new(10, 1).unwrap();
        let mut stopped = None;
        for _ in 0..32 {
            let dec = loop_ctrl.record_round(1, 2, 10, None, Some(&initial_bound), false);
            if let scheduler::CutLoopDecision::Stop(tr) = dec {
                stopped = Some(tr);
                break;
            }
        }
        let transition = stopped.expect("controller should cleanly transition to branching");
        assert!(!transition.cuts_active);
    }
}

#[cfg(feature = "vipr")]
#[test]
fn vipr_dag_cut_eviction_independence_and_parallel_stitching_pass_checker() {
    // Small pure-integer problem: min x0 + x1 s.t. 2 x0 + 2 x1 >= 3, x0,x1 in {0, 1}.
    // LP bound = 3/2, integer optimum = 2 at (1, 1).
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let row0 = mb
        .add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let lvl = objective::LevelId::new(0);
    let lp_pol = policy::LpBridgePolicy::default();
    let mip_pol = policy::MipPolicy::default();
    let mut clk = make_clock();

    // Part A: Commit a MIR cut into the global VIPR DAG and verify eviction from CutPool does
    // not invalidate root proof emission or Checker acceptance.
    let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
    let lp = [0.75, 0.75];
    let sep_env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &lp),
        separate::SeparationScope::root(structure::global_validity(), lvl),
    );
    let mir_cuts = test_support::separate_family(cut::SeparatorSlot::Mir, &sep_env, &bases).cuts;
    assert!(!mir_cuts.is_empty());

    let first_mir = mir_cuts.first().unwrap();
    let mut pool_check = pool::CutPool::with_capacity(4);
    let stamped = pool_check.insert(first_mir.clone()).unwrap();

    let mut root_dag = dag::ProofDag::from_problem(&prob, lvl).unwrap();
    let root_bounds = cert::basis::NodeActiveBounds::from_dag(&root_dag);
    let _committed_cut_step = root_dag
        .record_cut(first_mir, &root_bounds, dag::StepScope::Global)
        .unwrap();

    // Evict from CutPool completely before finalizing proof.
    assert!(pool_check.remove(stamped.row_ref).is_some());
    assert!(pool_check.is_empty());

    // Prove integer optimum (objective >= 2) using strong CG / MIR / root branch in ViprRecorder.
    let mut recorder = cert::ViprRecorder::new(&prob, lvl, &mip_pol, 1 << 20).unwrap();
    let r_id = cert::root_node_id();
    let n_lo = space_node::NodeId::new(0, 1);
    let n_hi = space_node::NodeId::new(0, 2);

    // Activate gridded incumbent U = 2 (cutoff c^T x <= 2 - 1 = 1) to test cutoff assumption & discharge!
    let inc_val = number::Rational::new(2, 1).unwrap();
    recorder.assume_gridded_cutoff(&inc_val).unwrap();

    // Snapshot for 2 workers, provide worker fragments in reverse order [Worker 1, Worker 0],
    // recording a MIR cut locally in Worker 1 before barrier stitch.
    recorder.record_branch(r_id, x0, 0, n_lo, n_hi).unwrap();
    let snapshot = recorder
        .snapshot_for_nodes(&[
            (clock::WorkerId::new(0), Some(n_lo)),
            (clock::WorkerId::new(1), Some(n_hi)),
        ])
        .unwrap();

    // Worker 1 (x0 >= 1): feasible optimum (1, 1) -> derive exact leaf dual bound >= 2!
    let mut frag1 = snapshot.start_builder(clock::WorkerId::new(1), Some(n_hi));
    let _cut_step1 = frag1.record_cut(n_hi, first_mir).unwrap();
    let claim1 = cert_leaf::derive_exact_leaf_with_hint_into_fragment(
        &mut frag1, &prob, n_hi, lvl, &lp_pol, None, &mut clk,
    )
    .unwrap();
    frag1.set_leaf_claim(n_hi, claim1).unwrap();

    // Worker 0 (x0 <= 0): 2 x0 + 2 x1 >= 3 with x0 <= 0 and x1 <= 1 is infeasible via 1-row Farkas!
    let mut frag0 = snapshot.start_builder(clock::WorkerId::new(0), Some(n_lo));
    let claim0 = cert_leaf::derive_exact_leaf_with_hint_into_fragment(
        &mut frag0,
        &prob,
        n_lo,
        lvl,
        &lp_pol,
        Some(cert::basis::LeafHint::Farkas(&[(
            row0,
            number::Rational::one(),
        )])),
        &mut clk,
    )
    .unwrap();
    frag0.set_leaf_claim(n_lo, claim0).unwrap();

    // Stitch fragments submitted out of worker order [frag1, frag0] -> canonical 0..1 barrier merge.
    recorder
        .stitch_fragments(vec![frag1.finish(), frag0.finish()])
        .unwrap();

    let incumbent = [number::Rational::one(), number::Rational::one()];
    let emitted = recorder
        .finish_and_emit(Some(&incumbent), Some(&inc_val), None)
        .unwrap();
    let text = String::from_utf8(emitted.bytes).unwrap();
    let verdict = format_vipr::checker::Checker::new(&text).check();
    assert_eq!(
        verdict,
        format_vipr::checker::Verdict::Accepted,
        "VIPR checker rejected certificate:\n{text}"
    );

    // Also verify stand-alone root claim derivation + CGLP DisjunctiveUnsplit cut emission passes Checker!
    let mut cglp_mb = builder::Builder::new();
    let cx0 = cglp_mb.add_binary().unwrap();
    let cx1 = cglp_mb.add_integer(0, 5).unwrap();
    cglp_mb
        .add_linear_domain(
            vec![(cx0, 2), (cx1, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    cglp_mb
        .add_linear_domain(
            vec![(cx0, -2), (cx1, 1)],
            domain::Range::AtLeast(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
    cglp_mb
        .add_level(
            objective::Sense::Minimize,
            vec![(cx1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let cglp_prob = cglp_mb.build().unwrap();
    let (cst, ccol_sides, crow_sides, cbases) = build_bases_and_sides(&cglp_prob);
    let col_lp = [0.5, 1.0];
    let cenv = separate::SeparationEnv::new(
        separate::ModelContext::new(&cglp_prob, &cst),
        separate::RelaxationState::new(&ccol_sides, &crow_sides, &col_lp),
        separate::SeparationScope::root(structure::global_validity(), lvl),
    );
    let cglp_cuts = test_support::separate_family(cut::SeparatorSlot::Cglp, &cenv, &cbases).cuts;
    let cglp_cut = cglp_cuts
        .iter()
        .find(|c| {
            matches!(
                c.vipr_metadata().kind,
                cut_proof::ViprDerivationKind::DisjunctiveUnsplit { .. }
            )
        })
        .expect("expected CGLP DisjunctiveUnsplit cut");

    let mut cglp_rec = cert::ViprRecorder::new(&cglp_prob, lvl, &mip_pol, 1 << 20).unwrap();
    let c_active = cert::basis::NodeActiveBounds::from_dag(cglp_rec.dag());
    let mut c_root_rec = cert::ViprRecorder::new(&cglp_prob, lvl, &mip_pol, 1 << 20).unwrap();
    let _cglp_claim = cert_leaf::derive_exact_root_claim_into_dag(
        c_root_rec.dag_mut(),
        &cglp_prob,
        lvl,
        &lp_pol,
        None,
        &mut clk,
    )
    .unwrap();
    let c_row0 = cglp_prob.constraints().iter().next().unwrap().0;
    let _dual_claim = c_root_rec
        .dag_mut()
        .derive_dual_bound_leaf(&cglp_prob, &c_active, &[(c_row0, number::Rational::one())])
        .unwrap();

    // Verify full CGLP DisjunctiveUnsplit derivation proves min x1 >= 2 cleanly under VIPR Checker!
    let cglp_neg_step = cglp_rec
        .dag_mut()
        .record_cut(cglp_cut, &c_active, dag::StepScope::Global)
        .unwrap();
    let cglp_node = cglp_rec.dag().get(cglp_neg_step).unwrap();
    let x1_coeff = match &cglp_node.kind {
        cert::basis::ProofNodeKind::Unsplit { constraint, .. } => constraint
            .terms
            .as_deref()
            .and_then(|ts| ts.iter().find(|&&(col, _)| col == cx1.slot()))
            .map(|(_, c)| c.clone())
            .unwrap(),
        other => panic!("expected Unsplit node from CGLP cut, got {other:?}"),
    };
    let scale = num_rational::BigRational::from_integer(1.into()) / &x1_coeff;
    let obj_from_cglp = cert::basis::ProofSink::push_linear(
        cglp_rec.dag_mut(),
        cert::basis::ViprConstraintSpec::objective_at_least(
            num_rational::BigRational::from_integer(2.into()),
        ),
        vec![(cglp_neg_step, scale)],
    )
    .unwrap();
    let cglp_bytes = cglp_rec
        .finish_and_emit(
            None,
            None,
            Some(&cert::basis::ProvedClaim::Bound {
                step: obj_from_cglp,
                bound: num_rational::BigRational::from_integer(2.into()),
            }),
        )
        .unwrap()
        .bytes;
    let cglp_text = String::from_utf8(cglp_bytes).unwrap();
    assert_eq!(
        format_vipr::checker::Checker::new(&cglp_text).check(),
        format_vipr::checker::Verdict::Accepted,
        "VIPR checker rejected CGLP DisjunctiveUnsplit cut derivation:\n{cglp_text}"
    );
}

#[test]
fn tree_cut_policy_density_headroom_and_regime_work_share_scale_continuously() {
    use milp_cuts::control::tree_policy;
    use milp_model::kernel::{metrics, regime};

    let tp = tree_policy::TreeCutPolicy::default();
    let snap_fn = tree_policy::LpSizeSnapshot::new;
    let hd_fn = tree_policy::DensityHeadroom::compute;
    for (ir, inz) in [(50_usize, 200_usize), (500, 3_000), (5_000, 40_000)] {
        let (mut ph, mut po, mut pe) = (u64::MAX, 0_u32, 0.0_f64);
        for m in [10_usize, 12, 15, 20, 25, 30] {
            let hd = hd_fn(snap_fn(ir, inz, ir * m / 10, inz * m / 10), &tp);
            let (o, e) = (
                hd.tighten_min_ortho_per_mille(100),
                hd.tighten_min_efficacy(1e-4),
            );
            assert!(hd.headroom_ppm() <= ph && o >= po && e >= pe);
            (ph, po, pe) = (hd.headroom_ppm(), o, e);
        }
        assert!(ph < 1_000_000 && po > 100 && pe > 1e-4);
    }
    let mut prev_p = 0_u64;
    for nnz in [4_usize, 16, 32, 64, 128, 256, 512] {
        let hd = hd_fn(snap_fn(100, 100 * nnz, 100, 100 * nnz), &tp);
        assert!(hd.pressure_milli() >= prev_p);
        prev_p = hd.pressure_milli();
    }
    assert!(prev_p > 500);

    let (lb0, lb1, inc) = (
        number::Rational::from(100_i64),
        number::Rational::from(105_i64),
        number::Rational::from(120_i64),
    );
    let eval = |p, q, k, i, m| tree_policy::evaluate_round_value(Some(p), Some(q), k, i, m, 1_000);
    let vd = eval(
        &lb0,
        &lb1,
        tree_policy::RoundOutcomeKind::Optimal,
        None,
        tree_policy::IncumbentDominationMode::EqualPermitted,
    );
    let vs = eval(
        &lb0,
        &lb0,
        tree_policy::RoundOutcomeKind::Cutoff,
        None,
        tree_policy::IncumbentDominationMode::EqualPermitted,
    );
    let vc = eval(
        &lb0,
        &inc,
        tree_policy::RoundOutcomeKind::Cutoff,
        Some(&inc),
        tree_policy::IncumbentDominationMode::EqualPermitted,
    );
    let vt = eval(
        &lb0,
        &inc,
        tree_policy::RoundOutcomeKind::Optimal,
        Some(&inc),
        tree_policy::IncumbentDominationMode::StrictOnly,
    );
    assert!(vd.is_productive() && !vd.is_pruned() && vd.rel_gain > 0.04);
    assert!(!vs.is_productive() && !vs.is_pruned() && vs.rel_gain == 0.0);
    assert!(vc.is_productive() && vc.is_pruned() && vt.is_productive() && !vt.is_pruned());

    let cp = policy::CutsPolicy::default();
    let tr = tree_policy::TreeFamilyTracker::new();
    let tp_cp = tree_policy::TreeCutPolicy::from_policy(cp);
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let a1 = tp_cp.total_work_allowance_sub_ticks(wu(80_000));
    assert!(tp_cp.total_work_allowance_sub_ticks(wu(160_000)) > a1);
    let ex = tree_policy::TreeCutEligibilityInput::new(cp, 8, 1).with_work(wu(80_000), a1);
    let dec = tp_cp.evaluate(&ex, &tr);
    assert!(dec == tp_cp.evaluate(&ex, &tr) && dec.work_allowance_sub_ticks == 0);
    assert_eq!(
        dec.eligibility,
        tree_policy::NodeCutEligibility::WorkShareExhausted
    );

    let r_tight = regime::SearchRegime::from_f64_bounds_and_metrics(
        Some(101.0),
        Some(0),
        Some(100.0),
        &metrics::Metrics::new(),
        0,
        regime::RegimeConfig::default(),
    );
    let r_wide = regime::SearchRegime::from_f64_bounds_and_metrics(
        Some(10_000.0),
        Some(0),
        Some(100.0),
        &metrics::Metrics::new(),
        0,
        regime::RegimeConfig::default(),
    );
    assert!(
        tp_cp.total_work_allowance_with_regime(wu(200_000), Some(&r_tight))
            > tp_cp.total_work_allowance_with_regime(wu(200_000), Some(&r_wide))
    );

    let by_s = |s| {
        let mut p = cp;
        p.strategy = s;
        tree_policy::TreeCutPolicy::from_policy(p)
    };
    let c = by_s(policy::CutStrategy::Conservative);
    let b = by_s(policy::CutStrategy::Balanced);
    let a = by_s(policy::CutStrategy::Aggressive);
    assert!(c.bound_distance_horizon < b.bound_distance_horizon);
    assert!(b.bound_distance_horizon < a.bound_distance_horizon);
    assert!(c.work_share_ppm < b.work_share_ppm && b.work_share_ppm < a.work_share_ppm);
    assert!(c.backoff_scale < b.backoff_scale && b.backoff_scale < a.backoff_scale);
}

#[test]
fn knapsack_f1_before_f0_avoids_f0_dp_inflation_and_tightens_cut() {
    let mut dummy_clk = make_clock();
    let _guard = dummy_clk.enter_dummy();
    let lvl = objective::LevelId::new(0);
    let scope = separate::SeparationScope::root(structure::global_validity(), lvl);

    // 6 x0 + 6 x1 + 6 x2 + 11 x3 + 13 y <= 23 at (0.6, 0.6, 0.6, 0.0, 1.0):
    // Lifting F0 (x3) before F1 (y) inflates `dp[4] = 23 <= 23` (aborting at max_dp_rhs=5 or
    // forcing beta_y = 3, rhs = 4). Lifting `rem_cand -> F1 -> F0` yields the tighter cut
    // `x0 + x1 + x2 + x3 + 2 y <= 3` even when `max_dp_rhs = 5`.
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    let y = mb.add_binary().unwrap();
    mb.add_linear_domain(
        vec![(x0, 6), (x1, 6), (x2, 6), (x3, 11), (y, 13)],
        domain::Range::AtMost(23),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
    let lp = [0.6, 0.6, 0.6, 0.0, 1.0];

    let mut cfg = settings::CutSettings::default();
    cfg.knapsack.max_dp_rhs = policy::PositiveCount::const_new(5);
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &lp),
        scope,
    )
    .with_control(separate::PassControl::new(cfg, u64::MAX, None));

    let res = test_support::separate_family(cut::SeparatorSlot::Knapsack, &env, &bases);
    let mut feasible = Vec::new();
    for mask in 0..(1_usize << 5) {
        let pt: Vec<i64> = (0..5).map(|i| i64::from(((mask >> i) & 1) != 0)).collect();
        if problem_satisfied_exactly(&prob, &pt) {
            feasible.push(pt);
        }
    }
    verify_cuts_exact("knapsack", &prob, &res.cuts, &lp, &feasible);
    assert!(
        res.cuts
            .iter()
            .any(|c| c.upper() == 3 && c.terms() == [(x0, 1), (x1, 1), (x2, 1), (x3, 1), (y, 2)]),
        "expected tightened F1-before-F0 cut `x0+x1+x2+x3+2y <= 3`, got {:?}",
        res.cuts
            .iter()
            .map(|c| (c.terms(), c.upper()))
            .collect::<Vec<_>>()
    );
}

#[test]
fn knapsack_gub_f1_before_f0_tightens_both_cover_rem_and_external_f0() {
    let mut dummy_clk = make_clock();
    let _guard = dummy_clk.enter_dummy();
    let lvl = objective::LevelId::new(0);
    let scope = separate::SeparationScope::root(structure::global_validity(), lvl);

    // GUB pair {x0, x4} (`x0 + x4 <= 1`) plus `6 x0 + 6 x1 + 6 x2 + 11 x3 + 11 x4 + 13 y <= 23`
    // at (0.6, 0.6, 0.6, 0.0, 0.0, 1.0) with `max_dp_rhs = 5`. Both `x4` (cover rem F0) and
    // `x3` (external F0) must be deferred until after `y` (F1) down-lifting.
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    let x4 = mb.add_binary().unwrap();
    let y = mb.add_binary().unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x4, 1)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x0, 6), (x1, 6), (x2, 6), (x3, 11), (x4, 11), (y, 13)],
        domain::Range::AtMost(23),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
    let lp = [0.6, 0.6, 0.6, 0.0, 0.0, 1.0];

    let mut cfg = settings::CutSettings::default();
    cfg.knapsack.max_dp_rhs = policy::PositiveCount::const_new(5);
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &lp),
        scope,
    )
    .with_control(separate::PassControl::new(cfg, u64::MAX, None));

    let res = test_support::separate_family(cut::SeparatorSlot::Knapsack, &env, &bases);
    let mut feasible = Vec::new();
    for mask in 0..(1_usize << 6) {
        let pt: Vec<i64> = (0..6).map(|i| i64::from(((mask >> i) & 1) != 0)).collect();
        if problem_satisfied_exactly(&prob, &pt) {
            feasible.push(pt);
        }
    }
    verify_cuts_exact("knapsack_gub", &prob, &res.cuts, &lp, &feasible);
    assert!(
        res.cuts.iter().any(|c| c.upper() == 3
            && c.terms() == [(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1), (y, 2)]),
        "expected GUB F1-before-F0 cut `x0+x1+x2+x3+x4+2y <= 3`, got {:?}",
        res.cuts
            .iter()
            .map(|c| (c.terms(), c.upper()))
            .collect::<Vec<_>>()
    );
}

#[test]
fn knapsack_emits_distinct_plain_and_gub_cuts_for_same_row() {
    let mut dummy_clk = make_clock();
    let _guard = dummy_clk.enter_dummy();
    let lvl = objective::LevelId::new(0);
    let scope = separate::SeparationScope::root(structure::global_validity(), lvl);

    // Clique `x0 + y0 <= 1` and knapsack `4 x0 + 4 y0 + 8 x1 <= 11` at (0.5, 0.5, 0.7):
    // - Plain cover lifts {x0, x1} -> `x0 + x1 <= 1` (y0 gets alpha = 0 since 11 - 4 >= 4).
    // - GUB cover lifts {G0={x0, y0}, x1} -> `x0 + y0 + x1 <= 1` (y0 lifted excluding x0).
    // Both distinct valid cuts must be emitted for the single knapsack row.
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let y0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (y0, 1)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x0, 4), (y0, 4), (x1, 8)],
        domain::Range::AtMost(11),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let (st, col_sides, row_sides, bases) = build_bases_and_sides(&prob);
    let lp = [0.5, 0.5, 0.7];
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &lp),
        scope,
    );

    let res = test_support::separate_family(cut::SeparatorSlot::Knapsack, &env, &bases);
    let mut feasible = Vec::new();
    for mask in 0..(1_usize << 3) {
        let pt: Vec<i64> = (0..3).map(|i| i64::from(((mask >> i) & 1) != 0)).collect();
        if problem_satisfied_exactly(&prob, &pt) {
            feasible.push(pt);
        }
    }
    verify_cuts_exact("knapsack_dual", &prob, &res.cuts, &lp, &feasible);
    assert_eq!(res.cuts.len(), 2, "expected both plain and GUB cuts");
    let has_plain = res
        .cuts
        .iter()
        .any(|c| c.upper() == 1 && c.terms() == [(x0, 1), (x1, 1)]);
    let has_gub = res
        .cuts
        .iter()
        .any(|c| c.upper() == 1 && c.terms() == [(x0, 1), (y0, 1), (x1, 1)]);
    assert!(
        has_plain && has_gub,
        "expected both `x0+x1<=1` and `x0+y0+x1<=1`, got {:?}",
        res.cuts
            .iter()
            .map(|c| (c.terms(), c.upper()))
            .collect::<Vec<_>>()
    );
}
