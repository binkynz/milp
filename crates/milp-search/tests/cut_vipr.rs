#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg(feature = "vipr")]

//! Integration tests verifying VIPR certification of cutting-plane derivations.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use proptest::prelude::*;

use milp_cert::{self as cert, basis as cert_basis, dag, leaf as cert_leaf};
use milp_core::problem::{self, builder, column, constraint, metadata, objective};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain};
use milp_cuts::control as scheduler;
use milp_cuts::control::round;
use milp_cuts::env as separate;
use milp_cuts::exact;
use milp_cuts::pool;
use milp_cuts::settings;
use milp_cuts::test_support;
use milp_exact::number;
use milp_format::vipr as format_vipr;
use milp_model::kernel::{cut, cut_proof, model as kernel_model, structure};
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;
use milp_testkit::SplitMix64;
use milp_testkit::oracle::{
    ColumnSpec, HoldSpec, ObjectiveSpec, RowSpec, SmallMilp, eval_terms_i128, range_holds_i128,
};
use milp_testkit::proptest_config;
#[cfg(feature = "vipr")]
#[test]
fn vipr_tree_fixed_binary_and_weighted_packings_pass_checker() {
    // 1. Tree-node fixed binaries (v=0 with coeff<0 on one branch, v=1 with coeff>0 on the other)
    // plus weighted packing cuts on both nodes, verified by VIPR checker.
    // min x0 + x1 + x2
    // s.t.
    //   r0: -3*xf + 2*x0 + 3*x1 <= 3   (at xf = 0 -> 2*x0 + 3*x1 <= 3 -> x0 + x1 <= 1;
    //                                   at xf = 1 -> 2*x0 + 3*x1 <= 6, not packing)
    //   r1:  3*xf + 2*x0 + 3*x1 <= 6   (at xf = 1 -> 2*x0 + 3*x1 <= 3 -> x0 + x1 <= 1)
    //   r2:  x0 + x1 + x2 >= 2
    let mut pb = builder::Builder::new();
    let xf = pb.add_binary().unwrap();
    let x0 = pb.add_binary().unwrap();
    let x1 = pb.add_binary().unwrap();
    let x2 = pb.add_binary().unwrap();
    let r0 = pb
        .add_linear_domain(
            vec![(xf, -3), (x0, 2), (x1, 3)],
            domain::Range::AtMost(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    let r1 = pb
        .add_linear_domain(
            vec![(xf, 3), (x0, 2), (x1, 3)],
            domain::Range::AtMost(6),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
    let r2 = pb
        .add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .unwrap();
    let lvl = pb
        .add_level(
            objective::Sense::Minimize,
            [(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let prob = pb.build().unwrap();
    let stores = structure::Structure::new();
    let row_sides = exact::read_row_bound_sides(&prob);
    let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());

    let mip_pol = policy::MipPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let mut recorder = cert::ViprRecorder::new(&prob, lvl, &mip_pol, 1 << 20).unwrap();
    let r_id = cert::root_node_id();
    let n_lo = space_node::NodeId::new(0, 1);
    let n_hi = space_node::NodeId::new(0, 2);
    let root_lin = space_node::Lineage::root(r_id);
    let lin_lo = space_node::Lineage::below(&root_lin, n_lo);
    let lin_hi = space_node::Lineage::below(&root_lin, n_hi);

    let inc_val = number::Rational::new(2, 1).unwrap();
    recorder.assume_gridded_cutoff(&inc_val).unwrap();
    recorder.record_branch(r_id, xf, 0, n_lo, n_hi).unwrap();
    let snapshot = recorder
        .snapshot_for_nodes(&[
            (clock::WorkerId::new(0), Some(n_lo)),
            (clock::WorkerId::new(1), Some(n_hi)),
        ])
        .unwrap();

    let bin_side = exact::BoundSides::new(
        domain::Bounds::new(0, 1).unwrap(),
        exact::SideAuthority::Exact,
        exact::SideAuthority::Exact,
    );

    // Node n_lo (xf == 0): separate cut from r0 (-3*xf + 2*x0 + 3*x1 <= 3).
    let lo_fix = exact::BoundSides::new(
        domain::Bounds::new(0, 0).unwrap(),
        exact::SideAuthority::Exact,
        exact::SideAuthority::Exact,
    );
    let col_sides_lo = vec![lo_fix, bin_side, bin_side, bin_side];
    let pt_lo = [0.0, 0.7, 0.7, 0.6];
    let scope_lo = separate::SeparationScope::root(validity::Validity::below(n_lo), lvl)
        .with_lineage(Some(&lin_lo));
    let env_lo = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &stores),
        separate::RelaxationState::new(&col_sides_lo, &row_sides, &pt_lo),
        scope_lo,
    )
    .with_certified(policy::CertifiedMode::Vipr);
    let cuts_lo = test_support::separate_family(cut::SeparatorSlot::Clique, &env_lo, &bases).cuts;
    assert_eq!(cuts_lo.len(), 1);
    let cut_lo = cuts_lo.first().unwrap();
    assert_eq!(cut_lo.terms(), &[(x0, 1), (x1, 1)]);
    assert_eq!(cut_lo.upper(), 1);

    let mut frag_lo = snapshot.start_builder(clock::WorkerId::new(0), Some(n_lo));
    let cut_step_lo = frag_lo.record_cut(n_lo, cut_lo).unwrap();
    let _ = (r0, r1, cut_step_lo);
    let claim_lo = cert_leaf::derive_exact_leaf_with_hint_into_fragment(
        &mut frag_lo,
        &prob,
        n_lo,
        lvl,
        &lp_pol,
        None,
        &mut clk,
    )
    .unwrap();
    frag_lo.set_leaf_claim(n_lo, claim_lo).unwrap();

    // Node n_hi (xf == 1): separate cut from r1 (3*xf + 2*x0 + 3*x1 <= 6).
    let hi_fix = exact::BoundSides::new(
        domain::Bounds::new(1, 1).unwrap(),
        exact::SideAuthority::Exact,
        exact::SideAuthority::Exact,
    );
    let col_sides_hi = vec![hi_fix, bin_side, bin_side, bin_side];
    let pt_hi = [1.0, 0.7, 0.7, 0.6];
    let scope_hi = separate::SeparationScope::root(validity::Validity::below(n_hi), lvl)
        .with_lineage(Some(&lin_hi));
    let env_hi = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &stores),
        separate::RelaxationState::new(&col_sides_hi, &row_sides, &pt_hi),
        scope_hi,
    )
    .with_certified(policy::CertifiedMode::Vipr);
    let cuts_hi = test_support::separate_family(cut::SeparatorSlot::Clique, &env_hi, &bases).cuts;
    assert_eq!(cuts_hi.len(), 1);
    let cut_hi = cuts_hi.first().unwrap();
    assert_eq!(cut_hi.terms(), &[(x0, 1), (x1, 1)]);
    assert_eq!(cut_hi.upper(), 1);

    let mut frag_hi = snapshot.start_builder(clock::WorkerId::new(1), Some(n_hi));
    let _cut_step_hi = frag_hi.record_cut(n_hi, cut_hi).unwrap();
    let claim_hi = cert_leaf::derive_exact_leaf_with_hint_into_fragment(
        &mut frag_hi,
        &prob,
        n_hi,
        lvl,
        &lp_pol,
        None,
        &mut clk,
    )
    .unwrap();
    frag_hi.set_leaf_claim(n_hi, claim_hi).unwrap();
    let _ = r2;

    recorder
        .stitch_fragments(vec![frag_lo.finish(), frag_hi.finish()])
        .unwrap();
    let incumbent = [
        number::Rational::zero(),
        number::Rational::one(),
        number::Rational::zero(),
        number::Rational::one(),
    ];
    let emitted = recorder
        .finish_and_emit(Some(&incumbent), Some(&inc_val), None)
        .unwrap();
    let text = String::from_utf8(emitted.bytes).unwrap();
    assert_eq!(
        format_vipr::checker::Checker::new(&text).check(),
        format_vipr::checker::Verdict::Accepted,
        "VIPR checker rejected fixed-binary weighted packing proof:\n{text}"
    );
}

#[cfg(feature = "vipr")]
#[test]
fn vipr_weighted_packings_across_k_2_3_4_and_triangle_pass_checker() {
    // K = 2, 3, 4 weighted & equal-coeff packings (including negative coefficients and
    // unrounded min_w > 1 triangle) checked directly via ProofDag::record_cut + emit_vipr_bytes.
    for k in 2_usize..=4 {
        let mut pb = builder::Builder::new();
        let vars: Vec<column::Id> = (0..k).map(|_| pb.add_binary().unwrap()).collect();
        // Equal-coeff rounded: 2*sum x_j <= 3 (K >= 2)
        pb.add_linear_domain(
            vars.iter().map(|&c| (c, 2)).collect(),
            domain::Range::AtMost(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        // Unequal weighted with negative coeff: 3*x0 - 5*x1 + 4*x2 + ... <= -1
        let mut wt_terms = Vec::with_capacity(k);
        let mut point = Vec::with_capacity(k);
        let mut lb_terms = Vec::with_capacity(k);
        for (idx, &col) in vars.iter().enumerate() {
            if idx == 1 {
                wt_terms.push((col, -5));
                lb_terms.push((col, -1));
                point.push(0.45_f64);
            } else {
                wt_terms.push((col, i64::try_from(idx + 3).unwrap()));
                lb_terms.push((col, 1));
                point.push(0.75_f64);
            }
        }
        pb.add_linear_domain(
            wt_terms,
            domain::Range::AtMost(-1),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        // Infeasibility partner: sum l_j >= 2 (i.e. x0 - x1 + x2 + ... >= 1)
        let lb_row = pb
            .add_linear_domain(
                lb_terms,
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(2)),
            )
            .unwrap();
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                vars.iter().map(|&c| (c, 1)),
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let stores = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        )
        .with_certified(policy::CertifiedMode::Vipr);
        let res = test_support::separate_family(cut::SeparatorSlot::Clique, &env, &bases);
        assert!(
            res.cuts.len() >= 2,
            "expected both equal-coeff and weighted packing cuts for K={k}, got {:?}",
            res.cuts
        );

        let wt_cut = res
            .cuts
            .iter()
            .find(|c| c.terms().len() == k && c.upper() == 0)
            .expect("expected complemented weighted packing cut");
        let mut root_dag = dag::ProofDag::from_problem(&prob, lvl).unwrap();
        let bounds = cert::basis::NodeActiveBounds::from_dag(&root_dag);
        for c in &res.cuts {
            root_dag
                .record_cut(c, &bounds, dag::StepScope::Global)
                .unwrap();
        }
        let wt_step = root_dag
            .record_cut(wt_cut, &bounds, dag::StepScope::Global)
            .unwrap();
        let lb_step = root_dag
            .basis()
            .pick_row_axiom_for_side(lb_row.slot(), domain::Side::Lower)
            .unwrap()
            .0;
        let absurd = cert::basis::ProofSink::push_linear(
            &mut root_dag,
            cert::basis::ViprConstraintSpec::absurd(),
            vec![
                (wt_step, num_rational::BigRational::from_integer(1.into())),
                (
                    lb_step,
                    num_rational::BigRational::from_integer((-1).into()),
                ),
            ],
        )
        .unwrap();
        let emitted = cert::emit::emit_vipr_bytes(
            &root_dag,
            Some(&cert::basis::ProvedClaim::Absurd(absurd)),
            None,
            1 << 20,
        )
        .unwrap();
        let text = String::from_utf8(emitted).unwrap();
        assert_eq!(
            format_vipr::checker::Checker::new(&text).check(),
            format_vipr::checker::Verdict::Accepted,
            "VIPR checker rejected K={k} weighted packing proof:\n{text}"
        );
    }

    // Also test Pass 2 triangle combining an unrounded min_w=2 edge (2*x0 + 2*x1 <= 2) with
    // unit edges (x0 + x2 <= 1, x1 + x2 <= 1) vs skipping rounded edge (2*x0 + 2*x1 <= 3) in VIPR.
    let mut pb = builder::Builder::new();
    let x0 = pb.add_binary().unwrap();
    let x1 = pb.add_binary().unwrap();
    let x2 = pb.add_binary().unwrap();
    let r_ab = pb
        .add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtMost(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    let r_ac = pb
        .add_linear_domain(
            vec![(x0, 1), (x2, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
    let r_bc = pb
        .add_linear_domain(
            vec![(x1, 1), (x2, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .unwrap();
    let _r_obj_lb = pb
        .add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(3)),
        )
        .unwrap();
    let lvl = pb
        .add_level(
            objective::Sense::Minimize,
            [(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let prob = pb.build().unwrap();
    let stores = structure::Structure::new();
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
    let pt = [0.45_f64, 0.45_f64, 0.45_f64];
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &stores),
        separate::RelaxationState::new(&col_sides, &row_sides, &pt),
        separate::SeparationScope::root(prob.validity(), lvl),
    )
    .with_certified(policy::CertifiedMode::Vipr);
    let res = test_support::separate_family(cut::SeparatorSlot::Clique, &env, &bases);
    let tri_cut = res
        .cuts
        .iter()
        .find(|c| c.terms().len() == 3 && c.upper() == 1)
        .expect("expected Pass 2 triangle cut from 2*x0+2*x1<=2 + unit edges");
    let _ = (r_ab, r_ac, r_bc);

    let mut dag_check = dag::ProofDag::from_problem(&prob, lvl).unwrap();
    let b_check = cert::basis::NodeActiveBounds::from_dag(&dag_check);
    let c_step = dag_check
        .record_cut(tri_cut, &b_check, dag::StepScope::Global)
        .unwrap();
    let obj_row_step = dag_check
        .basis()
        .pick_row_axiom_for_side(_r_obj_lb.slot(), domain::Side::Lower)
        .unwrap()
        .0;
    let absurd = cert::basis::ProofSink::push_linear(
        &mut dag_check,
        cert::basis::ViprConstraintSpec::absurd(),
        vec![
            (c_step, num_rational::BigRational::from_integer(1.into())),
            (
                obj_row_step,
                num_rational::BigRational::from_integer((-1).into()),
            ),
        ],
    )
    .unwrap();
    let emitted = cert::emit::emit_vipr_bytes(
        &dag_check,
        Some(&cert::basis::ProvedClaim::Absurd(absurd)),
        None,
        1 << 20,
    )
    .unwrap();
    let text = String::from_utf8(emitted).unwrap();
    assert_eq!(
        format_vipr::checker::Checker::new(&text).check(),
        format_vipr::checker::Verdict::Accepted,
        "VIPR checker rejected triangle weighted-packing proof:\n{text}"
    );

    // Verify a rounded edge (2*x0 + 2*x1 <= 3) is NOT used to emit an unsound rank-2 triangle
    // in CertifiedMode::Vipr, while still working in CertifiedMode::Off.
    let mut pb_rnd = builder::Builder::new();
    let rx0 = pb_rnd.add_binary().unwrap();
    let rx1 = pb_rnd.add_binary().unwrap();
    let rx2 = pb_rnd.add_binary().unwrap();
    pb_rnd
        .add_linear_domain(
            vec![(rx0, 2), (rx1, 2)],
            domain::Range::AtMost(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    pb_rnd
        .add_linear_domain(
            vec![(rx0, 1), (rx2, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
    pb_rnd
        .add_linear_domain(
            vec![(rx1, 1), (rx2, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .unwrap();
    let lvl_rnd = pb_rnd
        .add_level(
            objective::Sense::Minimize,
            [(rx0, 1), (rx1, 1), (rx2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let prob_rnd = pb_rnd.build().unwrap();
    let stores_rnd = structure::Structure::new();
    let col_sides_rnd = exact::read_col_bound_sides(&prob_rnd);
    let row_sides_rnd = exact::read_row_bound_sides(&prob_rnd);
    let bases_rnd =
        separate::collect_base_inequalities(&prob_rnd, &row_sides_rnd, prob_rnd.validity());
    let pt_rnd = [0.45_f64, 0.45_f64, 0.45_f64];
    let env_vipr = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob_rnd, &stores_rnd),
        separate::RelaxationState::new(&col_sides_rnd, &row_sides_rnd, &pt_rnd),
        separate::SeparationScope::root(prob_rnd.validity(), lvl_rnd),
    )
    .with_certified(policy::CertifiedMode::Vipr);
    let res_vipr = test_support::separate_family(cut::SeparatorSlot::Clique, &env_vipr, &bases_rnd);
    assert!(
        !res_vipr
            .cuts
            .iter()
            .any(|c| c.terms().len() == 3 && c.upper() == 1),
        "rounded edge must not form rank-2 triangle in VIPR mode: {:?}",
        res_vipr.cuts
    );
    let env_off = env_vipr.with_certified(policy::CertifiedMode::Off);
    let res_off = test_support::separate_family(cut::SeparatorSlot::Clique, &env_off, &bases_rnd);
    assert!(
        res_off
            .cuts
            .iter()
            .any(|c| c.terms().len() == 3 && c.upper() == 1),
        "rounded edge should still form Pass 2 triangle in non-VIPR mode"
    );
}

#[test]
fn scale_aware_root_fallback_rescues_30bit_quantization_without_deep_drops() {
    // Test both cases without deep drops (`|rho| >= 1e-6`):
    // 1) `rho_1 = 2e-4` (`>= 1e-4`): primary 20-bit quantization leaves excessive dynamism on `y`
    //    and extended 30-bit pass does not trigger (`has_tail_entries == false`).
    // 2) `rho_1 = 2e-6` (`>= 1e-6`): extended 24-bit quantization leaves excessive dynamism on `y`
    //    while 35-bit scale-aware quantization eliminates/bounds `y` cleanly.
    for &(y_scale_r0, y_scale_r1, rho1) in &[
        (1_000_000_i64, -5_000_000_000_i64, 2e-4_f64),
        (1_000_i64, -500_000_000_i64, 2e-6_f64),
    ] {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let y = b.add_continuous(0, 1_000).expect("y");
        let r0 = b
            .add_linear_domain(
                vec![(y, y_scale_r0)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        let r1 = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2), (y, y_scale_r1)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .expect("r1");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [2.5_f64, 0.0_f64, 0.0_f64];
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Lower),
            Some(basis::BasisStatus::Lower),
        ];
        let row_statuses = [
            Some(basis::BasisStatus::Upper),
            Some(basis::BasisStatus::Upper),
        ];
        let raw_rho = [
            (milp_cuts::TableauRowOrigin::Problem(r0), 1.0_f64),
            (milp_cuts::TableauRowOrigin::Problem(r1), rho1),
        ];

        let root_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let cut = test_support::separate_explicit_gomory_row(
            &root_env,
            milp_cuts::TableauVar::Column(x0),
            &raw_rho,
            &col_statuses,
            &row_statuses,
            &[],
        )
        .expect("global root scale-aware fallback must rescue 30-bit quantization failure");
        assert!(cut.efficacy(&point) > 0.0);

        #[cfg(feature = "vipr")]
        {
            let mut proof_dag =
                dag::ProofDag::from_problem(&prob, objective::LevelId::new(0)).expect("proof dag");
            let active = cert_basis::NodeActiveBounds::from_dag(&proof_dag);
            proof_dag
                .record_cut(&cut, &active, dag::StepScope::Global)
                .expect("VIPR ProofDag must certify rescued scale-aware GMI cut");
        }

        for feas in [[0_i128, 0, 0], [2, 0, 0], [0, 2, 0], [1, 1, 0]] {
            let lhs: i128 = cut
                .terms()
                .iter()
                .filter_map(|&(c, a)| feas.get(c.slot()).map(|&v| i128::from(a) * v))
                .sum();
            assert!(
                lhs <= i128::from(cut.upper()),
                "rescued cut must be valid at {feas:?}"
            );
        }

        let local_val = validity::Validity::below(space_node::NodeId::new(0, 7));
        let local_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(local_val, objective::LevelId::new(0)),
        );
        assert!(
            test_support::separate_explicit_gomory_row(
                &local_env,
                milp_cuts::TableauVar::Column(x0),
                &raw_rho,
                &col_statuses,
                &row_statuses,
                &[],
            )
            .is_none(),
            "local scope must not enter root-only scale-aware fallback"
        );
    }
}

#[test]
fn scale_aware_extended_weight_range_rescues_wide_row_norm_disparity() {
    let mut b = builder::Builder::new();
    let x0 = b.add_integer(0, 10).expect("x0");
    let x1 = b.add_integer(0, 10).expect("x1");
    let y = b.add_continuous(0, 1_000).expect("y");
    let z = b.add_continuous(0, 1_000).expect("z");
    // `r0` norm is 1e11 while `r1` norm is 1e10; with rho = [1.0, 1e-4], contrib ratio is
    // `100_000 > cfg.weight_range (10_000)` and `<= EXTENDED_WEIGHT_RANGE (1_000_000)`.
    let r0 = b
        .add_linear_domain(
            vec![(z, 100_000_000_000), (y, 1_000_000)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r0");
    let r1 = b
        .add_linear_domain(
            vec![(x0, 2), (x1, 2), (y, -10_000_000_000)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("r1");
    b.add_level(
        objective::Sense::Maximize,
        [(x0, 1), (x1, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let st = structure::Structure::new();
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let point = [2.5_f64, 0.0_f64, 0.0_f64, 0.0_f64];
    let col_statuses = [
        Some(basis::BasisStatus::Basic),
        Some(basis::BasisStatus::Lower),
        Some(basis::BasisStatus::Lower),
        Some(basis::BasisStatus::Lower),
    ];
    let row_statuses = [
        Some(basis::BasisStatus::Upper),
        Some(basis::BasisStatus::Upper),
    ];
    let raw_rho = [
        (milp_cuts::TableauRowOrigin::Problem(r0), 1.0_f64),
        (milp_cuts::TableauRowOrigin::Problem(r1), 1e-4_f64),
    ];
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &point),
        separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
    );

    let cut = test_support::separate_explicit_gomory_row(
        &env,
        milp_cuts::TableauVar::Column(x0),
        &raw_rho,
        &col_statuses,
        &row_statuses,
        &[],
    )
    .expect("EXTENDED_WEIGHT_RANGE must rescue wide row-norm disparity in scale-aware fallback");
    assert!(cut.efficacy(&point) > 0.0);

    #[cfg(feature = "vipr")]
    {
        let mut proof_dag =
            dag::ProofDag::from_problem(&prob, objective::LevelId::new(0)).expect("proof dag");
        let active = cert_basis::NodeActiveBounds::from_dag(&proof_dag);
        proof_dag
            .record_cut(&cut, &active, dag::StepScope::Global)
            .expect("VIPR ProofDag must certify wide-norm disparity GMI cut");
    }

    for feas in [[0_i128, 0, 0, 0], [2, 0, 0, 0], [0, 2, 0, 0], [1, 1, 0, 0]] {
        let lhs: i128 = cut
            .terms()
            .iter()
            .filter_map(|&(c, a)| feas.get(c.slot()).map(|&v| i128::from(a) * v))
            .sum();
        assert!(
            lhs <= i128::from(cut.upper()),
            "wide-norm cut must be valid at {feas:?}"
        );
    }
}

#[test]
fn gomory_tableau_vlb_substitution_ladder() {
    for &steering_free in &[true, false] {
        for &complemented in &[false, true] {
            for &scale in &[1_i64, 5_i64, 100_i64, 10_000_i64] {
                // Part A: `rounded_s != 0` (`2*z - x <= 2`, `x >= VLB(y)`).
                // At `y_active = 0`, `x = 1`, `z = 1.5` (VLB slack = 0).
                {
                    let mut b = builder::Builder::new();
                    let y = b.add_binary().expect("y");
                    let x = if steering_free {
                        b.add_column(
                            column::Column::sided(
                                column::Side::Free,
                                column::Side::Free,
                                column::Integrality::Continuous,
                            )
                            .expect("x"),
                        )
                        .expect("x col")
                    } else {
                        b.add_continuous(0, 1_000_000).expect("x")
                    };
                    let z = b.add_integer(-1_000_000, 1_000_000).expect("z");

                    let vlb_terms = if complemented {
                        // x >= scale*(1 - y) + 1 = -scale*y + (scale + 1) => x + scale*y >= scale + 1
                        vec![(x, 1), (y, scale)]
                    } else {
                        // x >= scale*y + 1 => x - scale*y >= 1
                        vec![(x, 1), (y, -scale)]
                    };
                    let vlb_rhs = if complemented { scale + 1 } else { 1 };
                    let r_vlb = b
                        .add_linear_domain(
                            vlb_terms,
                            domain::Range::AtLeast(vlb_rhs),
                            constraint::Origin::Model(constraint::Tag::new(0)),
                        )
                        .expect("vlb");
                    let r_main = b
                        .add_linear_domain(
                            vec![(z, 2), (x, -1)],
                            domain::Range::AtMost(2),
                            constraint::Origin::Model(constraint::Tag::new(1)),
                        )
                        .expect("main");
                    b.add_level(
                        objective::Sense::Maximize,
                        [(z, 1)],
                        0_i64,
                        objective::HoldRule::exact(),
                    )
                    .expect("obj");
                    let prob = b.build().expect("prob");
                    let st = structure::Structure::new();
                    let col_sides = exact::read_col_bound_sides(&prob);
                    let row_sides = exact::read_row_bound_sides(&prob);
                    let bases =
                        separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
                    let derived = milp_cuts::vub::DerivedVubIndex::from_bases(
                        &prob,
                        &col_sides,
                        prob.validity(),
                        None,
                        &bases,
                    );
                    let y_pt = if complemented { 1.0_f64 } else { 0.0_f64 };
                    let point = [y_pt, 1.0_f64, 1.5_f64];
                    let env = separate::SeparationEnv::new(
                        separate::ModelContext::new(&prob, &st),
                        separate::RelaxationState::new(&col_sides, &row_sides, &point),
                        separate::SeparationScope::root(
                            prob.validity(),
                            objective::LevelId::new(0),
                        ),
                    )
                    .with_derived_vubs(&derived);
                    let y_status = if complemented {
                        basis::BasisStatus::Upper
                    } else {
                        basis::BasisStatus::Lower
                    };
                    let col_statuses = [
                        Some(y_status),
                        Some(basis::BasisStatus::Basic),
                        Some(basis::BasisStatus::Basic),
                    ];
                    let row_statuses = [
                        Some(basis::BasisStatus::Lower),
                        Some(basis::BasisStatus::Upper),
                    ];
                    // `2*z - x <= 2` (`r_main`, +1) -> `z = 1 + 0.5*x - 0.5*s_main`,
                    // with `x` substituted by VLB (`r_vlb`).
                    let cut = test_support::separate_explicit_gomory_row(
                        &env,
                        milp_cuts::TableauVar::Column(z),
                        &[(milp_cuts::TableauRowOrigin::Problem(r_main), 0.5)],
                        &col_statuses,
                        &row_statuses,
                        &[],
                    )
                    .expect("Gomory cut must separate VLB-substituted continuous row");
                    assert!(cut.efficacy(&point) > 0.0);

                    for y_val in [0_i64, 1_i64] {
                        let x_min = if complemented {
                            scale * (1 - y_val) + 1
                        } else {
                            scale * y_val + 1
                        };
                        for x_val in [x_min, x_min + 1, x_min + 2, x_min + 3] {
                            // `2*z <= 2 + x_val`
                            let z_max = (2 + x_val).div_euclid(2);
                            for z_val in [z_max - 1, z_max] {
                                let feas =
                                    [i128::from(y_val), i128::from(x_val), i128::from(z_val)];
                                let lhs: i128 = cut
                                    .terms()
                                    .iter()
                                    .filter_map(|&(c, a)| {
                                        feas.get(c.slot()).map(|&v| i128::from(a) * v)
                                    })
                                    .sum();
                                assert!(
                                    lhs <= i128::from(cut.upper()),
                                    "cut invalid at y={y_val}, x={x_val}, z={z_val} (scale={scale}, complemented={complemented}, steering_free={steering_free})"
                                );
                            }
                        }
                    }
                    let _ = r_vlb;
                }

                // Part B: `rounded_s == 0` (`2*z + x <= 4`, `x >= VLB(y)`), certified under VIPR!
                // All remaining terms are integer, so VIPR `ProofDag::record_cut` must certify it.
                {
                    let mut b = builder::Builder::new();
                    let y = b.add_binary().expect("y");
                    let x = if steering_free {
                        b.add_column(
                            column::Column::sided(
                                column::Side::Free,
                                column::Side::Free,
                                column::Integrality::Continuous,
                            )
                            .expect("x"),
                        )
                        .expect("x col")
                    } else {
                        b.add_continuous(0, 1_000_000).expect("x")
                    };
                    let z = b.add_integer(-1_000_000, 1_000_000).expect("z");

                    let vlb_terms = if complemented {
                        vec![(x, 1), (y, scale)]
                    } else {
                        vec![(x, 1), (y, -scale)]
                    };
                    let vlb_rhs = if complemented { scale + 1 } else { 1 };
                    b.add_linear_domain(
                        vlb_terms,
                        domain::Range::AtLeast(vlb_rhs),
                        constraint::Origin::Model(constraint::Tag::new(0)),
                    )
                    .expect("vlb");
                    let r_main = b
                        .add_linear_domain(
                            vec![(z, 2), (x, 1)],
                            domain::Range::AtMost(4),
                            constraint::Origin::Model(constraint::Tag::new(1)),
                        )
                        .expect("main");
                    b.add_level(
                        objective::Sense::Maximize,
                        [(z, 1)],
                        0_i64,
                        objective::HoldRule::exact(),
                    )
                    .expect("obj");
                    let prob = b.build().expect("prob");
                    let st = structure::Structure::new();
                    let col_sides = exact::read_col_bound_sides(&prob);
                    let row_sides = exact::read_row_bound_sides(&prob);
                    let bases =
                        separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
                    let derived = milp_cuts::vub::DerivedVubIndex::from_bases(
                        &prob,
                        &col_sides,
                        prob.validity(),
                        None,
                        &bases,
                    );
                    let y_pt = if complemented { 1.0_f64 } else { 0.0_f64 };
                    let point = [y_pt, 1.0_f64, 1.5_f64];
                    let env = separate::SeparationEnv::new(
                        separate::ModelContext::new(&prob, &st),
                        separate::RelaxationState::new(&col_sides, &row_sides, &point),
                        separate::SeparationScope::root(
                            prob.validity(),
                            objective::LevelId::new(0),
                        ),
                    )
                    .with_certified(policy::CertifiedMode::Vipr)
                    .with_derived_vubs(&derived);
                    let y_status = if complemented {
                        basis::BasisStatus::Upper
                    } else {
                        basis::BasisStatus::Lower
                    };
                    let col_statuses = [
                        Some(y_status),
                        Some(basis::BasisStatus::Basic),
                        Some(basis::BasisStatus::Basic),
                    ];
                    let row_statuses = [
                        Some(basis::BasisStatus::Lower),
                        Some(basis::BasisStatus::Upper),
                    ];
                    let cut = test_support::separate_explicit_gomory_row(
                        &env,
                        milp_cuts::TableauVar::Column(z),
                        &[(milp_cuts::TableauRowOrigin::Problem(r_main), 0.5)],
                        &col_statuses,
                        &row_statuses,
                        &[],
                    )
                    .expect("VIPR-certified Gomory VLB cut must emit");
                    assert!(cut.efficacy(&point) > 0.0);

                    #[cfg(feature = "vipr")]
                    {
                        let mut proof_dag =
                            dag::ProofDag::from_problem(&prob, objective::LevelId::new(0))
                                .expect("proof dag");
                        let active = cert_basis::NodeActiveBounds::from_dag(&proof_dag);
                        proof_dag
                            .record_cut(&cut, &active, dag::StepScope::Global)
                            .expect("VIPR ProofDag must certify Gomory VLB cut");
                    }

                    for y_val in [0_i64, 1_i64] {
                        let x_min = if complemented {
                            scale * (1 - y_val) + 1
                        } else {
                            scale * y_val + 1
                        };
                        let z_max = (4 - x_min).div_euclid(2);
                        for z_val in [z_max - 1, z_max] {
                            let feas = [i128::from(y_val), i128::from(x_min), i128::from(z_val)];
                            let lhs: i128 = cut
                                .terms()
                                .iter()
                                .filter_map(|&(c, a)| {
                                    feas.get(c.slot()).map(|&v| i128::from(a) * v)
                                })
                                .sum();
                            assert!(
                                lhs <= i128::from(cut.upper()),
                                "VIPR cut invalid at y={y_val}, x={x_min}, z={z_val}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn mir_vlb_skips_unproven_vlb_in_vipr_and_certifies_rescued_cut() {
    // 1. Unproven VLB entry in `vlb_table` (lacking `vlb_premises`) must be skipped in
    // `CertifiedMode::Vipr` while still admitted in `CertifiedMode::Off`.
    let mut b = builder::Builder::new();
    let y = b.add_binary().expect("y");
    let x = b
        .add_column(
            column::Column::sided(
                column::Side::Free,
                column::Side::Free,
                column::Integrality::Continuous,
            )
            .expect("x"),
        )
        .expect("x_col");
    b.add_linear_domain(
        vec![(y, 5), (x, -1)],
        domain::Range::AtMost(-1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .expect("main");
    b.add_level(
        objective::Sense::Minimize,
        [(y, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let st = structure::Structure::new();
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let point = [0.5_f64, 3.5_f64];
    let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
    let mut derived = milp_cuts::vub::DerivedVubIndex::default();
    derived
        .vlb_table
        .insert(structure::VubEntry::new(x, y, 3, 2, prob.validity()));
    let cfg = settings::CutSettings::default();
    let env_vipr = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &point),
        separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
    )
    .with_control(separate::PassControl::new(cfg, 10_000, None))
    .with_derived_vubs(&derived)
    .with_certified(milp_model::policy::CertifiedMode::Vipr);

    let res_vipr = test_support::separate_family(cut::SeparatorSlot::Mir, &env_vipr, &bases);
    assert!(
        res_vipr.cuts.is_empty(),
        "CertifiedMode::Vipr must reject VLB without row premise"
    );
    let res_off = test_support::separate_family(
        cut::SeparatorSlot::Mir,
        &env_vipr.with_certified(milp_model::policy::CertifiedMode::Off),
        &bases,
    );
    assert!(
        !res_off.cuts.is_empty(),
        "CertifiedMode::Off admits VLB without row premise"
    );

    // 2. Backed VLB-rescued row in `CertifiedMode::Vipr` passes `ProofDag` and VIPR checker.
    #[cfg(feature = "vipr")]
    {
        for complemented in [false, true] {
            let mut vb = builder::Builder::new();
            let vy = vb.add_binary().expect("vy");
            let vz = vb.add_integer(0, 10).expect("vz");
            let vx = vb
                .add_column(
                    column::Column::sided(
                        column::Side::Free,
                        column::Side::Free,
                        column::Integrality::Continuous,
                    )
                    .expect("vx"),
                )
                .expect("vx_col");
            let vlb_terms = if complemented {
                vec![(vx, 1), (vy, 2)]
            } else {
                vec![(vx, 1), (vy, -2)]
            };
            let vlb_rhs = if complemented { 2 } else { 0 };
            vb.add_linear_domain(
                vlb_terms,
                domain::Range::AtLeast(vlb_rhs),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("vlb");
            vb.add_linear_domain(
                vec![(vz, 2), (vx, 1)],
                domain::Range::AtMost(3),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .expect("main");
            let lvl = vb
                .add_level(
                    objective::Sense::Maximize,
                    if complemented {
                        vec![(vz, 1), (vy, -1)]
                    } else {
                        vec![(vz, 1), (vy, 1)]
                    },
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .expect("obj");
            let vprob = vb.build().expect("vprob");
            let vst = structure::Structure::new();
            let vcs = exact::read_col_bound_sides(&vprob);
            let vrs = exact::read_row_bound_sides(&vprob);
            let vpt = [0.5_f64, 1.0_f64, 1.0_f64];
            let vbases = separate::collect_base_inequalities(&vprob, &vrs, vprob.validity());
            let vderived = milp_cuts::vub::DerivedVubIndex::from_bases(
                &vprob,
                &vcs,
                vprob.validity(),
                None,
                &vbases,
            );
            let venv = separate::SeparationEnv::new(
                separate::ModelContext::new(&vprob, &vst),
                separate::RelaxationState::new(&vcs, &vrs, &vpt),
                separate::SeparationScope::root(vprob.validity(), lvl),
            )
            .with_control(separate::PassControl::new(cfg, 10_000, None))
            .with_derived_vubs(&vderived)
            .with_certified(policy::CertifiedMode::Vipr);

            let vres = test_support::separate_family(cut::SeparatorSlot::Mir, &venv, &vbases);
            assert!(
                !vres.cuts.is_empty(),
                "expected VIPR-certified VLB-rescued MIR cut (complemented={complemented})"
            );

            let mut proof_dag = dag::ProofDag::from_problem(&vprob, lvl).expect("proof dag");
            let active = cert_basis::NodeActiveBounds::from_dag(&proof_dag);
            for c in &vres.cuts {
                proof_dag
                    .record_cut(c, &active, dag::StepScope::Global)
                    .unwrap_or_else(|e| {
                        panic!("ProofDag must certify VLB-rescued MIR cut {c:?}: {e:?}")
                    });
            }

            let mip_pol = policy::MipPolicy::default();
            let lp_pol = policy::LpBridgePolicy::default();
            let mut recorder =
                cert::ViprRecorder::new(&vprob, lvl, &mip_pol, 1 << 20).expect("recorder");
            let r_id = cert::root_node_id();
            let snap = recorder
                .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
                .expect("snap");
            let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
            for c in &vres.cuts {
                let _ = frag.record_cut(r_id, c).expect("record_cut");
            }
            let mut det =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let claim = cert_leaf::derive_exact_leaf_with_hint_into_fragment(
                &mut frag, &vprob, r_id, lvl, &lp_pol, None, &mut det,
            )
            .expect("derive leaf");
            frag.set_leaf_claim(r_id, claim).expect("leaf claim");
            recorder
                .stitch_fragments(vec![frag.finish()])
                .expect("stitch");
            let emitted = recorder.finish_and_emit(None, None, None).expect("emit");
            let text = String::from_utf8(emitted.bytes).expect("utf8");
            assert_eq!(
                format_vipr::checker::Checker::new(&text).check(),
                format_vipr::checker::Verdict::Accepted,
                "VIPR checker rejected VLB-rescued MIR cut proof:\n{text}"
            );
        }
    }
}

#[cfg(feature = "vipr")]
#[test]
fn vipr_conservation_chain_cuts_pass_checker_across_k_ladder() {
    for k in [3_usize, 4, 6] {
        let mut b = builder::Builder::new();
        let xs: Vec<_> = (0..k).map(|_| b.add_binary().expect("x")).collect();
        let cap = 4_i64 * i64::try_from(k - 1).expect("k") + 1;
        let mut zs = Vec::with_capacity(k + 1);
        for _ in 0..=k {
            zs.push(b.add_continuous(0, cap).expect("zk"));
        }
        let weight = 4_i64;
        let max_ones = cap / weight;
        b.add_linear_domain(
            vec![(*zs.first().expect("z0"), 1)],
            domain::Range::Equal(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("z0_fix");
        for (t, (pair, &x)) in zs.windows(2).zip(xs.iter()).enumerate() {
            let (Some(&z_prev), Some(&z_next)) = (pair.first(), pair.get(1)) else {
                continue;
            };
            b.add_linear_domain(
                vec![(z_prev, 1), (z_next, -1), (x, weight)],
                domain::Range::Equal(0),
                constraint::Origin::Model(constraint::Tag::new(
                    10_u32 + u32::try_from(t).expect("tag"),
                )),
            )
            .expect("chain_row");
        }
        // Force sum x_j >= max_ones + 1 so the telescoped StrongCG cut closes infeasibility!
        b.add_linear_domain(
            xs.iter().map(|&x| (x, 1)).collect(),
            domain::Range::AtLeast(max_ones + 1),
            constraint::Origin::Model(constraint::Tag::new(99)),
        )
        .expect("force_infeas");
        let lvl = b
            .add_level(
                objective::Sense::Maximize,
                xs.iter().map(|&x| (x, 1)),
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);

        let x_val = (cap as f64) / ((k as f64) * (weight as f64));
        let mut point = vec![x_val; k];
        for t in 0..=k {
            point.push((t as f64) * (weight as f64) * x_val);
        }

        let mut vipr_pol = policy::CutsPolicy::default();
        vipr_pol.family_bits = 1_u32 << cut::SeparatorSlot::StrongCg.bit();
        let mut cut_pool = pool::CutPool::with_capacity(64);
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let out = round::CutRound::new(vipr_pol).run(
            round::CutRoundInput::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), lvl),
                scheduler::RoundBudget::new(
                    16,
                    512,
                    clock::DetClock::work_units_to_sub_ticks(8_192),
                ),
                settings::CutSettings::from_policy(vipr_pol),
            )
            .with_certified(policy::CertifiedMode::Vipr),
            &[],
            None,
            &mut cut_pool,
            &mut det,
        );
        assert!(
            !out.accepted.is_empty(),
            "K={k}: expected certified rank-1 cut in CertifiedMode::Vipr"
        );

        // Verify ProofDag::record_cut accepts every emitted cut AND full VIPR Checker accepts.
        let mut proof_dag = dag::ProofDag::from_problem(&prob, lvl).expect("proof dag");
        let active = cert_basis::NodeActiveBounds::from_dag(&proof_dag);
        for c in &out.accepted {
            assert!(c.proof().is_rank_one());
            proof_dag
                .record_cut(c, &active, dag::StepScope::Global)
                .expect("ProofDag must certify telescoped conservation cut");
        }

        let mip_pol = policy::MipPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut recorder = cert::ViprRecorder::new(&prob, lvl, &mip_pol, 1 << 20).unwrap();
        let r_id = cert::root_node_id();
        let snap = recorder
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
            .unwrap();
        let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
        for c in &out.accepted {
            let _ = frag.record_cut(r_id, c).expect("record_cut");
        }
        let claim = cert_leaf::derive_exact_leaf_with_hint_into_fragment(
            &mut frag, &prob, r_id, lvl, &lp_pol, None, &mut det,
        )
        .expect("derive leaf");
        frag.set_leaf_claim(r_id, claim).expect("leaf claim");
        recorder
            .stitch_fragments(vec![frag.finish()])
            .expect("stitch");
        let emitted = recorder.finish_and_emit(None, None, None).expect("emit");
        let text = String::from_utf8(emitted.bytes).expect("utf8");
        assert_eq!(
            format_vipr::checker::Checker::new(&text).check(),
            format_vipr::checker::Verdict::Accepted,
            "K={k}: VIPR checker rejected telescoped conservation cut proof:\n{text}"
        );
    }
}

#[derive(Clone, Copy, Debug)]
enum ViprArchetype {
    PureInteger,
    MixedVubFlow,
    RangedNegative,
    ExtremeRhs,
    CliqueParity,
    GubImplied,
}

fn eval_terms_bigint(terms: &[(usize, i64)], point: &[i128]) -> BigInt {
    let mut sum = BigInt::zero();
    for &(col, coeff) in terms {
        let val = point.get(col).copied().unwrap_or(0);
        sum += BigInt::from(coeff) * BigInt::from(val);
    }
    sum
}

fn check_spec_feasible_i64(spec: &SmallMilp, point: &[i64]) -> bool {
    if point.len() != spec.columns.len() {
        return false;
    }
    for (col, &val) in spec.columns.iter().zip(point.iter()) {
        if val < col.lower || val > col.upper {
            return false;
        }
    }
    for row in &spec.rows {
        let act = eval_terms_i128(&row.terms, point);
        if !range_holds_i128(row.range, act) {
            return false;
        }
    }
    true
}

fn push_vipr_row_from_anchor(
    rows: &mut Vec<RowSpec>,
    terms: Vec<(usize, i64)>,
    anchor: &[i64],
    kind: u64,
    slack_lo: i64,
    slack_hi: i64,
) {
    let terms: Vec<(usize, i64)> = terms.into_iter().filter(|&(_, c)| c != 0).collect();
    if terms.is_empty() {
        return;
    }
    let Some(act) = i64::try_from(eval_terms_i128(&terms, anchor)).ok() else {
        return;
    };
    let s_lo = slack_lo.max(0);
    let s_hi = slack_hi.max(0);
    let range = match kind % 4 {
        0 => {
            let Some(hi) = act.checked_add(s_hi) else {
                return;
            };
            domain::Range::AtMost(hi)
        }
        1 => {
            let Some(lo) = act.checked_sub(s_lo) else {
                return;
            };
            domain::Range::AtLeast(lo)
        }
        2 => {
            let Some(lo) = act.checked_sub(s_lo) else {
                return;
            };
            let Some(hi) = act.checked_add(s_hi) else {
                return;
            };
            match domain::Between::new(lo, hi) {
                Ok(b) => domain::Range::Between(b),
                Err(_) => return,
            }
        }
        _ => domain::Range::Equal(act),
    };
    rows.push(RowSpec { terms, range });
}

fn build_vipr_diverse_spec(
    archetype: ViprArchetype,
    seed: u64,
) -> (SmallMilp, Vec<Vec<i128>>, Vec<f64>) {
    let mut rng = SplitMix64::new(seed);
    let mut columns = Vec::new();
    let mut rows = Vec::new();
    let mut anchor = Vec::new();
    let mut fallback_pt = Vec::new();

    match archetype {
        ViprArchetype::PureInteger => {
            let n_vars = rng.range_usize(3, 5);
            for idx in 0..n_vars {
                let (lo, hi) = if idx < 2 || rng.range_usize(0, 1) == 0 {
                    (0_i64, 1_i64)
                } else {
                    (rng.range_i64(-2, 0), rng.range_i64(1, 3))
                };
                columns.push(ColumnSpec {
                    lower: lo,
                    upper: hi,
                    kind: column::Integrality::Integer,
                });
                anchor.push(rng.range_i64(lo, hi));
                let frac = (rng.range_i64(15, 85) as f64) / 100.0;
                fallback_pt.push((lo as f64) + ((hi - lo) as f64) * frac);
            }
            let n_rows = rng.range_usize(2, 5);
            let scale_first = rng.range_i64(2, 5);
            for r in 0..n_rows {
                let terms: Vec<(usize, i64)> = if r == 0 && rng.range_usize(0, 1) == 0 {
                    (0..n_vars)
                        .filter_map(|i| {
                            if i < 3 || rng.range_usize(0, 1) == 0 {
                                let sgn = if rng.range_usize(0, 3) == 0 { -1 } else { 1 };
                                Some((i, sgn * scale_first))
                            } else {
                                None
                            }
                        })
                        .collect()
                } else {
                    (0..n_vars)
                        .filter_map(|i| {
                            let c = rng.range_i64(-5, 5);
                            (c != 0).then_some((i, c))
                        })
                        .collect()
                };
                push_vipr_row_from_anchor(
                    &mut rows,
                    terms,
                    &anchor,
                    rng.next_u64(),
                    rng.range_i64(0, 3),
                    rng.range_i64(0, 3),
                );
            }
        }
        ViprArchetype::MixedVubFlow => {
            let n_bin = rng.range_usize(2, 3);
            let n_flow = rng.range_usize(1, 2);
            let cont_mode = rng.range_usize(0, 2);
            for _ in 0..n_bin {
                columns.push(ColumnSpec {
                    lower: 0,
                    upper: 1,
                    kind: column::Integrality::Integer,
                });
                anchor.push(rng.range_i64(0, 1));
                fallback_pt.push((rng.range_i64(20, 80) as f64) / 100.0);
            }
            for j in 0..n_flow {
                let cap = rng.range_i64(3, 8);
                let kind = if cont_mode == 0 || (cont_mode == 1 && j == 0) {
                    column::Integrality::Continuous
                } else {
                    column::Integrality::Integer
                };
                let b_val = anchor.get(j).copied().unwrap_or(0);
                let lo = if rng.range_usize(0, 3) == 0 { -2 } else { 0 };
                let y_lo = if b_val == 0 { lo.max(0) } else { 0 };
                let y_hi = if b_val == 0 { 0 } else { cap };
                columns.push(ColumnSpec {
                    lower: lo,
                    upper: cap,
                    kind,
                });
                let y_a = rng.range_i64(y_lo, y_hi.max(y_lo));
                anchor.push(y_a);
                fallback_pt.push((rng.range_i64(1, cap - 1) as f64) + 0.3);
                let comp = rng.range_usize(0, 3) == 0;
                if !comp {
                    rows.push(RowSpec {
                        terms: vec![(n_bin + j, 1), (j, -cap)],
                        range: domain::Range::AtMost(0),
                    });
                } else {
                    let off = (y_a - cap * (1 - b_val)).max(0);
                    rows.push(RowSpec {
                        terms: vec![(n_bin + j, 1), (j, cap)],
                        range: domain::Range::AtMost(cap + off),
                    });
                }
                if rng.range_usize(0, 1) == 0 {
                    let vlb_f = rng.range_i64(1, 2);
                    if y_a >= vlb_f * b_val {
                        rows.push(RowSpec {
                            terms: vec![(n_bin + j, 1), (j, -vlb_f)],
                            range: domain::Range::AtLeast(0),
                        });
                    }
                }
            }
            let mut flow_terms = Vec::new();
            for j in 0..n_flow {
                let sgn = if j > 0 && rng.range_usize(0, 2) == 0 {
                    -1
                } else {
                    1
                };
                flow_terms.push((n_bin + j, sgn * rng.range_i64(1, 3)));
            }
            if rng.range_usize(0, 1) == 0 && n_bin > n_flow {
                flow_terms.push((n_bin - 1, rng.range_i64(-3, 3)));
            }
            let slack = rng.range_i64(0, 3);
            push_vipr_row_from_anchor(
                &mut rows,
                flow_terms,
                &anchor,
                rng.next_u64(),
                slack,
                slack + 1,
            );
        }
        ViprArchetype::RangedNegative => {
            let n_int = rng.range_usize(2, 4);
            let has_cont = rng.range_usize(0, 1) == 0;
            for idx in 0..n_int {
                let lo = rng.range_i64(-3, 0);
                let hi = if idx == 0 { 1 } else { rng.range_i64(1, 3) };
                columns.push(ColumnSpec {
                    lower: lo,
                    upper: hi,
                    kind: column::Integrality::Integer,
                });
                anchor.push(rng.range_i64(lo, hi));
                let frac = (rng.range_i64(15, 85) as f64) / 100.0;
                fallback_pt.push((lo as f64) + ((hi - lo) as f64) * frac);
            }
            if has_cont {
                let lo = rng.range_i64(-2, 0);
                let hi = rng.range_i64(2, 5);
                columns.push(ColumnSpec {
                    lower: lo,
                    upper: hi,
                    kind: column::Integrality::Continuous,
                });
                anchor.push(rng.range_i64(lo, hi));
                fallback_pt.push((lo as f64) + ((hi - lo) as f64) * 0.43);
            }
            let total = columns.len();
            let n_rows = rng.range_usize(2, 4);
            for r in 0..n_rows {
                let terms: Vec<(usize, i64)> = (0..total)
                    .filter_map(|i| {
                        let mag = rng.range_i64(1, 6);
                        let sgn = if rng.range_usize(0, 1) == 0 { -1 } else { 1 };
                        let keep = i < 2 || rng.range_usize(0, 2) > 0;
                        keep.then_some((i, sgn * mag))
                    })
                    .collect();
                let kind = if r == 0 { 2 } else { rng.next_u64() };
                push_vipr_row_from_anchor(
                    &mut rows,
                    terms,
                    &anchor,
                    kind,
                    rng.range_i64(0, 4),
                    rng.range_i64(0, 4),
                );
            }
        }
        ViprArchetype::ExtremeRhs => {
            let n_int = rng.range_usize(2, 3);
            let has_cont = rng.range_usize(0, 1) == 0;
            let scales = [100_i64, 1_000, 10_000, 100_000, 1_000_000, 10_000_000];
            let scale = scales
                .get(rng.range_usize(0, scales.len() - 1))
                .copied()
                .unwrap_or(10_000);
            for idx in 0..n_int {
                let (lo, hi) = if idx == 0 {
                    (0_i64, 1_i64)
                } else {
                    (rng.range_i64(-1, 0), rng.range_i64(1, 3))
                };
                columns.push(ColumnSpec {
                    lower: lo,
                    upper: hi,
                    kind: column::Integrality::Integer,
                });
                anchor.push(rng.range_i64(lo, hi));
                let frac = (rng.range_i64(20, 80) as f64) / 100.0;
                fallback_pt.push((lo as f64) + ((hi - lo) as f64) * frac);
            }
            if has_cont {
                columns.push(ColumnSpec {
                    lower: 0,
                    upper: 5,
                    kind: column::Integrality::Continuous,
                });
                anchor.push(rng.range_i64(0, 2));
                fallback_pt.push(0.75);
            }
            let total = columns.len();
            let terms0: Vec<(usize, i64)> = (0..total)
                .map(|i| {
                    let sgn = if rng.range_usize(0, 2) == 0 { -1 } else { 1 };
                    let mag = rng.range_i64(1, 4) * scale;
                    (i, sgn * mag)
                })
                .collect();
            let odd_hi = (scale / 2).max(1);
            let odd_lo = (scale / 3).max(1);
            push_vipr_row_from_anchor(&mut rows, terms0, &anchor, rng.next_u64(), odd_lo, odd_hi);
            let terms1: Vec<(usize, i64)> = (0..total)
                .map(|i| {
                    let sgn = if rng.range_usize(0, 2) == 0 { -1 } else { 1 };
                    let mag = if i == 0 {
                        rng.range_i64(1, 3) * scale
                    } else {
                        rng.range_i64(1, 5)
                    };
                    (i, sgn * mag)
                })
                .collect();
            push_vipr_row_from_anchor(
                &mut rows,
                terms1,
                &anchor,
                rng.next_u64(),
                rng.range_i64(0, 3),
                rng.range_i64(0, 3),
            );
        }
        ViprArchetype::CliqueParity => {
            let n_bin = rng.range_usize(3, 5);
            for _ in 0..n_bin {
                columns.push(ColumnSpec {
                    lower: 0,
                    upper: 1,
                    kind: column::Integrality::Integer,
                });
                anchor.push(0);
                fallback_pt.push(0.5);
            }
            let active_idx = rng.range_usize(0, n_bin - 1);
            if let Some(slot) = anchor.get_mut(active_idx) {
                *slot = 1;
            }
            let polarity: Vec<i64> = (0..n_bin)
                .map(|_| if rng.range_usize(0, 2) == 0 { -1 } else { 1 })
                .collect();
            for (i, j) in [(0, 1), (1, 2), (0, 2)] {
                let pi = polarity.get(i).copied().unwrap_or(1);
                let pj = polarity.get(j).copied().unwrap_or(1);
                let li = if pi > 0 {
                    anchor.get(i).copied().unwrap_or(0)
                } else {
                    1 - anchor.get(i).copied().unwrap_or(0)
                };
                let lj = if pj > 0 {
                    anchor.get(j).copied().unwrap_or(0)
                } else {
                    1 - anchor.get(j).copied().unwrap_or(0)
                };
                let offset = i64::from(pi < 0) + i64::from(pj < 0);
                let rhs = (1_i64).max(li + lj) - offset;
                if rng.range_usize(0, 2) == 0 {
                    let act = pi * anchor.get(i).copied().unwrap_or(0)
                        + pj * anchor.get(j).copied().unwrap_or(0);
                    rows.push(RowSpec {
                        terms: vec![(i, 2 * pi), (j, 2 * pj)],
                        range: domain::Range::AtMost((2 * rhs).max(2 * act + 1)),
                    });
                } else {
                    rows.push(RowSpec {
                        terms: vec![(i, pi), (j, pj)],
                        range: domain::Range::AtMost(rhs),
                    });
                }
            }
            if n_bin >= 4 {
                let terms: Vec<(usize, i64)> = (0..n_bin)
                    .map(|i| {
                        (
                            i,
                            polarity.get(i).copied().unwrap_or(1) * rng.range_i64(1, 3),
                        )
                    })
                    .collect();
                push_vipr_row_from_anchor(&mut rows, terms, &anchor, rng.next_u64(), 1, 2);
            }
        }
        ViprArchetype::GubImplied => {
            let n_bin = rng.range_usize(2, 3);
            let active = rng.range_usize(0, n_bin - 1);
            for i in 0..n_bin {
                columns.push(ColumnSpec {
                    lower: 0,
                    upper: 1,
                    kind: column::Integrality::Integer,
                });
                anchor.push(i64::from(i == active));
                fallback_pt.push(1.0 / (n_bin as f64));
            }
            let z_lo = rng.range_i64(-2, 0);
            let z_hi = rng.range_i64(6, 12);
            let z_cont = rng.range_usize(0, 1) == 0;
            columns.push(ColumnSpec {
                lower: z_lo,
                upper: z_hi,
                kind: if z_cont {
                    column::Integrality::Continuous
                } else {
                    column::Integrality::Integer
                },
            });
            let z_idx = n_bin;
            let z_anchor = rng.range_i64(z_lo, (z_lo + 3).min(z_hi));
            anchor.push(z_anchor);
            fallback_pt.push((z_hi as f64) * 0.65);

            let gub_terms: Vec<(usize, i64)> = (0..n_bin).map(|i| (i, 1)).collect();
            let gub_range = if rng.range_usize(0, 2) == 0 {
                domain::Range::Equal(1)
            } else {
                domain::Range::AtMost(1)
            };
            rows.push(RowSpec {
                terms: gub_terms,
                range: gub_range,
            });
            for i in 0..n_bin {
                let coeff = rng.range_i64(2, 7);
                let sign = if rng.range_usize(0, 3) == 0 { -1 } else { 1 };
                let terms = vec![(z_idx, 1), (i, sign * coeff)];
                let act = i64::try_from(eval_terms_i128(&terms, &anchor)).unwrap_or(0);
                let rhs = if sign > 0 {
                    act.max(z_hi - rng.range_i64(0, 2))
                } else {
                    act
                };
                let range = if sign > 0 {
                    domain::Range::AtMost(rhs)
                } else {
                    domain::Range::AtLeast(rhs)
                };
                rows.push(RowSpec { terms, range });
            }
        }
    }

    if rows.is_empty() {
        let terms: Vec<(usize, i64)> = (0..columns.len()).map(|i| (i, 1)).collect();
        let act = i64::try_from(eval_terms_i128(&terms, &anchor)).unwrap_or(0);
        rows.push(RowSpec {
            terms,
            range: domain::Range::AtMost(act.saturating_add(1)),
        });
    }

    let obj_terms: Vec<(usize, i64)> = (0..columns.len())
        .map(|i| (i, rng.range_i64(-2, 2)))
        .collect();
    let spec = SmallMilp {
        name: format!("vipr_{archetype:?}"),
        columns,
        rows,
        indicators: Vec::new(),
        cardinalities: Vec::new(),
        objectives: vec![ObjectiveSpec {
            sense: if rng.range_usize(0, 1) == 0 {
                objective::Sense::Minimize
            } else {
                objective::Sense::Maximize
            },
            terms: obj_terms,
            offset: 0,
            hold: HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    assert!(
        check_spec_feasible_i64(&spec, &anchor),
        "anchor witness must be feasible for {archetype:?} seed={seed}"
    );

    let has_cont = spec
        .columns
        .iter()
        .any(|c| c.kind == column::Integrality::Continuous);
    let mut witnesses = Vec::new();
    if !has_cont && let Some(all_feas) = spec.enumerate_feasible_integer_points(512) {
        for pt in all_feas {
            witnesses.push(pt.into_iter().map(i128::from).collect());
        }
    }
    if witnesses.is_empty() {
        witnesses.push(anchor.iter().copied().map(i128::from).collect());
        let zeros = vec![0_i64; spec.columns.len()];
        if check_spec_feasible_i64(&spec, &zeros) {
            witnesses.push(zeros.into_iter().map(i128::from).collect());
        }
    }

    (spec, witnesses, fallback_pt)
}

fn verify_cut_exact_and_vipr_checker(
    prob: &problem::Problem,
    lvl: objective::LevelId,
    cut_obj: &cut::Cut,
    witnesses: &[Vec<i128>],
    context: &str,
) {
    assert!(
        !matches!(
            cut_obj.proof().evidence,
            cut_proof::ProofEvidence::Relaxed(_)
        ),
        "{context}: emitted ProofEvidence::Relaxed in CertifiedMode::Vipr: {:?}",
        cut_obj.proof()
    );

    let cut_terms_idx: Vec<(usize, i64)> = cut_obj
        .terms()
        .iter()
        .map(|&(c, a)| (c.slot(), a))
        .collect();
    let cut_upper_big = BigInt::from(cut_obj.upper());
    for w in witnesses {
        let lhs = eval_terms_bigint(&cut_terms_idx, w);
        assert!(
            lhs <= cut_upper_big,
            "{context}: cut {:?} <= {} cut off feasible witness {w:?} (lhs={lhs})",
            cut_obj.terms(),
            cut_obj.upper()
        );
    }

    // Build an unmodified copy of `prob` plus one contradiction row `a^T x >= u + 1`
    // (using an auxiliary fixed binary `z = 1` when `u == i64::MAX` to avoid overflow).
    let mut cols: Vec<column::Column> = prob.columns().iter().map(|(_, c)| *c).collect();
    let mut cons: Vec<constraint::Constraint> =
        prob.constraints().iter().map(|(_, c)| c.clone()).collect();
    let next_tag = u32::try_from(cons.len()).unwrap_or(0);
    let neg_slot = cons.len();
    let mut neg_terms: Vec<(column::Id, i64)> = cut_obj.terms().to_vec();
    let mut z_row_slot: Option<usize> = None;

    if cut_obj.upper() < i64::MAX {
        cons.push(constraint::Constraint::new(
            constraint::ConstraintKind::Linear(constraint::LinearConstraint::new(
                neg_terms,
                domain::Range::AtLeast(cut_obj.upper() + 1),
            )),
            constraint::Origin::Model(constraint::Tag::new(next_tag)),
        ));
    } else {
        let z_col = column::Id::new(u32::try_from(cols.len()).expect("z col slot"));
        cols.push(column::Column::new(
            domain::Bounds::new(1_i64, 1_i64).expect("unit bounds"),
            column::Integrality::Integer,
        ));
        neg_terms.push((z_col, -1));
        cons.push(constraint::Constraint::new(
            constraint::ConstraintKind::Linear(constraint::LinearConstraint::new(
                neg_terms,
                domain::Range::AtLeast(i64::MAX),
            )),
            constraint::Origin::Model(constraint::Tag::new(next_tag)),
        ));
        let z_slot = cons.len();
        z_row_slot = Some(z_slot);
        cons.push(constraint::Constraint::new(
            constraint::ConstraintKind::Linear(constraint::LinearConstraint::new(
                vec![(z_col, 1)],
                domain::Range::AtLeast(1),
            )),
            constraint::Origin::Model(constraint::Tag::new(next_tag.saturating_add(1))),
        ));
    }

    let prob_with_neg = problem::Problem::new(
        column::Columns::new(cols),
        constraint::Constraints::new(cons),
        prob.objectives().clone(),
        metadata::TieOrder::default(),
        metadata::PriorityOrder::default(),
        metadata::Annotations::default(),
    );

    let mut proof_dag = dag::ProofDag::from_problem(&prob_with_neg, lvl)
        .unwrap_or_else(|e| panic!("{context}: ProofDag::from_problem failed: {e:?}"));
    let active = cert_basis::NodeActiveBounds::from_dag(&proof_dag);
    let cut_step = proof_dag
        .record_cut(cut_obj, &active, dag::StepScope::Global)
        .unwrap_or_else(|e| {
            panic!(
                "{context}: derive_cut rejected {:?} <= {} proof {:?}: {e:?}",
                cut_obj.terms(),
                cut_obj.upper(),
                cut_obj.proof()
            )
        });
    let neg_step = proof_dag
        .basis()
        .pick_row_axiom_for_side(neg_slot, domain::Side::Lower)
        .expect("neg_row lower axiom")
        .0;
    let mut combine = vec![
        (cut_step, BigRational::from_integer(BigInt::from(-1))),
        (neg_step, BigRational::from_integer(BigInt::from(1))),
    ];
    if let Some(zs) = z_row_slot {
        let z_step = proof_dag
            .basis()
            .pick_row_axiom_for_side(zs, domain::Side::Lower)
            .expect("z_row lower axiom")
            .0;
        combine.push((z_step, BigRational::from_integer(BigInt::from(1))));
    }
    let absurd = cert_basis::ProofSink::push_linear(
        &mut proof_dag,
        cert_basis::ViprConstraintSpec::absurd(),
        combine,
    )
    .unwrap_or_else(|e| panic!("{context}: push_linear absurd failed: {e:?}"));
    let emitted = cert::emit::emit_vipr_bytes(
        &proof_dag,
        Some(&cert_basis::ProvedClaim::Absurd(absurd)),
        None,
        4 << 20,
    )
    .unwrap_or_else(|e| panic!("{context}: emit_vipr_bytes failed: {e:?}"));
    let text = String::from_utf8(emitted).expect("utf8 vipr");
    let verdict = format_vipr::checker::Checker::new(&text).check();
    assert_eq!(
        verdict,
        format_vipr::checker::Verdict::Accepted,
        "{context}: VIPR checker rejected cut {:?} <= {}: {verdict:?}\n{text}",
        cut_obj.terms(),
        cut_obj.upper()
    );
}

fn arb_vipr_diverse_model()
-> impl Strategy<Value = (ViprArchetype, SmallMilp, Vec<Vec<i128>>, Vec<f64>)> {
    (0_usize..6, any::<u64>()).prop_map(|(kind, seed)| {
        let archetype = match kind {
            0 => ViprArchetype::PureInteger,
            1 => ViprArchetype::MixedVubFlow,
            2 => ViprArchetype::RangedNegative,
            3 => ViprArchetype::ExtremeRhs,
            4 => ViprArchetype::CliqueParity,
            _ => ViprArchetype::GubImplied,
        };
        let (spec, witnesses, fallback_pt) = build_vipr_diverse_spec(archetype, seed);
        (archetype, spec, witnesses, fallback_pt)
    })
}

proptest! {
    #![proptest_config(proptest_config(32))]

    #[test]
    fn all_nine_families_vipr_derive_cut_and_checker_property(
        (archetype, spec, witnesses, fallback_pt) in arb_vipr_diverse_model(),
        seed in any::<u64>(),
    ) {
        let prob = spec.to_problem().expect("problem");
        let lvl = objective::LevelId::new(0);
        let km = kernel_model::Model::from_problem(&prob).expect("kernel model");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());

        let mut cuts_pol = policy::CutsPolicy::default();
        cuts_pol.family_bits = settings::FamilyMask::ALL.bits();
        let cut_settings = settings::CutSettings::from_policy(cuts_pol);

        let lp_pol = policy::LpBridgePolicy::default();
        let mut sess = session::LpSession::from_kernel_model(&km, lp_pol).expect("lp session");
        let req = session::LpRequest::from_policy(&lp_pol)
            .with_budget(
                policy::PositiveCount::const_new(200),
                policy::DetBudget::from_ticks(8),
            )
            .with_bound_mode(policy::BoundEvalMode::Direct);
        let lp_outcome = sess.solve(req, None, &mut clk);
        let (lp_point, lp_optimal) = match lp_outcome {
            Ok(session::LpOutcome::Optimal { primal, .. }) => (primal, true),
            _ => (fallback_pt.clone(), false),
        };

        let all_slots = [
            cut::SeparatorSlot::Knapsack,
            cut::SeparatorSlot::Mir,
            cut::SeparatorSlot::Clique,
            cut::SeparatorSlot::ZeroHalf,
            cut::SeparatorSlot::Flow,
            cut::SeparatorSlot::StrongCg,
            cut::SeparatorSlot::Implied,
            cut::SeparatorSlot::Cglp,
        ];

        // Exercise both the real LP optimal point and (when different) a fractional fallback point
        // so all nine cut families are aggressively covered across pure/mixed/ranged/extreme MILPs.
        let points: Vec<(&str, &[f64])> = if lp_optimal {
            vec![("lp", &lp_point), ("frac", &fallback_pt)]
        } else {
            vec![("frac", &fallback_pt)]
        };

        for (pt_tag, pt) in points {
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, pt),
                separate::SeparationScope::root(prob.validity(), lvl),
            )
            .with_control(separate::PassControl::new(cut_settings, 64_000, None))
            .with_certified(policy::CertifiedMode::Vipr);

            for slot in all_slots {
                let res = test_support::separate_family(slot, &env, &bases);
                for cut_obj in &res.cuts {
                    let ctx = format!("{archetype:?}/{pt_tag}/{slot:?}/seed={seed}");
                    verify_cut_exact_and_vipr_checker(&prob, lvl, cut_obj, &witnesses, &ctx);
                }
            }

            if lp_optimal && pt_tag == "lp" {
                let mapping = milp_cuts::TableauRowMapping::empty();
                let res = test_support::separate_gomory_session(&mut sess, &mapping, &env);
                for cut_obj in &res.cuts {
                    let ctx = format!("{archetype:?}/lp/GomorySession/seed={seed}");
                    verify_cut_exact_and_vipr_checker(&prob, lvl, cut_obj, &witnesses, &ctx);
                }
            }

            // Also stress explicit Gomory tableau row separation directly.
            let linear_ids: Vec<constraint::Id> = prob
                .constraints()
                .iter()
                .filter_map(|(cid, con)| con.as_linear().map(|_| cid))
                .collect();
            if pt_tag == "frac"
                && let Some(&r0) = linear_ids.first()
            {
                let mut rng = SplitMix64::new(seed);
                let basic_col =
                    column::Id::new(rng.range_usize(0, prob.columns().len() - 1) as u32);
                let col_statuses: Vec<Option<basis::BasisStatus>> = (0..prob.columns().len())
                    .map(|i| {
                        if i == basic_col.slot() {
                            Some(basis::BasisStatus::Basic)
                        } else if col_sides.get(i).and_then(|s| s.exact_lower()).is_some() {
                            Some(basis::BasisStatus::Lower)
                        } else if col_sides.get(i).and_then(|s| s.exact_upper()).is_some() {
                            Some(basis::BasisStatus::Upper)
                        } else {
                            None
                        }
                    })
                    .collect();
                let row_statuses: Vec<Option<basis::BasisStatus>> = (0..linear_ids.len())
                    .map(|i| {
                        if row_sides.get(i).and_then(|s| s.exact_upper()).is_some() {
                            Some(basis::BasisStatus::Upper)
                        } else if row_sides.get(i).and_then(|s| s.exact_lower()).is_some() {
                            Some(basis::BasisStatus::Lower)
                        } else {
                            Some(basis::BasisStatus::Basic)
                        }
                    })
                    .collect();
                let rho_choices = [0.5_f64, -0.5, 0.25, 0.75, 1.0 / 3.0];
                let rho_w = rho_choices
                    .get(rng.range_usize(0, rho_choices.len() - 1))
                    .copied()
                    .unwrap_or(0.5);
                let rho = [(milp_cuts::TableauRowOrigin::Problem(r0), rho_w)];
                if let Some(gmi_cut) = test_support::separate_explicit_gomory_row(
                    &env,
                    milp_cuts::TableauVar::Column(basic_col),
                    &rho,
                    &col_statuses,
                    &row_statuses,
                    &[],
                ) {
                    let ctx = format!("{archetype:?}/frac/GomoryExplicit/seed={seed}");
                    verify_cut_exact_and_vipr_checker(&prob, lvl, &gmi_cut, &witnesses, &ctx);
                }
            }
        }
    }
}

#[test]
fn regression_knapsack_vipr_certifies_weighted_cover_with_cg_divisor() {
    // Shrunk counterexample: 3 x0 - 5 x1 + 2 x2 + 2 x3 == 5, x in {0, 1}.
    // Previously emitted -x0 + x1 <= -1 with divisor=1 (rejected by derive_cut);
    // now emits with exact CG divisor=3 and passes VIPR checker.
    let mut b = builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    let x3 = b.add_binary().expect("x3");
    b.add_linear_domain(
        vec![(x0, 3), (x1, -5), (x2, 2), (x3, 2)],
        domain::Range::Equal(5),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .expect("r0");
    let lvl = b
        .add_level(
            objective::Sense::Minimize,
            [(x0, 1), (x1, -1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
    let prob = b.build().expect("prob");
    let km = kernel_model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
    let pt = [0.61_f64, 0.32, 0.56, 0.62];
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &pt),
        separate::SeparationScope::root(prob.validity(), lvl),
    )
    .with_certified(policy::CertifiedMode::Vipr);
    let res = test_support::separate_family(cut::SeparatorSlot::Knapsack, &env, &bases);
    assert!(!res.cuts.is_empty(), "expected certified knapsack cut");
    let witnesses = [vec![1_i128, 0, 0, 1]];
    for c in &res.cuts {
        verify_cut_exact_and_vipr_checker(&prob, lvl, c, &witnesses, "regression_knapsack");
    }
}

#[test]
fn regression_clique_and_implied_vipr_reject_rounded_edge_in_triangle_and_split() {
    // Shrunk counterexample: -2 x0 + 2 x1 <= 1, 2 x1 + 2 x2 <= 2, -x0 + x2 <= 0, x in {0, 1}.
    // Previously Clique combined the rounded edge with divisor=1 linear_rows and Implied built
    // a SplitProof with uncertified divisor=1 arms; now every emitted cut passes VIPR checker.
    let mut b = builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    b.add_linear_domain(
        vec![(x0, -2), (x1, 2)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .expect("r0");
    b.add_linear_domain(
        vec![(x1, 2), (x2, 2)],
        domain::Range::AtMost(2),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .expect("r1");
    b.add_linear_domain(
        vec![(x0, -1), (x2, 1)],
        domain::Range::AtMost(0),
        constraint::Origin::Model(constraint::Tag::new(2)),
    )
    .expect("r2");
    let lvl = b
        .add_level(
            objective::Sense::Maximize,
            [(x0, -1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
    let prob = b.build().expect("prob");
    let km = kernel_model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
    let pt = [0.5_f64, 0.5, 0.5];
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &pt),
        separate::SeparationScope::root(prob.validity(), lvl),
    )
    .with_certified(policy::CertifiedMode::Vipr);
    let witnesses = [
        vec![0_i128, 0, 0],
        vec![1, 0, 0],
        vec![1, 1, 0],
        vec![1, 0, 1],
    ];
    for slot in [cut::SeparatorSlot::Clique, cut::SeparatorSlot::Implied] {
        let res = test_support::separate_family(slot, &env, &bases);
        for c in &res.cuts {
            verify_cut_exact_and_vipr_checker(
                &prob,
                lvl,
                c,
                &witnesses,
                &format!("regression_clique_implied/{slot:?}"),
            );
        }
    }
}

#[test]
fn regression_implied_vipr_certifies_rounded_two_var_vub() {
    // Shrunk counterexample: -2 x0 + 2 x1 <= 1, x in {0, 1}.
    // Previously Implied emitted -x0 + x1 <= 0 with divisor=1, Exact; now certifies divisor=2.
    let mut b = builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    b.add_linear_domain(
        vec![(x0, -2), (x1, 2)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .expect("r0");
    let lvl = b
        .add_level(
            objective::Sense::Minimize,
            [(x0, 1), (x1, -1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
    let prob = b.build().expect("prob");
    let km = kernel_model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
    let pt = [0.25_f64, 0.75];
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &pt),
        separate::SeparationScope::root(prob.validity(), lvl),
    )
    .with_certified(policy::CertifiedMode::Vipr);
    let res = test_support::separate_family(cut::SeparatorSlot::Implied, &env, &bases);
    assert!(!res.cuts.is_empty(), "expected certified implied VUB cut");
    let witnesses = [vec![0_i128, 0], vec![1, 0], vec![1, 1]];
    for c in &res.cuts {
        verify_cut_exact_and_vipr_checker(&prob, lvl, c, &witnesses, "regression_implied_vub");
    }
}

#[test]
fn regression_flow_vipr_skips_uncertifiable_nonlinear_flow_cover() {
    // Shrunk counterexample: x3 - 6 x0 <= 0, x4 - 4 x1 <= 0, -2 x2 + 2 x3 - 3 x4 == -14.
    // Previously Flow emitted x3 <= 0 with divisor=2, Exact (rejected by derive_cut).
    let mut b = builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    let x3 = b.add_integer(0, 6).expect("x3");
    let x4 = b.add_integer(0, 4).expect("x4");
    b.add_linear_domain(
        vec![(x0, -6), (x3, 1)],
        domain::Range::AtMost(0),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .expect("vub0");
    b.add_linear_domain(
        vec![(x1, -4), (x4, 1)],
        domain::Range::AtMost(0),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .expect("vub1");
    b.add_linear_domain(
        vec![(x2, -2), (x3, 2), (x4, -3)],
        domain::Range::Equal(-14),
        constraint::Origin::Model(constraint::Tag::new(2)),
    )
    .expect("flow");
    let lvl = b
        .add_level(
            objective::Sense::Minimize,
            [(x3, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
    let prob = b.build().expect("prob");
    let km = kernel_model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
    let pt = [0.5_f64, 0.5, 0.5, 2.0, 3.0];
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &pt),
        separate::SeparationScope::root(prob.validity(), lvl),
    )
    .with_certified(policy::CertifiedMode::Vipr);
    let res = test_support::separate_family(cut::SeparatorSlot::Flow, &env, &bases);
    let witnesses = [vec![0_i128, 1, 1, 0, 4]];
    for c in &res.cuts {
        verify_cut_exact_and_vipr_checker(&prob, lvl, c, &witnesses, "regression_flow");
    }
}

#[test]
fn regression_gomory_vipr_rem_comp_scaling_and_round_mode() {
    // Shrunk counterexample: ranged -2 x0 - 3 x1 + 2 x2 in [-3, 3], 5 x0 + 4 x1 >= -2.
    // Previously push_net_row_premises omitted rem_comp on non-restored rows and
    // unscale_rem_comp skipped row premises, emitting mismatched divisor/RoundMode::Exact.
    let mut b = builder::Builder::new();
    let x0 = b.add_integer(-1, 1).expect("x0");
    let x1 = b.add_integer(-2, 3).expect("x1");
    let x2 = b.add_binary().expect("x2");
    let r0 = b
        .add_linear_domain(
            vec![(x0, -2), (x1, -3), (x2, 2)],
            domain::Range::Between(domain::Between::new(-3, 3).expect("between")),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r0");
    b.add_linear_domain(
        vec![(x0, 5), (x1, 4)],
        domain::Range::AtLeast(-2),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .expect("r1");
    let lvl = b
        .add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 2), (x2, -1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
    let prob = b.build().expect("prob");
    let km = kernel_model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let pt = [0.0_f64, 1.0, 0.5];
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &pt),
        separate::SeparationScope::root(prob.validity(), lvl),
    )
    .with_certified(policy::CertifiedMode::Vipr);
    let lp_pol = policy::LpBridgePolicy::default();
    let mut sess = session::LpSession::from_kernel_model(&km, lp_pol).expect("lp");
    let req = session::LpRequest::from_policy(&lp_pol)
        .with_budget(
            policy::PositiveCount::const_new(200),
            policy::DetBudget::from_ticks(8),
        )
        .with_bound_mode(policy::BoundEvalMode::Direct);
    let witnesses = [vec![0_i128, 0, 0], vec![1, 0, 0], vec![0, 1, 0]];
    if let Ok(session::LpOutcome::Optimal { primal, .. }) = sess.solve(req, None, &mut clk) {
        let lp_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &primal),
            separate::SeparationScope::root(prob.validity(), lvl),
        )
        .with_certified(policy::CertifiedMode::Vipr);
        let mapping = milp_cuts::TableauRowMapping::empty();
        let res = test_support::separate_gomory_session(&mut sess, &mapping, &lp_env);
        for c in &res.cuts {
            verify_cut_exact_and_vipr_checker(&prob, lvl, c, &witnesses, "regression_gomory_lp");
        }
    }
    let col_statuses = [
        Some(basis::BasisStatus::Basic),
        Some(basis::BasisStatus::Upper),
        Some(basis::BasisStatus::Upper),
    ];
    let row_statuses = [
        Some(basis::BasisStatus::Lower),
        Some(basis::BasisStatus::Basic),
    ];
    if let Some(gmi) = test_support::separate_explicit_gomory_row(
        &env,
        milp_cuts::TableauVar::Column(x0),
        &[(milp_cuts::TableauRowOrigin::Problem(r0), 1.0 / 3.0)],
        &col_statuses,
        &row_statuses,
        &[],
    ) {
        verify_cut_exact_and_vipr_checker(&prob, lvl, &gmi, &witnesses, "regression_gomory_exp");
    }
}
