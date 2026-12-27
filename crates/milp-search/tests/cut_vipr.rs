#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg(feature = "vipr")]

//! Integration tests verifying VIPR certification of cutting-plane derivations.

use num_traits::Zero as _;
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
use milp_testkit::diverse;
use milp_testkit::oracle;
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
        let mut rec =
            cert::ViprRecorder::new(&prob, lvl, &policy::MipPolicy::default(), 1 << 20).unwrap();
        let bounds = cert::basis::NodeActiveBounds::from_dag(rec.dag());
        for c in &res.cuts {
            rec.dag_mut()
                .record_cut(c, &bounds, dag::StepScope::Global)
                .unwrap();
        }
        let wt_step = rec
            .dag_mut()
            .record_cut(wt_cut, &bounds, dag::StepScope::Global)
            .unwrap();
        let lb_step = rec
            .dag()
            .basis()
            .pick_row_axiom_for_side(lb_row.slot(), domain::Side::Lower)
            .unwrap()
            .0;
        let absurd = cert::basis::ProofSink::push_linear(
            rec.dag_mut(),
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
        let emitted = rec
            .finish_and_emit(None, None, Some(&cert::basis::ProvedClaim::Absurd(absurd)))
            .unwrap()
            .bytes;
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

    let mut rec_check =
        cert::ViprRecorder::new(&prob, lvl, &policy::MipPolicy::default(), 1 << 20).unwrap();
    let b_check = cert::basis::NodeActiveBounds::from_dag(rec_check.dag());
    let c_step = rec_check
        .dag_mut()
        .record_cut(tri_cut, &b_check, dag::StepScope::Global)
        .unwrap();
    let obj_row_step = rec_check
        .dag()
        .basis()
        .pick_row_axiom_for_side(_r_obj_lb.slot(), domain::Side::Lower)
        .unwrap()
        .0;
    let absurd = cert::basis::ProofSink::push_linear(
        rec_check.dag_mut(),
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
    let emitted = rec_check
        .finish_and_emit(None, None, Some(&cert::basis::ProvedClaim::Absurd(absurd)))
        .unwrap()
        .bytes;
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
                    let derived = milp_cuts::DerivedVubIndex::from_bases(
                        &prob,
                        &col_sides,
                        prob.validity(),
                        None,
                        milp_cuts::env::BaseSlices::new(&bases),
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
                    let derived = milp_cuts::DerivedVubIndex::from_bases(
                        &prob,
                        &col_sides,
                        prob.validity(),
                        None,
                        milp_cuts::env::BaseSlices::new(&bases),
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
    let mut derived = milp_cuts::DerivedVubIndex::default();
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
            let vderived = milp_cuts::DerivedVubIndex::from_bases(
                &vprob,
                &vcs,
                vprob.validity(),
                None,
                milp_cuts::env::BaseSlices::new(&vbases),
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

fn eval_terms_bigint(terms: &[(usize, i64)], point: &[i128]) -> num_bigint::BigInt {
    let mut sum = num_bigint::BigInt::zero();
    for &(col, coeff) in terms {
        let val = point.get(col).copied().unwrap_or(0);
        sum += num_bigint::BigInt::from(coeff) * num_bigint::BigInt::from(val);
    }
    sum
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
            cut_proof::ProofEvidence::Relaxed(_) | cut_proof::ProofEvidence::Uncertified
        ),
        "{context}: emitted uncertified or relaxed evidence in CertifiedMode::Vipr: {:?}",
        cut_obj.proof()
    );

    let cut_terms_idx: Vec<(usize, i64)> = cut_obj
        .terms()
        .iter()
        .map(|&(c, a)| (c.slot(), a))
        .collect();
    let cut_upper_big = num_bigint::BigInt::from(cut_obj.upper());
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

    let mut rec =
        cert::ViprRecorder::new(&prob_with_neg, lvl, &policy::MipPolicy::default(), 4 << 20)
            .unwrap_or_else(|e| panic!("{context}: ViprRecorder::new failed: {e:?}"));
    let active = cert_basis::NodeActiveBounds::from_dag(rec.dag());
    let cut_step = rec
        .dag_mut()
        .record_cut(cut_obj, &active, dag::StepScope::Global)
        .unwrap_or_else(|e| {
            panic!(
                "{context}: derive_cut rejected {:?} <= {} proof {:?}: {e:?}",
                cut_obj.terms(),
                cut_obj.upper(),
                cut_obj.proof()
            )
        });
    let neg_step = rec
        .dag()
        .basis()
        .pick_row_axiom_for_side(neg_slot, domain::Side::Lower)
        .expect("neg_row lower axiom")
        .0;
    let mut combine = vec![
        (
            cut_step,
            num_rational::BigRational::from_integer(num_bigint::BigInt::from(-1)),
        ),
        (
            neg_step,
            num_rational::BigRational::from_integer(num_bigint::BigInt::from(1)),
        ),
    ];
    if let Some(zs) = z_row_slot {
        let z_step = rec
            .dag()
            .basis()
            .pick_row_axiom_for_side(zs, domain::Side::Lower)
            .expect("z_row lower axiom")
            .0;
        combine.push((
            z_step,
            num_rational::BigRational::from_integer(num_bigint::BigInt::from(1)),
        ));
    }
    let absurd = cert_basis::ProofSink::push_linear(
        rec.dag_mut(),
        cert_basis::ViprConstraintSpec::absurd(),
        combine,
    )
    .unwrap_or_else(|e| panic!("{context}: push_linear absurd failed: {e:?}"));
    let emitted = rec
        .finish_and_emit(None, None, Some(&cert_basis::ProvedClaim::Absurd(absurd)))
        .unwrap_or_else(|e| panic!("{context}: finish_and_emit failed: {e:?}"))
        .bytes;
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

fn arb_diverse_model() -> impl Strategy<
    Value = (
        diverse::DiverseArchetype,
        oracle::SmallMilp,
        Vec<Vec<i128>>,
        Vec<f64>,
    ),
> {
    (0_usize..diverse::DiverseArchetype::ALL.len(), any::<u64>()).prop_map(|(kind, seed)| {
        let archetype = diverse::DiverseArchetype::from_index(kind);
        let (spec, witnesses, fallback_pt) = diverse::build_diverse_spec(archetype, seed);
        (archetype, spec, witnesses, fallback_pt)
    })
}

#[test]
fn all_nine_families_emit_vipr_checked_cuts_on_diverse_suite() {
    const SEEDS_PER_ARCHETYPE: u64 = 32;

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
    let mut slot_counts = [0_usize; 8];
    let mut gomory_session_cuts = 0_usize;
    let mut gomory_explicit_cuts = 0_usize;

    let lvl = objective::LevelId::new(0);
    let mut cuts_pol = policy::CutsPolicy::default();
    cuts_pol.family_bits = settings::FamilyMask::ALL.bits();
    let cut_settings = settings::CutSettings::from_policy(cuts_pol);
    let lp_pol = policy::LpBridgePolicy::default();
    let rho_choices = [0.5_f64, -0.5, 0.25, 0.75, 1.0 / 3.0];

    for archetype in diverse::DiverseArchetype::ALL {
        for seed in 0_u64..SEEDS_PER_ARCHETYPE {
            let (spec, witnesses, fallback_pt) = diverse::build_diverse_spec(archetype, seed);
            let prob = spec.to_problem().expect("problem");
            let km = kernel_model::Model::from_problem(&prob).expect("kernel model");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let st = structure::Structure::extract_from_model(&km, &mut clk);
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);
            let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());

            let mut sess = session::LpSession::from_kernel_model(&km, lp_pol).expect("lp session");
            let req = session::LpRequest::from_policy(&lp_pol)
                .with_budget(
                    policy::PositiveCount::const_new(200),
                    policy::DetBudget::from_ticks(8),
                )
                .with_bound_mode(policy::BoundEvalMode::Direct);
            let (lp_point, lp_optimal) = match sess.solve(req, None, &mut clk) {
                Ok(session::LpOutcome::Optimal { primal, .. }) => (primal, true),
                _ => (fallback_pt.clone(), false),
            };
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

                for (slot_idx, &slot) in all_slots.iter().enumerate() {
                    let res = test_support::separate_family(slot, &env, &bases);
                    for cut_obj in &res.cuts {
                        let ctx = format!("{archetype:?}/{pt_tag}/{slot:?}/seed={seed}");
                        verify_cut_exact_and_vipr_checker(&prob, lvl, cut_obj, &witnesses, &ctx);
                    }
                    if let Some(c) = slot_counts.get_mut(slot_idx) {
                        *c = c.saturating_add(res.cuts.len());
                    }
                }

                if lp_optimal && pt_tag == "lp" {
                    let mapping = milp_cuts::TableauRowMapping::empty();
                    let res = test_support::separate_gomory_session(&mut sess, &mapping, &env);
                    for cut_obj in &res.cuts {
                        let ctx = format!("{archetype:?}/lp/GomorySession/seed={seed}");
                        verify_cut_exact_and_vipr_checker(&prob, lvl, cut_obj, &witnesses, &ctx);
                    }
                    gomory_session_cuts = gomory_session_cuts.saturating_add(res.cuts.len());
                }

                let linear_ids: Vec<constraint::Id> = prob
                    .constraints()
                    .iter()
                    .filter_map(|(cid, con)| con.as_linear().map(|_| cid))
                    .collect();
                if pt_tag == "frac"
                    && let Some(&r0) = linear_ids.first()
                {
                    let mut rng = milp_testkit::SplitMix64::new(seed);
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
                        gomory_explicit_cuts = gomory_explicit_cuts.saturating_add(1);
                    }
                }
            }
        }
    }

    for (slot_idx, &slot) in all_slots.iter().enumerate() {
        let count = slot_counts.get(slot_idx).copied().unwrap_or(0);
        eprintln!("vipr slot={slot:?} checked={count}");
        assert!(
            count >= 1,
            "expected slot {slot:?} to emit >= 1 VIPR-checked cut on diverse suite"
        );
    }
    eprintln!(
        "vipr slot=Gomory session_checked={gomory_session_cuts} explicit_checked={gomory_explicit_cuts}"
    );
    assert!(
        gomory_session_cuts >= 1,
        "expected Gomory session path to emit >= 1 VIPR-checked cut on diverse suite"
    );
    assert!(
        gomory_explicit_cuts >= 1,
        "expected Gomory explicit-row path to emit >= 1 VIPR-checked cut on diverse suite"
    );
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(32))]

    #[test]
    fn all_nine_families_vipr_derive_cut_and_checker_property(
        (archetype, spec, witnesses, fallback_pt) in arb_diverse_model(),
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
                let mut rng = milp_testkit::SplitMix64::new(seed);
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

#[test]
fn a_cut_round_certifies_the_cover_of_twin_capacity_rows() {
    // Three capacity rows `2 x0j + 3 x1j + 3 x2j + 3 x3j <= 5 yj` over customers served at most
    // once. No single row holds the cover: the loads need three open twins, the point opens 2.2.
    const TWINS: usize = 3;
    let weights = [2_i64, 3, 3, 3];
    let mut b = builder::Builder::new();
    let mut tag = 0_u32;
    let mut origin = || {
        tag += 1;
        constraint::Origin::Model(constraint::Tag::new(tag))
    };
    let xs: Vec<Vec<column::Id>> = weights
        .iter()
        .map(|_| {
            (0..TWINS)
                .map(|_| b.add_continuous(0, 1).expect("x"))
                .collect()
        })
        .collect();
    let ys: Vec<column::Id> = (0..TWINS).map(|_| b.add_binary().expect("y")).collect();
    for served in &xs {
        let terms: Vec<_> = served.iter().map(|&x| (x, 1)).collect();
        b.add_linear_domain(terms, domain::Range::AtMost(1), origin())
            .expect("packing");
    }
    for (twin, &y) in ys.iter().enumerate() {
        let mut terms: Vec<_> = xs
            .iter()
            .zip(weights)
            .map(|(served, weight)| (*served.get(twin).expect("load"), weight))
            .collect();
        terms.push((y, -5));
        b.add_linear_domain(terms, domain::Range::AtMost(0), origin())
            .expect("capacity");
    }
    let lvl = b
        .add_level(
            objective::Sense::Minimize,
            xs.iter().flatten().map(|&x| (x, -7)),
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
    let prob = b.build().expect("prob");
    let km = kernel_model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let mut point = vec![1.0 / 3.0; weights.len() * TWINS];
    point.extend([11.0 / 15.0; TWINS]);

    let mut cuts_policy = policy::CutsPolicy::default();
    cuts_policy.family_bits = 1 << cut::SeparatorSlot::Flow.bit();
    let mut input = round::CutRoundInput::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &point),
        separate::SeparationScope::root(prob.validity(), lvl),
        scheduler::RoundBudget::new(16, 256, clock::DetClock::work_units_to_sub_ticks(64_000)),
        settings::CutSettings::from_policy(cuts_policy),
    );
    input.certified = policy::CertifiedMode::Vipr;
    let mut cut_pool = pool::CutPool::with_capacity(64);
    let out = round::CutRound::new(cuts_policy).run(input, &[], None, &mut cut_pool, &mut clk);

    let covers: Vec<_> = out
        .accepted
        .iter()
        .filter(|found| {
            ys.iter()
                .all(|&y| found.terms().iter().any(|&(c, _)| c == y))
        })
        .collect();
    assert!(!covers.is_empty(), "no cover over all twins");
    // Two twins serve the first three customers, and three twins serve everyone.
    let witness = |slots: &[usize]| -> Vec<i128> {
        (0..point.len())
            .map(|slot| i128::from(slots.contains(&slot)))
            .collect()
    };
    let two = [0, TWINS, 2 * TWINS + 1, 12, 13];
    let three = [0, TWINS, 2 * TWINS + 1, 3 * TWINS + 2, 12, 13, 14];
    let witnesses = [witness(&[]), witness(&two), witness(&three)];
    for found in covers {
        assert!(found.proof().as_split().is_some());
        verify_cut_exact_and_vipr_checker(&prob, lvl, found, &witnesses, "twin_cover");
    }
}
