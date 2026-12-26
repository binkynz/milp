//! Negative, edge-case, multi-level stitching, proof-cap, and model-cache tests for `milp-cert`.

use std::sync::Arc;

use milp_core::problem::{self, builder, column, constraint, metadata, objective, scalar};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain, row_origin};
use milp_model::kernel::{cut, cut_proof};

use crate::{self as cert, basis, dag, derive_cut, emit, leaf, stitch};

/// Builds raw unreduced `min x0 + x1 s.t. coeff*x0 + coeff*x1 <= rhs, x0, x1 in {0, 1}`
/// directly so row coefficients are not pre-divided by GCD.
fn scaled_upper_problem(
    coeff: i64,
    rhs: i64,
) -> (
    problem::Problem,
    column::Id,
    column::Id,
    constraint::Id,
    objective::LevelId,
) {
    let x0 = column::Id::new(0);
    let x1 = column::Id::new(1);
    let bounds = domain::Bounds::new(0_i64, 1_i64).expect("bounds");
    let cols = column::Columns::new(vec![
        column::Column::new(bounds, column::Integrality::Integer),
        column::Column::new(bounds, column::Integrality::Integer),
    ]);
    let c0 = constraint::Id::new(0);
    let cons = constraint::Constraints::new(vec![constraint::Constraint::new(
        constraint::ConstraintKind::Linear(constraint::LinearConstraint::new(
            vec![(x0, coeff), (x1, coeff)],
            domain::Range::AtMost(rhs),
        )),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )]);
    let lvl = objective::LevelId::new(0);
    let objs = objective::Objectives::new(
        vec![objective::Objective::new(vec![(x0, 1_i64), (x1, 1_i64)])],
        vec![objective::Level::new(
            objective::ObjectiveId::new(0),
            0,
            Some(1),
            objective::HoldRule::Exact,
            None,
            objective::Position::Last,
        )],
    );
    let prob = problem::Problem::new(
        cols,
        cons,
        objs,
        metadata::TieOrder::default(),
        metadata::PriorityOrder::default(),
        metadata::Annotations::default(),
    );
    (prob, x0, x1, c0, lvl)
}

/// Builds `min x0 + x1 s.t. x0 + x1 == 1, x0, x1 in {0, 1}`.
fn equality_problem() -> (
    milp_core::problem::Problem,
    column::Id,
    column::Id,
    constraint::Id,
    objective::LevelId,
) {
    let mut b = builder::Builder::new();
    let x0 = b
        .add_var(
            scalar::Bounds::between(0_i64, 1_i64).expect("bounds"),
            column::Integrality::Integer,
        )
        .expect("x0");
    let x1 = b
        .add_var(
            scalar::Bounds::between(0_i64, 1_i64).expect("bounds"),
            column::Integrality::Integer,
        )
        .expect("x1");
    let c0 = b
        .add_linear(
            vec![(x0, 1_i64), (x1, 1_i64)],
            scalar::LinearRange::eq(1_i64),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("c0");
    let lvl = b
        .add_level(
            objective::Sense::Minimize,
            vec![(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            objective::HoldRule::Exact,
        )
        .expect("lvl");
    let prob = b.build().expect("build");
    (prob, x0, x1, c0, lvl)
}

/// Builds `min x0 + x1 s.t. 2*x0 + 2*x1 <= 3, x0 in {0,1}, x1 in [0,1] continuous`.
fn mixed_scaled_problem() -> (
    milp_core::problem::Problem,
    column::Id,
    column::Id,
    constraint::Id,
    objective::LevelId,
) {
    let mut b = builder::Builder::new();
    let x0 = b
        .add_var(
            scalar::Bounds::between(0_i64, 1_i64).expect("bounds"),
            column::Integrality::Integer,
        )
        .expect("x0");
    let x1 = b
        .add_var(
            scalar::Bounds::between(0_i64, 1_i64).expect("bounds"),
            column::Integrality::Continuous,
        )
        .expect("x1");
    let c0 = b
        .add_linear(
            vec![(x0, 2_i64), (x1, 2_i64)],
            scalar::LinearRange::le(3_i64),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("c0");
    let lvl = b
        .add_level(
            objective::Sense::Minimize,
            vec![(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            objective::HoldRule::Exact,
        )
        .expect("lvl");
    let prob = b.build().expect("build");
    (prob, x0, x1, c0, lvl)
}

/// Builds raw identity-scaled `min 2*x0 + 2*x1 s.t. x0 + x1 >= 1, x0, x1 in {0, 1}`
/// with explicit integer objective grid `2`.
fn grid_two_problem() -> (problem::Problem, column::Id, column::Id, objective::LevelId) {
    let x0 = column::Id::new(0);
    let x1 = column::Id::new(1);
    let bounds = domain::Bounds::new(0_i64, 1_i64).expect("bounds");
    let cols = column::Columns::new(vec![
        column::Column::new(bounds, column::Integrality::Integer),
        column::Column::new(bounds, column::Integrality::Integer),
    ]);
    let cons = constraint::Constraints::new(vec![constraint::Constraint::new(
        constraint::ConstraintKind::Linear(constraint::LinearConstraint::new(
            vec![(x0, 1_i64), (x1, 1_i64)],
            domain::Range::AtLeast(1_i64),
        )),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )]);
    let lvl = objective::LevelId::new(0);
    let objs = objective::Objectives::new(
        vec![objective::Objective::new(vec![(x0, 2_i64), (x1, 2_i64)])],
        vec![objective::Level::new(
            objective::ObjectiveId::new(0),
            0,
            Some(2),
            objective::HoldRule::Exact,
            None,
            objective::Position::Last,
        )],
    );
    let prob = problem::Problem::new(
        cols,
        cons,
        objs,
        metadata::TieOrder::default(),
        metadata::PriorityOrder::default(),
        metadata::Annotations::default(),
    );
    (prob, x0, x1, lvl)
}

fn derive_linear_spec(
    d: &mut dag::ProofDag,
    origin_id: Option<constraint::Id>,
    cut_terms: &[(column::Id, i64)],
    cut_upper: i64,
    rounded: bool,
    divisor: i128,
    rows: &[(cut_proof::RowPremise, i128)],
) -> Result<basis::ProofStepId, cert::ViprError> {
    let basis_arc = Arc::clone(d.basis());
    let active = basis::NodeActiveBounds::from_dag(d);
    derive_cut::derive_linear_or_rounded_cut(
        &basis_arc,
        &active,
        &derive_cut::LinearCutSpec {
            origin_id,
            cut_terms,
            cut_upper,
            rounded,
            divisor,
            rows,
        },
        d,
    )
}

#[test]
fn split_cut_rejects_mismatched_arm_terms_and_invalid_parameters() {
    let (prob, x0, x1, c0, lvl) = super::binary_cover_problem();
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let basis_arc = Arc::clone(d.basis());
    let active = basis::NodeActiveBounds::from_dag(&d);
    let rp = cut_proof::RowPremise::problem(c0, domain::Side::Lower, 1, 1);

    // 1. Different column sets between arm 0 and arm 1.
    let arm_row_only = cut_proof::SplitArm::new(1, vec![(cut_proof::SplitPremise::Row(rp), 1)]);
    let arm_with_asm = cut_proof::SplitArm::new(
        1,
        vec![
            (cut_proof::SplitPremise::Row(rp), 1),
            (cut_proof::SplitPremise::Assumed, 1),
        ],
    );
    assert_eq!(
        derive_cut::derive_split_cut(
            &basis_arc,
            &active,
            &derive_cut::SplitCutSpec {
                origin_id: None,
                cut_terms: None,
                cut_upper: None,
                disjunction: &[(x0, 1)],
                floor: 0,
                arms: &[arm_row_only.clone(), arm_with_asm],
            },
            &mut d,
        ),
        Err(cert::ViprError::UnsupportedCutProof(None))
    );

    // 2. Same columns, different coefficient magnitudes between arm 0 and arm 1.
    let arm_row_double = cut_proof::SplitArm::new(1, vec![(cut_proof::SplitPremise::Row(rp), 2)]);
    assert_eq!(
        derive_cut::derive_split_cut(
            &basis_arc,
            &active,
            &derive_cut::SplitCutSpec {
                origin_id: Some(c0),
                cut_terms: None,
                cut_upper: None,
                disjunction: &[(x0, 1)],
                floor: 0,
                arms: &[arm_row_only.clone(), arm_row_double],
            },
            &mut d,
        ),
        Err(cert::ViprError::UnsupportedCutProof(Some(c0)))
    );

    // 3. Empty disjunction and all-zero disjunction coefficients.
    assert_eq!(
        derive_cut::derive_split_cut(
            &basis_arc,
            &active,
            &derive_cut::SplitCutSpec {
                origin_id: None,
                cut_terms: None,
                cut_upper: None,
                disjunction: &[],
                floor: 0,
                arms: &[arm_row_only.clone(), arm_row_only.clone()],
            },
            &mut d,
        ),
        Err(cert::ViprError::UnsupportedCutProof(None))
    );
    assert_eq!(
        derive_cut::derive_split_cut(
            &basis_arc,
            &active,
            &derive_cut::SplitCutSpec {
                origin_id: None,
                cut_terms: None,
                cut_upper: None,
                disjunction: &[(x0, 0), (x1, 0)],
                floor: 0,
                arms: &[arm_row_only.clone(), arm_row_only.clone()],
            },
            &mut d,
        ),
        Err(cert::ViprError::UnsupportedCutProof(None))
    );

    // 4. Non-positive arm divisor and negative arm weight.
    let bad_div_arm = cut_proof::SplitArm::new(0, vec![(cut_proof::SplitPremise::Row(rp), 1)]);
    assert_eq!(
        derive_cut::derive_split_cut(
            &basis_arc,
            &active,
            &derive_cut::SplitCutSpec {
                origin_id: None,
                cut_terms: None,
                cut_upper: None,
                disjunction: &[(x0, 1)],
                floor: 0,
                arms: &[bad_div_arm, arm_row_only.clone()],
            },
            &mut d,
        ),
        Err(cert::ViprError::UnsupportedCutProof(None))
    );
    let neg_div_arm = cut_proof::SplitArm::new(-3, vec![(cut_proof::SplitPremise::Row(rp), 1)]);
    assert_eq!(
        derive_cut::derive_split_cut(
            &basis_arc,
            &active,
            &derive_cut::SplitCutSpec {
                origin_id: None,
                cut_terms: None,
                cut_upper: None,
                disjunction: &[(x0, 1)],
                floor: 0,
                arms: &[neg_div_arm, arm_row_only.clone()],
            },
            &mut d,
        ),
        Err(cert::ViprError::UnsupportedCutProof(None))
    );
    let neg_weight_arm = cut_proof::SplitArm::new(1, vec![(cut_proof::SplitPremise::Row(rp), -1)]);
    assert_eq!(
        derive_cut::derive_split_cut(
            &basis_arc,
            &active,
            &derive_cut::SplitCutSpec {
                origin_id: None,
                cut_terms: None,
                cut_upper: None,
                disjunction: &[(x0, 1)],
                floor: 0,
                arms: &[arm_row_only, neg_weight_arm],
            },
            &mut d,
        ),
        Err(cert::ViprError::UnsupportedCutProof(None))
    );

    // 5. Continuous column in disjunction is rejected.
    let (mprob, _mx0, mx1, mc0, mlvl) = mixed_scaled_problem();
    let mut md = dag::ProofDag::from_problem(&mprob, mlvl).expect("mixed dag");
    let mb = Arc::clone(md.basis());
    let ma = basis::NodeActiveBounds::from_dag(&md);
    let mrp = cut_proof::RowPremise::problem(mc0, domain::Side::Upper, 1, 1);
    let marm = cut_proof::SplitArm::new(1, vec![(cut_proof::SplitPremise::Row(mrp), 1)]);
    assert_eq!(
        derive_cut::derive_split_cut(
            &mb,
            &ma,
            &derive_cut::SplitCutSpec {
                origin_id: None,
                cut_terms: None,
                cut_upper: None,
                disjunction: &[(mx1, 1)],
                floor: 0,
                arms: &[marm.clone(), marm],
            },
            &mut md,
        ),
        Err(cert::ViprError::UnsupportedCutProof(None))
    );
}

#[test]
fn derive_cut_rejects_rank2_cut_premises_in_linear_and_split_rules() {
    let (prob, x0, x1, c0, lvl) = super::binary_cover_problem();
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let cut_premise =
        cut_proof::RowPremise::cut(row_origin::RowRef::Pool(row_origin::PoolRef::new(0)), 1);

    // Linear/rounded cut rejects RowPremise::Cut.
    assert_eq!(
        derive_linear_spec(
            &mut d,
            Some(c0),
            &[(x0, -1), (x1, -1)],
            -1,
            false,
            1,
            &[(cut_premise, 1)],
        ),
        Err(cert::ViprError::UnsupportedCutProof(Some(c0)))
    );

    // Split cut rejects SplitPremise::Row(RowPremise::Cut).
    let basis_arc = Arc::clone(d.basis());
    let active = basis::NodeActiveBounds::from_dag(&d);
    let rank2_arm =
        cut_proof::SplitArm::new(1, vec![(cut_proof::SplitPremise::Row(cut_premise), 1)]);
    assert_eq!(
        derive_cut::derive_split_cut(
            &basis_arc,
            &active,
            &derive_cut::SplitCutSpec {
                origin_id: Some(c0),
                cut_terms: None,
                cut_upper: None,
                disjunction: &[(x0, 1)],
                floor: 0,
                arms: &[rank2_arm.clone(), rank2_arm],
            },
            &mut d,
        ),
        Err(cert::ViprError::UnsupportedCutProof(Some(c0)))
    );
}

#[test]
fn derive_cut_rejects_invalid_and_undersized_cg_divisors_and_verifies_valid_gcd_divisor() {
    // 1. 2000*x0 + 2000*x1 <= 3000 with row GCD factor 1000 and CG divisor 2 -> x0 + x1 <= 1.
    let (prob, x0, x1, c0, lvl) = scaled_upper_problem(2000, 3000);
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let rp_gcd = cut_proof::RowPremise::problem(c0, domain::Side::Upper, 1000, 1);

    // Non-positive cut divisors.
    for bad_div in [0_i128, -2_i128] {
        assert_eq!(
            derive_linear_spec(
                &mut d,
                Some(c0),
                &[(x0, 1), (x1, 1)],
                1,
                true,
                bad_div,
                &[(rp_gcd, 1)],
            ),
            Err(cert::ViprError::UnsupportedCutProof(Some(c0)))
        );
    }

    // Non-positive row premise divisor.
    for bad_row_div in [0_i64, -5_i64] {
        let bad_rp = cut_proof::RowPremise::problem(c0, domain::Side::Upper, bad_row_div, 1);
        assert_eq!(
            derive_linear_spec(
                &mut d,
                Some(c0),
                &[(x0, 1), (x1, 1)],
                1,
                true,
                2,
                &[(bad_rp, 1)],
            ),
            Err(cert::ViprError::UnsupportedCutProof(Some(c0)))
        );
    }

    // Negative row weight.
    assert_eq!(
        derive_linear_spec(
            &mut d,
            Some(c0),
            &[(x0, 1), (x1, 1)],
            1,
            true,
            2,
            &[(rp_gcd, -1)],
        ),
        Err(cert::ViprError::UnsupportedCutProof(Some(c0)))
    );

    // Undersized CG divisor (1 instead of 2) cannot certify x0 + x1 <= 1.
    assert_eq!(
        derive_linear_spec(
            &mut d,
            Some(c0),
            &[(x0, 1), (x1, 1)],
            1,
            true,
            1,
            &[(rp_gcd, 1)],
        ),
        Err(cert::ViprError::UnsupportedCutProof(Some(c0)))
    );

    // Valid GCD-divisor CG cut (row_div=1000, divisor=2) must emit a checker-accepted proof.
    let valid_step = derive_linear_spec(
        &mut d,
        Some(c0),
        &[(x0, 1), (x1, 1)],
        1,
        true,
        2,
        &[(rp_gcd, 1)],
    )
    .expect("valid GCD CG cut");
    assert!(matches!(
        d.get(valid_step).map(|n| &n.kind),
        Some(basis::ProofNodeKind::Rounded { constraint, .. }) if constraint.rhs == super::rat_i(1)
    ));
    let obj_step = d
        .push(basis::ProofNodeKind::Linear {
            constraint: basis::ViprConstraintSpec::objective_at_least(super::rat_i(0)),
            terms: vec![
                (
                    d.basis()
                        .axioms
                        .col_lower
                        .first()
                        .and_then(|o| o.as_ref())
                        .expect("x0 lb")
                        .step,
                    super::rat_i(1),
                ),
                (
                    d.basis()
                        .axioms
                        .col_lower
                        .get(1)
                        .and_then(|o| o.as_ref())
                        .expect("x1 lb")
                        .step,
                    super::rat_i(1),
                ),
            ],
        })
        .expect("obj bound");
    let claim = basis::ProvedClaim::Bound {
        step: obj_step,
        bound: super::rat_i(0),
    };
    let bytes = emit::emit_vipr_bytes(&d, Some(&claim), None, 1 << 20).expect("emit");
    super::assert_vipr_accepted(&bytes);

    // Also test composite GCD divisor 7000 on 7000*x0 + 7000*x1 <= 10000 -> x0 + x1 <= 1.
    let (cprob, cx0, cx1, cc0, clvl) = scaled_upper_problem(7000, 10000);
    let mut cd = dag::ProofDag::from_problem(&cprob, clvl).expect("composite dag");
    let rp_raw = cut_proof::RowPremise::problem(cc0, domain::Side::Upper, 1, 1);
    assert_eq!(
        derive_linear_spec(
            &mut cd,
            Some(cc0),
            &[(cx0, 1), (cx1, 1)],
            1,
            true,
            1000,
            &[(rp_raw, 1)],
        ),
        Err(cert::ViprError::UnsupportedCutProof(Some(cc0)))
    );
    let c_step = derive_linear_spec(
        &mut cd,
        Some(cc0),
        &[(cx0, 1), (cx1, 1)],
        1,
        true,
        7000,
        &[(rp_raw, 1)],
    )
    .expect("composite divisor 7000 CG cut");
    // Strengthen contradiction: combine x0 + x1 <= 1 with x0 >= 0, x1 >= 0 (valid cut step check).
    assert!(matches!(
        cd.get(c_step).map(|n| &n.kind),
        Some(basis::ProofNodeKind::Rounded { constraint, .. }) if constraint.rhs == super::rat_i(1)
    ));
    // Emit infeasible VIPR proof whose contradiction strictly depends on the GCD-divisor CG cut
    // from unreduced `7000*x0 + 7000*x1 <= 10000` combined with `x0 + x1 >= 2`.
    let (iprob, ix0, ix1, ic0, ilvl) = {
        let ix0 = column::Id::new(0);
        let ix1 = column::Id::new(1);
        let bounds = domain::Bounds::new(0_i64, 1_i64).expect("bounds");
        let cols = column::Columns::new(vec![
            column::Column::new(bounds, column::Integrality::Integer),
            column::Column::new(bounds, column::Integrality::Integer),
        ]);
        let ic0 = constraint::Id::new(0);
        let cons = constraint::Constraints::new(vec![
            constraint::Constraint::new(
                constraint::ConstraintKind::Linear(constraint::LinearConstraint::new(
                    vec![(ix0, 7000_i64), (ix1, 7000_i64)],
                    domain::Range::AtMost(10000_i64),
                )),
                constraint::Origin::Model(constraint::Tag::new(0)),
            ),
            constraint::Constraint::new(
                constraint::ConstraintKind::Linear(constraint::LinearConstraint::new(
                    vec![(ix0, 1_i64), (ix1, 1_i64)],
                    domain::Range::AtLeast(2_i64),
                )),
                constraint::Origin::Model(constraint::Tag::new(1)),
            ),
        ]);
        let ilvl = objective::LevelId::new(0);
        let objs = objective::Objectives::new(
            vec![objective::Objective::new(vec![(ix0, 1_i64), (ix1, 1_i64)])],
            vec![objective::Level::new(
                objective::ObjectiveId::new(0),
                0,
                Some(1),
                objective::HoldRule::Exact,
                None,
                objective::Position::Last,
            )],
        );
        let prob = problem::Problem::new(
            cols,
            cons,
            objs,
            metadata::TieOrder::default(),
            metadata::PriorityOrder::default(),
            metadata::Annotations::default(),
        );
        (prob, ix0, ix1, ic0, ilvl)
    };
    let mut id = dag::ProofDag::from_problem(&iprob, ilvl).expect("infeas dag");
    let irp = cut_proof::RowPremise::problem(ic0, domain::Side::Upper, 1, 1);
    let i_cut_step = derive_linear_spec(
        &mut id,
        Some(ic0),
        &[(ix0, 1), (ix1, 1)],
        1,
        true,
        7000,
        &[(irp, 1)],
    )
    .expect("cg cut for infeasibility");
    let (c1_step, _) = id
        .basis()
        .pick_row_axiom_for_side(1, domain::Side::Lower)
        .expect("c1 lower");
    let absurd_step = id
        .push(basis::ProofNodeKind::Linear {
            constraint: basis::ViprConstraintSpec::absurd(),
            terms: vec![(c1_step, super::rat_i(1)), (i_cut_step, super::rat_i(-1))],
        })
        .expect("absurd from cg cut");
    let i_bytes = emit::emit_vipr_bytes(
        &id,
        Some(&basis::ProvedClaim::Absurd(absurd_step)),
        None,
        1 << 20,
    )
    .expect("emit infeas cg proof");
    super::assert_vipr_accepted(&i_bytes);

    // 2. Rounding cut involving a continuous variable must be rejected.
    let (mprob, mx0, mx1, mc0, mlvl) = mixed_scaled_problem();
    let mut md = dag::ProofDag::from_problem(&mprob, mlvl).expect("mixed dag");
    let mrp = cut_proof::RowPremise::problem(mc0, domain::Side::Upper, 1, 1);
    assert_eq!(
        derive_linear_spec(
            &mut md,
            Some(mc0),
            &[(mx0, 1), (mx1, 1)],
            1,
            true,
            2,
            &[(mrp, 1)],
        ),
        Err(cert::ViprError::UnsupportedCutProof(Some(mc0)))
    );
}

#[test]
fn derive_cut_rejects_wrong_side_row_premises_and_accepts_equality_both_sides() {
    // AtLeast-only row rejects Side::Upper.
    let (prob_ge, x0, x1, c_ge, lvl_ge) = super::binary_cover_problem();
    let mut d_ge = dag::ProofDag::from_problem(&prob_ge, lvl_ge).expect("dag ge");
    let wrong_upper = cut_proof::RowPremise::problem(c_ge, domain::Side::Upper, 1, 1);
    assert_eq!(
        derive_linear_spec(
            &mut d_ge,
            Some(c_ge),
            &[(x0, 1), (x1, 1)],
            1,
            false,
            1,
            &[(wrong_upper, 1)],
        ),
        Err(cert::ViprError::UnknownReference)
    );
    let basis_ge = Arc::clone(d_ge.basis());
    let active_ge = basis::NodeActiveBounds::from_dag(&d_ge);
    let bad_arm_ge =
        cut_proof::SplitArm::new(1, vec![(cut_proof::SplitPremise::Row(wrong_upper), 1)]);
    assert_eq!(
        derive_cut::derive_split_cut(
            &basis_ge,
            &active_ge,
            &derive_cut::SplitCutSpec {
                origin_id: Some(c_ge),
                cut_terms: None,
                cut_upper: None,
                disjunction: &[(x0, 1)],
                floor: 0,
                arms: &[bad_arm_ge.clone(), bad_arm_ge],
            },
            &mut d_ge,
        ),
        Err(cert::ViprError::UnknownReference)
    );

    // AtMost-only row rejects Side::Lower.
    let (prob_le, lx0, lx1, c_le, lvl_le) = scaled_upper_problem(2, 3);
    let mut d_le = dag::ProofDag::from_problem(&prob_le, lvl_le).expect("dag le");
    let wrong_lower = cut_proof::RowPremise::problem(c_le, domain::Side::Lower, 1, 1);
    assert_eq!(
        derive_linear_spec(
            &mut d_le,
            Some(c_le),
            &[(lx0, -1), (lx1, -1)],
            -1,
            false,
            1,
            &[(wrong_lower, 1)],
        ),
        Err(cert::ViprError::UnknownReference)
    );

    // Equality row supports both Side::Lower and Side::Upper cleanly.
    let (prob_eq, ex0, ex1, c_eq, lvl_eq) = equality_problem();
    let mut d_eq = dag::ProofDag::from_problem(&prob_eq, lvl_eq).expect("dag eq");
    let eq_lo = cut_proof::RowPremise::problem(c_eq, domain::Side::Lower, 1, 1);
    let eq_hi = cut_proof::RowPremise::problem(c_eq, domain::Side::Upper, 1, 1);
    let s_lo = derive_linear_spec(
        &mut d_eq,
        Some(c_eq),
        &[(ex0, -1), (ex1, -1)],
        -1,
        false,
        1,
        &[(eq_lo, 1)],
    )
    .expect("eq lower side");
    let s_hi = derive_linear_spec(
        &mut d_eq,
        Some(c_eq),
        &[(ex0, 1), (ex1, 1)],
        1,
        false,
        1,
        &[(eq_hi, 1)],
    )
    .expect("eq upper side");
    let obj_bound = d_eq
        .push(basis::ProofNodeKind::Linear {
            constraint: basis::ViprConstraintSpec::objective_at_least(super::rat_i(1)),
            terms: vec![(s_lo, super::rat_i(-1))],
        })
        .expect("obj from eq lower");
    assert!(d_eq.get(s_hi).is_some());
    let bytes = emit::emit_vipr_bytes(
        &d_eq,
        Some(&basis::ProvedClaim::Bound {
            step: obj_bound,
            bound: super::rat_i(1),
        }),
        None,
        1 << 20,
    )
    .expect("emit eq");
    super::assert_vipr_accepted(&bytes);
}

#[test]
fn multi_epoch_multi_level_stitch_verifies_and_is_order_independent() {
    let (prob, x0, x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let lp_pol = pol.lp_bridge;
    let r_id = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let n3 = space_node::NodeId::new(1, 3);
    let n4 = space_node::NodeId::new(1, 4);

    let run_with_order = |reverse_epoch2: bool| -> Vec<u8> {
        let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());

        // Epoch 1: worker 0 splits root into (n1: x0<=0, n2: x0>=1).
        let snap1 = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
            .expect("snap1");
        let mut f0 = snap1.start_builder(clock::WorkerId::new(0), Some(r_id));
        f0.open_branch(r_id, x0.slot(), 0, n1, n2)
            .expect("open root");
        rec.stitch_fragments(vec![f0.finish()]).expect("stitch e1");

        // Epoch 2: worker 1 splits n1 on x1 and closes n3/n4; worker 2 closes n2.
        let snap2 = rec
            .snapshot_for_nodes(&[
                (clock::WorkerId::new(1), Some(n1)),
                (clock::WorkerId::new(2), Some(n2)),
            ])
            .expect("snap2");
        let mut f1 = snap2.start_builder(clock::WorkerId::new(1), Some(n1));
        f1.open_branch(n1, x1.slot(), 0, n3, n4).expect("open n1");
        let c3 = leaf::derive_exact_leaf_with_hint_into_fragment(
            &mut f1, &prob, n3, lvl, &lp_pol, None, &mut clk,
        )
        .expect("leaf n3");
        f1.set_leaf_claim(n3, c3).expect("claim n3");
        let c4 = leaf::derive_exact_leaf_with_hint_into_fragment(
            &mut f1, &prob, n4, lvl, &lp_pol, None, &mut clk,
        )
        .expect("leaf n4");
        f1.set_leaf_claim(n4, c4).expect("claim n4");

        let mut f2 = snap2.start_builder(clock::WorkerId::new(2), Some(n2));
        let c2 = leaf::derive_exact_leaf_with_hint_into_fragment(
            &mut f2, &prob, n2, lvl, &lp_pol, None, &mut clk,
        )
        .expect("leaf n2");
        f2.set_leaf_claim(n2, c2).expect("claim n2");

        let batch = if reverse_epoch2 {
            vec![f2.finish(), f1.finish()]
        } else {
            vec![f1.finish(), f2.finish()]
        };
        rec.stitch_fragments(batch).expect("stitch e2");

        let inc_vals = [super::core_rat(1, 1), super::core_rat(0, 1)];
        let inc_obj = super::core_rat(1, 1);
        let emitted = rec
            .finish_and_emit(Some(&inc_vals), Some(&inc_obj), None)
            .expect("emit");
        assert!(emitted.proven);
        super::assert_vipr_accepted(&emitted.bytes);
        emitted.bytes
    };

    let bytes_fwd = run_with_order(false);
    let bytes_rev = run_with_order(true);
    assert_eq!(bytes_fwd, bytes_rev);
}

#[test]
fn stitch_rejects_stale_prefix_and_partial_tree_reports_unproven() {
    let (prob, x0, x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let r_id = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);

    // Build a snapshot from a recorder with extra committed steps and try stitching it into a
    // fresh recorder with fewer committed steps -> UnknownReference.
    let mut longer = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("longer");
    longer.record_branch(r_id, x0, 0, n1, n2).expect("branch");
    let snap_longer = longer
        .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
        .expect("snap longer");
    let stale_frag = snap_longer
        .start_builder(clock::WorkerId::new(0), Some(r_id))
        .finish();
    let mut shorter = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("shorter");
    assert_eq!(
        shorter.stitch_fragments(vec![stale_frag]),
        Err(cert::ViprError::UnknownReference)
    );

    // Out-of-range global ref inside a fragment leaf claim -> UnknownReference.
    let snap_short = shorter
        .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
        .expect("snap short");
    let mut bad_frag = snap_short.start_builder(clock::WorkerId::new(0), Some(r_id));
    bad_frag
        .set_leaf_claim(
            r_id,
            stitch::FragProvedClaim::Absurd(stitch::FragStepRef::Global(basis::ProofStepId::new(
                999,
            ))),
        )
        .expect("set bad global ref");
    assert_eq!(
        shorter.stitch_fragments(vec![bad_frag.finish()]),
        Err(cert::ViprError::UnknownReference)
    );

    // Partially open multi-level tree reports proven == false instead of fabricating a claim.
    let mut partial = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("partial");
    partial.record_branch(r_id, x0, 0, n1, n2).expect("branch");
    let n3 = space_node::NodeId::new(0, 3);
    let n4 = space_node::NodeId::new(0, 4);
    partial
        .record_branch(n1, x1, 0, n3, n4)
        .expect("sub-branch");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
    let n3_bounds = partial.node_bounds(n3).cloned().expect("n3 bounds");
    let c3 = leaf::derive_exact_leaf_with_hint_into_dag(
        partial.dag_mut(),
        &prob,
        &n3_bounds,
        lvl,
        &pol.lp_bridge,
        None,
        &mut clk,
    )
    .expect("leaf n3");
    partial.record_leaf(n3, c3).expect("record n3");
    let emitted = partial.finish_and_emit(None, None, None).expect("emit");
    assert!(!emitted.proven);
}

#[test]
fn gridded_cutoff_with_grid_gt_one_verifies_end_to_end() {
    let (prob, _x0, _x1, lvl) = grid_two_problem();
    let pol = super::vipr_policy();
    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
    assert_eq!(rec.dag().objective_grid(), Some(2));

    let inc_obj = super::core_rat(2, 1);
    let (cutoff_step, rhs) = rec
        .assume_gridded_cutoff(&inc_obj)
        .expect("cutoff")
        .expect("gridded cutoff created");
    assert_eq!(rhs, super::rat_i(0));
    assert_eq!(
        rec.dag().step_scope(cutoff_step),
        Some(dag::StepScope::Cutoff)
    );

    // With cutoff 2*x0 + 2*x1 <= 0 and constraint x0 + x1 >= 1, root is immediately infeasible.
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
    let root_bounds = rec
        .node_bounds(cert::root_node_id())
        .cloned()
        .expect("root bounds");
    let claim = leaf::derive_exact_leaf_with_hint_into_dag(
        rec.dag_mut(),
        &prob,
        &root_bounds,
        lvl,
        &pol.lp_bridge,
        None,
        &mut clk,
    )
    .expect("leaf under cutoff");
    rec.record_leaf(cert::root_node_id(), claim)
        .expect("record root");

    let inc_vals = [super::core_rat(1, 1), super::core_rat(0, 1)];
    let emitted = rec
        .finish_and_emit(Some(&inc_vals), Some(&inc_obj), None)
        .expect("emit with grid=2 discharge");
    assert!(emitted.proven);
    super::assert_vipr_accepted(&emitted.bytes);
}

#[test]
fn live_bytes_and_proof_cap_enforced_across_stitch_cutoff_leaf_and_collapse() {
    let (prob, x0, _x1, lvl) = grid_two_problem();
    let pol = super::vipr_policy();
    let r_id = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);

    // 1. Cap tightly above initial live_bytes rejects stitch_fragments cleanly.
    let base = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("base");
    let tight_cap = base.live_bytes().saturating_add(16);
    let mut rec_stitch = cert::ViprRecorder::new(&prob, lvl, &pol, tight_cap).expect("rec_stitch");
    let snap = rec_stitch
        .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
        .expect("snap");
    let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
    frag.open_branch(r_id, x0.slot(), 0, n1, n2)
        .expect("open branch");
    assert_eq!(
        rec_stitch.stitch_fragments(vec![frag.finish()]),
        Err(cert::ViprError::ProofCapExceeded { cap: tight_cap })
    );

    // 2. Cap tightly above initial live_bytes rejects assume_gridded_cutoff.
    let mut rec_cut = cert::ViprRecorder::new(&prob, lvl, &pol, tight_cap).expect("rec_cut");
    assert_eq!(
        rec_cut.assume_gridded_cutoff(&super::core_rat(2, 1)),
        Err(cert::ViprError::ProofCapExceeded { cap: tight_cap })
    );

    // 3. Recording a valid branch grows live_bytes, and a cap below that blocks record_leaf.
    let mut rec_leaf = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec_leaf");
    let initial_bytes = rec_leaf.live_bytes();
    rec_leaf.record_branch(r_id, x0, 0, n1, n2).expect("branch");
    let after_branch_bytes = rec_leaf.live_bytes();
    assert!(after_branch_bytes > initial_bytes);

    let mut rec_emit_cap =
        cert::ViprRecorder::new(&prob, lvl, &pol, after_branch_bytes.saturating_add(16))
            .expect("rec_emit_cap");
    rec_emit_cap
        .record_branch(r_id, x0, 0, n1, n2)
        .expect("branch fits");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
    let b1 = rec_emit_cap.node_bounds(n1).cloned().expect("b1");
    let b2 = rec_emit_cap.node_bounds(n2).cloned().expect("b2");
    let c1 = leaf::derive_exact_leaf_with_hint_into_dag(
        rec_emit_cap.dag_mut(),
        &prob,
        &b1,
        lvl,
        &pol.lp_bridge,
        None,
        &mut clk,
    )
    .expect("c1");
    let c2 = leaf::derive_exact_leaf_with_hint_into_dag(
        rec_emit_cap.dag_mut(),
        &prob,
        &b2,
        lvl,
        &pol.lp_bridge,
        None,
        &mut clk,
    )
    .expect("c2");
    // Leaf accounting pushes live_bytes past cap on record_leaf.
    let res1 = rec_emit_cap.record_leaf(n1, c1);
    let res2 = rec_emit_cap.record_leaf(n2, c2);
    assert!(
        matches!(
            (res1, res2),
            (Err(cert::ViprError::ProofCapExceeded { .. }), _)
                | (_, Err(cert::ViprError::ProofCapExceeded { .. }))
        ),
        "expected ProofCapExceeded when leaf steps exceed proof_cap"
    );

    // 4. Cap equal to live_bytes after recording both leaves rejects tree collapse during
    //    finish_and_emit when unsplit_branches appends proof steps.
    let mut rec_measure = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec_measure");
    rec_measure
        .record_branch(r_id, x0, 0, n1, n2)
        .expect("branch");
    for nid in [n1, n2] {
        let b = rec_measure.node_bounds(nid).cloned().expect("bounds");
        let c = leaf::derive_exact_leaf_with_hint_into_dag(
            rec_measure.dag_mut(),
            &prob,
            &b,
            lvl,
            &pol.lp_bridge,
            None,
            &mut clk,
        )
        .expect("leaf");
        rec_measure.record_leaf(nid, c).expect("record leaf");
    }
    let exact_leaf_cap = rec_measure.live_bytes();

    let mut rec_collapse =
        cert::ViprRecorder::new(&prob, lvl, &pol, exact_leaf_cap).expect("rec_collapse");
    rec_collapse
        .record_branch(r_id, x0, 0, n1, n2)
        .expect("branch fits");
    for nid in [n1, n2] {
        let b = rec_collapse.node_bounds(nid).cloned().expect("bounds");
        let c = leaf::derive_exact_leaf_with_hint_into_dag(
            rec_collapse.dag_mut(),
            &prob,
            &b,
            lvl,
            &pol.lp_bridge,
            None,
            &mut clk,
        )
        .expect("leaf");
        rec_collapse.record_leaf(nid, c).expect("leaf fits");
    }
    let inc_vals = [super::core_rat(1, 1), super::core_rat(0, 1)];
    let inc_obj = super::core_rat(2, 1);
    assert_eq!(
        rec_collapse.finish_and_emit(Some(&inc_vals), Some(&inc_obj), None),
        Err(cert::ViprError::ProofCapExceeded {
            cap: exact_leaf_cap
        })
    );
}

#[test]
fn cached_leaf_model_reuses_identical_problem_and_rebuilds_on_switch() {
    let (prob_a, x0_a, _x1_a, _c0_a, lvl_a) = super::binary_cover_problem();
    let (prob_b, _x0_b, _c0_b, _c1_b, lvl_b) = super::simple_infeasible_box_problem();
    // Same shape as prob_a (2 binary vars, 1 linear >= constraint), different RHS and objective.
    let (prob_same_shape, _sx0, _sx1, _sc0, lvl_s) = {
        let mut b = builder::Builder::new();
        let x0 = b
            .add_var(
                scalar::Bounds::between(0_i64, 1_i64).expect("bounds"),
                column::Integrality::Integer,
            )
            .expect("x0");
        let x1 = b
            .add_var(
                scalar::Bounds::between(0_i64, 1_i64).expect("bounds"),
                column::Integrality::Integer,
            )
            .expect("x1");
        let c0 = b
            .add_linear(
                vec![(x0, 1_i64), (x1, 1_i64)],
                scalar::LinearRange::ge(2_i64),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("c0");
        let lvl = b
            .add_level(
                objective::Sense::Minimize,
                vec![(x0, 3_i64), (x1, 5_i64)],
                0_i64,
                objective::HoldRule::Exact,
            )
            .expect("lvl");
        (b.build().expect("build"), x0, x1, c0, lvl)
    };

    let pol = super::vipr_policy();
    let cached_a = leaf::CachedLeafModel::from_problem(&prob_a).expect("cached_a");
    assert!(cached_a.matches_problem(&prob_a));
    assert!(!cached_a.matches_problem(&prob_b));
    assert!(!cached_a.matches_problem(&prob_same_shape));

    // 1. Reusing cached_a across consecutive leaves is deterministic and produces verified VIPR bytes.
    let run_two_leaves = |cache: Option<&leaf::CachedLeafModel>| -> Vec<u8> {
        let mut rec = cert::ViprRecorder::new(&prob_a, lvl_a, &pol, 1 << 20).expect("rec");
        let r_id = cert::root_node_id();
        let n_lo = space_node::NodeId::new(0, 1);
        let n_hi = space_node::NodeId::new(0, 2);
        rec.record_branch(r_id, x0_a, 0, n_lo, n_hi)
            .expect("branch");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());

        for nid in [n_lo, n_hi] {
            let bounds = rec.node_bounds(nid).cloned().expect("bounds");
            let req = leaf::LeafDerivRequest {
                problem: &prob_a,
                active_level: lvl_a,
                lp_policy: &pol.lp_bridge,
                hint: None,
                cached_model: cache,
            };
            let claim = leaf::derive_exact_leaf_with_hint_cached_into_dag(
                rec.dag_mut(),
                &bounds,
                &req,
                &mut clk,
            )
            .expect("leaf");
            rec.record_leaf(nid, claim).expect("record leaf");
        }
        let inc_vals = [super::core_rat(1, 1), super::core_rat(0, 1)];
        let inc_obj = super::core_rat(1, 1);
        let emitted = rec
            .finish_and_emit(Some(&inc_vals), Some(&inc_obj), None)
            .expect("emit");
        assert!(emitted.proven);
        super::assert_vipr_accepted(&emitted.bytes);
        emitted.bytes
    };
    // Repeated runs reusing cached_a produce byte-for-byte identical verified certificates.
    // Note: an uncached run (`None`) creates a fresh simplex model lineage per leaf, so the
    // second leaf cold-starts (different but equally valid VIPR proof).
    assert_eq!(
        run_two_leaves(Some(&cached_a)),
        run_two_leaves(Some(&cached_a))
    );
    let _uncached_bytes = run_two_leaves(None);

    // 2. Passing stale cached_a for prob_b (different dimensions) cleanly rebuilds and proves infeasibility.
    let mut rec_b = cert::ViprRecorder::new(&prob_b, lvl_b, &pol, 1 << 20).expect("rec_b");
    let mut clk_b = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
    let claim_b = leaf::derive_exact_root_claim_cached_into_dag(
        rec_b.dag_mut(),
        &prob_b,
        lvl_b,
        &pol.lp_bridge,
        None,
        Some(&cached_a),
        &mut clk_b,
    )
    .expect("root claim for prob_b with stale cache");
    assert!(matches!(claim_b, basis::ProvedClaim::Absurd(_)));
    let emitted_b = rec_b
        .finish_and_emit(None, None, Some(&claim_b))
        .expect("emit prob_b");
    assert!(emitted_b.proven);
    super::assert_vipr_accepted(&emitted_b.bytes);

    // 3. Passing stale cached_a for prob_same_shape (same dimensions, different obj/RHS) cleanly
    //    rebuilds and proves exact objective bound 8 (not prob_a's 1).
    let mut rec_s = cert::ViprRecorder::new(&prob_same_shape, lvl_s, &pol, 1 << 20).expect("rec_s");
    let mut clk_s = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
    let claim_s = leaf::derive_exact_root_claim_cached_into_dag(
        rec_s.dag_mut(),
        &prob_same_shape,
        lvl_s,
        &pol.lp_bridge,
        None,
        Some(&cached_a),
        &mut clk_s,
    )
    .expect("root claim for prob_same_shape with stale cache");
    assert!(
        claim_s.step().index()
            >= usize::try_from(rec_s.dag().initial_con_count()).expect("con count fits")
    );
    match &claim_s {
        basis::ProvedClaim::Bound { bound, .. } => assert_eq!(*bound, super::rat_i(8)),
        other => panic!("expected Bound(8) for prob_same_shape, got {other:?}"),
    }
    let inc_vals_s = [super::core_rat(1, 1), super::core_rat(1, 1)];
    let inc_obj_s = super::core_rat(8, 1);
    let emitted_s = rec_s
        .finish_and_emit(Some(&inc_vals_s), Some(&inc_obj_s), Some(&claim_s))
        .expect("emit prob_same_shape");
    assert!(emitted_s.proven);
    super::assert_vipr_accepted(&emitted_s.bytes);
}

#[test]
fn rounded_cut_from_equality_row_passes_exact_checker() {
    let mut b = builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let c0 = b
        .add_linear_domain(
            vec![(x0, 2_i64), (x1, 2_i64)],
            domain::Range::Equal(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("eq");
    let lvl = b
        .add_level(
            objective::Sense::Minimize,
            vec![(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("lvl");
    let prob = b.build().expect("build");

    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let active = basis::NodeActiveBounds::from_dag(&d);
    let rp = cut_proof::RowPremise::problem(c0, domain::Side::Upper, 1, 3);
    let proof = super::global_combined_cut_proof(cut_proof::CombinedProof::new(
        vec![(rp, 1)],
        Vec::new(),
        2,
        cut_proof::RoundMode::IntegerRounded,
    ));
    let cut_obj =
        cut::Cut::new(cut::SeparatorSlot::Gomory, vec![(x0, 1), (x1, 1)], 1, proof).expect("cut");
    let cut_step = d
        .record_cut(&cut_obj, &active, dag::StepScope::Global)
        .expect("record cut from equality");
    let rec_bytes = emit::emit_vipr_bytes(&d, None, None, 1 << 20).expect("emit");
    super::assert_vipr_accepted(&rec_bytes);
    assert!(matches!(
        d.get(cut_step).map(|n| &n.kind),
        Some(basis::ProofNodeKind::Rounded { .. })
    ));
}

#[test]
fn from_problem_rejects_indicator_constraint() {
    let mut b = builder::Builder::new();
    let z = b.add_binary().expect("z");
    let x = b.add_binary().expect("x");
    let ind_id = b
        .add_indicator_domain(
            z,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::If,
            vec![(x, 1_i64)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("ind");
    let lvl = b
        .add_level(
            objective::Sense::Minimize,
            vec![(x, 1_i64)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("lvl");
    let prob = b.build().expect("build");

    assert_eq!(
        dag::ProofDag::from_problem(&prob, lvl).unwrap_err(),
        cert::ViprError::UnsupportedConstraintKind(ind_id)
    );
}

#[test]
fn record_branch_overflow_leaves_no_orphaned_assumption() {
    let mut b = builder::Builder::new();
    let x = b.add_binary().expect("x");
    let lvl = b
        .add_level(
            objective::Sense::Minimize,
            vec![(x, 1_i64)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("lvl");
    let prob = b.build().expect("build");
    let pol = super::vipr_policy();
    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
    let len_before = rec.dag().nodes().len();

    let err = rec.record_branch(
        cert::root_node_id(),
        x,
        i64::MAX,
        space_node::NodeId::new(0, 1),
        space_node::NodeId::new(0, 2),
    );
    assert_eq!(err, Err(cert::ViprError::CapacityOverflow));
    assert_eq!(rec.dag().nodes().len(), len_before);
}

#[test]
fn record_branch_proof_cap_exceeded_leaves_dag_unchanged() {
    let (prob, x0, _x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let base = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("base");
    let tight_cap = base.live_bytes().saturating_add(10);
    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, tight_cap).expect("rec");
    let len_before = rec.dag().nodes().len();

    let err = rec.record_branch(
        cert::root_node_id(),
        x0,
        0,
        space_node::NodeId::new(0, 1),
        space_node::NodeId::new(0, 2),
    );
    assert_eq!(
        err,
        Err(cert::ViprError::ProofCapExceeded { cap: tight_cap })
    );
    assert_eq!(rec.dag().nodes().len(), len_before);

    // Also test a cap that fits the two BranchRecords but not the two assumption nodes.
    let root_bounds = base
        .node_bounds(cert::root_node_id())
        .cloned()
        .expect("root bounds");
    let rec_bytes = cert::estimate_branch_record_bytes(&cert::BranchRecord {
        parent: None,
        asm_step: None,
        children: None,
        leaf_claim: None,
        active_bounds: root_bounds,
    });
    let rec_only_cap = base.live_bytes().saturating_add(2 * rec_bytes);
    let mut rec2 = cert::ViprRecorder::new(&prob, lvl, &pol, rec_only_cap).expect("rec2");
    let len_before2 = rec2.dag().nodes().len();
    let err2 = rec2.record_branch(
        cert::root_node_id(),
        x0,
        0,
        space_node::NodeId::new(0, 1),
        space_node::NodeId::new(0, 2),
    );
    assert_eq!(
        err2,
        Err(cert::ViprError::ProofCapExceeded { cap: rec_only_cap })
    );
    assert_eq!(rec2.dag().nodes().len(), len_before2);
}

#[test]
fn record_branch_accounts_dag_mut_before_pre_push_cap_check() {
    let (prob, x0, _x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let base = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("base");
    let root_bounds = base
        .node_bounds(cert::root_node_id())
        .cloned()
        .expect("root bounds");
    let rec_bytes = cert::estimate_branch_record_bytes(&cert::BranchRecord {
        parent: None,
        asm_step: None,
        children: None,
        leaf_claim: None,
        active_bounds: root_bounds,
    });
    // Room for two records + two assumptions + small margin, so pre-push check passes *unless*
    // steps pushed directly via dag_mut() are accounted beforehand.
    let cap = base
        .live_bytes()
        .saturating_add(2 * rec_bytes)
        .saturating_add(250);
    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, cap).expect("rec");
    let _ = rec
        .dag_mut()
        .assume_bound(x0, domain::Side::Upper, 1)
        .expect("uncounted asm 1");
    let _ = rec
        .dag_mut()
        .assume_bound(x0, domain::Side::Lower, 0)
        .expect("uncounted asm 2");
    let len_before = rec.dag().nodes().len();
    let open_before = rec.open_leaf_ids();

    let err = rec.record_branch(
        cert::root_node_id(),
        x0,
        0,
        space_node::NodeId::new(0, 1),
        space_node::NodeId::new(0, 2),
    );
    assert_eq!(err, Err(cert::ViprError::ProofCapExceeded { cap }));
    assert_eq!(rec.dag().nodes().len(), len_before);
    assert_eq!(rec.open_leaf_ids(), open_before);
}

#[test]
fn remap_ref_enforces_cross_scope_isolation() {
    use basis::ProofSink as _;

    let (prob, x0, _x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let r_id = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);

    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
    let (cutoff_step, _) = rec
        .assume_gridded_cutoff(&super::core_rat(2, 1))
        .expect("cutoff")
        .expect("gridded cutoff");
    rec.record_branch(r_id, x0, 0, n1, n2).expect("branch");
    let n1_asm = rec
        .node_bounds(n1)
        .and_then(|b| b.upper.get(x0.slot()))
        .and_then(|e| e.as_ref())
        .map(|ab| ab.step)
        .expect("n1 asm");
    let spec =
        basis::ViprConstraintSpec::new(basis::ViprSense::AtMost, super::rat_i(1), Some(Vec::new()));

    // 1. Global -> Cutoff must be rejected.
    {
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
            .expect("snap");
        let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
        frag.set_scope(dag::StepScope::Global);
        frag.push_linear(
            spec.clone(),
            vec![(stitch::FragStepRef::Global(cutoff_step), super::rat_i(1))],
        )
        .expect("push");
        assert!(matches!(
            rec.stitch_fragments(vec![frag.finish()]),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
    }

    // 2. Global -> Node(_) must be rejected.
    {
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
            .expect("snap");
        let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
        frag.set_scope(dag::StepScope::Global);
        frag.push_linear(
            spec.clone(),
            vec![(stitch::FragStepRef::Global(n1_asm), super::rat_i(1))],
        )
        .expect("push");
        assert!(matches!(
            rec.stitch_fragments(vec![frag.finish()]),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
    }

    // 3. Cutoff -> Node(_) must be rejected.
    {
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
            .expect("snap");
        let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
        frag.set_scope(dag::StepScope::Cutoff);
        frag.push_linear(
            spec.clone(),
            vec![(stitch::FragStepRef::Global(n1_asm), super::rat_i(1))],
        )
        .expect("push");
        assert!(matches!(
            rec.stitch_fragments(vec![frag.finish()]),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
    }

    // 4. Sibling Node(n2) -> Node(n1) must be rejected.
    {
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(n2))])
            .expect("snap");
        let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(n2));
        frag.set_scope(dag::StepScope::Node(n2));
        frag.push_linear(
            spec.clone(),
            vec![(stitch::FragStepRef::Global(n1_asm), super::rat_i(1))],
        )
        .expect("push");
        assert!(matches!(
            rec.stitch_fragments(vec![frag.finish()]),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
    }

    // 5. Local ref cross-scope violations must be rejected.
    for (src_scope, dst_scope, node) in [
        (dag::StepScope::Cutoff, dag::StepScope::Global, r_id),
        (dag::StepScope::Node(n1), dag::StepScope::Global, n1),
        (dag::StepScope::Node(n1), dag::StepScope::Cutoff, n1),
        (dag::StepScope::Node(n1), dag::StepScope::Node(n2), n1),
    ] {
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(node))])
            .expect("snap");
        let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(node));
        frag.set_scope(src_scope);
        let local0 = frag.push_assumption(spec.clone()).expect("push local0");
        frag.set_scope(dst_scope);
        frag.push_linear(spec.clone(), vec![(local0, super::rat_i(1))])
            .expect("push local1");
        assert!(
            matches!(
                rec.stitch_fragments(vec![frag.finish()]),
                Err(cert::ViprError::ConflictingTreeUpdate(_))
            ),
            "expected rejection for Local {src_scope:?} -> {dst_scope:?}"
        );
    }

    // 6. Positive: same-node (Global + Local) and Node(n1)-scoped Unsplit referencing Node(n1).
    let n1_child = space_node::NodeId::new(0, 3);
    let n1_child2 = space_node::NodeId::new(0, 4);
    rec.record_branch(n1, _x1, 0, n1_child, n1_child2)
        .expect("branch n1");
    {
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(n1))])
            .expect("snap");
        let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(n1));
        frag.set_scope(dag::StepScope::Node(n1));
        let arm0 = frag.push_assumption(spec.clone()).expect("arm0");
        let arm1 = frag.push_assumption(spec.clone()).expect("arm1");
        let d0 = frag
            .push_linear(
                spec.clone(),
                vec![
                    (stitch::FragStepRef::Global(n1_asm), super::rat_i(1)),
                    (arm0, super::rat_i(1)),
                ],
            )
            .expect("d0");
        let d1 = frag
            .push_linear(spec.clone(), vec![(arm1, super::rat_i(1))])
            .expect("d1");
        frag.push_unsplit(spec.clone(), d0, arm0, d1, arm1)
            .expect("unsplit same node");
        rec.stitch_fragments(vec![frag.finish()])
            .expect("same-node and node-scoped unsplit accepted");
    }

    // 7. Positive: child -> ancestor node scope.
    {
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(n1_child))])
            .expect("snap");
        let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(n1_child));
        frag.set_scope(dag::StepScope::Node(n1_child));
        frag.push_linear(
            spec.clone(),
            vec![(stitch::FragStepRef::Global(n1_asm), super::rat_i(1))],
        )
        .expect("child->ancestor");
        rec.stitch_fragments(vec![frag.finish()])
            .expect("child->ancestor accepted");
    }

    // 8. Negative: Node(n2)-scoped Unsplit referencing Node(n1) arm must be rejected.
    {
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(n2))])
            .expect("snap");
        let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(n2));
        frag.set_scope(dag::StepScope::Node(n2));
        let own = frag.push_assumption(spec.clone()).expect("own");
        frag.push_unsplit(spec, own, stitch::FragStepRef::Global(n1_asm), own, own)
            .expect("push bad unsplit");
        assert!(matches!(
            rec.stitch_fragments(vec![frag.finish()]),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
    }
}

#[test]
fn merge_fragment_tree_rejects_closed_or_branched_parent() {
    let (prob, x0, _x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let r_id = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let n3 = space_node::NodeId::new(0, 3);
    let n4 = space_node::NodeId::new(0, 4);

    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
    rec.record_branch(r_id, x0, 0, n1, n2).expect("branch");
    let c0_step = basis::ProofStepId::new(0);
    rec.record_leaf(n1, basis::ProvedClaim::Absurd(c0_step))
        .expect("close n1");

    let empty_bounds = stitch::FragmentActiveBounds {
        lower: vec![None; prob.columns().len()],
        upper: vec![None; prob.columns().len()],
    };

    // Parent n1 is already closed.
    let mut tree1 = std::collections::BTreeMap::new();
    tree1.insert(
        n3,
        stitch::FragBranchRecord {
            parent: Some(n1),
            asm_step: None,
            children: None,
            leaf_claim: None,
            active_bounds: empty_bounds.clone(),
        },
    );
    let frag1 = stitch::WorkerProofFragment {
        worker: clock::WorkerId::new(0),
        committed_len: rec.dag().committed_len().expect("len"),
        nodes: Vec::new(),
        tree_nodes: tree1,
    };
    assert!(matches!(
        rec.stitch_fragments(vec![frag1]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));

    // Parent r_id already has children [n1, n2], so n4 cannot attach to r_id.
    let mut tree2 = std::collections::BTreeMap::new();
    tree2.insert(
        n4,
        stitch::FragBranchRecord {
            parent: Some(r_id),
            asm_step: None,
            children: None,
            leaf_claim: None,
            active_bounds: empty_bounds,
        },
    );
    let frag2 = stitch::WorkerProofFragment {
        worker: clock::WorkerId::new(0),
        committed_len: rec.dag().committed_len().expect("len"),
        nodes: Vec::new(),
        tree_nodes: tree2,
    };
    assert!(matches!(
        rec.stitch_fragments(vec![frag2]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
}

#[test]
fn merge_fragment_tree_rejects_cross_node_and_conflicting_parent() {
    let (prob, x0, _x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let r_id = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let n3 = space_node::NodeId::new(0, 3);
    let n4 = space_node::NodeId::new(0, 4);

    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
    rec.record_branch(r_id, x0, 0, n1, n2).expect("branch");
    let committed_len = rec.dag().committed_len().expect("len");
    let empty_bounds = stitch::FragmentActiveBounds {
        lower: vec![None; prob.columns().len()],
        upper: vec![None; prob.columns().len()],
    };
    let n1_bounds = {
        let existing = rec.tree_nodes.get(&n1).expect("n1");
        stitch::FragmentActiveBounds {
            lower: existing
                .active_bounds
                .lower
                .iter()
                .map(|b| {
                    b.as_ref()
                        .map(|a| (stitch::FragStepRef::Global(a.step), a.value.clone()))
                })
                .collect(),
            upper: existing
                .active_bounds
                .upper
                .iter()
                .map(|b| {
                    b.as_ref()
                        .map(|a| (stitch::FragStepRef::Global(a.step), a.value.clone()))
                })
                .collect(),
        }
    };
    let make_frag = |nid, record| stitch::WorkerProofFragment {
        worker: clock::WorkerId::new(0),
        committed_len,
        nodes: Vec::new(),
        tree_nodes: std::collections::BTreeMap::from([(nid, record)]),
    };

    // 1. Existing child n1 cannot be claimed as a branch child of sibling n2.
    let cross_child = make_frag(
        n2,
        stitch::FragBranchRecord {
            parent: Some(r_id),
            asm_step: None,
            children: Some([(n1, domain::Side::Upper), (n3, domain::Side::Lower)]),
            leaf_claim: None,
            active_bounds: empty_bounds.clone(),
        },
    );
    assert!(matches!(
        rec.stitch_fragments(vec![cross_child]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));

    // 2. Existing node n1 cannot be re-parented under sibling n2.
    let reparent = make_frag(
        n1,
        stitch::FragBranchRecord {
            parent: Some(n2),
            asm_step: None,
            children: None,
            leaf_claim: None,
            active_bounds: n1_bounds,
        },
    );
    assert!(matches!(
        rec.stitch_fragments(vec![reparent]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));

    // 3. Branch children must be distinct from each other and their parent.
    let duplicate_kids = make_frag(
        n3,
        stitch::FragBranchRecord {
            parent: None,
            asm_step: None,
            children: Some([(n4, domain::Side::Upper), (n4, domain::Side::Lower)]),
            leaf_claim: None,
            active_bounds: empty_bounds.clone(),
        },
    );
    assert!(matches!(
        rec.stitch_fragments(vec![duplicate_kids]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    let self_child = make_frag(
        n3,
        stitch::FragBranchRecord {
            parent: None,
            asm_step: None,
            children: Some([(n3, domain::Side::Upper), (n4, domain::Side::Lower)]),
            leaf_claim: None,
            active_bounds: empty_bounds.clone(),
        },
    );
    assert!(matches!(
        rec.stitch_fragments(vec![self_child]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));

    // 4. Already-branched parent r_id rejects a duplicate branch children update.
    let duplicate_branch = make_frag(
        r_id,
        stitch::FragBranchRecord {
            parent: None,
            asm_step: None,
            children: Some([(n3, domain::Side::Upper), (n4, domain::Side::Lower)]),
            leaf_claim: None,
            active_bounds: empty_bounds,
        },
    );
    assert!(matches!(
        rec.stitch_fragments(vec![duplicate_branch]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
}

#[test]
fn discharge_cutoff_tags_intermediate_cutoff_and_final_global() {
    let (prob, _x0, _x1, _c0, lvl) = super::binary_cover_problem();
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let (_, _) = d
        .assume_gridded_cutoff(&super::core_rat(3, 1))
        .expect("cutoff 1")
        .expect("created 1");
    let (c2, _) = d
        .assume_gridded_cutoff(&super::core_rat(2, 1))
        .expect("cutoff 2")
        .expect("created 2");
    let active = basis::NodeActiveBounds::from_dag(&d);
    let claim = d
        .derive_farkas_leaf(&prob, &active, &[])
        .unwrap_or(basis::ProvedClaim::Absurd(c2));

    let discharged = d.discharge_cutoff(claim).expect("discharge");
    let unsplit_steps: Vec<(basis::ProofStepId, Option<dag::StepScope>)> = d
        .nodes()
        .iter()
        .enumerate()
        .filter(|(_, n)| matches!(n.kind, basis::ProofNodeKind::Unsplit { .. }))
        .map(|(i, _)| {
            let id = basis::ProofStepId::new(u32::try_from(i).expect("fits"));
            (id, d.step_scope(id))
        })
        .collect();
    assert_eq!(unsplit_steps.len(), 2);
    assert_eq!(
        unsplit_steps.first().and_then(|x| x.1),
        Some(dag::StepScope::Cutoff)
    );
    assert_eq!(
        unsplit_steps.last().and_then(|x| x.1),
        Some(dag::StepScope::Global)
    );
    assert_eq!(discharged.step(), unsplit_steps.last().expect("last").0);
}

#[test]
fn finish_and_emit_discharges_fallback_root_claim() {
    let (prob, _x0, _x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
    let inc_obj = super::core_rat(1, 1);
    let _ = rec
        .assume_gridded_cutoff(&inc_obj)
        .expect("cutoff")
        .expect("created");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
    let root_bounds = rec
        .node_bounds(cert::root_node_id())
        .cloned()
        .expect("root bounds");
    let fallback = leaf::derive_exact_leaf_with_hint_into_dag(
        rec.dag_mut(),
        &prob,
        &root_bounds,
        lvl,
        &pol.lp_bridge,
        None,
        &mut clk,
    )
    .expect("fallback claim");
    assert!(!rec.has_leaf_claim(cert::root_node_id()));

    let inc_vals = [super::core_rat(1, 1), super::core_rat(0, 1)];
    let emitted = rec
        .finish_and_emit(Some(&inc_vals), Some(&inc_obj), Some(&fallback))
        .expect("emit with fallback");
    assert!(emitted.proven);
    super::assert_vipr_accepted(&emitted.bytes);
}

#[test]
fn derive_any_crossed_bound_with_propagates_sink_error() {
    struct FailingSink;
    impl basis::ProofSink for FailingSink {
        type Ref = basis::ProofStepId;

        fn global_ref(id: basis::ProofStepId) -> Self::Ref {
            id
        }

        fn push_assumption(
            &mut self,
            _constraint: basis::ViprConstraintSpec,
        ) -> Result<Self::Ref, cert::ViprError> {
            Err(cert::ViprError::ProofCapExceeded { cap: 7 })
        }

        fn push_linear(
            &mut self,
            _constraint: basis::ViprConstraintSpec,
            _terms: Vec<(Self::Ref, num_rational::BigRational)>,
        ) -> Result<Self::Ref, cert::ViprError> {
            Err(cert::ViprError::ProofCapExceeded { cap: 7 })
        }

        fn push_rounded(
            &mut self,
            _constraint: basis::ViprConstraintSpec,
            _terms: Vec<(Self::Ref, num_rational::BigRational)>,
        ) -> Result<Self::Ref, cert::ViprError> {
            Err(cert::ViprError::ProofCapExceeded { cap: 7 })
        }

        fn push_unsplit(
            &mut self,
            _constraint: basis::ViprConstraintSpec,
            _first_derived: Self::Ref,
            _first_asm: Self::Ref,
            _second_derived: Self::Ref,
            _second_asm: Self::Ref,
        ) -> Result<Self::Ref, cert::ViprError> {
            Err(cert::ViprError::ProofCapExceeded { cap: 7 })
        }
    }

    let step = basis::ProofStepId::new(0);
    let active = basis::NodeActiveBounds {
        lower: vec![Some(basis::ActiveBound::new(step, super::rat_i(2)))],
        upper: vec![Some(basis::ActiveBound::new(step, super::rat_i(1)))],
    };
    let mut sink = FailingSink;
    let err = crate::derive::derive_any_crossed_bound_with(&active, &mut sink);
    assert_eq!(err, Err(cert::ViprError::ProofCapExceeded { cap: 7 }));
}

#[test]
fn derive_cut_sums_duplicate_cut_terms_and_cancels_zero_sums() {
    // 2000*x0 + 2000*x1 <= 3000 with row_div = 1000, divisor = 2 -> x0 + x1 <= 1.
    let (prob, x0, x1, c0, lvl) = scaled_upper_problem(2000, 3000);
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let rp_gcd = cut_proof::RowPremise::problem(c0, domain::Side::Upper, 1000, 1);

    // Duplicate entries sum: (x0, 2) + (x0, -1) => (x0, 1); (x1, 4) + (x1, -3) => (x1, 1).
    let step = derive_linear_spec(
        &mut d,
        Some(c0),
        &[(x0, 2), (x0, -1), (x1, 4), (x1, -3)],
        1,
        true,
        2,
        &[(rp_gcd, 1)],
    )
    .expect("duplicate cut_terms should sum cleanly to x0 + x1 <= 1");
    let rec = d.get(step).expect("derived step");
    match &rec.kind {
        basis::ProofNodeKind::Rounded { constraint, .. } => {
            assert_eq!(
                constraint.terms.as_deref(),
                Some(&[(x0.slot(), super::rat_i(1)), (x1.slot(), super::rat_i(1))][..])
            );
        }
        other => panic!("expected Rounded proof node, got {other:?}"),
    }

    // Duplicate entries that cancel to 0 must be omitted canonically.
    let cancel_step = derive_linear_spec(
        &mut d,
        Some(c0),
        &[(x0, 1), (x1, 1), (x1, 5), (x1, -5)],
        1,
        true,
        2,
        &[(rp_gcd, 1)],
    )
    .expect("canceling duplicate cut_terms should sum cleanly to x0 + x1 <= 1");
    let cancel_rec = d.get(cancel_step).expect("cancel step");
    match &cancel_rec.kind {
        basis::ProofNodeKind::Rounded { constraint, .. } => {
            assert_eq!(
                constraint.terms.as_deref(),
                Some(&[(x0.slot(), super::rat_i(1)), (x1.slot(), super::rat_i(1))][..])
            );
        }
        other => panic!("expected Rounded proof node, got {other:?}"),
    }
}

#[test]
fn global_cut_uses_global_axioms_instead_of_local_branch_assumptions() {
    let (prob, x0, x1, c0, lvl) = scaled_upper_problem(1, 2);
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let node_id = space_node::NodeId::new(0, 1);
    let local_asm = d
        .assume_bound_for(x0, domain::Side::Upper, 0, node_id)
        .expect("local asm");
    let mut active = basis::NodeActiveBounds::from_dag(&d);
    active.tighten(x0.slot(), domain::Side::Upper, local_asm, 0);

    // Derive a global cut `x1 <= 2` from `x0 + x1 <= 2` using `x0 >= 0` (global) and
    // verify `x1 <= 2` does not pull in `local_asm` even if a global cut eliminates `x0`.
    let rp = cut_proof::RowPremise::problem(c0, domain::Side::Upper, 1, 1);
    let cut_obj = cut::Cut::new(
        cut::SeparatorSlot::Mir,
        vec![(x1, 1)],
        2,
        cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(prob.validity(), false),
            cut_proof::CombinedProof::new(vec![(rp, 1)], vec![], 1, cut_proof::RoundMode::Exact),
        ),
    )
    .expect("cut");
    let basis_arc = Arc::clone(d.basis());
    let step = super::derive::derive_cut_with(&basis_arc, &active, &cut_obj, &mut d)
        .expect("global cut derives from global axioms");
    let node = d.get(step).expect("step");
    match &node.kind {
        basis::ProofNodeKind::Linear { terms, .. } => {
            assert!(
                !terms.iter().any(|(dep, _)| *dep == local_asm),
                "global cut must not reference node-local assumption {local_asm:?}"
            );
        }
        other => panic!("expected Linear step, got {other:?}"),
    }

    // Even when a global cut *would* benefit from a tighter local upper bound (x0 <= 0 -> x1 <= 2
    // via -x0 <= 0), global derivation must use global axiom x0 <= 1 (failing target RHS 2 -> no leak).
    let tight_cut = cut::Cut::new(
        cut::SeparatorSlot::Mir,
        vec![(x0, 2), (x1, 1)],
        2,
        cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(prob.validity(), false),
            cut_proof::CombinedProof::new(vec![(rp, 1)], vec![], 1, cut_proof::RoundMode::Exact),
        ),
    )
    .expect("tight cut");
    let err = super::derive::derive_cut_with(&basis_arc, &active, &tight_cut, &mut d);
    assert_eq!(err, Err(cert::ViprError::UnsupportedCutProof(Some(c0))));
}

#[test]
fn derive_split_cut_merges_duplicate_disjunction_cols_and_validates_target() {
    let (prob, x0, x1, c0, lvl) = scaled_upper_problem(2, 3);
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let basis_arc = Arc::clone(d.basis());
    let active = basis::NodeActiveBounds::from_dag(&d);
    let rp = cut_proof::RowPremise::problem(c0, domain::Side::Upper, 1, 1);
    let arm = cut_proof::SplitArm::new(2, vec![(cut_proof::SplitPremise::Row(rp), 1)]);

    // Duplicate disjunction terms `(x0, 2), (x0, -1)` merge cleanly into a single `(x0, 1)`.
    let step = derive_cut::derive_split_cut(
        &basis_arc,
        &active,
        &derive_cut::SplitCutSpec {
            origin_id: Some(c0),
            cut_terms: Some(&[(x0, 1), (x1, 1)]),
            cut_upper: Some(2),
            disjunction: &[(x0, 2), (x0, -1)],
            floor: 0,
            arms: &[arm.clone(), arm.clone()],
        },
        &mut d,
    )
    .expect("merged disjunction and matching target succeed");
    assert!(matches!(
        d.get(step).map(|n| &n.kind),
        Some(basis::ProofNodeKind::Unsplit { .. })
    ));

    // Empty target terms (after zero-filtering) must fail without mutating the sink.
    let nodes_before = d.nodes().len();
    let len_before = d.committed_len().expect("len");
    assert_eq!(
        derive_cut::derive_split_cut(
            &basis_arc,
            &active,
            &derive_cut::SplitCutSpec {
                origin_id: Some(c0),
                cut_terms: Some(&[(x0, 0)]),
                cut_upper: Some(2),
                disjunction: &[(x0, 1)],
                floor: 0,
                arms: &[arm.clone(), arm.clone()],
            },
            &mut d,
        ),
        Err(cert::ViprError::UnsupportedCutProof(Some(c0)))
    );
    assert_eq!(d.nodes().len(), nodes_before);
    assert_eq!(d.committed_len().expect("len"), len_before);

    // Mismatched target terms must fail with UnsupportedCutProof without mutating the sink.
    assert_eq!(
        derive_cut::derive_split_cut(
            &basis_arc,
            &active,
            &derive_cut::SplitCutSpec {
                origin_id: Some(c0),
                cut_terms: Some(&[(x0, 1)]),
                cut_upper: Some(2),
                disjunction: &[(x0, 1)],
                floor: 0,
                arms: &[arm.clone(), arm.clone()],
            },
            &mut d,
        ),
        Err(cert::ViprError::UnsupportedCutProof(Some(c0)))
    );
    assert_eq!(d.nodes().len(), nodes_before);
    assert_eq!(d.committed_len().expect("len"), len_before);

    // Target upper bound tighter than derived RHS (3/2 > 1) must fail without mutating the sink.
    assert_eq!(
        derive_cut::derive_split_cut(
            &basis_arc,
            &active,
            &derive_cut::SplitCutSpec {
                origin_id: Some(c0),
                cut_terms: Some(&[(x0, 1), (x1, 1)]),
                cut_upper: Some(1),
                disjunction: &[(x0, 1)],
                floor: 0,
                arms: &[arm.clone(), arm],
            },
            &mut d,
        ),
        Err(cert::ViprError::UnsupportedCutProof(Some(c0)))
    );
    assert_eq!(d.nodes().len(), nodes_before);
    assert_eq!(d.committed_len().expect("len"), len_before);
}

#[test]
fn fragment_builder_global_disjunctive_unsplit_uses_global_axiom_bounds() {
    let (prob, x0, x1, c0, lvl) = scaled_upper_problem(2, 3);
    let pol = super::vipr_policy();
    let rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
    let r_id = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let snap = rec
        .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
        .expect("snap");
    let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
    // Branch on x0 so node n1 has a tighter local upper bound (x0 <= 0) than the global axiom (x0 <= 1).
    frag.open_branch(r_id, x0.slot(), 0, n1, n2)
        .expect("open_branch");

    let rp = cut_proof::RowPremise::problem(c0, domain::Side::Upper, 1, 1);
    let cp_global = cut_proof::ColumnPremise::new(x0, domain::Side::Upper, 1);
    let arm0 = cut_proof::SplitArm::new(
        2,
        vec![
            (cut_proof::SplitPremise::Row(rp), 1),
            (cut_proof::SplitPremise::Column(cp_global), 2),
        ],
    );
    let arm1 = arm0.clone();
    // 0.5 * (2*x0 + 2*x1 <= 3) + 1.0 * (x0 <= 1) => 2*x0 + x1 <= 5/2 <= 3 (valid globally).
    let global_split = cut::Cut::new(
        cut::SeparatorSlot::Mir,
        vec![(x0, 2), (x1, 1)],
        3,
        cut_proof::CutProof::split(
            validity::ValidityGuard::from_authorized(prob.validity(), false),
            cut_proof::SplitProof::new(vec![(x0, 1)], 0, [arm0.clone(), arm1.clone()]),
        ),
    )
    .expect("global split cut");

    let step = frag
        .record_cut(n1, &global_split)
        .expect("global split cut uses GlobalAxiomBounds even under tighter local node bound");
    assert!(matches!(step, stitch::FragStepRef::Local(_)));

    // A tighter target upper bound (2 < 5/2) must be rejected even though n1 has x0 <= 0.
    let tight_global_split = cut::Cut::new(
        cut::SeparatorSlot::Mir,
        vec![(x0, 2), (x1, 1)],
        2,
        cut_proof::CutProof::split(
            validity::ValidityGuard::from_authorized(prob.validity(), false),
            cut_proof::SplitProof::new(vec![(x0, 1)], 0, [arm0, arm1]),
        ),
    )
    .expect("tight global split cut");
    assert_eq!(
        frag.record_cut(n1, &tight_global_split),
        Err(cert::ViprError::UnsupportedCutProof(None))
    );
}

#[test]
fn collapse_tree_scopes_internal_and_root_unsplits_correctly() {
    let (prob, x0, x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let r_id = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let n3 = space_node::NodeId::new(1, 3);
    let n4 = space_node::NodeId::new(1, 4);

    // 1. Without cutoff: internal n1 unsplit is Node(n1), root unsplit is Global.
    {
        let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
        rec.record_branch(r_id, x0, 0, n1, n2).expect("branch root");
        rec.record_branch(n1, x1, 0, n3, n4).expect("branch n1");
        for nid in [n3, n4, n2] {
            let bounds = rec.node_bounds(nid).cloned().expect("bounds");
            let claim = leaf::derive_exact_leaf_with_hint_into_dag(
                rec.dag_mut(),
                &prob,
                &bounds,
                lvl,
                &pol.lp_bridge,
                None,
                &mut clk,
            )
            .expect("leaf");
            rec.record_leaf(nid, claim).expect("record leaf");
        }
        let inc_vals = [super::core_rat(1, 1), super::core_rat(0, 1)];
        let inc_obj = super::core_rat(1, 1);
        let emitted = rec
            .finish_and_emit(Some(&inc_vals), Some(&inc_obj), None)
            .expect("emit");
        assert!(emitted.proven);
        super::assert_vipr_accepted(&emitted.bytes);

        let unsplit_scopes: Vec<Option<dag::StepScope>> = rec
            .dag()
            .nodes()
            .iter()
            .enumerate()
            .filter(|(_, n)| matches!(n.kind, basis::ProofNodeKind::Unsplit { .. }))
            .map(|(i, _)| {
                rec.dag()
                    .step_scope(basis::ProofStepId::new(u32::try_from(i).expect("fits")))
            })
            .collect();
        assert_eq!(
            unsplit_scopes,
            vec![Some(dag::StepScope::Node(n1)), Some(dag::StepScope::Global)]
        );
    }

    // 2. With active gridded cutoff and cutoff-dependent leaves: internal n1 is Node(n1), root is
    //    Cutoff, final discharge is Global; cutoff_premises stays intact across repeat emissions.
    {
        let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
        let inc_obj = super::core_rat(1, 1);
        let (cutoff_asm, _) = rec
            .assume_gridded_cutoff(&inc_obj)
            .expect("cutoff")
            .expect("gridded");
        rec.record_branch(r_id, x0, 0, n1, n2).expect("branch root");
        rec.record_branch(n1, x1, 0, n3, n4).expect("branch n1");

        let (c0_step, _) = rec
            .dag()
            .basis()
            .pick_row_axiom_for_side(_c0.slot(), domain::Side::Lower)
            .expect("c0 axiom");
        let n1_bounds = rec.node_bounds(n1).cloned().expect("n1 bounds");
        let n2_bounds = rec.node_bounds(n2).cloned().expect("n2 bounds");
        let n3_bounds = rec.node_bounds(n3).cloned().expect("n3 bounds");
        let n4_bounds = rec.node_bounds(n4).cloned().expect("n4 bounds");

        // n3 (x0 <= 0, x1 <= 0) contradicts x0 + x1 >= 1.
        let n1_x0_le = n1_bounds
            .upper
            .get(x0.slot())
            .and_then(|o| o.as_ref())
            .expect("x0<=0")
            .step;
        let n3_x1_le = n3_bounds
            .upper
            .get(x1.slot())
            .and_then(|o| o.as_ref())
            .expect("x1<=0")
            .step;
        let n3_step = rec
            .dag_mut()
            .push_with_scope(
                basis::ProofNodeKind::Linear {
                    constraint: basis::ViprConstraintSpec::absurd(),
                    terms: vec![
                        (c0_step, super::rat_i(1)),
                        (n1_x0_le, super::rat_i(-1)),
                        (n3_x1_le, super::rat_i(-1)),
                    ],
                },
                dag::StepScope::Node(n3),
            )
            .expect("n3 absurd");
        rec.record_leaf(n3, basis::ProvedClaim::Absurd(n3_step))
            .expect("record n3");

        // n4 (x0 <= 0, x1 >= 1) contradicts cutoff x0 + x1 <= 0 with x0 >= 0.
        let x0_ge_0 = n4_bounds
            .lower
            .get(x0.slot())
            .and_then(|o| o.as_ref())
            .expect("x0>=0")
            .step;
        let n4_x1_ge = n4_bounds
            .lower
            .get(x1.slot())
            .and_then(|o| o.as_ref())
            .expect("x1>=1")
            .step;
        let n4_step = rec
            .dag_mut()
            .push_with_scope(
                basis::ProofNodeKind::Linear {
                    constraint: basis::ViprConstraintSpec::absurd(),
                    terms: vec![
                        (n4_x1_ge, super::rat_i(1)),
                        (x0_ge_0, super::rat_i(1)),
                        (cutoff_asm, super::rat_i(-1)),
                    ],
                },
                dag::StepScope::Node(n4),
            )
            .expect("n4 absurd");
        rec.record_leaf(n4, basis::ProvedClaim::Absurd(n4_step))
            .expect("record n4");

        // n2 (x0 >= 1) contradicts cutoff x0 + x1 <= 0 with x1 >= 0.
        let n2_x0_ge = n2_bounds
            .lower
            .get(x0.slot())
            .and_then(|o| o.as_ref())
            .expect("x0>=1")
            .step;
        let x1_ge_0 = n2_bounds
            .lower
            .get(x1.slot())
            .and_then(|o| o.as_ref())
            .expect("x1>=0")
            .step;
        let n2_step = rec
            .dag_mut()
            .push_with_scope(
                basis::ProofNodeKind::Linear {
                    constraint: basis::ViprConstraintSpec::absurd(),
                    terms: vec![
                        (n2_x0_ge, super::rat_i(1)),
                        (x1_ge_0, super::rat_i(1)),
                        (cutoff_asm, super::rat_i(-1)),
                    ],
                },
                dag::StepScope::Node(n2),
            )
            .expect("n2 absurd");
        rec.record_leaf(n2, basis::ProvedClaim::Absurd(n2_step))
            .expect("record n2");

        let inc_vals = [super::core_rat(1, 1), super::core_rat(0, 1)];
        let emitted1 = rec
            .finish_and_emit(Some(&inc_vals), Some(&inc_obj), None)
            .expect("first emit");
        assert!(emitted1.proven);
        super::assert_vipr_accepted(&emitted1.bytes);
        assert_eq!(rec.dag().cutoff_premises().len(), 1);

        let unsplit_scopes: Vec<Option<dag::StepScope>> = rec
            .dag()
            .nodes()
            .iter()
            .enumerate()
            .filter(|(_, n)| matches!(n.kind, basis::ProofNodeKind::Unsplit { .. }))
            .map(|(i, _)| {
                rec.dag()
                    .step_scope(basis::ProofStepId::new(u32::try_from(i).expect("fits")))
            })
            .collect();
        assert_eq!(
            unsplit_scopes,
            vec![
                Some(dag::StepScope::Node(n1)),
                Some(dag::StepScope::Cutoff),
                Some(dag::StepScope::Global),
            ]
        );

        let emitted2 = rec
            .finish_and_emit(Some(&inc_vals), Some(&inc_obj), None)
            .expect("second emit");
        assert!(emitted2.proven);
        super::assert_vipr_accepted(&emitted2.bytes);
        assert_eq!(rec.dag().cutoff_premises().len(), 1);
    }
}

#[test]
fn unsplit_branches_global_rejects_open_non_global_assumptions() {
    let (prob, x0, x1, _c0, lvl) = super::binary_cover_problem();
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let n_ancestor = space_node::NodeId::new(0, 9);

    let asm_lo = d
        .assume_bound_for(x0, domain::Side::Upper, 0, n1)
        .expect("asm lo");
    let asm_hi = d
        .assume_bound_for(x0, domain::Side::Lower, 1, n2)
        .expect("asm hi");
    let ancestor_asm = d
        .assume_bound_for(x1, domain::Side::Upper, 0, n_ancestor)
        .expect("ancestor asm");
    let below_leaking = d
        .push_with_scope(
            basis::ProofNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::absurd(),
                terms: vec![(asm_lo, super::rat_i(1)), (ancestor_asm, super::rat_i(1))],
            },
            dag::StepScope::Node(n1),
        )
        .expect("below leaking");
    let above_clean = d
        .push_with_scope(
            basis::ProofNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::absurd(),
                terms: vec![(asm_hi, super::rat_i(1))],
            },
            dag::StepScope::Node(n2),
        )
        .expect("above clean");

    let below_claim = basis::ProvedClaim::Absurd(below_leaking);
    let above_claim = basis::ProvedClaim::Absurd(above_clean);
    let len_before = d.nodes().len();

    assert!(matches!(
        d.unsplit_branches(
            &below_claim,
            asm_lo,
            &above_claim,
            asm_hi,
            dag::StepScope::Global,
        ),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert_eq!(d.nodes().len(), len_before);

    // Global unsplit also rejects a branch leaking an undischarged StepScope::Cutoff assumption.
    let (cutoff_asm, _) = d
        .assume_gridded_cutoff(&super::core_rat(1, 1))
        .expect("cutoff")
        .expect("gridded");
    let below_leaking_cutoff = d
        .push_with_scope(
            basis::ProofNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::absurd(),
                terms: vec![(asm_lo, super::rat_i(1)), (cutoff_asm, super::rat_i(1))],
            },
            dag::StepScope::Node(n1),
        )
        .expect("below leaking cutoff");
    let len_before_cutoff = d.nodes().len();
    assert!(matches!(
        d.unsplit_branches(
            &basis::ProvedClaim::Absurd(below_leaking_cutoff),
            asm_lo,
            &above_claim,
            asm_hi,
            dag::StepScope::Global,
        ),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert_eq!(d.nodes().len(), len_before_cutoff);

    // Same operands under Node(n_ancestor) scope succeed and keep the step node-scoped.
    let scoped = d
        .unsplit_branches(
            &below_claim,
            asm_lo,
            &above_claim,
            asm_hi,
            dag::StepScope::Node(n_ancestor),
        )
        .expect("node-scoped unsplit");
    assert_eq!(
        d.step_scope(scoped.step()),
        Some(dag::StepScope::Node(n_ancestor))
    );
}

#[test]
fn discharge_cutoff_rejects_open_node_assumption_and_is_idempotent() {
    let (prob, x0, _x1, c0, lvl) = super::binary_cover_problem();
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let n1 = space_node::NodeId::new(0, 1);

    // Even with no active cutoff premises, an open StepScope::Node assumption must be rejected.
    let orphan_node_asm = d
        .assume_bound_for(x0, domain::Side::Upper, 0, n1)
        .expect("orphan node asm");
    let len_empty_before = d.nodes().len();
    assert!(matches!(
        d.discharge_cutoff(basis::ProvedClaim::Absurd(orphan_node_asm)),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert_eq!(d.nodes().len(), len_empty_before);

    let (_, _) = d
        .assume_gridded_cutoff(&super::core_rat(3, 1))
        .expect("cutoff 1")
        .expect("gridded 1");
    let (c2, _) = d
        .assume_gridded_cutoff(&super::core_rat(2, 1))
        .expect("cutoff 2")
        .expect("gridded 2");
    let node_asm = d
        .assume_bound_for(x0, domain::Side::Upper, 0, n1)
        .expect("node asm");
    let leaking = d
        .push_with_scope(
            basis::ProofNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::absurd(),
                terms: vec![(c2, super::rat_i(1)), (node_asm, super::rat_i(1))],
            },
            dag::StepScope::Node(n1),
        )
        .expect("leaking step");

    let len_before = d.nodes().len();
    let premises_before = d.cutoff_premises().len();
    assert_eq!(premises_before, 2);

    // Reject open StepScope::Node assumption without mutating DAG or clearing cutoff_premises.
    assert!(matches!(
        d.discharge_cutoff(basis::ProvedClaim::Absurd(leaking)),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert_eq!(d.nodes().len(), len_before);
    assert_eq!(d.cutoff_premises().len(), premises_before);

    // Clean cutoff discharge keeps cutoff_premises intact and is idempotent per claim.
    let discharged = d
        .discharge_cutoff(basis::ProvedClaim::Absurd(c2))
        .expect("clean discharge");
    assert_eq!(d.cutoff_premises().len(), premises_before);
    let len_after_first = d.nodes().len();
    let discharged_again = d
        .discharge_cutoff(discharged.clone())
        .expect("idempotent second discharge");
    assert_eq!(discharged_again, discharged);
    assert_eq!(d.nodes().len(), len_after_first);
    assert_eq!(d.cutoff_premises().len(), premises_before);

    // Repeated finish_and_emit with a cutoff-dependent fallback root claim passes checker both times.
    let pol = super::vipr_policy();
    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
    let inc_obj = super::core_rat(1, 1);
    let (cutoff_asm, _) = rec
        .assume_gridded_cutoff(&inc_obj)
        .expect("cutoff")
        .expect("gridded");
    let (c0_step, _) = rec
        .dag()
        .basis()
        .pick_row_axiom_for_side(c0.slot(), domain::Side::Lower)
        .expect("c0 axiom");
    let fallback_step = rec
        .dag_mut()
        .push_with_scope(
            basis::ProofNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::absurd(),
                terms: vec![(c0_step, super::rat_i(1)), (cutoff_asm, super::rat_i(-1))],
            },
            dag::StepScope::Cutoff,
        )
        .expect("fallback step");
    let fallback = basis::ProvedClaim::Absurd(fallback_step);
    let inc_vals = [super::core_rat(1, 1), super::core_rat(0, 1)];
    let first_emit = rec
        .finish_and_emit(Some(&inc_vals), Some(&inc_obj), Some(&fallback))
        .expect("first emit");
    assert!(first_emit.proven);
    assert_eq!(rec.dag().cutoff_premises().len(), 1);
    super::assert_vipr_accepted(&first_emit.bytes);

    let second_emit = rec
        .finish_and_emit(Some(&inc_vals), Some(&inc_obj), Some(&fallback))
        .expect("second emit");
    assert!(second_emit.proven);
    assert_eq!(rec.dag().cutoff_premises().len(), 1);
    super::assert_vipr_accepted(&second_emit.bytes);
}

#[test]
fn finish_and_emit_rolls_back_dag_on_collapse_and_discharge_failure() {
    let (prob, x0, x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let r_id = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let n3 = space_node::NodeId::new(1, 3);
    let n4 = space_node::NodeId::new(1, 4);
    let inc_vals = [super::core_rat(1, 1), super::core_rat(0, 1)];
    let inc_obj = super::core_rat(1, 1);

    // 1. Measure a 2-level tree so cap allows Node(n1) unsplit but rejects root unsplit.
    let mut rec_measure = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("measure");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
    rec_measure
        .record_branch(r_id, x0, 0, n1, n2)
        .expect("branch root");
    rec_measure
        .record_branch(n1, x1, 0, n3, n4)
        .expect("branch n1");
    for nid in [n3, n4, n2] {
        let bounds = rec_measure.node_bounds(nid).cloned().expect("bounds");
        let claim = leaf::derive_exact_leaf_with_hint_into_dag(
            rec_measure.dag_mut(),
            &prob,
            &bounds,
            lvl,
            &pol.lp_bridge,
            None,
            &mut clk,
        )
        .expect("leaf");
        rec_measure.record_leaf(nid, claim).expect("record leaf");
    }
    let pre_collapse_live = rec_measure.live_bytes();
    rec_measure
        .finish_and_emit(Some(&inc_vals), Some(&inc_obj), None)
        .expect("measure emit");
    let total_collapse_delta = rec_measure.live_bytes() - pre_collapse_live;
    let partial_cap = pre_collapse_live + total_collapse_delta / 2;

    let mut rec_cap = cert::ViprRecorder::new(&prob, lvl, &pol, partial_cap).expect("rec_cap");
    let mut clk2 = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
    rec_cap
        .record_branch(r_id, x0, 0, n1, n2)
        .expect("branch root");
    rec_cap.record_branch(n1, x1, 0, n3, n4).expect("branch n1");
    for nid in [n3, n4, n2] {
        let bounds = rec_cap.node_bounds(nid).cloned().expect("bounds");
        let claim = leaf::derive_exact_leaf_with_hint_into_dag(
            rec_cap.dag_mut(),
            &prob,
            &bounds,
            lvl,
            &pol.lp_bridge,
            None,
            &mut clk2,
        )
        .expect("leaf");
        rec_cap.record_leaf(nid, claim).expect("record leaf");
    }
    let nodes_before_cap = rec_cap.dag().nodes().len();
    let live_before_cap = rec_cap.live_bytes();
    assert_eq!(
        rec_cap.finish_and_emit(Some(&inc_vals), Some(&inc_obj), None),
        Err(cert::ViprError::ProofCapExceeded { cap: partial_cap })
    );
    assert_eq!(rec_cap.dag().nodes().len(), nodes_before_cap);
    assert_eq!(rec_cap.live_bytes(), live_before_cap);

    // 2. If discharge_cutoff fails after internal Node(n1) and root Cutoff unsplits, both roll back.
    let mut rec_disch = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec_disch");
    let (cutoff_asm, _) = rec_disch
        .assume_gridded_cutoff(&inc_obj)
        .expect("cutoff")
        .expect("gridded");
    rec_disch
        .record_branch(r_id, x0, 0, n1, n2)
        .expect("branch root");
    rec_disch
        .record_branch(n1, x1, 0, n3, n4)
        .expect("branch n1");
    let foreign_node = space_node::NodeId::new(0, 99);
    let foreign_asm = rec_disch
        .dag_mut()
        .assume_bound_for(x0, domain::Side::Upper, 0, foreign_node)
        .expect("foreign asm");
    let n1_bounds = rec_disch.node_bounds(n1).cloned().expect("n1 bounds");
    let n2_bounds = rec_disch.node_bounds(n2).cloned().expect("n2 bounds");
    let n3_bounds = rec_disch.node_bounds(n3).cloned().expect("n3 bounds");
    let n4_bounds = rec_disch.node_bounds(n4).cloned().expect("n4 bounds");
    let n1_x0_le = n1_bounds
        .upper
        .get(x0.slot())
        .and_then(|o| o.as_ref())
        .expect("x0<=0")
        .step;
    let n3_x1_le = n3_bounds
        .upper
        .get(x1.slot())
        .and_then(|o| o.as_ref())
        .expect("x1<=0")
        .step;
    let n4_x1_ge = n4_bounds
        .lower
        .get(x1.slot())
        .and_then(|o| o.as_ref())
        .expect("x1>=1")
        .step;
    let n2_x0_ge = n2_bounds
        .lower
        .get(x0.slot())
        .and_then(|o| o.as_ref())
        .expect("x0>=1")
        .step;
    let n3_step = rec_disch
        .dag_mut()
        .push_with_scope(
            basis::ProofNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::absurd(),
                terms: vec![
                    (n1_x0_le, super::rat_i(1)),
                    (n3_x1_le, super::rat_i(1)),
                    (foreign_asm, super::rat_i(1)),
                ],
            },
            dag::StepScope::Node(n3),
        )
        .expect("n3");
    let n4_step = rec_disch
        .dag_mut()
        .push_with_scope(
            basis::ProofNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::absurd(),
                terms: vec![(n4_x1_ge, super::rat_i(1)), (cutoff_asm, super::rat_i(-1))],
            },
            dag::StepScope::Node(n4),
        )
        .expect("n4");
    let n2_step = rec_disch
        .dag_mut()
        .push_with_scope(
            basis::ProofNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::absurd(),
                terms: vec![(n2_x0_ge, super::rat_i(1)), (cutoff_asm, super::rat_i(-1))],
            },
            dag::StepScope::Node(n2),
        )
        .expect("n2");
    rec_disch
        .record_leaf(n3, basis::ProvedClaim::Absurd(n3_step))
        .expect("leaf n3");
    rec_disch
        .record_leaf(n4, basis::ProvedClaim::Absurd(n4_step))
        .expect("leaf n4");
    rec_disch
        .record_leaf(n2, basis::ProvedClaim::Absurd(n2_step))
        .expect("leaf n2");
    let nodes_before_disch = rec_disch.dag().nodes().len();
    let live_before_disch = rec_disch.live_bytes();
    assert!(matches!(
        rec_disch.finish_and_emit(Some(&inc_vals), Some(&inc_obj), None),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert_eq!(rec_disch.dag().nodes().len(), nodes_before_disch);
    assert_eq!(rec_disch.live_bytes(), live_before_disch);
    assert_eq!(rec_disch.dag().cutoff_premises().len(), 1);
}
