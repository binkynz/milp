//! Unit tests for recession ray verification, exact Farkas/dual bound certificates, and VIPR
//! proof DAGs.

use std::sync::Arc;

use milp_exact::number;

use crate::domain;
use crate::problem::{self, builder, column, constraint, objective, scalar, value};
use crate::proof::{self, farkas, vipr};
use crate::space::{self, hold, lazy};

fn col(slot: u32) -> column::Id {
    column::Id::new(slot)
}

fn cid(slot: u32) -> constraint::Id {
    constraint::Id::new(slot)
}

fn first_level() -> objective::LevelId {
    objective::LevelId::new(0)
}

struct StubLazy {
    id: lazy::Id,
    support: Vec<column::Id>,
    owned: Vec<column::Id>,
    up_locks: Option<u32>,
}

impl lazy::LazyFamily for StubLazy {
    fn id(&self) -> lazy::Id {
        self.id
    }

    fn capabilities(&self) -> lazy::Capabilities {
        lazy::Capabilities::IntegralOnly
    }

    fn support(&self) -> &[column::Id] {
        &self.support
    }

    fn owned(&self) -> &[column::Id] {
        &self.owned
    }

    fn check(&self, _: &space::Point, _: &mut lazy::Meter) -> lazy::Verdict {
        lazy::Verdict::Holds
    }

    fn complete(&self, pt: &space::Point, _: &mut lazy::Meter) -> Option<space::Point> {
        Some(pt.clone())
    }

    fn separate(
        &self,
        _: &space::Relaxed,
        _: &mut Vec<constraint::LinearConstraint>,
        _: &mut lazy::Meter,
    ) {
    }

    fn locks(&self, _: column::Id) -> Option<lazy::Locks> {
        self.up_locks.map(|up| lazy::Locks::new(0, up))
    }
}

#[test]
fn ray_check_validates_ordering_bounds_constraints_holds_and_lazy_locks() {
    let mut b = builder::Builder::new();
    let x = b
        .sided(
            column::Column::sided(
                column::Side::Finite(0),
                column::Side::Free,
                column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    let y = b
        .sided(
            column::Column::sided(
                column::Side::Finite(0),
                column::Side::Finite(10),
                column::Integrality::Integer,
            )
            .unwrap(),
        )
        .unwrap();
    let origin = constraint::Origin::Model(constraint::Tag::new(0));
    let c0 = b
        .add_linear(vec![(x, 1), (y, -1)], scalar::LinearRange::ge(0), origin)
        .unwrap();
    let o0 = b.objective(vec![(x, -2)]).unwrap();
    b.level(objective::Level::new(
        o0,
        0,
        None,
        objective::HoldRule::Exact,
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let problem = b.build().unwrap();

    // Valid improving ray (+x).
    let good = proof::Ray::new(vec![(x, 1)]);
    assert_eq!(good.check(&problem, first_level(), &[], &[]), Ok(()));

    // Rejection cases matching legacy certification invariants.
    assert_eq!(
        proof::Ray::new(vec![]).check(&problem, first_level(), &[], &[]),
        Err(proof::Refusal::Empty)
    );
    assert_eq!(
        proof::Ray::new(vec![(x, -1)]).check(&problem, first_level(), &[], &[]),
        Err(proof::Refusal::Column(x))
    );
    assert_eq!(
        proof::Ray::new(vec![(y, 1)]).check(&problem, first_level(), &[], &[]),
        Err(proof::Refusal::Column(y))
    );
    assert_eq!(
        proof::Ray::new(vec![(x, 0)]).check(&problem, first_level(), &[], &[]),
        Err(proof::Refusal::Column(x))
    );
    assert_eq!(
        proof::Ray::new(vec![(y, 1), (x, 1)]).check(&problem, first_level(), &[], &[]),
        Err(proof::Refusal::Order)
    );
    assert_eq!(
        proof::Ray::new(vec![(x, 1), (x, 1)]).check(&problem, first_level(), &[], &[]),
        Err(proof::Refusal::Order)
    );
    assert_eq!(
        proof::Ray::new(vec![(col(9), 1)]).check(&problem, first_level(), &[], &[]),
        Err(proof::Refusal::Unknown(col(9)))
    );

    // Held column box and held constraint upper cap block stepping +x.
    let held_box = hold::Effect::new(vec![(x, 100)], vec![]);
    assert_eq!(
        good.check(&problem, first_level(), &[held_box], &[]),
        Err(proof::Refusal::Held(x))
    );
    let held_row = hold::Effect::new(vec![], vec![(c0, 50)]);
    assert_eq!(
        good.check(&problem, first_level(), &[held_row], &[]),
        Err(proof::Refusal::Constraint(c0))
    );

    // Opaque or locked lazy family blocks stepping +x.
    let opaque = StubLazy {
        id: lazy::Id::new(0),
        support: vec![x],
        owned: vec![],
        up_locks: None,
    };
    let locked = StubLazy {
        id: lazy::Id::new(0),
        support: vec![],
        owned: vec![x],
        up_locks: Some(1),
    };
    let unlocked = StubLazy {
        id: lazy::Id::new(0),
        support: vec![x],
        owned: vec![],
        up_locks: Some(0),
    };
    assert_eq!(
        good.check(&problem, first_level(), &[], &[&opaque]),
        Err(proof::Refusal::Lazy(lazy::Id::new(0)))
    );
    assert_eq!(
        good.check(&problem, first_level(), &[], &[&locked]),
        Err(proof::Refusal::Lazy(lazy::Id::new(0)))
    );
    assert_eq!(
        good.check(&problem, first_level(), &[], &[&unlocked]),
        Ok(())
    );
}

#[test]
fn ray_check_at_enforces_active_indicator_payload_at_base_point() {
    let mut b = builder::Builder::new();
    let s = b.add_binary().unwrap();
    let x = b
        .sided(
            column::Column::sided(
                column::Side::Finite(0),
                column::Side::Free,
                column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    let origin = constraint::Origin::Model(constraint::Tag::new(0));
    b.add_indicator(
        s,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::If,
        vec![(x, 1)],
        scalar::LinearRange::le(10),
        origin,
    )
    .unwrap();
    let o0 = b.objective(vec![(x, -1)]).unwrap();
    b.level(objective::Level::new(
        o0,
        0,
        None,
        objective::HoldRule::Exact,
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let problem = b.build().unwrap();

    let ray = proof::Ray::new(vec![(x, 1)]);
    // Indicator is not fixed globally active (`s` is [0, 1]), so global ray check passes,
    // `check_at` passes when `s = 0`, and refuses when `s = 1` activates `x <= 10`.
    assert_eq!(ray.check(&problem, first_level(), &[], &[]), Ok(()));
    assert_eq!(
        ray.check_at(
            &problem,
            &space::Point::new(vec![0, 0]),
            first_level(),
            &[],
            &[]
        ),
        Ok(())
    );
    assert_eq!(
        ray.check_at(
            &problem,
            &space::Point::new(vec![1, 0]),
            first_level(),
            &[],
            &[]
        ),
        Err(proof::Refusal::Indicator(cid(0)))
    );
}

#[test]
fn farkas_and_dual_bound_certificates_verify_exact_infeasibility_and_lp_bounds() {
    // System: x >= 0, y >= 0, -x - y <= -4 (i.e. x + y >= 4), x + y <= 3.
    let mut b = builder::Builder::new();
    let x = b.add_integer(0, 10).unwrap();
    let y = b.add_integer(0, 10).unwrap();
    let origin = constraint::Origin::Model(constraint::Tag::new(0));
    b.add_linear(vec![(x, 1), (y, 1)], scalar::LinearRange::ge(4), origin)
        .unwrap();
    b.add_linear(vec![(x, 1), (y, 1)], scalar::LinearRange::le(3), origin)
        .unwrap();
    let o0 = b.objective(vec![(x, 3), (y, 5)]).unwrap();
    b.level(objective::Level::new(
        o0,
        2,
        None,
        objective::HoldRule::Exact,
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let problem = b.build().unwrap();

    // Multiplier -1 on c0 (x+y >= 4) and +1 on c1 (x+y <= 3):
    // 0 = (-1)*(x+y) + (+1)*(x+y) <= (-1)*4 + (+1)*3 = -1 -> contradiction!
    let valid_farkas = farkas::FarkasCertificate::new(
        vec![
            (cid(0), number::Rational::from(-1)),
            (cid(1), number::Rational::one()),
        ],
        vec![],
        problem.validity(),
    );
    assert_eq!(valid_farkas.verify(&problem), Ok(()));

    // Insufficient certificate only using c1 (x + y <= 3, with y >= 0 box gives 0 <= 3).
    let weak_farkas = farkas::FarkasCertificate::new(
        vec![(cid(1), number::Rational::one())],
        vec![],
        problem.validity(),
    );
    assert!(matches!(
        weak_farkas.verify(&problem),
        Err(farkas::FarkasError::NoContradiction { .. })
    ));

    // Dual bound on min 3x + 5y + 2 using multiplier +3 on c0 (x + y >= 4):
    // reduced costs (0, 2) >= 0, box min 0, row bound 12 + offset 2 = 14 >= 14.
    let dual = farkas::DualBoundCertificate::new(
        first_level(),
        number::Rational::from(14),
        vec![(cid(0), number::Rational::from(3))],
        vec![],
        problem.validity(),
    );
    assert_eq!(dual.verify(&problem), Ok(number::Rational::from(14)));
    assert_eq!(dual.bound_ratio(), Some(value::Value::from(14)));

    // Unused Arc import guard via problem::with_families check.
    let fam: Arc<dyn lazy::LazyFamily + Send + Sync> = Arc::new(StubLazy {
        id: lazy::Id::new(0),
        support: vec![x],
        owned: vec![y],
        up_locks: Some(0),
    });
    let _with_fam = problem
        .with_families(lazy::Families::new(vec![fam]))
        .unwrap();

    // Verify CutoffUsage converts strictly to level-scoped validity only on matching view.
    let view = objective::View::new(first_level(), objective::Position::Last);
    assert_eq!(
        vipr::CutoffUsage::Global.into_validity(None),
        Some(problem::Problem::default().validity())
    );
    assert_eq!(
        vipr::CutoffUsage::AtLevel(first_level()).into_validity(Some(view)),
        Some(view.at_cutoff())
    );
    assert_eq!(
        vipr::CutoffUsage::AtLevel(objective::LevelId::new(9)).into_validity(Some(view)),
        None
    );
}

#[test]
fn vipr_dag_verifies_chvatal_rounding_and_complementary_unsplit_discharge() {
    // Classic unsplit/rounding example: 2x + 2y >= 1 on integers x, y -> rounding yields x + y >= 1;
    // split on binary z in {0, 1}: (z <= 0) => x >= 1, (z >= 1) => x >= 1 -> global x >= 1.
    let mut b = builder::Builder::new();
    let x = b.add_integer(0, 5).unwrap();
    let y = b.add_integer(0, 5).unwrap();
    let z = b.add_binary().unwrap();
    let origin = constraint::Origin::Model(constraint::Tag::new(0));
    b.add_linear(vec![(x, 2), (y, 2)], scalar::LinearRange::ge(1), origin)
        .unwrap();
    b.add_linear(vec![(x, 1), (z, 1)], scalar::LinearRange::ge(1), origin)
        .unwrap();
    b.add_linear(vec![(x, 1), (z, -1)], scalar::LinearRange::ge(0), origin)
        .unwrap();
    let o0 = b.objective(vec![(x, 1)]).unwrap();
    b.level(objective::Level::new(
        o0,
        0,
        None,
        objective::HoldRule::Exact,
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let problem = b.build().unwrap();

    let sid = vipr::ProofStepId::new;
    let half = number::Rational::new(1, 2).unwrap();
    let one = number::Rational::one();
    let neg_one = number::Rational::from(-1);

    let dag = vipr::ProofDag::new(vec![
        // 0: Axiom 2x + 2y >= 1
        vipr::ProofStep::new(
            sid(0),
            vipr::ProofConstraint::new(
                vec![
                    (x, number::Rational::from(2)),
                    (y, number::Rational::from(2)),
                ],
                vipr::ProofSense::GreaterEqual,
                one.clone(),
            ),
            vipr::ProofStepKind::Axiom(vipr::AxiomSource::Constraint(cid(0))),
        ),
        // 1: CG rounded derivation: 0.5*(2x + 2y >= 1) => x + y >= 1
        vipr::ProofStep::new(
            sid(1),
            vipr::ProofConstraint::new(
                vec![(x, one.clone()), (y, one.clone())],
                vipr::ProofSense::GreaterEqual,
                one.clone(),
            ),
            vipr::ProofStepKind::Derived(vipr::Derivation::new(vec![(sid(0), half)], true)),
        ),
        // 2: Axiom x + z >= 1
        vipr::ProofStep::new(
            sid(2),
            vipr::ProofConstraint::new(
                vec![(x, one.clone()), (z, one.clone())],
                vipr::ProofSense::GreaterEqual,
                one.clone(),
            ),
            vipr::ProofStepKind::Axiom(vipr::AxiomSource::Constraint(cid(1))),
        ),
        // 3: Axiom x - z >= 0
        vipr::ProofStep::new(
            sid(3),
            vipr::ProofConstraint::new(
                vec![(x, one.clone()), (z, neg_one.clone())],
                vipr::ProofSense::GreaterEqual,
                number::Rational::zero(),
            ),
            vipr::ProofStepKind::Axiom(vipr::AxiomSource::Constraint(cid(2))),
        ),
        // 4: Left branch assumption z <= 0
        vipr::ProofStep::new(
            sid(4),
            vipr::ProofConstraint::new(
                vec![(z, one.clone())],
                vipr::ProofSense::LessEqual,
                number::Rational::zero(),
            ),
            vipr::ProofStepKind::Assumption(vipr::AssumptionKind::Branch),
        ),
        // 5: Left consequence: (x + z >= 1) + (-1)*(z <= 0) => x >= 1
        vipr::ProofStep::new(
            sid(5),
            vipr::ProofConstraint::new(
                vec![(x, one.clone())],
                vipr::ProofSense::GreaterEqual,
                one.clone(),
            ),
            vipr::ProofStepKind::Derived(vipr::Derivation::new(
                vec![(sid(2), one.clone()), (sid(4), neg_one)],
                false,
            )),
        ),
        // 6: Right branch assumption z >= 1
        vipr::ProofStep::new(
            sid(6),
            vipr::ProofConstraint::new(
                vec![(z, one.clone())],
                vipr::ProofSense::GreaterEqual,
                one.clone(),
            ),
            vipr::ProofStepKind::Assumption(vipr::AssumptionKind::Branch),
        ),
        // 7: Right consequence: (x - z >= 0) + (1)*(z >= 1) => x >= 1
        vipr::ProofStep::new(
            sid(7),
            vipr::ProofConstraint::new(
                vec![(x, one.clone())],
                vipr::ProofSense::GreaterEqual,
                one.clone(),
            ),
            vipr::ProofStepKind::Derived(vipr::Derivation::new(
                vec![(sid(3), one.clone()), (sid(6), one)],
                false,
            )),
        ),
        // 8: Unsplit discharging assumptions 4 (z <= 0) and 6 (z >= 1) -> global x >= 1
        vipr::ProofStep::new(
            sid(8),
            vipr::ProofConstraint::new(
                vec![(x, number::Rational::one())],
                vipr::ProofSense::GreaterEqual,
                number::Rational::one(),
            ),
            vipr::ProofStepKind::Unsplit(vipr::UnsplitRule {
                left: sid(5),
                left_assumption: sid(4),
                right: sid(7),
                right_assumption: sid(6),
            }),
        ),
    ]);

    let claim = vipr::ProofClaim::Optimality {
        level: first_level(),
        objective: value::Value::from(1),
        proof_step: sid(8),
        validity: problem.validity(),
    };
    assert_eq!(dag.verify(&problem, &claim), Ok(()));

    // Stopping at step 5 leaves assumption 4 undischarged.
    let open_claim = vipr::ProofClaim::DualBound {
        level: first_level(),
        bound: number::Rational::one(),
        proof_step: sid(5),
        validity: problem.validity(),
    };
    assert_eq!(
        dag.verify(&problem, &open_claim),
        Err(vipr::ViprError::UndischargedAssumption {
            root: sid(5),
            assumption: sid(4),
        })
    );
}

#[test]
fn ray_checks_only_if_inactive_iff_and_held_levels() {
    let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));

    // Unfixed `OnlyIf`: ray `(x: 1)` on `y in {0, 1}, x >= 0, y == 1 <- x >= 10` is INVALID
    // when anchored at `(y=0, x=0)` (`Ray::check_at`), while anchored at `(y=1, x=0)` (`y == 1`
    // satisfies `OnlyIf`) it is VALID.
    let mut b = builder::Builder::new();
    let y = b.add_binary().unwrap();
    let x = b
        .add_column(
            column::Column::sided(
                column::Side::Finite(0),
                column::Side::Free,
                column::Integrality::Integer,
            )
            .unwrap(),
        )
        .unwrap();
    b.add_indicator_domain(
        y,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::OnlyIf,
        vec![(x, 1)],
        domain::Range::AtLeast(10),
        tag(0),
    )
    .unwrap();
    b.add_level(
        objective::Sense::Minimize,
        vec![(x, -1)],
        0,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob_only_if = b.build().unwrap();
    let ray_x = proof::Ray::new(vec![(x, 1)]);
    let base_zero = space::Point::new(vec![0, 0]);
    assert!(
        ray_x
            .check_at(&prob_only_if, &base_zero, first_level(), &[], &[])
            .is_err()
    );
    // When `y = 1` at base point `(y=1, x=0)`, `OnlyIf` is already satisfied for all `x`: valid!
    let base_one = space::Point::new(vec![1, 0]);
    assert!(
        ray_x
            .check_at(&prob_only_if, &base_one, first_level(), &[], &[])
            .is_ok()
    );

    // Fixed inactive `Iff` (`y in 0..=0`, `y == 1 <=> x >= 10`) rejects `r = (x: 1)` both in
    // `check` and `check_at`.
    let mut bi = builder::Builder::new();
    let yi = bi.add_integer(0, 0).unwrap();
    let xi = bi
        .add_column(
            column::Column::sided(
                column::Side::Finite(0),
                column::Side::Free,
                column::Integrality::Integer,
            )
            .unwrap(),
        )
        .unwrap();
    bi.add_indicator_domain(
        yi,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::Iff,
        vec![(xi, 1)],
        domain::Range::AtLeast(10),
        tag(0),
    )
    .unwrap();
    bi.add_level(
        objective::Sense::Minimize,
        vec![(xi, -1)],
        0,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob_fixed_iff = bi.build().unwrap();
    let ray_xi = proof::Ray::new(vec![(xi, 1)]);
    assert!(
        ray_xi
            .check(&prob_fixed_iff, first_level(), &[], &[])
            .is_err()
    );
    assert!(
        ray_xi
            .check_at(&prob_fixed_iff, &base_zero, first_level(), &[], &[])
            .is_err()
    );

    // Held-level filtering (`HeldLevels::AllEarlier` vs `HeldLevels::Only(&[])` for DropHold):
    // Level 0: `min y`; Level 1: `min -x` with `x - y <= 0, x >= 0, y >= 0`.
    let mut bl = builder::Builder::new();
    let x_l = bl
        .add_column(
            column::Column::sided(
                column::Side::Finite(0),
                column::Side::Free,
                column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    let y_l = bl
        .add_column(
            column::Column::sided(
                column::Side::Finite(0),
                column::Side::Free,
                column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    bl.add_linear_domain(vec![(x_l, 1), (y_l, -1)], domain::Range::AtMost(0), tag(0))
        .unwrap();
    bl.add_level(
        objective::Sense::Minimize,
        vec![(y_l, 1)],
        0,
        objective::HoldRule::exact(),
    )
    .unwrap();
    bl.add_level(
        objective::Sense::Minimize,
        vec![(x_l, -1)],
        0,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob_lex = bl.build().unwrap();
    let level1 = objective::LevelId::new(1);
    let ray_xy = proof::Ray::new(vec![(x_l, 1), (y_l, 1)]);
    assert!(
        ray_xy
            .check_with_held_levels(&prob_lex, level1, &[], &[], proof::HeldLevels::AllEarlier)
            .is_err()
    );
    assert!(
        ray_xy
            .check_with_held_levels(&prob_lex, level1, &[], &[], proof::HeldLevels::Only(&[]))
            .is_ok()
    );

    // Exact fractional continuous coordinates in `check_at_rationals` must not be zeroed:
    // `w1 = 9/10, w2 = 3/5` makes `2*w1 + 2*w2 + 2*u1 - 2*u2 = 3 > 2` (outside `<= 2`),
    // whereas zeroing `w1, w2` would falsely evaluate `0 <= 2` (inside) and reject the ray.
    let mut br = builder::Builder::new();
    let w1 = br
        .add_column(column::Column::bounded(0, 1, column::Integrality::Continuous).unwrap())
        .unwrap();
    let w2 = br
        .add_column(column::Column::bounded(0, 1, column::Integrality::Continuous).unwrap())
        .unwrap();
    let u1 = br
        .add_column(
            column::Column::sided(
                column::Side::Finite(0),
                column::Side::Free,
                column::Integrality::Integer,
            )
            .unwrap(),
        )
        .unwrap();
    let u2 = br
        .add_column(
            column::Column::sided(
                column::Side::Finite(0),
                column::Side::Free,
                column::Integrality::Integer,
            )
            .unwrap(),
        )
        .unwrap();
    let yr = br.add_binary().unwrap();
    br.add_linear_domain(vec![(u1, 1), (u2, -1)], domain::Range::Equal(0), tag(0))
        .unwrap();
    br.add_indicator_domain(
        yr,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::OnlyIf,
        vec![(w1, 2), (w2, 2), (u1, 2), (u2, -2)],
        domain::Range::AtMost(2),
        tag(1),
    )
    .unwrap();
    br.add_level(
        objective::Sense::Minimize,
        vec![(u1, -1)],
        0,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob_rat = br.build().unwrap();
    let base_rat = vec![
        number::Rational::new(9, 10).unwrap(),
        number::Rational::new(3, 5).unwrap(),
        number::Rational::from(10_i128),
        number::Rational::from(10_i128),
        number::Rational::from(0_i128),
    ];
    let ray_u = proof::Ray::new(vec![(u1, 1), (u2, 1)]);
    assert!(
        ray_u
            .check_at_rationals(&prob_rat, &base_rat, first_level(), &[], &[])
            .is_ok()
    );
}

#[test]
fn vipr_cutoff_assumption_cannot_widen_to_all_levels_or_after() {
    let mut b = builder::Builder::new();
    let x = b.add_integer(0, 10).unwrap();
    let tag = constraint::Origin::Model(constraint::Tag::new(0));
    b.add_linear(vec![(x, 1)], scalar::LinearRange::ge(5), tag)
        .unwrap();
    let o0 = b.objective(vec![(x, 1)]).unwrap();
    let o1 = b.objective(vec![(x, 2)]).unwrap();
    b.level(objective::Level::new(
        o0,
        0,
        None,
        objective::HoldRule::Exact,
        None,
        objective::Position::Earlier,
    ))
    .unwrap();
    b.level(objective::Level::new(
        o1,
        0,
        None,
        objective::HoldRule::Exact,
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let problem = b.build().unwrap();
    let lvl0 = objective::LevelId::new(0);
    let lvl1 = objective::LevelId::new(1);
    let sid = vipr::ProofStepId::new;
    let one = number::Rational::one();

    // Derive contradiction from axiom x >= 5 and cutoff assumption 2x <= 8 at level 1.
    let dag = vipr::ProofDag::new(vec![
        vipr::ProofStep::new(
            sid(0),
            vipr::ProofConstraint::new(
                vec![(x, one.clone())],
                vipr::ProofSense::GreaterEqual,
                number::Rational::from(5),
            ),
            vipr::ProofStepKind::Axiom(vipr::AxiomSource::Constraint(cid(0))),
        ),
        vipr::ProofStep::new(
            sid(1),
            vipr::ProofConstraint::new(
                vec![(x, number::Rational::from(2))],
                vipr::ProofSense::LessEqual,
                number::Rational::from(8),
            ),
            vipr::ProofStepKind::Assumption(vipr::AssumptionKind::Cutoff(lvl1)),
        ),
        vipr::ProofStep::new(
            sid(2),
            vipr::ProofConstraint::new(
                vec![],
                vipr::ProofSense::GreaterEqual,
                number::Rational::from(2),
            ),
            vipr::ProofStepKind::Derived(vipr::Derivation::new(
                vec![
                    (sid(0), number::Rational::from(2)),
                    (sid(1), number::Rational::from(-1)),
                ],
                false,
            )),
        ),
    ]);

    // Reject widening to AllLevels.
    let claim_all = vipr::ProofClaim::Infeasible {
        proof_step: sid(2),
        validity: problem.validity(),
    };
    assert_eq!(
        dag.verify(&problem, &claim_all),
        Err(vipr::ViprError::CutoffValidityMismatch {
            step: sid(1),
            level: lvl1,
        })
    );

    // Reject widening to After(lvl0), which covers lvl1, lvl2, ...
    let view0 = objective::View::new(lvl0, objective::Position::Earlier);
    let claim_after0 = vipr::ProofClaim::Infeasible {
        proof_step: sid(2),
        validity: view0.after(),
    };
    assert_eq!(
        dag.verify(&problem, &claim_after0),
        Err(vipr::ViprError::CutoffValidityMismatch {
            step: sid(1),
            level: lvl1,
        })
    );

    // Reject strictly scoped Reach::Level(lvl1) when no cutoff value is bound.
    let view1 = objective::View::new(lvl1, objective::Position::Last);
    let claim_lvl1 = vipr::ProofClaim::Infeasible {
        proof_step: sid(2),
        validity: view1.at_cutoff(),
    };
    assert_eq!(
        dag.verify(&problem, &claim_lvl1),
        Err(vipr::ViprError::InvalidCutoff {
            step: sid(1),
            level: lvl1,
        })
    );

    // Accept strictly scoped Reach::Level(lvl1) when matching cutoff 2x <= 8 is bound.
    let cutoff_8 = number::Rational::from(8);
    assert_eq!(
        dag.verify_with_cutoff(&problem, &claim_lvl1, Some((lvl1, &cutoff_8))),
        Ok(())
    );
    // Reject looser claimed cutoff (10) than assumed (8) and mismatched level.
    let cutoff_10 = number::Rational::from(10);
    assert_eq!(
        dag.verify_with_cutoff(&problem, &claim_lvl1, Some((lvl1, &cutoff_10))),
        Err(vipr::ViprError::InvalidCutoff {
            step: sid(1),
            level: lvl1,
        })
    );
    assert_eq!(
        dag.verify_with_cutoff(&problem, &claim_lvl1, Some((lvl0, &cutoff_8))),
        Err(vipr::ViprError::InvalidCutoff {
            step: sid(1),
            level: lvl1,
        })
    );
    // Reject DualBound above claimed cutoff proved from a cutoff contradiction.
    let over_bound = vipr::ProofClaim::DualBound {
        level: lvl1,
        bound: number::Rational::from(9),
        proof_step: sid(2),
        validity: view1.at_cutoff(),
    };
    assert_eq!(
        dag.verify_with_cutoff(&problem, &over_bound, Some((lvl1, &cutoff_8))),
        Err(vipr::ViprError::ClaimNotEntailed)
    );
    // One-step fake contradiction disguised as a cutoff assumption is rejected.
    let fake = vipr::ProofDag::new(vec![vipr::ProofStep::new(
        sid(0),
        vipr::ProofConstraint::new(vec![], vipr::ProofSense::GreaterEqual, one.clone()),
        vipr::ProofStepKind::Assumption(vipr::AssumptionKind::Cutoff(lvl0)),
    )]);
    let fake_claim = vipr::ProofClaim::Infeasible {
        proof_step: sid(0),
        validity: view0.at_cutoff(),
    };
    assert_eq!(
        fake.verify(&problem, &fake_claim),
        Err(vipr::ViprError::InvalidCutoff {
            step: sid(0),
            level: lvl0,
        })
    );
    assert_eq!(
        fake.verify_with_cutoff(
            &problem,
            &fake_claim,
            Some((lvl0, &number::Rational::from(5)))
        ),
        Err(vipr::ViprError::InvalidCutoff {
            step: sid(0),
            level: lvl0,
        })
    );
    // Cutoff assumption cannot be discharged via Unsplit.
    let unsplit_cutoff = vipr::ProofDag::new(vec![
        vipr::ProofStep::new(
            sid(0),
            vipr::ProofConstraint::new(
                vec![(x, one.clone())],
                vipr::ProofSense::LessEqual,
                number::Rational::from(4),
            ),
            vipr::ProofStepKind::Assumption(vipr::AssumptionKind::Cutoff(lvl0)),
        ),
        vipr::ProofStep::new(
            sid(1),
            vipr::ProofConstraint::new(
                vec![(x, one.clone())],
                vipr::ProofSense::GreaterEqual,
                number::Rational::from(5),
            ),
            vipr::ProofStepKind::Assumption(vipr::AssumptionKind::Branch),
        ),
        vipr::ProofStep::new(
            sid(2),
            vipr::ProofConstraint::new(
                vec![(x, one.clone())],
                vipr::ProofSense::GreaterEqual,
                number::Rational::from(0),
            ),
            vipr::ProofStepKind::Axiom(vipr::AxiomSource::ColumnLower(x)),
        ),
        vipr::ProofStep::new(
            sid(3),
            vipr::ProofConstraint::new(
                vec![(x, one.clone())],
                vipr::ProofSense::GreaterEqual,
                number::Rational::from(0),
            ),
            vipr::ProofStepKind::Unsplit(vipr::UnsplitRule {
                left: sid(2),
                left_assumption: sid(0),
                right: sid(2),
                right_assumption: sid(1),
            }),
        ),
    ]);
    let unsplit_claim = vipr::ProofClaim::DualBound {
        level: lvl0,
        bound: number::Rational::zero(),
        proof_step: sid(3),
        validity: view0.at_cutoff(),
    };
    assert_eq!(
        unsplit_cutoff.verify_with_cutoff(
            &problem,
            &unsplit_claim,
            Some((lvl0, &number::Rational::from(4))),
        ),
        Err(vipr::ViprError::InvalidSplit { step: sid(3) })
    );
}

#[test]
fn farkas_and_ray_reject_zero_duplicate_out_of_range_wrong_sign_and_overflow() {
    let mut b = builder::Builder::new();
    let x = b
        .sided(
            column::Column::sided(
                column::Side::Free,
                column::Side::Free,
                column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    let tag = constraint::Origin::Model(constraint::Tag::new(0));
    b.add_linear(vec![(x, 1)], scalar::LinearRange::le(5), tag)
        .unwrap();
    let o0 = b.objective(vec![(x, 1)]).unwrap();
    b.level(objective::Level::new(
        o0,
        0,
        None,
        objective::HoldRule::Exact,
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let problem = b.build().unwrap();
    let one = number::Rational::one();

    // Zero multiplier rejected.
    assert_eq!(
        farkas::FarkasCertificate::new(
            vec![(cid(0), number::Rational::zero())],
            vec![],
            problem.validity(),
        )
        .verify(&problem),
        Err(farkas::FarkasError::ZeroMultiplier(cid(0)))
    );

    // Duplicate constraint ID rejected.
    assert_eq!(
        farkas::FarkasCertificate::new(
            vec![(cid(0), one.clone()), (cid(0), one.clone())],
            vec![],
            problem.validity(),
        )
        .verify(&problem),
        Err(farkas::FarkasError::Order)
    );

    // Out-of-range constraint ID rejected.
    assert_eq!(
        farkas::FarkasCertificate::new(vec![(cid(9), one.clone())], vec![], problem.validity(),)
            .verify(&problem),
        Err(farkas::FarkasError::UnknownConstraint(cid(9)))
    );

    // Negative multiplier on AtMost row lacks finite lower side.
    assert_eq!(
        farkas::FarkasCertificate::new(
            vec![(cid(0), number::Rational::from(-1))],
            vec![],
            problem.validity(),
        )
        .verify(&problem),
        Err(farkas::FarkasError::InfiniteConstraintSide(cid(0)))
    );

    // Positive multiplier on AtMost row leaves free variable coefficient non-zero.
    assert_eq!(
        farkas::FarkasCertificate::new(vec![(cid(0), one.clone())], vec![], problem.validity(),)
            .verify(&problem),
        Err(farkas::FarkasError::InfiniteColumnBound(x))
    );

    // Ray with i128::MIN step on row/obj with coefficient -1 overflows cleanly.
    let mut bo = builder::Builder::new();
    let fx = bo
        .sided(
            column::Column::sided(
                column::Side::Free,
                column::Side::Free,
                column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    bo.add_linear(vec![(fx, -1)], scalar::LinearRange::le(0), tag)
        .unwrap();
    let ob = bo.objective(vec![(fx, 1)]).unwrap();
    bo.level(objective::Level::new(
        ob,
        0,
        None,
        objective::HoldRule::Exact,
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let prob_ovf = bo.build().unwrap();
    assert_eq!(
        proof::Ray::new(vec![(fx, i128::MIN)]).check(&prob_ovf, first_level(), &[], &[]),
        Err(proof::Refusal::Overflow)
    );
}

#[test]
fn farkas_and_dual_bound_enforce_held_cap_origin_and_reach() {
    let mut b = builder::Builder::new();
    let x = b.add_integer(0, 10).unwrap();
    let model_row = b
        .add_linear(
            vec![(x, 1)],
            scalar::LinearRange::le(10),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    let lvl0 = b
        .add_level(
            objective::Sense::Minimize,
            vec![(x, 1)],
            0,
            objective::HoldRule::Exact,
        )
        .unwrap();
    let lvl1 = b
        .add_level(
            objective::Sense::Minimize,
            vec![(x, -1)],
            0,
            objective::HoldRule::Exact,
        )
        .unwrap();
    let problem = b.build().unwrap();
    let hold_row = problem.objectives().level(lvl0).unwrap().row().unwrap();
    let one = number::Rational::one();
    let view0 = objective::View::new(lvl0, objective::Position::Earlier);
    let view1 = objective::View::new(lvl1, objective::Position::Last);

    // Model constraint cannot be capped via held_caps.
    assert_eq!(
        farkas::FarkasCertificate::new(
            vec![(model_row, one.clone())],
            vec![(model_row, -100)],
            problem.validity(),
        )
        .verify(&problem),
        Err(farkas::FarkasError::InvalidHeldCap(model_row))
    );
    // Unknown constraint in held_caps is rejected.
    assert_eq!(
        farkas::FarkasCertificate::new(
            vec![(model_row, one.clone())],
            vec![(cid(99), -100)],
            view0.after(),
        )
        .verify(&problem),
        Err(farkas::FarkasError::UnknownConstraint(cid(99)))
    );
    // Level hold row cannot be used under AllLevels or Level(lvl0).
    for validity in [problem.validity(), view0.at_cutoff()] {
        assert_eq!(
            farkas::FarkasCertificate::new(
                vec![(hold_row, one.clone())],
                vec![(hold_row, -1)],
                validity,
            )
            .verify(&problem),
            Err(farkas::FarkasError::InvalidHeldCap(hold_row))
        );
    }
    // Level hold row IS accepted under After(lvl0) and Level(lvl1).
    for validity in [view0.after(), view1.at_cutoff()] {
        assert_eq!(
            farkas::FarkasCertificate::new(
                vec![(hold_row, one.clone())],
                vec![(hold_row, -1)],
                validity,
            )
            .verify(&problem),
            Ok(())
        );
    }
    // DualBoundCertificate rejects model row, invalid reach, and earlier >= self.level.
    assert_eq!(
        farkas::DualBoundCertificate::new(
            lvl1,
            number::Rational::from(100),
            vec![(model_row, number::Rational::from(-1))],
            vec![(model_row, -100)],
            view0.after(),
        )
        .verify(&problem),
        Err(farkas::FarkasError::InvalidHeldCap(model_row))
    );
    assert_eq!(
        farkas::DualBoundCertificate::new(
            lvl0,
            number::Rational::from(100),
            vec![(hold_row, number::Rational::from(-1))],
            vec![(hold_row, -100)],
            view0.after(),
        )
        .verify(&problem),
        Err(farkas::FarkasError::InvalidHeldCap(hold_row))
    );
    // Valid DualBoundCertificate on lvl1 using hold_row cap x <= 2 => -x >= -2.
    assert_eq!(
        farkas::DualBoundCertificate::new(
            lvl1,
            number::Rational::from(-2),
            vec![(hold_row, number::Rational::from(-1))],
            vec![(hold_row, 2)],
            view0.after(),
        )
        .verify(&problem),
        Ok(number::Rational::from(-2))
    );
    // DualBoundCertificate rejects validity scope excluding the bounded level.
    assert_eq!(
        farkas::DualBoundCertificate::new(
            lvl0,
            number::Rational::from(0),
            vec![],
            vec![],
            view1.at_cutoff(),
        )
        .verify(&problem),
        Err(farkas::FarkasError::InvalidScope(lvl0))
    );
    // Held cap with Origin::Level(lvl0) that does not match level(lvl0).row() is rejected.
    let mut b2 = builder::Builder::new();
    let x2 = b2.add_integer(0, 10).unwrap();
    let lvl0_2 = b2
        .add_level(
            objective::Sense::Minimize,
            vec![(x2, 1)],
            0,
            objective::HoldRule::Exact,
        )
        .unwrap();
    let lvl1_2 = b2
        .add_level(
            objective::Sense::Minimize,
            vec![(x2, -1)],
            0,
            objective::HoldRule::Exact,
        )
        .unwrap();
    let fake_hold = b2
        .add_linear(
            vec![(x2, 1)],
            scalar::LinearRange::le(10),
            constraint::Origin::Level(lvl0_2),
        )
        .unwrap();
    let prob2 = b2.build().unwrap();
    let view0_2 = objective::View::new(lvl0_2, objective::Position::Earlier);
    assert_eq!(
        farkas::DualBoundCertificate::new(
            lvl1_2,
            number::Rational::from(-2),
            vec![(fake_hold, number::Rational::from(-1))],
            vec![(fake_hold, 2)],
            view0_2.after(),
        )
        .verify(&prob2),
        Err(farkas::FarkasError::InvalidHeldCap(fake_hold))
    );
    assert_eq!(
        farkas::FarkasCertificate::new(
            vec![(fake_hold, one)],
            vec![(fake_hold, -1)],
            view0_2.after(),
        )
        .verify(&prob2),
        Err(farkas::FarkasError::InvalidHeldCap(fake_hold))
    );
}
