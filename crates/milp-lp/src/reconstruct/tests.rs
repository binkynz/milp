//! Parity tests for deferred dual/primal verification and steered-basis fallback semantics.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use num_traits::{One as _, Signed as _, Zero as _};

use milp_core::{clock, domain};
use milp_exact::{integer, linear, number};
use milp_simplex::{
    model as simplex_model, policy as simplex_policy, session as simplex_session,
    solve as simplex_solve,
};

use crate::ExactLpRelaxation as _;
use crate::verify;

#[test]
fn deferred_duals_stay_unreduced_until_materialized() {
    let col = verify::ActiveCol {
        lower: 0,
        upper: 10,
        free_lower: verify::SideFreedom::Bounded,
        free_upper: verify::SideFreedom::Bounded,
    };
    let cols = [col, col, col];
    let terms0 = [(0_usize, 1_i64), (1_usize, 2_i64)];
    let terms1 = [(1_usize, 1_i64), (2_usize, 1_i64)];
    let rows = [
        verify::RowInfo {
            terms: &terms0,
            range: Some(domain::Range::AtLeast(1)),
            box_lower: 1,
            box_upper: 100,
            free_lower: verify::SideFreedom::Bounded,
            free_upper: verify::SideFreedom::Free,
        },
        verify::RowInfo {
            terms: &terms1,
            range: Some(domain::Range::AtMost(10)),
            box_lower: -10,
            box_upper: 10,
            free_lower: verify::SideFreedom::Free,
            free_upper: verify::SideFreedom::Bounded,
        },
    ];
    let costs_min = [5_i64, 1_i64, 0_i64];
    let col_statuses = [
        simplex_session::snapshot::Status::Lower,
        simplex_session::snapshot::Status::Basic,
        simplex_session::snapshot::Status::Lower,
    ];
    let row_statuses = [
        simplex_session::snapshot::Status::Lower,
        simplex_session::snapshot::Status::Upper,
    ];
    let col_to_basic = [u32::MAX, 0, u32::MAX];
    let nonbasic_rows = [0_u32, 1_u32];
    let ctx = verify::EvalContext {
        cols: &cols,
        rows: &rows,
        costs_min: &costs_min,
        offset_min: 0,
        col_statuses: &col_statuses,
        row_statuses: &row_statuses,
        col_to_basic: &col_to_basic,
        nonbasic_rows: &nonbasic_rows,
        need_duals: verify::NeedDuals::Yes,
    };

    // y0 = 1/2, y1 = 0 (unreduced with a >128-bit common factor).
    // A^T y = [1/2, 1, 0], rc = c - A^T y = [9/2, 0, 0].
    let common = (num_bigint::BigInt::one() << 136_u32) + 23_i64;
    let y_den = num_bigint::BigInt::from(2_i64) * &common;
    let y_nums = [common, num_bigint::BigInt::zero()];

    let deferred =
        verify::dual::verify_duals_deferred(&ctx, &y_nums, &y_den).expect("deferred duals valid");
    match &deferred {
        verify::dual::DeferredDuals::Big {
            y_nonbasic,
            rc_nums,
            y_den: raw_den,
        } => {
            assert_eq!(raw_den, &y_den);
            let &(r0, ref y0_num) = y_nonbasic.first().expect("row 0 dual present");
            assert_eq!(r0, 0);
            assert!(
                integer::gcd_bigint(y0_num, raw_den) > num_bigint::BigInt::one(),
                "y0 must remain unreduced until primal check passes"
            );
            let Some(rc0_big) = rc_nums.first().and_then(|entry| match entry {
                verify::dual::RcEntry::Scaled(v) => Some(v),
                _ => None,
            }) else {
                panic!("expected scaled rc0");
            };
            assert!(
                integer::gcd_bigint(rc0_big, raw_den) > num_bigint::BigInt::one(),
                "rc0 must remain unreduced until primal check passes"
            );
        }
        other => panic!("expected DeferredDuals::Big, got {other:?}"),
    }

    let expected = verify::verify_duals(&ctx, &y_nums, &y_den).expect("eager duals valid");
    let got = deferred.materialize(rows.len()).expect("materialize duals");
    assert_eq!(got, expected);
}

#[test]
fn steered_retry_uses_deferred_duals_without_eager_reduction() {
    let mut pb = simplex_model::builder::Builder::new();
    let b_x0 = domain::Bounds::steered(domain::Endpoint::Finite(0), domain::Endpoint::Finite(3))
        .expect("x0 bounds");
    let b_x1 = domain::Bounds::steered(domain::Endpoint::Finite(5), domain::Endpoint::Finite(10))
        .expect("x1 steering stand-in");
    let cid0 = pb
        .steered(
            b_x0,
            simplex_model::column::Steering::of(
                simplex_model::column::SideRole::Owned,
                simplex_model::column::SideRole::Owned,
            ),
        )
        .expect("add x0");
    let cid1 = pb
        .steered(
            b_x1,
            simplex_model::column::Steering::of(
                simplex_model::column::SideRole::Steering,
                simplex_model::column::SideRole::Steering,
            ),
        )
        .expect("add x1");
    let (mut ob, _) = pb
        .objective(simplex_model::term::Terms::new(vec![]).expect("empty objective terms"))
        .expect("objective");
    let one_coeff = domain::Coefficient::new(1).expect("coeff 1");
    let row_terms = simplex_model::term::Terms::new(vec![(cid0, one_coeff), (cid1, one_coeff)])
        .expect("row terms");
    let rid0 = ob.row(row_terms, domain::Range::Equal(7)).expect("add row");
    let model = Arc::new(ob.build());
    let mut sess = simplex_session::Session::new(model, simplex_policy::SimplexPolicy::default());

    let budget = simplex_solve::Budget::new(simplex_solve::Pivots::new(100));
    let _out = sess
        .solve(simplex_solve::Request::new(budget))
        .expect("solve");

    let snap = sess.basis(simplex_session::snapshot::Weights::Drop);
    // Construct target mirroring the session: x0 in [0, 3], x1 free (None, None).
    let prime_bounds = [(Some(0), Some(3)), (None, None)];
    let mirror_rows = [crate::MirrorRow {
        terms: vec![(0, 1), (1, 1)],
        range: Some(domain::Range::Equal(7)),
        scale: number::Rational::one(),
    }];
    let col_ids = [cid0, cid1];
    let row_ids = [Some(rid0)];
    let costs_min = [0_i64, 0_i64];
    let target = super::VerifyTarget {
        prime_bounds: &prime_bounds,
        rows: &mirror_rows,
        col_ids: &col_ids,
        row_ids: &row_ids,
        costs_min: &costs_min,
        need_duals: verify::NeedDuals::Yes,
    };

    assert_ne!(
        snap.status(cid1),
        Some(simplex_session::snapshot::Status::Basic),
        "steered column x1 must be nonbasic so steered-retry path is exercised"
    );
    let deferred = super::reconstruct_basis_deferred_with_limit(
        &target,
        &sess,
        &snap,
        linear::Limit::Unlimited,
        None,
    )
    .expect("steered retry should succeed");
    let verify::PrimalCheck::Scaled {
        primal_nums,
        common_den,
        ..
    } = deferred.primal.into_scaled().expect("into_scaled")
    else {
        panic!("expected scaled primal");
    };
    assert_eq!(primal_nums.len(), 2);
    assert!(common_den.is_positive());
    // Steered x1 = 5 forces x0 = 2 (unsteered x1 = 0 would give x0 = 7 > 3).
    assert_eq!(
        num_rational::BigRational::new(primal_nums.first().cloned().unwrap(), common_den.clone()),
        num_rational::BigRational::from_integer(num_bigint::BigInt::from(2_i64))
    );
    assert_eq!(
        num_rational::BigRational::new(primal_nums.get(1).cloned().unwrap(), common_den),
        num_rational::BigRational::from_integer(num_bigint::BigInt::from(5_i64))
    );
    assert!(matches!(
        deferred.duals,
        verify::dual::DeferredDuals::Small { .. }
    ));

    // Tighten row range so steered retry ALSO fails (act = 7 != 10).
    let tight_rows = [crate::MirrorRow {
        terms: vec![(0, 1), (1, 1)],
        range: Some(domain::Range::Equal(10)),
        scale: number::Rational::one(),
    }];
    let tight_target = super::VerifyTarget {
        rows: &tight_rows,
        ..target
    };
    assert!(
        super::reconstruct_basis_deferred_with_limit(
            &tight_target,
            &sess,
            &snap,
            linear::Limit::Unlimited,
            None,
        )
        .is_none()
    );
}

#[test]
fn lp_solve_scaled_maximize_and_minimize_match_exact_solutions() {
    let x = crate::Var::from_slot(0);
    let y = crate::Var::from_slot(1);
    let var_bounds = [
        (
            Some(number::Rational::new(-1, 3).unwrap()),
            Some(number::Rational::new(5, 2).unwrap()),
        ),
        (
            Some(number::Rational::zero()),
            Some(number::Rational::new(7, 4).unwrap()),
        ),
    ];
    let rows = [
        (
            vec![
                (x, number::Rational::new(2, 5).unwrap()),
                (y, number::Rational::new(3, 7).unwrap()),
            ],
            Some(number::Rational::new(1, 5).unwrap()),
            Some(number::Rational::new(6, 5).unwrap()),
        ),
        (
            vec![
                (x, number::Rational::new(1, 2).unwrap()),
                (y, number::Rational::new(-1, 3).unwrap()),
            ],
            None,
            Some(number::Rational::new(4, 3).unwrap()),
        ),
    ];
    let obj_terms = [
        (x, number::Rational::new(3, 4).unwrap()),
        (y, number::Rational::new(-5, 6).unwrap()),
    ];
    let obj_const = number::Rational::new(7, 11).unwrap();

    for sense in [crate::LpSense::Minimize, crate::LpSense::Maximize] {
        let mut sess = crate::ExactLpSession::from_rational(
            &var_bounds,
            &rows,
            sense,
            &obj_terms,
            &obj_const,
            simplex_policy::SimplexPolicy::default(),
        )
        .expect("build session");

        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let sol = sess
            .solve(&crate::LpOptions::default(), &mut clk)
            .expect("solve");
        assert_eq!(sol.status(), crate::Status::Optimal);
        let obj = sol.objective().expect("objective");
        let primals = sol.primals();
        let px = primals.first().expect("x");
        let py = primals.get(1).expect("y");
        let expected_obj = px * &number::Rational::new(3, 4).unwrap()
            + py * &number::Rational::new(-5, 6).unwrap()
            + obj_const.clone();
        assert_eq!(obj, &expected_obj);
        assert_eq!(sol.duals().len(), 2);
        assert_eq!(sol.reduced_costs().len(), 2);
        for val in primals
            .iter()
            .chain(sol.duals())
            .chain(sol.reduced_costs())
            .chain(std::iter::once(obj))
        {
            let big = val.to_big_rational();
            assert_eq!(
                integer::gcd_bigint(big.numer(), big.denom()),
                num_bigint::BigInt::one(),
                "rational must be in lowest terms"
            );
            assert!(big.denom() > &num_bigint::BigInt::zero());
        }
    }
}
