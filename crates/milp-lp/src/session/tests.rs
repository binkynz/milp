#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use milp_core::{clock, exec};
use milp_exact::number;
use milp_simplex::policy as simplex_policy;

use crate::ExactLpRelaxation as _;

mod execution;
mod reporting;
mod sharpness;

fn rat(n: i128, d: i128) -> number::Rational {
    number::Rational::new(n, d).expect("valid rational")
}

#[test]
fn session_replace_objective_and_incremental_restore_preserve_warm_model() {
    let x = crate::Var::from_slot(0);
    let y = crate::Var::from_slot(1);
    let mut sess = super::ExactLpSession::from_rational(
        &[
            (Some(rat(0, 1)), Some(rat(4, 1))),
            (Some(rat(0, 1)), Some(rat(4, 1))),
        ],
        &[(vec![(x, rat(1, 1)), (y, rat(1, 1))], None, Some(rat(5, 1)))],
        crate::LpSense::Maximize,
        &[(x, rat(1, 1)), (y, rat(2, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("session");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    let s1 = sess.solve(&crate::LpOptions::new(), &mut clk).expect("s1");
    assert_eq!(s1.status(), crate::Status::Optimal);
    assert_eq!(s1.objective(), Some(&rat(9, 1)));

    sess.replace_objective(
        crate::LpSense::Maximize,
        &[(x, rat(3, 1)), (y, rat(1, 1))],
        &rat(1, 1),
    )
    .expect("replace obj");
    let s2 = sess.solve(&crate::LpOptions::new(), &mut clk).expect("s2");
    assert_eq!(s2.status(), crate::Status::Optimal);
    assert_eq!(s2.objective(), Some(&rat(14, 1)));

    let mark = sess.mark();
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Upper, &rat(2, 1))
            .expect("tighten"),
        crate::Tightened::Applied
    );
    let s3 = sess.solve(&crate::LpOptions::new(), &mut clk).expect("s3");
    assert_eq!(s3.objective(), Some(&rat(10, 1)));
    sess.restore(mark).expect("restore");
    let s4 = sess.solve(&crate::LpOptions::new(), &mut clk).expect("s4");
    assert_eq!(s4.objective(), Some(&rat(14, 1)));
}

#[test]
fn session_rejects_empty_bounds_and_unreachable_row() {
    let x = crate::Var::from_slot(0);
    assert!(
        super::ExactLpSession::from_rational(
            &[(Some(rat(5, 1)), Some(rat(2, 1)))],
            &[],
            crate::LpSense::Minimize,
            &[],
            &rat(0, 1),
            simplex_policy::SimplexPolicy::default(),
        )
        .is_err()
    );

    let mut sess = super::ExactLpSession::from_rational(
        &[(Some(rat(0, 1)), Some(rat(2, 1)))],
        &[],
        crate::LpSense::Minimize,
        &[(x, rat(1, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("session");
    assert!(sess.add_rational_row(&[], Some(rat(1, 1)), None).is_err());
}

#[test]
fn restore_across_rescaling_preserves_appended_rows_and_replaced_objective() {
    let x = crate::Var::from_slot(0);
    let y = crate::Var::from_slot(1);
    let mut sess = super::ExactLpSession::from_rational(
        &[
            (Some(rat(0, 1)), Some(rat(4, 1))),
            (Some(rat(0, 1)), Some(rat(4, 1))),
        ],
        &[(vec![(x, rat(1, 1)), (y, rat(1, 1))], None, Some(rat(5, 1)))],
        crate::LpSense::Minimize,
        &[(x, rat(1, 1)), (y, rat(1, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("session");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    let m1 = sess.mark();
    // Fractional tightenings trigger two column rescalings on `x` (scale 1 -> 3 -> 6).
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Lower, &rat(1, 3))
            .expect("lo 1/3"),
        crate::Tightened::Applied
    );
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Lower, &rat(1, 2))
            .expect("lo 1/2"),
        crate::Tightened::Applied
    );
    // Global non-trailed mutations after rescaling.
    sess.add_rational_row(&[(x, rat(1, 1)), (y, rat(1, 1))], None, Some(rat(3, 1)))
        .expect("append global cut");
    sess.replace_objective(
        crate::LpSense::Maximize,
        &[(x, rat(2, 1)), (y, rat(1, 1))],
        &rat(5, 1),
    )
    .expect("replace objective");
    assert_eq!(sess.num_rows(), 2);

    // Restore across both rescalings: `x` lower bound reverts to 0, while cut row and new obj persist.
    sess.restore(m1).expect("restore m1");
    assert_eq!(sess.num_rows(), 2);
    assert_eq!(
        sess.bounds(x),
        Some(crate::scale::EndpointPair {
            lower: Some(rat(0, 1)),
            upper: Some(rat(4, 1)),
        })
    );

    let sol = sess
        .solve(&crate::LpOptions::new(), &mut clk)
        .expect("solve");
    assert_eq!(sol.status(), crate::Status::Optimal);
    // Max 2x + y + 5 subject to x + y <= 3, 0 <= x, y <= 4 -> x = 3, y = 0, obj = 11.
    assert_eq!(sol.primal(x), Some(&rat(3, 1)));
    assert_eq!(sol.primal(y), Some(&rat(0, 1)));
    assert_eq!(sol.objective(), Some(&rat(11, 1)));
}

#[test]
fn restore_rejects_stale_mark_from_dead_rescaled_branch() {
    let x = crate::Var::from_slot(0);
    let mut sess = super::ExactLpSession::from_rational(
        &[(Some(rat(0, 1)), Some(rat(4, 1)))],
        &[],
        crate::LpSense::Minimize,
        &[(x, rat(1, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("session");

    let m1 = sess.mark();
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Lower, &rat(1, 3))
            .expect("rescale 1/3"),
        crate::Tightened::Applied
    );
    let m2 = sess.mark();
    sess.restore(m1).expect("restore m1");
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Lower, &rat(1, 5))
            .expect("rescale 1/5"),
        crate::Tightened::Applied
    );
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Lower, &rat(2, 7))
            .expect("rescale 2/7"),
        crate::Tightened::Applied
    );
    assert_eq!(
        sess.restore(m2),
        Err(crate::LpError::StaleMark),
        "mark from undone rescaled branch must be rejected as stale"
    );

    // Mixed in-place -> restore -> rescale branch must also invalidate the old mark.
    sess.restore(m1).expect("restore m1 again");
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Lower, &rat(1, 1))
            .expect("in-place 1"),
        crate::Tightened::Applied
    );
    let m_inplace = sess.mark();
    sess.restore(m1).expect("restore m1 before rescale");
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Lower, &rat(1, 3))
            .expect("rescale 1/3 again"),
        crate::Tightened::Applied
    );
    assert_eq!(
        sess.restore(m_inplace),
        Err(crate::LpError::StaleMark),
        "in-place mark from undone branch must be rejected after rescaled regrowth"
    );
}

#[test]
fn recession_settle_with_pivots_reports_executed_simplex_pivots() {
    let x = crate::Var::from_slot(0);
    let y = crate::Var::from_slot(1);
    let bounded_sess = super::ExactLpSession::from_rational(
        &[(None, None), (None, None)],
        &[
            (vec![(x, rat(3, 1)), (y, rat(1, 1))], Some(rat(5, 1)), None),
            (vec![(x, rat(1, 1)), (y, rat(2, 1))], Some(rat(4, 1)), None),
        ],
        crate::LpSense::Minimize,
        &[(x, rat(1, 1)), (y, rat(1, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("bounded free session");
    let mirror = bounded_sess.mirror().as_view();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let (verdict, pivots) = crate::recession::settle_with_pivots(
        &mirror,
        (
            simplex_policy::SimplexPolicy::default(),
            &exec::Execution::Inline,
        ),
        milp_simplex::solve::Budget::new(milp_simplex::solve::Pivots::new(1000)),
        None,
        &mut clk,
    )
    .expect("bounded free recession settle");
    assert_eq!(verdict, crate::recession::RecessionVerdict::Bounded);
    assert!(
        pivots > 0,
        "recession LP solve must report its executed simplex pivots"
    );
}

#[test]
fn from_problem_indexes_rescale_objectives_by_objective_slot() {
    use milp_core::problem;

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    // Case 1: unused ObjectiveId(0) + active Maximize ObjectiveId(1) with sigma != 1 and constant != 0.
    let mut b = problem::builder::Builder::new();
    let x = b.add_continuous(0_i64, 4_i64).expect("col");
    let _unused = b.objective(vec![(x, 1)]).expect("unused obj");
    let _lvl = b
        .add_level(
            problem::objective::Sense::Maximize,
            vec![(x, rat(1, 2))],
            rat(7, 2),
            problem::objective::HoldRule::Exact,
        )
        .expect("level");
    let prob = b.build().expect("build");
    let (_, lvl0) = prob.objectives().levels().next().expect("lvl0");
    assert_eq!(lvl0.objective().slot(), 1);
    let mut sess =
        super::ExactLpSession::from_problem(&prob, simplex_policy::SimplexPolicy::default())
            .expect("from_problem");
    let sol = sess
        .solve(&crate::LpOptions::new(), &mut clk)
        .expect("solve");
    assert_eq!(sol.status(), crate::Status::Optimal);
    // max (1/2)x + 7/2 on [0, 4] = 2 + 7/2 = 11/2.
    assert_eq!(sol.objective(), Some(&rat(11, 2)));

    // Case 2: unused ObjectiveId(0) + rescaled PendingLevel::Raw on ObjectiveId(1) with non-zero offset.
    let mut b_raw = problem::builder::Builder::new();
    let y = b_raw
        .add_continuous(rat(0, 1), rat(3, 2))
        .expect("scaled col");
    let _unused_raw = b_raw.objective(vec![(y, 1)]).expect("unused raw obj");
    let obj1 = b_raw.objective(vec![(y, 2)]).expect("active raw obj");
    assert_eq!(obj1.slot(), 1);
    b_raw
        .level(problem::objective::Level::new(
            obj1,
            11,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Last,
        ))
        .expect("raw level");
    let prob_raw = b_raw.build().expect("build raw");
    let (_, lvl0_raw) = prob_raw.objectives().levels().next().expect("lvl0 raw");
    assert_eq!(lvl0_raw.offset(), 0);
    let mut sess_raw =
        super::ExactLpSession::from_problem(&prob_raw, simplex_policy::SimplexPolicy::default())
            .expect("from_problem raw");
    let sol_raw = sess_raw
        .solve(&crate::LpOptions::new(), &mut clk)
        .expect("solve raw");
    assert_eq!(sol_raw.status(), crate::Status::Optimal);
    // min 2 * y_scaled + 11 for y_scaled in [0, 3] = 11.
    assert_eq!(sol_raw.objective(), Some(&rat(11, 1)));
}

fn scale_raw_for_test(raw_model: &milp_core::raw::RawModel) -> milp_core::scale::ScaledSpec {
    milp_core::scale::ExactScaler::exact()
        .scale(raw_model, None)
        .expect("scale raw model")
}

fn dec(v: i64) -> milp_exact::decimal::Decimal {
    milp_exact::decimal::Decimal::integer(v)
}

fn coeff(v: i64) -> milp_core::domain::Coefficient {
    milp_core::domain::Coefficient::try_from(v).expect("valid coeff")
}

fn raw_model_to_rational_session(
    spec: &milp_core::scale::ScaledSpec,
    policy: simplex_policy::SimplexPolicy,
) -> super::ExactLpSession {
    let var_bounds: Vec<(Option<number::Rational>, Option<number::Rational>)> = spec
        .columns
        .iter()
        .map(|col| {
            (
                col.lower_side
                    .finite()
                    .map(|v| number::Rational::from(i128::from(v))),
                col.upper_side
                    .finite()
                    .map(|v| number::Rational::from(i128::from(v))),
            )
        })
        .collect();
    let rows: Vec<super::RationalRowSpec> = spec
        .rows
        .iter()
        .map(|row| {
            let terms = row
                .terms
                .iter()
                .map(|&(idx, c)| {
                    (
                        crate::Var::from_slot(u32::try_from(idx).expect("slot")),
                        number::Rational::from(i128::from(c.get())),
                    )
                })
                .collect();
            let (lo, hi) = row.range.bounds();
            (
                terms,
                lo.map(|v| number::Rational::from(i128::from(v))),
                hi.map(|v| number::Rational::from(i128::from(v))),
            )
        })
        .collect();
    let obj_terms: Vec<(crate::Var, number::Rational)> = spec
        .objectives
        .first()
        .map(|obj| {
            obj.terms
                .iter()
                .map(|&(idx, c)| {
                    (
                        crate::Var::from_slot(u32::try_from(idx).expect("slot")),
                        number::Rational::from(i128::from(c.get())),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    super::ExactLpSession::from_rational(
        &var_bounds,
        &rows,
        crate::LpSense::Minimize,
        &obj_terms,
        &rat(0, 1),
        policy,
    )
    .expect("from_rational")
}

#[test]
fn from_scaled_spec_validation_rejects_bad_inputs_and_accepts_empty_feasible_row() {
    use milp_core::{domain, raw};

    let policy = simplex_policy::SimplexPolicy::default();
    let base_model = raw::RawModel::new(
        "base",
        vec![
            raw::RawColumn::new(
                "x",
                raw::RawVarKind::Continuous,
                raw::RawBounds::new(Some(dec(0)), Some(dec(5))),
            ),
            raw::RawColumn::new(
                "y",
                raw::RawVarKind::Continuous,
                raw::RawBounds::new(Some(dec(0)), Some(dec(5))),
            ),
        ],
        vec![raw::RawRow::at_most(
            "r0",
            vec![(0, dec(1)), (1, dec(1))],
            dec(4),
        )],
        vec![raw::RawObjective::minimize(
            "obj",
            vec![(0, dec(2)), (1, dec(4))],
        )],
    )
    .expect("base model");
    let base_spec = scale_raw_for_test(&base_model);

    // 1. Empty feasible row is accepted and preserves row count.
    let mut empty_ok = base_spec.clone();
    let mut empty_row = base_spec.rows.first().expect("row 0").clone();
    empty_row.terms.clear();
    empty_row.range = domain::Range::between(-2, 3).expect("range");
    empty_ok.rows.push(empty_row);
    let mut sess_ok =
        super::ExactLpSession::from_scaled_spec(&empty_ok, policy).expect("empty feasible row");
    assert_eq!(sess_ok.num_rows(), 2);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let sol = sess_ok
        .solve(&crate::LpOptions::new(), &mut clk)
        .expect("solve");
    assert_eq!(sol.status(), crate::Status::Optimal);
    assert_eq!(sol.objective(), Some(&rat(0, 1)));

    // 2. Empty infeasible rows return Err(UnreachableRow).
    for bad_range in [
        domain::Range::AtLeast(1),
        domain::Range::AtMost(-1),
        domain::Range::Equal(2),
        domain::Range::between(1, 3).expect("range"),
    ] {
        let mut empty_bad = base_spec.clone();
        let row0 = empty_bad.rows.first_mut().expect("row 0");
        row0.terms.clear();
        row0.range = bad_range;
        assert_eq!(
            super::ExactLpSession::from_scaled_spec(&empty_bad, policy).unwrap_err(),
            crate::LpError::UnreachableRow,
            "expected UnreachableRow for {bad_range:?}"
        );
    }

    // 3. Out-of-range column index returns Err(UnknownVar) in row and objective.
    let mut oor_row = base_spec.clone();
    oor_row
        .rows
        .first_mut()
        .expect("row 0")
        .terms
        .push((2, coeff(1)));
    assert_eq!(
        super::ExactLpSession::from_scaled_spec(&oor_row, policy).unwrap_err(),
        crate::LpError::UnknownVar(crate::Var::from_slot(2))
    );
    let mut oor_obj = base_spec.clone();
    oor_obj
        .objectives
        .first_mut()
        .expect("obj 0")
        .terms
        .push((5, coeff(1)));
    assert_eq!(
        super::ExactLpSession::from_scaled_spec(&oor_obj, policy).unwrap_err(),
        crate::LpError::UnknownVar(crate::Var::from_slot(5))
    );

    // 4. Duplicate column index is rejected in both row and objective (sorted and unsorted).
    let mut dup_row_sorted = base_spec.clone();
    dup_row_sorted.rows.first_mut().expect("row 0").terms = vec![(0, coeff(1)), (0, coeff(2))];
    assert!(super::ExactLpSession::from_scaled_spec(&dup_row_sorted, policy).is_err());

    let mut dup_row_unsorted = base_spec.clone();
    dup_row_unsorted.rows.first_mut().expect("row 0").terms =
        vec![(1, coeff(1)), (0, coeff(1)), (1, coeff(2))];
    assert!(super::ExactLpSession::from_scaled_spec(&dup_row_unsorted, policy).is_err());

    let mut dup_obj = base_spec.clone();
    dup_obj.objectives.first_mut().expect("obj 0").terms =
        vec![(1, coeff(2)), (0, coeff(2)), (1, coeff(4))];
    assert!(super::ExactLpSession::from_scaled_spec(&dup_obj, policy).is_err());

    // 5. Multiple objectives rejected with Err(NotPureLp).
    let mut multi_obj = base_spec;
    let extra = multi_obj.objectives.first().expect("obj 0").clone();
    multi_obj.objectives.push(extra);
    assert!(matches!(
        super::ExactLpSession::from_scaled_spec(&multi_obj, policy),
        Err(crate::LpError::NotPureLp { .. })
    ));
}

#[test]
fn from_scaled_spec_matches_from_rational_on_ranged_free_fixed_and_non_unit_gcd() {
    use milp_core::raw;

    let policy = simplex_policy::SimplexPolicy::default();

    // Optimal: ranged row, free column, fixed column, non-unit GCD objective (gcd = 3).
    let opt_model = raw::RawModel::new(
        "opt",
        vec![
            raw::RawColumn::new(
                "x_free",
                raw::RawVarKind::Continuous,
                raw::RawBounds::free(),
            ),
            raw::RawColumn::new(
                "y_fixed",
                raw::RawVarKind::Continuous,
                raw::RawBounds::fixed(dec(2)),
            ),
            raw::RawColumn::new(
                "z_nonneg",
                raw::RawVarKind::Continuous,
                raw::RawBounds::nonnegative(),
            ),
        ],
        vec![
            raw::RawRow::between("r_range", vec![(0, dec(1)), (1, dec(1))], dec(1), dec(5))
                .expect("range"),
            raw::RawRow::at_least("r_ge", vec![(0, dec(2)), (2, dec(1))], dec(3)),
        ],
        vec![raw::RawObjective::minimize(
            "obj",
            vec![(0, dec(6)), (1, dec(9)), (2, dec(12))],
        )],
    )
    .expect("opt model");
    let opt_spec = scale_raw_for_test(&opt_model);
    let mut s_spec = super::ExactLpSession::from_scaled_spec(&opt_spec, policy).expect("spec");
    let mut s_rat = raw_model_to_rational_session(&opt_spec, policy);
    let mut c1 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut c2 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let r_spec = s_spec
        .solve(&crate::LpOptions::new(), &mut c1)
        .expect("sol spec");
    let r_rat = s_rat
        .solve(&crate::LpOptions::new(), &mut c2)
        .expect("sol rat");
    assert_eq!(r_spec.status(), crate::Status::Optimal);
    assert_eq!(r_spec.status(), r_rat.status());
    assert_eq!(r_spec.primals(), r_rat.primals());
    assert_eq!(r_spec.objective(), r_rat.objective());
    // x_free = 3/2, y_fixed = 2, z_nonneg = 0 -> 6*(3/2) + 9*2 + 12*0 = 27
    assert_eq!(r_spec.objective(), Some(&rat(27, 1)));
    assert_eq!(s_spec.mirror().objective().rescale.sigma(), &rat(1, 3));

    // Infeasible: ranged row + fixed column contradiction, parity on status & farkas.
    let inf_model = raw::RawModel::new(
        "inf",
        vec![
            raw::RawColumn::new(
                "x",
                raw::RawVarKind::Continuous,
                raw::RawBounds::new(Some(dec(0)), Some(dec(10))),
            ),
            raw::RawColumn::new(
                "y",
                raw::RawVarKind::Continuous,
                raw::RawBounds::fixed(dec(1)),
            ),
            raw::RawColumn::new(
                "z",
                raw::RawVarKind::Continuous,
                raw::RawBounds::new(Some(dec(0)), Some(dec(10))),
            ),
        ],
        vec![
            raw::RawRow::between("r1", vec![(0, dec(1)), (2, dec(1))], dec(1), dec(3)).expect("r1"),
            raw::RawRow::at_least("r2", vec![(0, dec(1)), (1, dec(1)), (2, dec(1))], dec(5)),
        ],
        vec![raw::RawObjective::minimize(
            "obj",
            vec![(0, dec(6)), (1, dec(12)), (2, dec(18))],
        )],
    )
    .expect("inf model");
    let inf_spec = scale_raw_for_test(&inf_model);
    let mut s_inf_spec =
        super::ExactLpSession::from_scaled_spec(&inf_spec, policy).expect("inf spec");
    let mut s_inf_rat = raw_model_to_rational_session(&inf_spec, policy);
    let mut c3 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut c4 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let r_inf_spec = s_inf_spec
        .solve(&crate::LpOptions::new(), &mut c3)
        .expect("sol inf spec");
    let r_inf_rat = s_inf_rat
        .solve(&crate::LpOptions::new(), &mut c4)
        .expect("sol inf rat");
    assert_eq!(r_inf_spec.status(), crate::Status::Infeasible);
    assert_eq!(r_inf_spec.status(), r_inf_rat.status());
    assert_eq!(r_inf_spec.farkas(), r_inf_rat.farkas());

    // Unbounded: free column + non-unit GCD objective, parity on status & ray.
    let unb_model = raw::RawModel::new(
        "unb",
        vec![
            raw::RawColumn::new(
                "x_free",
                raw::RawVarKind::Continuous,
                raw::RawBounds::free(),
            ),
            raw::RawColumn::new(
                "y",
                raw::RawVarKind::Continuous,
                raw::RawBounds::fixed(dec(1)),
            ),
        ],
        vec![raw::RawRow::at_least(
            "r1",
            vec![(0, dec(1)), (1, dec(1))],
            dec(0),
        )],
        vec![raw::RawObjective::minimize(
            "obj",
            vec![(0, dec(-6)), (1, dec(9))],
        )],
    )
    .expect("unb model");
    let unb_spec = scale_raw_for_test(&unb_model);
    let mut s_unb_spec =
        super::ExactLpSession::from_scaled_spec(&unb_spec, policy).expect("unb spec");
    let mut s_unb_rat = raw_model_to_rational_session(&unb_spec, policy);
    let mut c5 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut c6 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let r_unb_spec = s_unb_spec
        .solve(&crate::LpOptions::new(), &mut c5)
        .expect("sol unb spec");
    let r_unb_rat = s_unb_rat
        .solve(&crate::LpOptions::new(), &mut c6)
        .expect("sol unb rat");
    assert_eq!(r_unb_spec.status(), crate::Status::Unbounded);
    assert_eq!(r_unb_spec.status(), r_unb_rat.status());
    assert_eq!(r_unb_spec.ray(), r_unb_rat.ray());
}

#[test]
fn a_solve_configures_the_policy_and_the_session_alike_and_keeps_the_seed_on_zero() {
    let x = crate::Var::from_slot(0);
    let mut sess = super::ExactLpSession::from_rational(
        &[(Some(rat(0, 1)), Some(rat(4, 1)))],
        &[(vec![(x, rat(2, 1))], None, Some(rat(5, 1)))],
        crate::LpSense::Maximize,
        &[(x, rat(1, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("session");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    for (method, scaling, seed, held) in [
        (crate::LpMethod::Primal, crate::LpScaling::None, 9, 9),
        (crate::LpMethod::Dual, crate::LpScaling::Equilibrated, 0, 9),
    ] {
        let mut opts = crate::LpOptions::new();
        opts.method = method;
        opts.scaling = scaling;
        opts.seed = seed;
        let solved = sess.solve(&opts, &mut clk).expect("solve");
        assert_eq!(solved.objective(), Some(&rat(5, 2)));

        for policy in [*sess.policy(), sess.inner_session().policy()] {
            assert_eq!(policy.dispatch.method, method.to_simplex());
            assert_eq!(policy.scaling.mode, scaling.to_simplex());
            assert_eq!(policy.perturbation.seed, held);
        }
    }
}

#[test]
fn from_parts_rejects_mismatched_col_scales() {
    let err = crate::ExactLpSession::from_parts(
        vec![(Some(0), Some(1)), (Some(0), Some(1))],
        Vec::new(),
        crate::MirrorObjective {
            sense: crate::LpSense::Minimize,
            terms: Vec::new(),
            rescale: milp_core::scale::ObjectiveRescale::new(
                milp_core::raw::RawSense::Minimize,
                number::Rational::one(),
                number::Rational::zero(),
            ),
        },
        vec![number::Rational::one()],
        simplex_policy::SimplexPolicy::default(),
    )
    .expect_err("mismatched col_scales must fail loudly");
    assert!(matches!(err, crate::LpError::Simplex { .. }));
}

// A continuous `x` followed by one `[0, inf)` slack, with one scale per entry of `scales` and, in
// scaled units, one row `x + slack` per entry of `rows`.
fn problem_with_trailing_slack(
    scales: Vec<number::Rational>,
    slack_cost: i64,
    rows: &[milp_core::domain::Range],
) -> milp_core::problem::Problem {
    use milp_core::problem::{builder, column, constraint, objective};

    let side = column::Side::Finite;
    let mut b = builder::Builder::new();
    let x = b
        .sided(
            column::Column::sided(side(0), side(100), column::Integrality::Continuous)
                .expect("x box"),
        )
        .expect("x");
    let slack = b
        .sided(
            column::Column::sided(side(0), column::Side::Free, column::Integrality::Continuous)
                .expect("slack box"),
        )
        .expect("slack");
    for &range in rows {
        b.add_linear_domain(
            vec![(x, 1), (slack, 1)],
            range,
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
    }
    let mut costs = vec![(x, -1)];
    costs.extend((slack_cost != 0).then_some((slack, slack_cost)));
    let obj = b.objective(costs).expect("objective");
    b.level(objective::Level::new(
        obj,
        0,
        None,
        objective::HoldRule::Exact,
        None,
        objective::Position::Last,
    ))
    .expect("level");
    let objectives = vec![milp_core::scale::ObjectiveRescale::new(
        milp_core::raw::RawSense::Minimize,
        number::Rational::one(),
        number::Rational::zero(),
    )];

    b.build()
        .expect("build")
        .with_rescale(milp_core::scale::Rescale::new(scales, objectives))
}

#[test]
fn from_problem_gives_trailing_synthetic_columns_unit_scale() {
    let prob =
        problem_with_trailing_slack(vec![rat(2, 1)], 0, &[milp_core::domain::Range::Equal(7)]);
    let mut sess =
        super::ExactLpSession::from_problem(&prob, simplex_policy::SimplexPolicy::default())
            .expect("synthetic column accepted");
    let sol = sess
        .solve(
            &crate::LpOptions::new(),
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .expect("solve");
    assert_eq!(sol.status(), crate::Status::Optimal);
    // x_scaled = 2 * x = 7, and the slack is reported as it stands.
    assert_eq!(sol.primals(), [rat(7, 2), rat(0, 1)]);
}

#[test]
fn from_problem_rejects_rescale_maps_that_do_not_fit() {
    let one = number::Rational::one;
    let equal = [milp_core::domain::Range::Equal(7)];
    let too_many = problem_with_trailing_slack(vec![one(), one(), one()], 0, &equal);
    let costly_leftover = problem_with_trailing_slack(vec![one()], 1, &equal);
    let boxed_leftover = problem_with_trailing_slack(Vec::new(), 0, &equal);
    for prob in [too_many, costly_leftover, boxed_leftover] {
        let err =
            super::ExactLpSession::from_problem(&prob, simplex_policy::SimplexPolicy::default())
                .expect_err("misfit rescale map must fail loudly");
        assert!(matches!(err, crate::LpError::NotPureLp { .. }), "{err:?}");
    }
}

#[test]
fn trailing_slack_outside_exactly_one_equality_is_rejected_by_solve_and_check_alike() {
    let one = number::Rational::one;
    let equal = milp_core::domain::Range::Equal(7);
    let ranged = milp_core::domain::Range::between(0, 9).expect("range");
    for (label, rows) in [
        ("no row", &[][..]),
        ("two equalities", &[equal, equal]),
        ("equality then inequality", &[equal, ranged]),
        ("inequality then equality", &[ranged, equal]),
        ("inequality alone", &[ranged]),
    ] {
        let prob = problem_with_trailing_slack(vec![one()], 0, rows);
        let err = super::problem_col_scales(&prob).expect_err(label);
        assert!(
            matches!(err, crate::LpError::NotPureLp { .. }),
            "{label}: {err:?}"
        );
        let extended = milp_core::check::extend_scaled_point(&prob, vec![one()]);
        assert!(
            matches!(
                extended,
                Err(milp_core::check::Violation::LengthMismatch {
                    expected: 2,
                    actual: 1
                })
            ),
            "{label}: {extended:?}"
        );
    }
}
