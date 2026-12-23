//! Tests that a session answers LPs whose violations a feasibility tolerance hides.

use milp_core::clock;
use milp_exact::number;
use milp_simplex::policy as simplex_policy;

use crate::ExactLpRelaxation as _;

type Range = (Option<i128>, Option<i128>);

fn session(
    columns: &[Range],
    rows: &[(&[i128], Range)],
    costs: &[i128],
) -> crate::session::ExactLpSession {
    let terms = |values: &[i128]| -> Vec<(crate::Var, number::Rational)> {
        (0..)
            .zip(values)
            .filter(|(_, value)| **value != 0)
            .map(|(slot, &value)| (crate::Var::from_slot(slot), number::Rational::from(value)))
            .collect()
    };
    let range = |(lower, upper): Range| {
        (
            lower.map(number::Rational::from),
            upper.map(number::Rational::from),
        )
    };
    let columns: Vec<_> = columns.iter().map(|&bounds| range(bounds)).collect();
    let rows: Vec<_> = rows
        .iter()
        .map(|&(values, bounds)| {
            let (lower, upper) = range(bounds);
            (terms(values), lower, upper)
        })
        .collect();
    crate::session::ExactLpSession::from_rational(
        &columns,
        &rows,
        crate::LpSense::Minimize,
        &terms(costs),
        &number::Rational::from(0),
        simplex_policy::SimplexPolicy::default(),
    )
    .unwrap()
}

fn status(session: &mut crate::session::ExactLpSession, method: crate::LpMethod) -> crate::Status {
    let mut options = crate::LpOptions::new();
    options.method = method;
    options.presolve = crate::LpPresolve::Off;
    let mut clock = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    session.solve(&options, &mut clock).unwrap().status()
}

const METHODS: [crate::LpMethod; 3] = [
    crate::LpMethod::Dual,
    crate::LpMethod::Primal,
    crate::LpMethod::Auto,
];

#[test]
fn a_session_is_sharp_where_the_policy_alone_is_not() {
    assert_eq!(
        simplex_policy::SimplexPolicy::default().sharpness,
        simplex_policy::Sharpness::Off
    );
    let session = session(&[(Some(0), Some(1))], &[], &[1]);
    for policy in [*session.policy(), session.inner_session().policy()] {
        assert_eq!(policy.sharpness, simplex_policy::Sharpness::On);
    }
}

// The second row leaves x0 = 7348, which the first is 248 away from in 3e11.
#[test]
fn a_row_missed_within_the_tolerance_is_infeasible() {
    for method in METHODS {
        let mut session = session(
            &[(Some(7_348), Some(7_352))],
            &[
                (
                    &[-45_078_531],
                    (Some(-331_237_046_118), Some(-331_237_046_036)),
                ),
                (&[8], (Some(58_784), Some(58_784))),
            ],
            &[0],
        );
        assert_eq!(status(&mut session, method), crate::Status::Infeasible);
    }
}

// 6 x0 = -4 and 2 x0 in [0, 1] exclude each other, while x1 falls without end.
#[test]
fn an_infeasible_lp_on_a_ray_is_infeasible() {
    for method in METHODS {
        let mut session = session(
            &[(None, None), (None, Some(-3))],
            &[
                (&[6, 0], (Some(-4), Some(-4))),
                (&[2, 0], (Some(0), Some(1))),
                (&[0, 2], (None, Some(-2))),
                (&[-1, -5], (Some(2), None)),
            ],
            &[3, 3],
        );
        assert_eq!(status(&mut session, method), crate::Status::Infeasible);
    }
}
