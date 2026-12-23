//! Reported duals, reduced costs, and infeasibility proofs hold for the declared model.

use num_traits::{Signed as _, Zero as _};
use proptest::prelude::*;

use milp_core::clock;
use milp_exact::number;
use milp_lp::ExactLpRelaxation as _;
use milp_simplex::policy as simplex_policy;

type Big = num_rational::BigRational;
type Sides = (Option<Big>, Option<Big>);

/// One declared LP, kept apart from the session so checks never read solver state.
#[derive(Clone, Debug)]
struct Declared {
    sense: milp_lp::LpSense,
    cols: Vec<Sides>,
    rows: Vec<(Vec<(usize, Big)>, Sides)>,
    costs: Vec<Big>,
}

fn rat(n: i64, d: i64) -> Big {
    Big::new(n.into(), d.into())
}

fn int(n: i64) -> Big {
    rat(n, 1)
}

fn within(lower: i64, upper: i64) -> Sides {
    (Some(int(lower)), Some(int(upper)))
}

fn at_most(upper: i64) -> Sides {
    (None, Some(int(upper)))
}

fn at_least(lower: i64) -> Sides {
    (Some(int(lower)), None)
}

fn row(terms: &[(usize, i64)], sides: Sides) -> (Vec<(usize, Big)>, Sides) {
    (terms.iter().map(|&(j, a)| (j, int(a))).collect(), sides)
}

fn main_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
}

fn var(j: usize) -> milp_lp::Var {
    milp_lp::Var::from_slot(u32::try_from(j).unwrap_or(u32::MAX))
}

fn dot(terms: &[(usize, Big)], values: &[Big]) -> Big {
    terms
        .iter()
        .filter_map(|(j, a)| Some(a * values.get(*j)?))
        .sum()
}

// `values -= multiplier * terms`.
fn subtract(values: &mut [Big], terms: &[(usize, Big)], multiplier: &Big) {
    for (j, a) in terms {
        if let Some(value) = values.get_mut(*j) {
            *value -= a * multiplier;
        }
    }
}

fn number(value: &Big) -> number::Rational {
    number::Rational::from_big(value.clone())
}

fn bigs(values: &[number::Rational]) -> Vec<Big> {
    values
        .iter()
        .map(number::Rational::to_big_rational)
        .collect()
}

impl Declared {
    fn session(&self) -> Result<milp_lp::ExactLpSession, milp_lp::LpError> {
        let sides =
            |(lower, upper): &Sides| (lower.as_ref().map(number), upper.as_ref().map(number));
        let cols: Vec<_> = self.cols.iter().map(sides).collect();
        let rows: Vec<_> = self
            .rows
            .iter()
            .map(|(terms, range)| {
                let (lower, upper) = sides(range);
                let terms = terms.iter().map(|(j, a)| (var(*j), number(a))).collect();
                (terms, lower, upper)
            })
            .collect();
        let costs: Vec<_> = self
            .costs
            .iter()
            .enumerate()
            .map(|(j, c)| (var(j), number(c)))
            .collect();

        milp_lp::ExactLpSession::from_rational(
            &cols,
            &rows,
            self.sense,
            &costs,
            &number::Rational::zero(),
            simplex_policy::SimplexPolicy::default(),
        )
    }

    /// Solves without presolve, which reports no duals, and checks the answer.
    fn solve(&self) -> Result<milp_lp::LpSolution, String> {
        let options = milp_lp::LpOptions::new().with_presolve(milp_lp::LpPresolve::Off);
        let solution = self
            .session()
            .and_then(|mut session| session.solve(&options, &mut main_clock()))
            .map_err(|err| err.to_string())?;
        self.check(&solution)?;
        Ok(solution)
    }

    // The same optimum stated in the other sense.
    fn negated(&self) -> Self {
        let mut out = self.clone();
        out.sense = match self.sense {
            milp_lp::LpSense::Minimize => milp_lp::LpSense::Maximize,
            _ => milp_lp::LpSense::Minimize,
        };
        for cost in &mut out.costs {
            *cost = -&*cost;
        }
        out
    }

    fn check(&self, solution: &milp_lp::LpSolution) -> Result<(), String> {
        match solution.status() {
            milp_lp::Status::Optimal => self.check_optimal(solution),
            milp_lp::Status::Infeasible => self.check_infeasible(solution),
            _ => Ok(()),
        }
    }

    /// Primal feasibility, stationarity, signs, complementary slackness, and strong duality.
    fn check_optimal(&self, solution: &milp_lp::LpSolution) -> Result<(), String> {
        let primals = bigs(solution.primals());
        let duals = bigs(solution.duals());
        let reduced = bigs(solution.reduced_costs());
        if duals.len() != self.rows.len() || reduced.len() != self.cols.len() {
            return Err("missing duals".to_owned());
        }

        let mut stationary = self.costs.clone();
        let mut dual_objective = Big::zero();
        for (i, ((terms, sides), y)) in self.rows.iter().zip(&duals).enumerate() {
            let activity = dot(terms, &primals);
            dual_objective += self
                .priced(y, &activity, sides)
                .map_err(|e| format!("row {i}: {e}"))?;
            subtract(&mut stationary, terms, y);
        }
        if stationary != reduced {
            return Err(format!("reduced costs {reduced:?} are not {stationary:?}"));
        }
        for (j, ((sides, x), rc)) in self.cols.iter().zip(&primals).zip(&reduced).enumerate() {
            dual_objective += self
                .priced(rc, x, sides)
                .map_err(|e| format!("column {j}: {e}"))?;
        }

        let objective: Big = self.costs.iter().zip(&primals).map(|(c, x)| c * x).sum();
        if solution.objective() != Some(&number(&objective)) || objective != dual_objective {
            return Err(format!("objective {objective}, dual {dual_objective}"));
        }
        Ok(())
    }

    // `multiplier` times the declared side it prices, which `value` must rest on.
    fn priced(&self, multiplier: &Big, value: &Big, (lower, upper): &Sides) -> Result<Big, String> {
        if lower.as_ref().is_some_and(|l| value < l) || upper.as_ref().is_some_and(|u| value > u) {
            return Err(format!("{value} is infeasible"));
        }
        if multiplier.is_zero() {
            return Ok(Big::zero());
        }
        let prices_lower = multiplier.is_positive() == (self.sense == milp_lp::LpSense::Minimize);
        let side = if prices_lower { lower } else { upper };
        if side.as_ref() != Some(value) {
            return Err(format!("{multiplier} prices {side:?} at {value}"));
        }
        Ok(multiplier * value)
    }

    /// The multipliers contradict declared sides and bounds by exactly the reported margin.
    fn check_infeasible(&self, solution: &milp_lp::LpSolution) -> Result<(), String> {
        let Some(farkas) = solution.farkas() else {
            return Ok(());
        };
        let priced = |value: &Big, (lower, upper): &Sides| {
            let side = if value.is_positive() { lower } else { upper };
            side.as_ref()
                .map(|side| value * side)
                .ok_or_else(|| format!("{value} prices an open side"))
        };
        let mut margin = Big::zero();
        let mut residual = vec![Big::zero(); self.cols.len()];
        for (handle, value) in farkas.multipliers() {
            let value = value.to_big_rational();
            let (terms, sides) = self
                .rows
                .get(handle.index())
                .ok_or_else(|| format!("{handle:?} is undeclared"))?;
            margin += priced(&value, sides).map_err(|e| format!("{handle:?}: {e}"))?;
            subtract(&mut residual, terms, &value);
        }
        for (value, sides) in residual.iter().zip(&self.cols) {
            if !value.is_zero() {
                margin += priced(value, sides)?;
            }
        }
        if !margin.is_positive() || farkas.margin().to_big_rational() != margin {
            return Err(format!("margin {margin}, reported {}", farkas.margin()));
        }
        Ok(())
    }
}

/// `min -x + 3y  s.t.  x in sides,  -x + 2y = 2,  0 <= x, y <= 9`, optimal at `x = 0, y = 1`.
fn slack_row(sides: Sides) -> Declared {
    Declared {
        sense: milp_lp::LpSense::Minimize,
        cols: vec![within(0, 9), within(0, 9)],
        rows: vec![row(&[(0, 1)], sides), row(&[(0, -1), (1, 2)], within(2, 2))],
        costs: vec![int(-1), int(3)],
    }
}

fn assert_reports(model: &Declared, duals: &[Big], reduced: &[Big]) {
    let reported = model.solve().map(|solution| {
        (
            solution.status(),
            bigs(solution.duals()),
            bigs(solution.reduced_costs()),
        )
    });
    let expected = (milp_lp::Status::Optimal, duals.to_vec(), reduced.to_vec());
    assert_eq!(reported, Ok(expected));
}

#[test]
fn slack_row_at_implied_lower_limit_reports_zero_dual() {
    let model = slack_row(at_most(2));
    assert_reports(&model, &[int(0), rat(3, 2)], &[rat(1, 2), int(0)]);
    assert_reports(
        &model.negated(),
        &[int(0), rat(-3, 2)],
        &[rat(-1, 2), int(0)],
    );
}

#[test]
fn slack_row_at_implied_upper_limit_reports_zero_dual() {
    // Under `x -> -x`, `-x <= 2` is slack at the activity limit `x <= 0` its column implies.
    let model = Declared {
        cols: vec![within(-9, 0), within(0, 9)],
        rows: vec![
            row(&[(0, 1)], at_least(-2)),
            row(&[(0, 1), (1, 2)], within(2, 2)),
        ],
        costs: vec![int(1), int(3)],
        ..slack_row(at_most(2))
    };
    assert_reports(&model, &[int(0), rat(3, 2)], &[rat(-1, 2), int(0)]);
    assert_reports(
        &model.negated(),
        &[int(0), rat(-3, 2)],
        &[rat(1, 2), int(0)],
    );
}

#[test]
fn ranged_row_slack_on_both_declared_sides_reports_zero_dual() {
    let model = slack_row(within(-3, 2));
    assert_reports(&model, &[int(0), rat(3, 2)], &[rat(1, 2), int(0)]);
    assert_reports(
        &model.negated(),
        &[int(0), rat(-3, 2)],
        &[rat(-1, 2), int(0)],
    );
}

#[test]
fn row_tight_on_its_declared_side_never_prices_the_implied_one() {
    // `x <= 0` is tight, yet only `x >= 0` can carry the positive multiplier.
    let model = slack_row(at_most(0));
    assert_reports(&model, &[int(0), rat(3, 2)], &[rat(1, 2), int(0)]);
    // Declared as `x = 0` the row owns that side; either split of the multiplier is optimal.
    slack_row(within(0, 0)).solve().expect("solves");
}

#[test]
fn rational_scales_keep_folded_duals_exact() {
    // `slack_row` in the units `x = 7 u`, `y = 11 v`, with rows and costs rescaled as well.
    let model = Declared {
        sense: milp_lp::LpSense::Minimize,
        cols: vec![
            (Some(int(0)), Some(rat(9, 7))),
            (Some(int(0)), Some(rat(9, 11))),
        ],
        rows: vec![
            (vec![(0, rat(35, 3))], (None, Some(rat(10, 3)))),
            (
                vec![(0, rat(-7, 13)), (1, rat(22, 13))],
                (Some(rat(2, 13)), Some(rat(2, 13))),
            ),
        ],
        costs: vec![rat(-7, 5), rat(33, 5)],
    };
    assert_reports(&model, &[int(0), rat(39, 10)], &[rat(7, 10), int(0)]);
    assert_reports(
        &model.negated(),
        &[int(0), rat(-39, 10)],
        &[rat(-7, 10), int(0)],
    );
}

#[test]
fn wide_denominators_keep_folded_duals_exact() {
    // A chain `q_k z_{k+1} = p_k z_k` drives the shared dual denominator past `i128`.
    let primes = [
        999_983, 999_979, 999_961, 999_959, 999_953, 999_931, 999_917, 999_907, 999_883,
    ];
    let mut model = slack_row(at_most(2));
    for (k, (p, q)) in primes.iter().zip(primes.iter().skip(1)).enumerate() {
        model.cols.push(within(0, 9));
        model
            .rows
            .push(row(&[(k + 1, -p), (k + 2, *q)], within(0, 0)));
        model.costs.push(int(1));
    }
    for model in [model.clone(), model.negated()] {
        let solution = model.solve().expect("solves");
        assert_eq!(solution.status(), milp_lp::Status::Optimal);
        let duals = bigs(solution.duals());
        assert!(duals.iter().any(|y| y.denom().bits() > 128));
        assert!(duals.first().is_some_and(|y| y.is_zero()));
        let reduced = bigs(solution.reduced_costs());
        assert!(reduced.first().is_some_and(|rc| !rc.is_zero()));
    }
}

#[test]
fn infeasibility_proof_never_prices_an_undeclared_side() {
    // `x >= 5` has no upper side; the contradiction rests on the column bound `x <= 5` instead.
    let model = Declared {
        sense: milp_lp::LpSense::Minimize,
        cols: vec![within(-1, 5), at_least(-2), (None, None)],
        rows: vec![
            row(&[(2, -3)], within(8, 8)),
            row(&[(0, 1)], at_least(5)),
            row(&[(0, -1), (1, 2), (2, -3)], within(9, 9)),
            row(&[(0, 2), (1, -2)], within(8, 13)),
        ],
        costs: vec![int(3), int(2), int(3)],
    };
    let solution = model.solve().expect("solves");
    assert_eq!(solution.status(), milp_lp::Status::Infeasible);
    assert!(solution.farkas().is_some());
}

prop_compose! {
    fn sides(center: i64, span: i64)(
        kind in 0..5_u8,
        base in -center..=center,
        width in 0..=span,
    ) -> Sides {
        match kind {
            0 => at_most(base),
            1 => at_least(base),
            _ => within(base, base + width),
        }
    }
}

prop_compose! {
    fn declared()(n in 1..5_usize, m in 1..5_usize)(
        minimize in any::<bool>(),
        cols in prop::collection::vec(sides(2, 6), n),
        rows in prop::collection::vec(
            (prop::collection::vec(-2..=3_i64, n), sides(5, 3), 1..4_i64),
            m,
        ),
        costs in prop::collection::vec((-3..=3_i64, 1..4_i64), n),
    ) -> Declared {
        Declared {
            sense: if minimize {
                milp_lp::LpSense::Minimize
            } else {
                milp_lp::LpSense::Maximize
            },
            cols,
            rows: rows
                .into_iter()
                .filter(|(coeffs, ..)| coeffs.iter().any(|&a| a != 0))
                .map(|(coeffs, sides, den)| {
                    let terms = coeffs.into_iter().enumerate().filter(|&(_, a)| a != 0);
                    (terms.map(|(j, a)| (j, rat(a, den))).collect(), sides)
                })
                .collect(),
            costs: costs.into_iter().map(|(n, d)| rat(n, d)).collect(),
        }
    }
}

fn options() -> impl Strategy<Value = milp_lp::LpOptions> {
    let method = prop_oneof![
        Just(milp_lp::LpMethod::Dual),
        Just(milp_lp::LpMethod::Primal),
        Just(milp_lp::LpMethod::Sifting),
        Just(milp_lp::LpMethod::Auto),
    ];
    let scaling = prop_oneof![
        Just(milp_lp::LpScaling::Equilibrated),
        Just(milp_lp::LpScaling::None),
    ];
    (method, scaling).prop_map(|(method, scaling)| {
        milp_lp::LpOptions::new()
            .with_method(method)
            .with_scaling(scaling)
    })
}

/// Change made to a session between two solves.
#[derive(Clone, Debug)]
enum Edit {
    Tighten {
        col: prop::sample::Index,
        side: milp_lp::Side,
        value: Big,
    },
    /// Undoes the latest applied [`Edit::Tighten`] still standing.
    Restore,
}

fn edit() -> impl Strategy<Value = Edit> {
    let side = prop_oneof![Just(milp_lp::Side::Lower), Just(milp_lp::Side::Upper)];
    let tighten =
        (any::<prop::sample::Index>(), side, -2..=3_i64, 1..4_i64).prop_map(|(col, side, n, d)| {
            Edit::Tighten {
                col,
                side,
                value: rat(n, d),
            }
        });
    prop_oneof![3 => tighten, 2 => Just(Edit::Restore)]
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(512))]

    /// Every answer of one session holds, whichever engine and scaling each solve picks.
    #[test]
    fn reported_multipliers_hold_for_the_declared_model(
        mut model in declared(),
        first in options(),
        steps in prop::collection::vec((edit(), options()), 1..6),
    ) {
        // Rows out of reach of their column bounds are refused at build.
        let Ok(mut session) = model.session() else { return Ok(()) };
        let mut clk = main_clock();
        let mut solve =
            |session: &mut milp_lp::ExactLpSession, model: &Declared, opts: &milp_lp::LpOptions| {
                session
                    .solve(opts, &mut clk)
                    .map_err(|err| format!("unexpected solve error: {err}"))
                    .and_then(|solution| model.check(&solution))
            };
        prop_assert_eq!(solve(&mut session, &model, &first), Ok(()));

        let mut standing = Vec::new();
        for (edit, opts) in &steps {
            match edit {
                Edit::Tighten { col, side, value } => {
                    let mark = session.mark();
                    let j = col.index(model.cols.len());
                    match session.tighten_bound(var(j), *side, &number(value)) {
                        Ok(milp_lp::Tightened::Applied) => {}
                        Ok(milp_lp::Tightened::Unchanged | milp_lp::Tightened::Empty)
                        | Err(milp_lp::LpError::WidensBound { .. } | milp_lp::LpError::UnreachableRow) => continue,
                        other => {
                            return Err(proptest::test_runner::TestCaseError::fail(format!(
                                "unexpected tighten_bound outcome: {other:?}"
                            )));
                        }
                    }
                    standing.push((mark, model.clone()));
                    if let Some((lower, upper)) = model.cols.get_mut(j) {
                        let bound = if *side == milp_lp::Side::Lower { lower } else { upper };
                        *bound = Some(value.clone());
                    }
                }
                Edit::Restore => {
                    let Some((mark, before)) = standing.pop() else { continue };
                    prop_assert_eq!(session.restore(mark), Ok(()));
                    model = before;
                }
            }
            prop_assert_eq!(solve(&mut session, &model, opts), Ok(()));
        }
    }
}
