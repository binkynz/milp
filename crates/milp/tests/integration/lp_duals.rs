//! Exact optimality conditions of the duals and reduced costs reported by [`milp::lp`].

use milp::{exact, lp, model};

use crate::support;

type Range = (Option<exact::Rational>, Option<exact::Rational>);

/// Unscaled LP data kept beside the solver so its answers are checked against the source model.
struct Case {
    sense: model::Sense,
    boxes: Vec<Range>,
    costs: Vec<exact::Rational>,
    rows: Vec<(Vec<(usize, exact::Rational)>, Range)>,
}

impl Case {
    /// Plants a feasible point and a sign-feasible dual point, so an optimum always exists.
    fn planted(rng: &mut support::SplitMix64, cols: usize, rows: usize) -> Self {
        let sense = if rng.coin(1, 2) {
            model::Sense::Minimize
        } else {
            model::Sense::Maximize
        };
        let mut boxes = Vec::new();
        let mut point = Vec::new();
        let mut costs = Vec::new();
        for _ in 0..cols {
            let at = exact::Rational::from(rng.range_i64(-4, 4));
            boxes.push(range_around(rng, &at, 5));
            point.push(at);
            costs.push(planted_multiplier(rng, boxes.last().unwrap(), sense));
        }
        let mut out_rows = Vec::new();
        for _ in 0..rows {
            let mut terms = Vec::new();
            let mut activity = exact::Rational::zero();
            for (col, at) in point.iter().enumerate() {
                let coeff = fraction(rng, 6);
                if coeff.is_zero() || rng.coin(1, 3) {
                    continue;
                }
                activity = activity + &coeff * at;
                terms.push((col, coeff));
            }
            let mut range = range_around(rng, &activity, 3);
            if range == (None, None) {
                range.0 = Some(activity);
            }
            let y = planted_multiplier(rng, &range, sense);
            for (col, coeff) in &terms {
                let cost = costs.get_mut(*col).unwrap();
                *cost = &*cost + coeff * &y;
            }
            out_rows.push((terms, range));
        }

        Self {
            sense,
            boxes,
            costs,
            rows: out_rows,
        }
    }

    fn solve(&self, opts: &lp::LpOptions) -> (lp::LpSolution, Vec<lp::Var>, Vec<lp::Row>) {
        let mut lm = lp::LpModel::new();
        let vars: Vec<lp::Var> = self
            .boxes
            .iter()
            .map(|(lo, hi)| {
                let bounds = model::Bounds::new(lo.clone(), hi.clone()).unwrap();
                lm.real_var(bounds).unwrap()
            })
            .collect();
        let rows = self
            .rows
            .iter()
            .map(|(terms, range)| {
                let terms: Vec<(lp::Var, exact::Rational)> = terms
                    .iter()
                    .map(|(col, coeff)| (*vars.get(*col).unwrap(), coeff.clone()))
                    .collect();
                match range.clone() {
                    (Some(lo), Some(hi)) => lm.add_range(terms, lo, hi),
                    (Some(lo), None) => lm.add_ge(terms, lo),
                    (None, Some(hi)) => lm.add_le(terms, hi),
                    (None, None) => panic!("planted rows are bounded"),
                }
                .unwrap()
            })
            .collect();
        lm.set_objective(self.sense, vars.iter().copied().zip(self.costs.clone()))
            .unwrap();
        let sol = lm.build().unwrap().solve_with(opts).unwrap();
        (sol, vars, rows)
    }

    /// Checks primal feasibility, stationarity, sign feasibility, and complementary slackness,
    /// which together prove optimality independently of the solver.
    fn assert_kkt(&self, sol: &lp::LpSolution, vars: &[lp::Var], rows: &[lp::Row]) {
        assert_eq!(sol.status(), lp::Status::Optimal);
        let mut stationary = self.costs.clone();
        for ((terms, range), &row) in self.rows.iter().zip(rows) {
            let y = sol.dual(row).expect("reported dual");
            let mut activity = exact::Rational::zero();
            for (col, coeff) in terms {
                let var = *vars.get(*col).unwrap();
                activity = activity + coeff * &sol[var];
                let slot = stationary.get_mut(*col).unwrap();
                *slot = &*slot - coeff * y;
            }
            self.assert_complementary(&activity, y, range);
        }
        let mut objective = exact::Rational::zero();
        for ((&var, range), (cost, rc)) in vars
            .iter()
            .zip(&self.boxes)
            .zip(self.costs.iter().zip(&stationary))
        {
            assert_eq!(sol.reduced_cost(var), Some(rc), "rc = c - A^T y");
            self.assert_complementary(&sol[var], rc, range);
            objective = objective + cost * &sol[var];
        }
        assert_eq!(sol.objective(), Some(&objective));
        assert_eq!(sol.safe_dual_bound(), Some(&objective));
    }

    fn assert_complementary(
        &self,
        value: &exact::Rational,
        mult: &exact::Rational,
        (lo, hi): &Range,
    ) {
        assert!(lo.as_ref().is_none_or(|lo| value >= lo));
        assert!(hi.as_ref().is_none_or(|hi| value <= hi));
        let (raises, lowers) = if self.sense == model::Sense::Minimize {
            (mult.is_positive(), mult.is_negative())
        } else {
            (mult.is_negative(), mult.is_positive())
        };
        if raises {
            assert_eq!(Some(value), lo.as_ref(), "multiplier {mult} needs lower");
        } else if lowers {
            assert_eq!(Some(value), hi.as_ref(), "multiplier {mult} needs upper");
        }
    }
}

fn fraction(rng: &mut support::SplitMix64, max: i64) -> exact::Rational {
    let num = i128::from(rng.range_i64(-max, max));
    exact::Rational::new(num, i128::from(rng.range_i64(1, 7))).unwrap()
}

/// Returns a random box holding `at`: free, one-sided, ranged, or fixed.
fn range_around(rng: &mut support::SplitMix64, at: &exact::Rational, slack: i64) -> Range {
    let mut side = |sign: i64| {
        rng.coin(3, 4)
            .then(|| at + &exact::Rational::from(sign * rng.range_i64(0, slack)))
    };
    (side(-1), side(1))
}

/// Returns a multiplier whose sign `range` permits under `sense`.
fn planted_multiplier(
    rng: &mut support::SplitMix64,
    (lo, hi): &Range,
    sense: model::Sense,
) -> exact::Rational {
    let size = fraction(rng, 5).abs();
    let raises = match (lo, hi) {
        (None, None) => return exact::Rational::zero(),
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (Some(_), Some(_)) => rng.coin(1, 2),
    };
    if raises == (sense == model::Sense::Minimize) {
        size
    } else {
        -size
    }
}

#[test]
fn reported_duals_satisfy_exact_optimality_conditions_and_skipping_changes_nothing_else() {
    let mut rng = support::SplitMix64::new(0x5eed_d0a1);
    let mut nonzero_duals = 0_usize;
    for (cols, rows) in [(2, 2), (4, 3), (6, 6), (9, 5), (12, 14), (20, 16)] {
        for _ in 0..12 {
            let case = Case::planted(&mut rng, cols, rows);
            let report = lp::LpOptions::new().with_duals(lp::LpDuals::Report);
            let (full, vars, row_ids) = case.solve(&report);
            case.assert_kkt(&full, &vars, &row_ids);
            nonzero_duals += row_ids
                .iter()
                .filter(|&&r| full.dual(r).is_some_and(|y| !y.is_zero()))
                .count();

            let (bare, _, _) = case.solve(&lp::LpOptions::new().with_duals(lp::LpDuals::Skip));
            assert!(row_ids.iter().all(|&r| bare.dual(r).is_none()));
            assert!(vars.iter().all(|&v| bare.reduced_cost(v).is_none()));
            assert_eq!(bare.status(), full.status());
            assert_eq!(bare.objective(), full.objective());
            assert_eq!(bare.safe_dual_bound(), full.safe_dual_bound());
            assert_eq!(bare.primals(), full.primals());
            assert_eq!(bare.pivots(), full.pivots());
            assert_eq!(bare.work_units(), full.work_units());
            for &var in &vars {
                assert_eq!(bare.basis_status(var), full.basis_status(var));
            }
        }
    }
    assert!(nonzero_duals > 100, "only {nonzero_duals} nonzero duals");
}
