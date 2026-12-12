#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Integration tests for unbounded LPs and MILPs: every entry point settles them as unbounded with
//! an exact improving recession ray, including steered optima whose values rest on stand-ins.

use milp::{lp, model, options};

mod support;

#[derive(Clone, Copy, Debug)]
enum Domain {
    Free,
    AtLeast(i64),
    Between(i64, i64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Real,
    Integer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sense {
    Maximize,
    Minimize,
}

// `Σ a_j x_j <= rhs`, or `>= rhs` when `at_least`.
#[derive(Clone, Debug)]
struct Row {
    terms: Vec<(usize, i64)>,
    at_least: bool,
    rhs: i64,
}

#[derive(Clone, Debug)]
struct Spec {
    domains: Vec<Domain>,
    rows: Vec<Row>,
    objective: Vec<(usize, i64)>,
    sense: Sense,
}

impl Spec {
    fn build(&self, kind: Kind) -> (model::BuiltModel, Vec<model::Var>) {
        let mut m = model::Model::new();
        let vars: Vec<model::Var> = self
            .domains
            .iter()
            .map(|&domain| match (kind, domain) {
                (Kind::Real, Domain::Free) => m.real_var(..).unwrap(),
                (Kind::Real, Domain::AtLeast(lo)) => m.real_var(lo..).unwrap(),
                (Kind::Real, Domain::Between(lo, hi)) => m.real_var(lo..=hi).unwrap(),
                (Kind::Integer, Domain::Free) => m.int_var(..).unwrap(),
                (Kind::Integer, Domain::AtLeast(lo)) => m.int_var(lo..).unwrap(),
                (Kind::Integer, Domain::Between(lo, hi)) => m.int_var(lo..=hi).unwrap(),
            })
            .collect();
        let expr = |terms: &[(usize, i64)]| -> model::LinearExpr {
            terms
                .iter()
                .map(|&(j, a)| (*vars.get(j).unwrap(), a))
                .collect()
        };
        for row in &self.rows {
            let lhs = expr(&row.terms);
            let constraint = if row.at_least {
                lhs.ge(row.rhs)
            } else {
                lhs.le(row.rhs)
            };
            m.constrain(constraint).unwrap();
        }
        let objective = expr(&self.objective);
        match self.sense {
            Sense::Maximize => m.maximize(objective).unwrap(),
            Sense::Minimize => m.minimize(objective).unwrap(),
        };
        (m.build().unwrap(), vars)
    }

    // Exact recession-ray conditions on the spec itself, independent of the facade's checker.
    fn assert_ray(&self, label: &str, steps: &[i128]) {
        let step = |j: usize| *steps.get(j).unwrap();
        let dot = |terms: &[(usize, i64)]| -> i128 {
            terms.iter().map(|&(j, a)| i128::from(a) * step(j)).sum()
        };
        for (j, domain) in self.domains.iter().enumerate() {
            match domain {
                Domain::Free => {}
                Domain::AtLeast(_) => assert!(step(j) >= 0, "{label}: step {j} leaves its bound"),
                Domain::Between(..) => assert_eq!(step(j), 0, "{label}: boxed step {j}"),
            }
        }
        for row in &self.rows {
            let activity = dot(&row.terms);
            let recedes = if row.at_least {
                activity >= 0
            } else {
                activity <= 0
            };
            assert!(recedes, "{label}: ray leaves row {row:?}");
        }
        let gain = dot(&self.objective);
        let improves = match self.sense {
            Sense::Maximize => gain > 0,
            Sense::Minimize => gain < 0,
        };
        assert!(improves, "{label}: ray does not improve the objective");
    }

    // Solves through the MIP entry point and, for a pure LP, the incremental LP path too.
    fn assert_unbounded(&self, label: &str, kind: Kind) {
        let (built, vars) = self.build(kind);
        let out = built
            .solve(&options::Options::default())
            .unwrap_or_else(|err| panic!("{label}: {err}"));
        assert!(out.is_unbounded(), "{label}: {out:?}");
        support::assert_outcome_valid(label, &built, &out);
        let ray = out
            .ray()
            .unwrap_or_else(|| panic!("{label}: no ray in {out:?}"));
        let steps: Vec<i128> = vars.iter().map(|&v| ray.step(v)).collect();
        self.assert_ray(label, &steps);

        if kind == Kind::Real {
            let mut session = built.to_lp().unwrap();
            let solution = session
                .solve()
                .unwrap_or_else(|err| panic!("{label} (LP path): {err}"));
            assert_eq!(solution.status(), lp::Status::Unbounded, "{label}: LP path");
            let ray = solution.ray().unwrap();
            let steps: Vec<i128> = vars
                .iter()
                .map(|&v| ray.step(session.var_for(v).unwrap()))
                .collect();
            self.assert_ray(&format!("{label} (LP path)"), &steps);
        }
    }
}

// `max 2x + 3y` over `3x - 7y <= 5`, `x, y >= 0`. The dual simplex reaches its steered optimum
// with `x` and the row on stand-ins and `y = 4·2^53/7` basic, which no f64 iterate holds exactly.
fn stand_in_vertex(sense: Sense) -> Spec {
    let sign = match sense {
        Sense::Maximize => 1,
        Sense::Minimize => -1,
    };
    Spec {
        domains: vec![Domain::AtLeast(0), Domain::AtLeast(0)],
        rows: vec![Row {
            terms: vec![(0, 3), (1, -7)],
            at_least: false,
            rhs: 5,
        }],
        objective: vec![(0, 2 * sign), (1, 3 * sign)],
        sense,
    }
}

// A chain `3x_i - 7x_{i+1} + z <= 5` (every other row written as `>=` negated) whose ray runs
// through every link, so certifying it takes a pivot per link. Odd links are free, every third
// is bounded below at a negative value, and a boxed `z` sits in every row.
fn chain(links: usize, sense: Sense) -> Spec {
    let z = links + 1;
    let mut domains: Vec<Domain> = (0..=links)
        .map(|i| match i % 3 {
            _ if i % 2 == 1 => Domain::Free,
            2 => Domain::AtLeast(-4),
            _ => Domain::AtLeast(0),
        })
        .collect();
    domains.push(Domain::Between(0, 10));
    let rows = (0..links)
        .map(|i| {
            let terms = vec![(i, 3), (i + 1, -7), (z, 1)];
            if i % 2 == 0 {
                Row {
                    terms,
                    at_least: false,
                    rhs: 5,
                }
            } else {
                Row {
                    terms: terms.into_iter().map(|(j, a)| (j, -a)).collect(),
                    at_least: true,
                    rhs: -5,
                }
            }
        })
        .collect();
    let sign = match sense {
        Sense::Maximize => 1,
        Sense::Minimize => -1,
    };
    let objective = (0..=links)
        .map(|i| (i, sign * i64::try_from(i + 2).unwrap()))
        .chain(std::iter::once((z, sign)))
        .collect();
    Spec {
        domains,
        rows,
        objective,
        sense,
    }
}

// Two free columns whose improving ray `x = y = t` is the only direction left by `x - y <= 1`.
fn free_pair(sense: Sense) -> Spec {
    let sign = match sense {
        Sense::Maximize => 1,
        Sense::Minimize => -1,
    };
    Spec {
        domains: vec![Domain::Free, Domain::Free],
        rows: vec![
            Row {
                terms: vec![(0, 1), (1, -1)],
                at_least: false,
                rhs: 1,
            },
            Row {
                terms: vec![(0, 1), (1, -1)],
                at_least: true,
                rhs: -3,
            },
        ],
        objective: vec![(0, sign), (1, 2 * sign)],
        sense,
    }
}

#[test]
fn stand_in_vertex_lp_is_unbounded_with_an_exact_ray() {
    for sense in [Sense::Maximize, Sense::Minimize] {
        stand_in_vertex(sense).assert_unbounded(&format!("stand-in {sense:?}"), Kind::Real);
    }
}

#[test]
fn unbounded_lp_ladder_certifies_rays_through_both_entry_points() {
    for sense in [Sense::Maximize, Sense::Minimize] {
        free_pair(sense).assert_unbounded(&format!("free pair {sense:?}"), Kind::Real);
        for links in [1, 2, 3, 5, 8] {
            chain(links, sense).assert_unbounded(&format!("chain {links} {sense:?}"), Kind::Real);
        }
    }
}

#[test]
fn unbounded_milp_ladder_certifies_integer_rays() {
    for sense in [Sense::Maximize, Sense::Minimize] {
        stand_in_vertex(sense)
            .assert_unbounded(&format!("integer stand-in {sense:?}"), Kind::Integer);
        free_pair(sense).assert_unbounded(&format!("integer free pair {sense:?}"), Kind::Integer);
        for links in [1, 2, 3, 5] {
            chain(links, sense)
                .assert_unbounded(&format!("integer chain {links} {sense:?}"), Kind::Integer);
        }
    }
}
