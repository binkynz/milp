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

#[test]
fn bounded_unboxed_mip_above_stand_in_never_claims_optimal() {
    let no_presolve = options::Options::default().with_effort(options::Effort::custom(
        options::Presolve::Off,
        options::Cuts::Standard,
        options::Heuristics::Standard,
    ));
    for depth in [5_usize, 6] {
        let mut m = model::Model::new();
        let x0 = m.int_var(0..=1_000).unwrap();
        let mut xs = vec![x0];
        for _ in 0..depth {
            let xi = m.int_var(0..).unwrap();
            let prev = *xs.last().unwrap();
            m.constrain((xi - 1_000 * prev).le(0)).unwrap();
            xs.push(xi);
        }
        let last = *xs.last().unwrap();
        m.minimize(-last).unwrap();
        let built = m.build().unwrap();
        let out = built.solve(&no_presolve).unwrap();
        assert!(
            !out.is_optimal() && !out.is_unbounded(),
            "depth={depth}: must not claim optimal or unbounded above 2^53: {out:?}"
        );
        assert!(
            out.dual_bound().is_none(),
            "depth={depth}: must have no fake dual bound: {:?}",
            out.dual_bound()
        );
        support::assert_outcome_valid(&format!("unboxed-chain-{depth}"), &built, &out);
    }

    // With presolve enabled and `x0` resisting dual-fixing (positive cost `+1`), presolve keeps
    // the chain alive while LP still hits the `2^53` steering box below `10^18`.
    {
        let mut m = model::Model::new();
        let x0 = m.int_var(0..=1_000).unwrap();
        let mut xs = vec![x0];
        for _ in 0..5 {
            let xi = m.int_var(0..).unwrap();
            let prev = *xs.last().unwrap();
            m.constrain((xi - 1_000 * prev).le(0)).unwrap();
            xs.push(xi);
        }
        let last = *xs.last().unwrap();
        m.minimize(x0 - last).unwrap();
        let built = m.build().unwrap();
        let out = built.solve(&options::Options::default()).unwrap();
        assert!(
            !out.is_optimal() && !out.is_unbounded(),
            "default options unboxed chain above 2^53 must not claim optimal/unbounded: {out:?}"
        );
        assert!(
            out.dual_bound().is_none(),
            "default options fake dual bound: {:?}",
            out.dual_bound()
        );
        support::assert_outcome_valid("unboxed-chain-default-opts", &built, &out);
    }
}

#[test]
fn boxed_stand_in_row_never_certifies_fake_optimum() {
    const STAND_IN: i64 = 1_i64 << 53;
    let minimal_opts = options::Options::default().with_effort(options::Effort::Minimal);
    for kind in [Kind::Integer, Kind::Real] {
        for coeff in [2_i64, 3, 4] {
            let mut m = model::Model::new();
            let x = match kind {
                Kind::Integer => m.int_var(0..=STAND_IN).unwrap(),
                Kind::Real => m.real_var(0..=STAND_IN).unwrap(),
            };
            m.constrain((coeff * x).ge(0)).unwrap();
            m.minimize(-x).unwrap();
            let built = m.build().unwrap();
            let out = built.solve(&minimal_opts).unwrap();
            if out.is_optimal() {
                assert_eq!(
                    out.objective(),
                    Some(&milp::exact::Rational::from(-STAND_IN)),
                    "kind={kind:?} coeff={coeff}: certified fake sub-optimal steered row stand-in instead of -2^53: {out:?}"
                );
            } else {
                assert!(
                    out.dual_bound().is_none(),
                    "kind={kind:?} coeff={coeff}: fake dual bound {:?}",
                    out.dual_bound()
                );
            }
            support::assert_outcome_valid(
                &format!("boxed-stand-in-{kind:?}-{coeff}"),
                &built,
                &out,
            );
        }
    }

    // With default options (presolve on), a non-redundant row `2x - 2y >= 1` still triggers the
    // row upper steering stand-in (`2x - 2y <= 2^53`) below `x = 2^53`.
    {
        let mut m = model::Model::new();
        let x = m.int_var(0..=STAND_IN).unwrap();
        let y = m.int_var(-1..=1).unwrap();
        m.constrain((2 * x - 2 * y).ge(1)).unwrap();
        m.minimize(-x).unwrap();
        let built = m.build().unwrap();
        let out = built.solve(&options::Options::default()).unwrap();
        if out.is_optimal() {
            assert_eq!(
                out.objective(),
                Some(&milp::exact::Rational::from(-STAND_IN)),
                "default options boxed steered row certified fake sub-optimal value: {out:?}"
            );
        } else {
            assert!(
                out.dual_bound().is_none(),
                "default options boxed fake dual bound: {:?}",
                out.dual_bound()
            );
        }
        support::assert_outcome_valid("boxed-stand-in-default-opts", &built, &out);
    }
}

#[test]
fn bounded_mip_with_unfixed_indicators_is_optimal() {
    for copies in [1_usize, 2, 3] {
        let mut m = model::Model::new();
        let mut obj_terms = Vec::with_capacity(copies);
        for _ in 0..copies {
            let y = m.bin_var().unwrap();
            let x = m.real_var(0..).unwrap();
            m.constrain(y.is_one().implies(x.le(10))).unwrap();
            m.constrain(y.is_zero().implies(x.le(10))).unwrap();
            obj_terms.push((x, -1_i64));
        }
        let obj: model::LinearExpr = obj_terms.into_iter().collect();
        m.minimize(obj).unwrap();
        let built = m.build().unwrap();
        let out = built.solve(&options::Options::default()).unwrap();
        assert!(
            out.is_optimal(),
            "copies={copies}: expected Optimal, got {out:?}"
        );
        let expected = milp::exact::Rational::from(-10_i64 * i64::try_from(copies).unwrap());
        assert_eq!(out.objective(), Some(&expected), "copies={copies}");
        support::assert_outcome_valid(&format!("unfixed-indicators-{copies}"), &built, &out);
    }
}

#[test]
fn bounded_mip_with_fixed_active_indicator_is_optimal() {
    for copies in [1_usize, 2, 3] {
        let mut m = model::Model::new();
        let mut obj_terms = Vec::with_capacity(copies);
        for _ in 0..copies {
            let y = m.int_var(1..=1).unwrap();
            let x = m.real_var(0..).unwrap();
            m.constrain(y.is_one().implies(x.le(10))).unwrap();
            obj_terms.push((x, -1_i64));
        }
        let obj: model::LinearExpr = obj_terms.into_iter().collect();
        m.minimize(obj).unwrap();
        let built = m.build().unwrap();
        let out = built.solve(&options::Options::default()).unwrap();
        assert!(
            out.is_optimal(),
            "copies={copies}: expected Optimal, got {out:?}"
        );
        let expected = milp::exact::Rational::from(-10_i64 * i64::try_from(copies).unwrap());
        assert_eq!(out.objective(), Some(&expected), "copies={copies}");
        support::assert_outcome_valid(&format!("fixed-active-indicator-{copies}"), &built, &out);
    }
}

#[test]
fn infeasible_mip_with_unbounded_lp_relaxation_returns_infeasible() {
    for open_cols in [1_usize, 2, 3] {
        let mut m = model::Model::new();
        let y = m.bin_var().unwrap();
        let mut obj_terms = Vec::with_capacity(open_cols);
        for _ in 0..open_cols {
            let x = m.real_var(0..).unwrap();
            obj_terms.push((x, -1_i64));
        }
        m.constrain(model::LinearExpr::eq(2 * y, 1)).unwrap();
        let obj: model::LinearExpr = obj_terms.into_iter().collect();
        m.minimize(obj).unwrap();
        let built = m.build().unwrap();
        let out = built.solve(&options::Options::default()).unwrap();
        assert!(
            out.is_infeasible(),
            "open_cols={open_cols}: expected Infeasible, got {out:?}"
        );
        support::assert_outcome_valid(
            &format!("infeasible-unbounded-lp-{open_cols}"),
            &built,
            &out,
        );
    }

    // Disconnected multi-block model: block 1 recedes (`min -x, x >= 0`) while block 2 has no
    // integer point (`2y = 1, y in {0, 1}`), exercising multi-block infeasibility dominance.
    {
        let mut m = model::Model::new();
        let x = m.real_var(0..).unwrap();
        let y = m.bin_var().unwrap();
        m.constrain(model::LinearExpr::eq(2 * y, 1)).unwrap();
        m.minimize(-x).unwrap();
        let built = m.build().unwrap();
        let out = built.solve(&options::Options::default()).unwrap();
        assert!(
            out.is_infeasible(),
            "disconnected multi-block expected Infeasible, got {out:?}"
        );
        support::assert_outcome_valid("infeasible-unbounded-multi-block", &built, &out);
    }
}

#[test]
fn infeasible_lp_with_steered_surrogate_returns_infeasible() {
    for shift in [24_u32, 26, 28] {
        let big = 1_i64 << shift;
        let mut m = model::Model::new();
        let x = m.real_var(0..).unwrap();
        let y = m.real_var(0..).unwrap();
        let z = m.real_var(0..).unwrap();
        // Couple three open columns so presolve keeps the contradiction intact while simplex scales
        // each row by `big`: `(x + z) - big*y <= 0` and `-(x + z) + big*y <= -1` sum to `0 <= -1`,
        // yet their scaled RHS gap `1 / big` lies well inside primal feasibility tolerance.
        m.constrain((x + z - big * y).le(0)).unwrap();
        m.constrain((-x - z + big * y).le(-1)).unwrap();
        m.minimize(-x - z).unwrap();
        let built = m.build().unwrap();

        let mip_out = built.solve(&options::Options::default()).unwrap();
        assert!(
            mip_out.is_infeasible(),
            "shift={shift}: MIP entry expected Infeasible, got {mip_out:?}"
        );
        support::assert_outcome_valid(&format!("steered-infeasible-mip-{shift}"), &built, &mip_out);

        let mut sess = built.to_lp().unwrap();
        let lp_sol = sess.solve().unwrap();
        assert_eq!(
            lp_sol.status(),
            lp::Status::Infeasible,
            "shift={shift}: LP entry expected Infeasible, got {lp_sol:?}"
        );
    }
}
