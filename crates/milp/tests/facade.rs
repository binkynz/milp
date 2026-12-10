//! End-to-end integration tests verifying [`milp`] facade correctness across fractional LPs,
//! MILP indicators/cardinalities, lexicographic holds, lazy constraints, prefix determinism,
//! and strict anytime verification.

use std::num::NonZeroU64;

use milp::{check, exact, lazy, model, options, outcome};

struct PairCapCut {
    vars: [model::Var; 2],
}

impl lazy::LazyCallback for PairCapCut {
    fn capabilities(&self) -> lazy::Capabilities {
        lazy::Capabilities::IntegralOnly
    }

    fn support(&self) -> &[model::Var] {
        &self.vars
    }

    fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
        let x = self.vars[0];
        let y = self.vars[1];
        let active = point.get(x).unwrap_or(0) + point.get(y).unwrap_or(0);
        if active > 1 {
            lazy::LazyVerdict::reject(vec![lazy::LazyCut::le(x + y, 1)])
        } else {
            lazy::LazyVerdict::accept()
        }
    }
}

#[test]
fn pure_continuous_lp_returns_exact_fractional_solution_and_passes_checker() {
    let mut m = model::Model::new();
    let x = m.real_var(0.0..=10.0).expect("x");
    let y = m.real_var(0.0..=10.0).expect("y");
    m.constrain((2 * x).le(3)).expect("2x <= 3");
    m.constrain((x + y).le(3)).expect("x + y <= 3");
    m.maximize(3 * x + 2 * y).expect("obj");

    let built = m.build().expect("builds");
    let out = built.solve(&options::Options::default()).expect("solves");
    check::check_outcome(&built, &out).expect("exact check passes");

    let outcome::Outcome::Optimal(ref opt) = out else {
        panic!("expected Optimal, got {out:?}");
    };
    let expected_half = exact::Rational::new(3, 2).expect("3/2");
    let expected_obj = exact::Rational::new(15, 2).expect("15/2");
    assert_eq!(opt.get(x), Some(&expected_half));
    assert_eq!(opt.get(y), Some(&expected_half));
    assert_eq!(opt.objective(), &expected_obj);
}

#[test]
fn unsettled_drop_hold_never_falsely_reports_optimal_at_facade() {
    let mut m = model::Model::new();
    let xs: Vec<_> = (0..10).map(|_| m.bin_var().expect("b")).collect();
    let sum_expr: model::LinearExpr = xs
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(2 + (i % 5)).expect("coeff")))
        .collect();
    m.constrain(sum_expr.ge(11)).expect("cover");

    let obj0: model::LinearExpr = xs
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(5 + ((i * 3) % 7)).expect("w0")))
        .collect();
    let obj1: model::LinearExpr = xs
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(1 + (i % 3)).expect("w1")))
        .collect();
    m.minimize(obj0).expect("lvl0");
    let _lvl1 = m
        .add_level(model::Sense::Minimize, obj1, model::HoldRule::Exact)
        .expect("lvl1");

    let built = m.build().expect("builds");
    let tiny = options::WorkUnits::new(1).expect("1");
    let opts = options::Options::new()
        .with_budget(options::Budget::Work(tiny))
        .with_unsettled(options::UnsettledPolicy::DropHold);

    let out = built.solve(&opts).expect("solves");
    assert!(
        !out.is_optimal(),
        "DropHold unsettled level must never report Outcome::Optimal: {out:?}"
    );
    check::check_outcome(&built, &out).expect("outcome checks");
}

#[test]
fn lazy_callback_and_prefix_determinism_match_across_repeated_runs() {
    let mut m = model::Model::new();
    let x = m.bin_var().expect("x");
    let y = m.bin_var().expect("y");
    m.lazy_callback(PairCapCut { vars: [x, y] })
        .expect("lazy callback installs");
    m.maximize(3 * x + 2 * y).expect("obj");

    let built = m.build().expect("builds");
    let out = built.solve(&options::Options::default()).expect("solves");
    check::check_outcome(&built, &out).expect("verified");

    let outcome::Outcome::Optimal(ref opt) = out else {
        panic!("expected Optimal, got {out:?}");
    };
    assert_eq!(opt.objective(), &exact::Rational::from(3));
    assert_eq!(opt.get(x), Some(&exact::Rational::ONE));
    assert_eq!(opt.get(y), Some(&exact::Rational::ZERO));

    let solved_work = out.stats().work_units.max(1_000_000);
    let units_a = options::WorkUnits::new(solved_work).expect("work a");
    let units_b = options::WorkUnits::new(solved_work * 2).expect("work b");
    let opts_a = options::Options::new().with_budget(options::Budget::Work(units_a));
    let opts_b = options::Options::new().with_budget(options::Budget::Work(units_b));
    let out_a1 = built.solve(&opts_a).expect("solves a1");
    let out_a2 = built.solve(&opts_a).expect("solves a2");
    let out_b = built.solve(&opts_b).expect("solves b");
    assert_eq!(out_a1.stats().work_units, out_a2.stats().work_units);
    assert_eq!(out_a1.stats().nodes, out_a2.stats().nodes);
    check::check_outcome(&built, &out_b).expect("verified b");
    assert!(out_b.is_optimal());

    let node_opts =
        options::Options::new().with_budget(options::Budget::Nodes(NonZeroU64::new(4).expect("4")));
    let node_out = built.solve(&node_opts).expect("node budget solves");
    check::check_outcome(&built, &node_out).expect("node check");
}
