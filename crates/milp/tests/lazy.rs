#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Integration tests for deterministic lazy constraint callbacks (`LazyCallback`, `LazyCut`,
//! `LazyVerdict`, disjoint `support()`/`owned()`, `complete()`, `locks()`, `is_equivariant()`).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use milp::{check, exact, exec, lazy, model, options, outcome};

mod support;

struct PairCapCut {
    vars: [model::Var; 2],
    calls: Arc<AtomicUsize>,
}

impl lazy::LazyCallback for PairCapCut {
    fn capabilities(&self) -> lazy::Capabilities {
        lazy::Capabilities::IntegralOnly
    }

    fn support(&self) -> &[model::Var] {
        &self.vars
    }

    fn locks(&self, _var: model::Var) -> Option<lazy::Locks> {
        Some(lazy::Locks::new(0, 1))
    }

    fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let x = *self.vars.first().unwrap();
        let y = *self.vars.get(1).unwrap();
        if point.get(x).unwrap_or(0) + point.get(y).unwrap_or(0) > 1 {
            lazy::LazyVerdict::reject([lazy::LazyCut::le(x + y, 1)])
        } else {
            lazy::LazyVerdict::accept()
        }
    }
}

struct SubtourTsp4 {
    edges: Vec<(usize, usize, model::Var)>,
    support_vars: Vec<model::Var>,
    calls: Arc<AtomicUsize>,
}

impl SubtourTsp4 {
    fn new(edge_specs: &[(usize, usize, model::Var)]) -> Self {
        let support_vars = edge_specs.iter().map(|&(_, _, v)| v).collect();
        Self {
            edges: edge_specs.to_vec(),
            support_vars,
            calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl lazy::LazyCallback for SubtourTsp4 {
    fn capabilities(&self) -> lazy::Capabilities {
        lazy::Capabilities::Fractional
    }

    fn support(&self) -> &[model::Var] {
        &self.support_vars
    }

    fn is_equivariant(&self) -> bool {
        false
    }

    fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
        self.calls.fetch_add(1, Ordering::Relaxed);
        // Find all 2-city subtours on {0,1,2,3}: pairs (0,1), (0,2), (0,3) (and complements).
        for &(a, b) in &[(0_usize, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            let mut sum = 0_i64;
            let mut cut_vars = Vec::new();
            for &(u, v, var) in &self.edges {
                if (u == a || u == b) && (v == a || v == b) {
                    sum += point.get(var).unwrap_or(0);
                    cut_vars.push((var, 1_i64));
                }
            }
            if sum > 1 {
                let expr: model::LinearExpr = cut_vars.into_iter().collect();
                return lazy::LazyVerdict::reject([lazy::LazyCut::le(expr, 1)]);
            }
        }
        lazy::LazyVerdict::accept()
    }

    fn separate(&self, point: &lazy::RelaxedPoint) -> Vec<lazy::LazyCut> {
        let mut cuts = Vec::new();
        for &(a, b) in &[(0_usize, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            let mut sum = 0.0_f64;
            let mut cut_vars = Vec::new();
            for &(u, v, var) in &self.edges {
                if (u == a || u == b) && (v == a || v == b) {
                    sum += point.value(var).unwrap_or(0.0);
                    cut_vars.push((var, 1_i64));
                }
            }
            if sum > 1.0 + 1e-6 {
                let expr: model::LinearExpr = cut_vars.into_iter().collect();
                cuts.push(lazy::LazyCut::le(expr, 1));
            }
        }
        cuts
    }
}

struct OwnedRepairCallback {
    support: Vec<model::Var>,
    owned: Vec<model::Var>,
}

impl lazy::LazyCallback for OwnedRepairCallback {
    fn support(&self) -> &[model::Var] {
        &self.support
    }

    fn owned(&self) -> &[model::Var] {
        &self.owned
    }

    fn complete(&self, point: &lazy::Point) -> Option<lazy::Point> {
        let x = *self.support.first()?;
        let y = *self.owned.first()?;
        let target_y = 1 - point.get(x).unwrap_or(0);
        point.with_updates([(y, target_y)])
    }

    fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
        let x = *self.support.first().unwrap();
        let y = *self.owned.first().unwrap();
        if point.get(x).unwrap_or(0) + point.get(y).unwrap_or(0) == 1 {
            lazy::LazyVerdict::accept()
        } else {
            lazy::LazyVerdict::reject([lazy::LazyCut::eq(x + y, 1)])
        }
    }
}

struct BadForeignCutCallback {
    support: Vec<model::Var>,
    foreign: model::Var,
}

impl lazy::LazyCallback for BadForeignCutCallback {
    fn support(&self) -> &[model::Var] {
        &self.support
    }

    fn check(&self, _point: &lazy::Point) -> lazy::LazyVerdict {
        lazy::LazyVerdict::reject([lazy::LazyCut::le(self.foreign, 0)])
    }
}

struct BadNonViolatingCutCallback {
    support: Vec<model::Var>,
}

impl lazy::LazyCallback for BadNonViolatingCutCallback {
    fn support(&self) -> &[model::Var] {
        &self.support
    }

    fn check(&self, _point: &lazy::Point) -> lazy::LazyVerdict {
        let x = *self.support.first().unwrap();
        // Cut x <= 1 is trivially satisfied by any binary x in {0, 1}.
        lazy::LazyVerdict::reject([lazy::LazyCut::le(x, 1)])
    }
}

#[test]
fn pair_cap_and_subtour_tsp_lazy_callbacks_find_exact_optimal_solutions() {
    // 1. Pair cap under presolve + sequential
    let mut m = model::Model::new();
    let x = m.bin_var().unwrap();
    let y = m.bin_var().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    m.lazy_callback(PairCapCut {
        vars: [x, y],
        calls: Arc::clone(&calls),
    })
    .unwrap();
    m.maximize(3 * x + 2 * y).unwrap();

    let built = m.build().unwrap();
    let out = built.solve(&options::Options::default()).unwrap();
    support::assert_outcome_valid("pair_cap_lazy", &built, &out);
    assert!(calls.load(Ordering::Relaxed) >= 1);
    let outcome::Outcome::Optimal(opt) = out else {
        panic!("expected Optimal, got {out:?}");
    };
    assert_eq!(opt.objective(), &exact::Rational::from(3));
    assert_eq!(opt.get(x).unwrap(), &exact::Rational::ONE);
    assert_eq!(opt.get(y).unwrap(), &exact::Rational::ZERO);

    // 2. 4-node TSP with asymmetric costs where cheapest 2-matching has two 2-cycles:
    // Optimal single 4-cycle: 0->2->1->3->0 costs 1+10+1+10 vs 0->1->2->3->0.
    // Costs on undirected 6 edges (u<v):
    // (0,1)=1, (2,3)=1 (paired 2-cycles cost 2+2=4!), whereas crossing edges cost:
    // (0,2)=5, (1,3)=5, (0,3)=6, (1,2)=6.
    // Optimal TSP tour picks (0,1)=1, (2,3)=1, (0,2)=5, (1,3)=5 => cost 12.
    let mut tsp = model::Model::new();
    let mut edges = Vec::new();
    for &(u, v, cost) in &[
        (0_usize, 1_usize, 1_i64),
        (2, 3, 1),
        (0, 2, 5),
        (1, 3, 5),
        (0, 3, 6),
        (1, 2, 6),
    ] {
        let e = tsp.bin_var().unwrap();
        edges.push((u, v, cost, e));
    }
    // Degree 2 at every vertex 0..4
    for node in 0..4 {
        let inc: model::LinearExpr = edges
            .iter()
            .filter(|&&(u, v, _, _)| u == node || v == node)
            .map(|&(_, _, _, var)| (var, 1_i64))
            .collect();
        tsp.constrain(inc.eq(2)).unwrap();
    }
    let obj: model::LinearExpr = edges.iter().map(|&(_, _, c, v)| (v, c)).collect();
    tsp.minimize(obj).unwrap();

    let cb_specs: Vec<(usize, usize, model::Var)> =
        edges.iter().map(|&(u, v, _, var)| (u, v, var)).collect();
    let tsp_cb = SubtourTsp4::new(&cb_specs);
    let tsp_calls = Arc::clone(&tsp_cb.calls);
    tsp.lazy_callback(tsp_cb).unwrap();

    let tsp_built = tsp.build().unwrap();
    let tsp_out = tsp_built.solve(&options::Options::default()).unwrap();
    support::assert_outcome_valid("tsp4_lazy", &tsp_built, &tsp_out);
    assert!(tsp_calls.load(Ordering::Relaxed) >= 1);
    let outcome::Outcome::Optimal(tsp_opt) = tsp_out else {
        panic!("expected TSP4 Optimal, got {tsp_out:?}");
    };
    assert_eq!(tsp_opt.objective(), &exact::Rational::from(12));
}

#[test]
fn disjoint_support_owned_and_completion_work_while_overlapping_fails_build() {
    // 1. Overlapping support() and owned() rejected at Model::build()
    let mut overlap = model::Model::new();
    let a = overlap.bin_var().unwrap();
    overlap
        .lazy_callback(OwnedRepairCallback {
            support: vec![a],
            owned: vec![a],
        })
        .unwrap();
    overlap.minimize(a).unwrap();
    assert!(matches!(
        overlap.build(),
        Err(model::BuildError::InvalidLazyFamily { .. })
    ));

    // 2. Valid disjoint support() + owned() repairs and solves cleanly
    let mut ok = model::Model::new();
    let s = ok.bin_var().unwrap();
    let w = ok.bin_var().unwrap();
    ok.lazy_callback(OwnedRepairCallback {
        support: vec![s],
        owned: vec![w],
    })
    .unwrap();
    ok.maximize(3 * s + w).unwrap();
    let built = ok.build().unwrap();
    let out = built.solve(&options::Options::default()).unwrap();
    support::assert_outcome_valid("owned_repair", &built, &out);
    let outcome::Outcome::Optimal(opt) = out else {
        panic!("expected Optimal, got {out:?}");
    };
    assert_eq!(opt.objective(), &exact::Rational::from(3));
    assert_eq!(opt.get(s).unwrap(), &exact::Rational::ONE);
    assert_eq!(opt.get(w).unwrap(), &exact::Rational::ZERO);
}

#[test]
fn invalid_or_non_violating_lazy_cuts_and_parallel_determinism() {
    // 1. Out-of-scope variable in LazyCut produces SolveError::InvalidLazyCut
    let mut m_foreign_cut = model::Model::new();
    let x = m_foreign_cut.bin_var().unwrap();
    let mut other = model::Model::new();
    let _o0 = other.bin_var().unwrap();
    let foreign_var = other.bin_var().unwrap();
    m_foreign_cut
        .lazy_callback(BadForeignCutCallback {
            support: vec![x],
            foreign: foreign_var,
        })
        .unwrap();
    m_foreign_cut.maximize(x).unwrap();
    let built_foreign = m_foreign_cut.build().unwrap();
    let res_foreign = built_foreign.solve(&options::Options::default());
    assert!(
        matches!(res_foreign, Err(outcome::SolveError::InvalidLazyCut { .. })),
        "expected InvalidLazyCut for foreign var, got {res_foreign:?}"
    );

    // 2. Non-violating cut from check() produces SolveError::InvalidLazyCut
    let mut m_nonviol = model::Model::new();
    let v = m_nonviol.bin_var().unwrap();
    m_nonviol
        .lazy_callback(BadNonViolatingCutCallback { support: vec![v] })
        .unwrap();
    m_nonviol.maximize(v).unwrap();
    let built_nonviol = m_nonviol.build().unwrap();
    let res_nonviol = built_nonviol.solve(&options::Options::default());
    assert!(
        matches!(res_nonviol, Err(outcome::SolveError::InvalidLazyCut { .. })),
        "expected InvalidLazyCut for non-violating cut, got {res_nonviol:?}"
    );

    // 3. Multi-worker parallel determinism with lazy callbacks
    let mut m_par = model::Model::new();
    let p0 = m_par.bin_var().unwrap();
    let p1 = m_par.bin_var().unwrap();
    let p2 = m_par.bin_var().unwrap();
    m_par
        .lazy_callback(PairCapCut {
            vars: [p0, p1],
            calls: Arc::new(AtomicUsize::new(0)),
        })
        .unwrap();
    m_par
        .lazy_callback(PairCapCut {
            vars: [p1, p2],
            calls: Arc::new(AtomicUsize::new(0)),
        })
        .unwrap();
    m_par.maximize(4 * p0 + 3 * p1 + 5 * p2).unwrap();
    let built_par = m_par.build().unwrap();

    let opts = options::Options::new()
        .with_effort(options::Effort::Thorough)
        .with_parallelism(options::Parallelism::workers(
            exec::WorkerCount::new(2).unwrap(),
        ));
    let out1 = built_par.solve(&opts).unwrap();
    let out2 = built_par.solve(&opts).unwrap();
    assert!(check::check_outcome(&built_par, &out1).is_ok());
    assert_eq!(out1.objective(), Some(&exact::Rational::from(9)));
    assert_eq!(out1.objective(), out2.objective());
    assert_eq!(out1.stats().nodes, out2.stats().nodes);
    assert_eq!(out1.stats().work_units, out2.stats().work_units);
}
