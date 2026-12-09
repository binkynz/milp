#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::str::FromStr as _;

use milp::{check, exact, lazy, model, options, solve};

struct NoAllSelected {
    vars: Vec<model::Var>,
}

impl lazy::LazyFamily for NoAllSelected {
    fn support(&self) -> &[model::Var] {
        &self.vars
    }

    fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
        let sum: i128 = self
            .vars
            .iter()
            .filter_map(|&v| point.int_value(v).map(i128::from))
            .sum();
        let limit = i64::try_from(self.vars.len().saturating_sub(1)).unwrap_or(0);
        if sum <= i128::from(limit) {
            lazy::LazyVerdict::Accept
        } else {
            let terms = self.vars.iter().map(|&v| (v, 1));
            lazy::LazyVerdict::Reject(vec![lazy::LazyCut::le(terms, limit)])
        }
    }

    fn separate(&self, point: &lazy::RelaxedPoint, out: &mut Vec<lazy::LazyCut>) {
        let sum: f64 = self.vars.iter().filter_map(|&v| point.value(v)).sum();
        let limit = self.vars.len().saturating_sub(1);
        if sum > (limit as f64) + 1e-6 {
            let terms = self.vars.iter().map(|&v| (v, 1));
            out.push(lazy::LazyCut::le(terms, i64::try_from(limit).unwrap_or(0)));
        }
    }
}

struct ActivationCharge {
    open_vars: Vec<model::Var>,
    charge_var: model::Var,
}

impl lazy::LazyFamily for ActivationCharge {
    fn support(&self) -> &[model::Var] {
        &self.open_vars
    }

    fn owned(&self) -> &[model::Var] {
        std::slice::from_ref(&self.charge_var)
    }

    fn evaluate_owned(&self, support_vals: &[i64], owned_out: &mut [i64]) -> lazy::LazyEvaluated {
        let Some(slot) = owned_out.first_mut() else {
            return lazy::LazyEvaluated::Unsupported;
        };
        let count: i64 = support_vals
            .iter()
            .copied()
            .fold(0_i64, i64::saturating_add);
        *slot = if count == 0 {
            0
        } else {
            10_i64.saturating_add(4_i64.saturating_mul(count))
        };
        lazy::LazyEvaluated::Evaluated
    }

    fn complete(&self, point: &lazy::Point) -> Option<lazy::Point> {
        let count: i64 = self
            .open_vars
            .iter()
            .filter_map(|&v| point.int_value(v))
            .fold(0_i64, i64::saturating_add);
        let required = if count == 0 {
            0
        } else {
            10_i64.saturating_add(4_i64.saturating_mul(count))
        };
        point.with_values([(self.charge_var, required)])
    }

    fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
        let active: Vec<model::Var> = self
            .open_vars
            .iter()
            .copied()
            .filter(|&v| point.int_value(v) == Some(1))
            .collect();
        let count = i64::try_from(active.len()).unwrap_or(0);
        let required = if count == 0 {
            0
        } else {
            10_i64.saturating_add(4_i64.saturating_mul(count))
        };
        let current = point.int_value(self.charge_var).unwrap_or(0);
        if current >= required {
            lazy::LazyVerdict::Accept
        } else {
            let mut terms: Vec<(model::Var, i64)> =
                active.iter().map(|&v| (v, -required)).collect();
            terms.push((self.charge_var, 1));
            let rhs = required.saturating_mul(1_i64.saturating_sub(count));
            lazy::LazyVerdict::Reject(vec![lazy::LazyCut::ge(terms, rhs)])
        }
    }
}

#[test]
fn lazy_family_integral_and_fractional_separation() {
    let mut b = model::Builder::new();
    let (v0, v1, v2) = (
        b.add_binary().unwrap(),
        b.add_binary().unwrap(),
        b.add_binary().unwrap(),
    );
    b.set_objective(model::Sense::Maximize, [(v0, 4), (v1, 3), (v2, 2)])
        .unwrap();
    b.add_lazy_family(NoAllSelected {
        vars: vec![v0, v1, v2],
    })
    .unwrap();
    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(7)));
    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(v0), Some(1));
    assert_eq!(sol.int_value(v1), Some(1));
    assert_eq!(sol.int_value(v2), Some(0));
}

#[test]
fn lazy_family_evaluate_owned_activation_charge() {
    let mut b = model::Builder::new();
    let (a, c) = (b.add_binary().unwrap(), b.add_binary().unwrap());
    let charge = b.add_integer(0, 100).unwrap();
    b.add_ge([(a, 1), (c, 1)], 1).unwrap();
    b.set_objective(model::Sense::Minimize, [(a, 20), (c, 25), (charge, 1)])
        .unwrap();
    b.add_lazy_family(ActivationCharge {
        open_vars: vec![a, c],
        charge_var: charge,
    })
    .unwrap();

    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(34)));
    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(a), Some(1));
    assert_eq!(sol.int_value(c), Some(0));
    assert_eq!(sol.int_value(charge), Some(14));

    let mut b2 = model::Builder::new();
    let (a2, c2) = (b2.add_binary().unwrap(), b2.add_binary().unwrap());
    let charge2 = b2.add_integer(0, 100).unwrap();
    b2.add_eq([(a2, 1), (c2, 1)], 2).unwrap();
    b2.set_objective(model::Sense::Minimize, [(a2, 20), (c2, 25), (charge2, 1)])
        .unwrap();
    b2.add_lazy_family(ActivationCharge {
        open_vars: vec![a2, c2],
        charge_var: charge2,
    })
    .unwrap();
    let out2 = b2
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out2.status(), solve::Status::Optimal);
    assert_eq!(out2.objective(), Some(&exact::Rational::from(63)));
    let sol2 = out2.solution().unwrap();
    assert_eq!(sol2.int_value(a2), Some(1));
    assert_eq!(sol2.int_value(c2), Some(1));
    assert_eq!(sol2.int_value(charge2), Some(18));
}

#[test]
fn lazy_family_fail_closed_on_invalid_cuts_default_and_search_only() {
    #[derive(Clone, Copy)]
    enum BadKind {
        EmptyList,
        EmptyTerms,
        OutOfSupport,
        NotViolated,
    }
    struct BadFamily {
        support: Vec<model::Var>,
        outsider: model::Var,
        kind: BadKind,
    }
    impl lazy::LazyFamily for BadFamily {
        fn support(&self) -> &[model::Var] {
            &self.support
        }
        fn check(&self, _point: &lazy::Point) -> lazy::LazyVerdict {
            let first = *self.support.first().unwrap();
            match self.kind {
                BadKind::EmptyList => lazy::LazyVerdict::Reject(Vec::new()),
                BadKind::EmptyTerms => {
                    lazy::LazyVerdict::Reject(vec![lazy::LazyCut::le([(first, 0)], 0)])
                }
                BadKind::OutOfSupport => {
                    lazy::LazyVerdict::Reject(vec![lazy::LazyCut::le([(self.outsider, 1)], 0)])
                }
                BadKind::NotViolated => {
                    lazy::LazyVerdict::Reject(vec![lazy::LazyCut::le([(first, 1)], 10)])
                }
            }
        }
    }

    for opts in [options::Options::default(), options::Options::search_only()] {
        for kind in [
            BadKind::EmptyList,
            BadKind::EmptyTerms,
            BadKind::OutOfSupport,
            BadKind::NotViolated,
        ] {
            let mut b = model::Builder::new();
            let x = b.add_binary().unwrap();
            let y = b.add_binary().unwrap();
            b.set_objective(model::Sense::Maximize, [(x, 5), (y, 1)])
                .unwrap();
            b.add_lazy_family(BadFamily {
                support: vec![x],
                outsider: y,
                kind,
            })
            .unwrap();
            let res = b.build().unwrap().solve(&opts);
            assert!(
                matches!(res, Err(solve::SolveError::InvalidLazyCut { .. })),
                "expected InvalidLazyCut, got {res:?}"
            );
        }
    }
}

#[test]
fn lazy_family_build_rejects_continuous_or_overlapping_vars() {
    struct BadSupport(Vec<model::Var>, Vec<model::Var>);
    impl lazy::LazyFamily for BadSupport {
        fn support(&self) -> &[model::Var] {
            &self.0
        }
        fn owned(&self) -> &[model::Var] {
            &self.1
        }
        fn check(&self, _point: &lazy::Point) -> lazy::LazyVerdict {
            lazy::LazyVerdict::Accept
        }
    }

    let mut b = model::Builder::new();
    let c = b.add_continuous(0, 5).unwrap();
    b.set_objective(model::Sense::Minimize, [(c, 1)]).unwrap();
    b.add_lazy_family(BadSupport(vec![c], vec![])).unwrap();
    assert!(matches!(
        b.build(),
        Err(model::BuildError::InvalidLazyFamily { .. })
    ));

    let mut b2 = model::Builder::new();
    let x = b2.add_binary().unwrap();
    b2.set_objective(model::Sense::Minimize, [(x, 1)]).unwrap();
    b2.add_lazy_family(BadSupport(vec![x], vec![x])).unwrap();
    assert!(matches!(
        b2.build(),
        Err(model::BuildError::InvalidLazyFamily { .. })
    ));
}

#[test]
fn lazy_family_owned_half_bounded_var_not_falsely_unbounded() {
    struct CapOwned {
        trigger: model::Var,
        owned_var: model::Var,
    }
    impl lazy::LazyFamily for CapOwned {
        fn support(&self) -> &[model::Var] {
            std::slice::from_ref(&self.trigger)
        }
        fn owned(&self) -> &[model::Var] {
            std::slice::from_ref(&self.owned_var)
        }
        fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
            let val = point.int_value(self.owned_var).unwrap_or(0);
            if val <= 5 {
                lazy::LazyVerdict::Accept
            } else {
                lazy::LazyVerdict::Reject(vec![lazy::LazyCut::le([(self.owned_var, 1)], 5)])
            }
        }
    }

    let mut b = model::Builder::new();
    let trigger = b.add_binary().unwrap();
    let owned_var = b.add_nonnegative_integer().unwrap();
    b.set_objective(model::Sense::Maximize, [(owned_var, 1)])
        .unwrap();
    b.add_lazy_family(CapOwned { trigger, owned_var }).unwrap();

    let opts = options::Options::default()
        .with_budget(options::Budget::Units(options::work_units!(5_000)));
    let out = b.build().unwrap().solve(&opts).unwrap();
    assert_ne!(out.status(), solve::Status::Unbounded);
    assert_ne!(out.status(), solve::Status::InfeasibleOrUnbounded);
    assert!(out.ray().is_none());
}

#[test]
fn lazy_family_preserved_in_unbounded_twin_never_claims_unbounded_if_infeasible() {
    struct RequirePositiveX {
        x: model::Var,
    }
    impl lazy::LazyFamily for RequirePositiveX {
        fn support(&self) -> &[model::Var] {
            std::slice::from_ref(&self.x)
        }
        fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
            let val = point.int_value(self.x).unwrap_or(0);
            if val >= 1 {
                lazy::LazyVerdict::Accept
            } else {
                lazy::LazyVerdict::Reject(vec![lazy::LazyCut::ge([(self.x, 1)], 1)])
            }
        }
    }

    let mut b = model::Builder::new();
    let x = b.add_integer(0, 0).unwrap();
    let y = b.add_nonnegative_integer().unwrap();
    b.set_objective(model::Sense::Maximize, [(y, 1)]).unwrap();
    b.add_lazy_family(RequirePositiveX { x }).unwrap();

    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_ne!(out.status(), solve::Status::Unbounded);
    assert!(out.solution().is_none());
}

#[test]
fn lazy_family_fractional_capabilities_and_locks_override() {
    struct FractionalSum {
        vars: Vec<model::Var>,
    }
    impl lazy::LazyFamily for FractionalSum {
        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::Fractional
        }

        fn support(&self) -> &[model::Var] {
            &self.vars
        }

        fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
            let sum: i64 = self.vars.iter().filter_map(|&v| point.int_value(v)).sum();
            if sum <= 1 {
                lazy::LazyVerdict::Accept
            } else {
                lazy::LazyVerdict::Reject(vec![lazy::LazyCut::le(
                    self.vars.iter().map(|&v| (v, 1)),
                    1,
                )])
            }
        }

        fn separate(&self, point: &lazy::RelaxedPoint, out: &mut Vec<lazy::LazyCut>) {
            let sum: f64 = self.vars.iter().filter_map(|&v| point.value(v)).sum();
            if sum > 1.0 + 1e-6 {
                out.push(lazy::LazyCut::le(self.vars.iter().map(|&v| (v, 1)), 1));
            }
        }

        fn locks(&self, _var: model::Var) -> Option<lazy::Locks> {
            Some(lazy::Locks::new(0, 1))
        }
    }

    let mut b = model::Builder::new();
    let x = b.add_binary().unwrap();
    let y = b.add_binary().unwrap();
    b.set_objective(model::Sense::Maximize, [(x, 3), (y, 2)])
        .unwrap();
    b.add_lazy_family(FractionalSum { vars: vec![x, y] })
        .unwrap();

    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(3)));
}

#[test]
fn lazy_cut_try_constructors_and_relaxed_point_unscaling() {
    use std::str::FromStr as _;
    use std::sync::{Arc, Mutex};

    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();

    let cut_le = lazy::LazyCut::try_le([], dec("1.5")).unwrap();
    assert_eq!(cut_le.terms(), &[]);
    let cut_ge = lazy::LazyCut::try_ge([], rat(1, 2)).unwrap();
    assert_eq!(cut_ge.range(), model::Range::at_least(1));
    let cut_eq = lazy::LazyCut::try_eq([], 3).unwrap();
    assert_eq!(cut_eq.range(), model::Range::equal(3));
    let cut_btw = lazy::LazyCut::try_between([], dec("1.0"), dec("3.0")).unwrap();
    assert_eq!(cut_btw.range(), model::Range::between(1, 3).unwrap());
    assert_eq!(
        lazy::LazyCut::try_between([], dec("2.0"), dec("1.0")),
        Err(exact::ScalingError::CrossedRange)
    );

    struct ScaledContinuousObserverFamily {
        x: model::Var,
        y: model::Var,
        c: model::Var,
        support: Vec<model::Var>,
        observed_c: Arc<Mutex<Vec<f64>>>,
    }

    impl lazy::LazyFamily for ScaledContinuousObserverFamily {
        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::Fractional
        }

        fn support(&self) -> &[model::Var] {
            &self.support
        }

        fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
            let xv = point.int_value(self.x).unwrap_or(0);
            let yv = point.int_value(self.y).unwrap_or(0);
            if xv + yv <= 1 {
                lazy::LazyVerdict::Accept
            } else {
                // 0.5*x + 0.5*y <= 0.5  <=>  x + y <= 1
                let half = exact::Decimal::from_str("0.5").unwrap();
                let cut =
                    lazy::LazyCut::try_le([(self.x, half.clone()), (self.y, half.clone())], half)
                        .unwrap();
                lazy::LazyVerdict::Reject(vec![cut])
            }
        }

        fn separate(&self, point: &lazy::RelaxedPoint, out: &mut Vec<lazy::LazyCut>) {
            if let Some(cv) = point.value(self.c)
                && let Ok(mut guard) = self.observed_c.lock()
            {
                guard.push(cv);
            }
            let xv = point.value(self.x).unwrap_or(0.0);
            let yv = point.value(self.y).unwrap_or(0.0);
            if xv + yv > 1.0 + 1e-6 {
                // (1/3)*x + (1/3)*y <= 1/3  <=>  x + y <= 1
                let third = exact::Rational::new(1, 3).unwrap();
                let cut = lazy::LazyCut::try_le(
                    [(self.x, third.clone()), (self.y, third.clone())],
                    third,
                )
                .unwrap();
                out.push(cut);
            }
        }
    }

    let mut b = model::Builder::new();
    let x = b.add_binary().unwrap();
    let y = b.add_binary().unwrap();
    // Scaled continuous variable c in [0.25, 0.75] (s_c = 4, c' in [1, 3]).
    let c = b.add_continuous(dec("0.25"), dec("0.75")).unwrap();
    // 3*x + 2*y - 8*c <= 0 forces fractional c' (= 1.5 when x=1, y=0 -> c = 0.375).
    b.add_le([(x, 3), (y, 2), (c, -8)], 0).unwrap();
    b.set_objective(model::Sense::Maximize, [(x, 3), (y, 2), (c, -4)])
        .unwrap();
    let observed_c = Arc::new(Mutex::new(Vec::new()));
    b.add_lazy_family(ScaledContinuousObserverFamily {
        x,
        y,
        c,
        support: vec![x, y],
        observed_c: Arc::clone(&observed_c),
    })
    .unwrap();

    let opts = options::Options::default().with_presolve(options::Presolve::Disabled);
    let out = b.build().unwrap().solve(&opts).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    // Max at x = 1, y = 0, c = 0.375 => 3 + 0 - 4*(0.375) = 1.5 = 3/2.
    assert_eq!(out.objective(), Some(&rat(3, 2)));
    let obs = observed_c.lock().unwrap();
    assert!(!obs.is_empty());
    for &cv in obs.iter() {
        assert!(
            (0.25 - 1e-9..=0.75 + 1e-9).contains(&cv),
            "expected unscaled c in [0.25, 0.75], got {cv}"
        );
    }
}

#[test]
fn lazy_cut_try_le_ge_eq_between_with_decimal_and_rational_in_real_solve() {
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();

    // Integer support vars a, b, c in [0, 3], d binary, plus continuous scaled c_var in [0.25, 1.5].
    // The LazyFamily enforces:
    //   1) try_le (Decimal):  0.5*a + 0.5*b <= 1.5  (i.e. a + b <= 3)
    //   2) try_ge (Rational): (1/3)*b + (1/3)*c >= 2/3  (i.e. b + c >= 2)
    //   3) try_eq (Decimal):  if d == 1, 0.25*a == 0.25*(2) -> wait: unconditional cut if violated:
    //      Make a == 2*d enforced lazily via 0.25*a - 0.5*d == 0.0 (always valid!).
    //   4) try_between (Rational): 1/2 <= (1/2)*a + (1/4)*c <= 5/4 (i.e. 2 <= 2*a + c <= 5)
    // Maximize 5*a + 4*b + 3*c + 2*d - 2*c_var, with c_var >= 0.25 (so c_var = 0.25).
    // Valid max over integer constraints:
    //   a = 2*d => d in {0, 1} => a in {0, 2}.
    //   If d = 1, a = 2:
    //     a + b <= 3 => b <= 1.
    //     2*a + c <= 5 => 4 + c <= 5 => c <= 1.
    //     b + c >= 2 => b = 1, c = 1!
    //     obj = 5*2 + 4*1 + 3*1 + 2*1 - 2*(0.25) = 10 + 4 + 3 + 2 - 0.5 = 18.5 = 37/2.
    //   If d = 0, a = 0:
    //     b <= 3, 2 <= c <= 5 (c <= 3), b + c >= 2 => b = 3, c = 3 => 4*3 + 3*3 - 0.5 = 20.5?
    //     Wait: if a=0, b=3, c=3 -> 4*3 + 3*3 = 21 > 19!
    //     Let's force d = 1 or make objective favor a + d strongly, e.g. 8*a + 4*b + 3*c + 10*d - 2*c_var:
    //       At d=1, a=2, b=1, c=1: 16 + 4 + 3 + 10 - 0.5 = 32.5 = 65/2.
    //       At d=0, a=0, b=3, c=3: 0 + 12 + 9 + 0 - 0.5 = 20.5.
    //     And to ensure ALL 4 cuts can be triggered during search (initial relaxation/candidates try a=3, b=3, c=3, d=1, etc.),
    //     at unconstrained LP/initial integer point (a=3, b=3, c=3, d=1):
    //       - 0.5*a + 0.5*b = 3.0 > 1.5 -> triggers try_le!
    //       - 0.25*a - 0.5*d = 0.25 != 0 -> triggers try_eq!
    //       - (1/2)*a + (1/4)*c = 2.25 > 5/4 -> triggers try_between!
    //     Wait: what triggers try_ge (b + c >= 2)? Let's make objective -4*b - 3*c? No, then b=0, c=0 triggers try_ge!
    //     Let's use: maximize 8*a - 2*b - 3*c + 10*d - 2*c_var!
    //     Then unconstrained wants a=3, d=1, b=0, c=0!
    //       - b + c = 0 < 2 => triggers try_ge!
    //       - 0.25*a - 0.5*d = 0.25 != 0 => triggers try_eq!
    //       - if later a=2, b=2 -> triggers try_le (a+b <= 3)!
    //       - and a=2, c=2 -> 2*2 + 2 = 6 > 5 -> triggers try_between!
    //     Wait: with maximize 8*a - 2*b - 3*c + 10*d - 2*c_var:
    //       At d=1, a=2, b+c >= 2, min cost for (b, c) is b=2, c=0? Wait: try_le says a + b <= 3 => b <= 1!
    //       So b=1, c=1!
    //       obj = 16 - 2 - 3 + 10 - 0.5 = 20.5 = 41/2!
    //       Compare d=0, a=0, b+c >= 2: best is b=2, c=0 => -4 - 0.5 = -4.5.
    struct AllFourTryCutsFamily {
        a: model::Var,
        b: model::Var,
        c: model::Var,
        d: model::Var,
        support: Vec<model::Var>,
    }

    impl lazy::LazyFamily for AllFourTryCutsFamily {
        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::Fractional
        }

        fn support(&self) -> &[model::Var] {
            &self.support
        }

        fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
            let av = point.int_value(self.a).unwrap_or(0);
            let bv = point.int_value(self.b).unwrap_or(0);
            let cv = point.int_value(self.c).unwrap_or(0);
            let dv = point.int_value(self.d).unwrap_or(0);

            let mut cuts = Vec::new();
            if av + bv > 3 {
                let half = exact::Decimal::from_str("0.5").unwrap();
                let rhs = exact::Decimal::from_str("1.5").unwrap();
                cuts.push(
                    lazy::LazyCut::try_le([(self.a, half.clone()), (self.b, half)], rhs).unwrap(),
                );
            }
            if bv + cv < 2 {
                let third = exact::Rational::new(1, 3).unwrap();
                let rhs = exact::Rational::new(2, 3).unwrap();
                cuts.push(
                    lazy::LazyCut::try_ge([(self.b, third.clone()), (self.c, third)], rhs).unwrap(),
                );
            }
            if av != 2 * dv {
                let quarter = exact::Decimal::from_str("0.25").unwrap();
                let neg_half = exact::Decimal::from_str("-0.5").unwrap();
                let zero = exact::Decimal::from_str("0.0").unwrap();
                cuts.push(
                    lazy::LazyCut::try_eq([(self.a, quarter), (self.d, neg_half)], zero).unwrap(),
                );
            }
            if !(2..=5).contains(&(2 * av + cv)) {
                let half = exact::Rational::new(1, 2).unwrap();
                let quarter = exact::Rational::new(1, 4).unwrap();
                let lo = exact::Rational::new(1, 2).unwrap();
                let hi = exact::Rational::new(5, 4).unwrap();
                cuts.push(
                    lazy::LazyCut::try_between([(self.a, half), (self.c, quarter)], lo, hi)
                        .unwrap(),
                );
            }

            if cuts.is_empty() {
                lazy::LazyVerdict::Accept
            } else {
                lazy::LazyVerdict::Reject(cuts)
            }
        }

        fn separate(&self, point: &lazy::RelaxedPoint, out: &mut Vec<lazy::LazyCut>) {
            let av = point.value(self.a).unwrap_or(0.0);
            let bv = point.value(self.b).unwrap_or(0.0);
            let cv = point.value(self.c).unwrap_or(0.0);
            let dv = point.value(self.d).unwrap_or(0.0);
            if av + bv > 3.0 + 1e-6 {
                let half = exact::Decimal::from_str("0.5").unwrap();
                let rhs = exact::Decimal::from_str("1.5").unwrap();
                out.push(
                    lazy::LazyCut::try_le([(self.a, half.clone()), (self.b, half)], rhs).unwrap(),
                );
            }
            if bv + cv < 2.0 - 1e-6 {
                let third = exact::Rational::new(1, 3).unwrap();
                let rhs = exact::Rational::new(2, 3).unwrap();
                out.push(
                    lazy::LazyCut::try_ge([(self.b, third.clone()), (self.c, third)], rhs).unwrap(),
                );
            }
            if (av - 2.0 * dv).abs() > 1e-6 {
                let quarter = exact::Decimal::from_str("0.25").unwrap();
                let neg_half = exact::Decimal::from_str("-0.5").unwrap();
                let zero = exact::Decimal::from_str("0.0").unwrap();
                out.push(
                    lazy::LazyCut::try_eq([(self.a, quarter), (self.d, neg_half)], zero).unwrap(),
                );
            }
            let act = 2.0 * av + cv;
            if !(2.0 - 1e-6..=5.0 + 1e-6).contains(&act) {
                let half = exact::Rational::new(1, 2).unwrap();
                let quarter = exact::Rational::new(1, 4).unwrap();
                let lo = exact::Rational::new(1, 2).unwrap();
                let hi = exact::Rational::new(5, 4).unwrap();
                out.push(
                    lazy::LazyCut::try_between([(self.a, half), (self.c, quarter)], lo, hi)
                        .unwrap(),
                );
            }
        }
    }

    let mut builder = model::Builder::new();
    let a = builder.add_integer(0, 3).unwrap();
    let b = builder.add_integer(0, 3).unwrap();
    let c = builder.add_integer(0, 3).unwrap();
    let d = builder.add_binary().unwrap();
    let c_var = builder.add_continuous(dec("0.25"), dec("1.5")).unwrap();
    builder
        .set_objective(
            model::Sense::Maximize,
            [(a, 8), (b, -2), (c, -3), (d, 10), (c_var, -2)],
        )
        .unwrap();
    builder
        .add_lazy_family(AllFourTryCutsFamily {
            a,
            b,
            c,
            d,
            support: vec![a, b, c, d],
        })
        .unwrap();

    let mdl = builder.build().unwrap();
    let out = mdl.solve(&options::Options::default()).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&rat(41, 2)));
    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(a), Some(2));
    assert_eq!(sol.int_value(b), Some(1));
    assert_eq!(sol.int_value(c), Some(1));
    assert_eq!(sol.int_value(d), Some(1));
    assert_eq!(sol.value(c_var), Some(&rat(1, 4)));
    assert_eq!(
        check::check_model(&mdl, sol, check::CheckMode::Integral).unwrap(),
        vec![rat(41, 2)]
    );
}

#[test]
fn root_cuts_fractional_lazy_separation_observes_fractional_points_and_cuts() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    struct FractionalRootSeparator {
        x: model::Var,
        y: model::Var,
        support: Vec<model::Var>,
        observed_fractional: Arc<Mutex<Vec<(f64, f64)>>>,
        cuts_emitted: Arc<AtomicUsize>,
    }

    impl lazy::LazyFamily for FractionalRootSeparator {
        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::Fractional
        }

        fn support(&self) -> &[model::Var] {
            &self.support
        }

        fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
            let xv = point.int_value(self.x).unwrap_or(0);
            let yv = point.int_value(self.y).unwrap_or(0);
            if xv + yv <= 1 {
                lazy::LazyVerdict::Accept
            } else {
                lazy::LazyVerdict::Reject(vec![lazy::LazyCut::le([(self.x, 1), (self.y, 1)], 1)])
            }
        }

        fn separate(&self, point: &lazy::RelaxedPoint, out: &mut Vec<lazy::LazyCut>) {
            let xv = point.value(self.x).unwrap_or(0.0);
            let yv = point.value(self.y).unwrap_or(0.0);
            let x_frac = (xv - xv.round()).abs() > 0.05;
            let y_frac = (yv - yv.round()).abs() > 0.05;
            if (x_frac || y_frac)
                && let Ok(mut guard) = self.observed_fractional.lock()
            {
                guard.push((xv, yv));
            }
            if xv + yv > 1.0 + 1e-6 {
                self.cuts_emitted.fetch_add(1, Ordering::Relaxed);
                out.push(lazy::LazyCut::le([(self.x, 1), (self.y, 1)], 1));
            }
        }
    }

    for presolve in [options::Presolve::Enabled, options::Presolve::Disabled] {
        let mut b = model::Builder::new();
        let x = b.add_integer(0, 2).unwrap();
        let y = b.add_integer(0, 2).unwrap();
        // Coprime 2u + 3v <= 7, 3u + 2v <= 7 keeps root LP strictly fractional at (1.4, 1.4)
        // even under full presolve, until separate_fractional emits x + y <= 1.
        b.add_le([(x, 2), (y, 3)], 7).unwrap();
        b.add_le([(x, 3), (y, 2)], 7).unwrap();
        b.set_objective(model::Sense::Maximize, [(x, 10), (y, 11)])
            .unwrap();

        let observed_fractional = Arc::new(Mutex::new(Vec::new()));
        let cuts_emitted = Arc::new(AtomicUsize::new(0));
        b.add_lazy_family(FractionalRootSeparator {
            x,
            y,
            support: vec![x, y],
            observed_fractional: Arc::clone(&observed_fractional),
            cuts_emitted: Arc::clone(&cuts_emitted),
        })
        .unwrap();

        let mdl = b.build().unwrap();
        let opts = options::Options::default().with_presolve(presolve);
        let out = mdl.solve(&opts).unwrap();
        assert_eq!(out.status(), solve::Status::Optimal);
        assert_eq!(out.objective(), Some(&exact::Rational::from(11)));
        let sol = out.solution().unwrap();
        assert_eq!(sol.int_value(x), Some(0));
        assert_eq!(sol.int_value(y), Some(1));
        assert_eq!(
            check::check_model(&mdl, sol, check::CheckMode::Integral).unwrap(),
            vec![exact::Rational::from(11)]
        );
        assert!(
            !observed_fractional.lock().unwrap().is_empty(),
            "expected separate() to see fractional root LP point with presolve={presolve:?}"
        );
        assert!(
            cuts_emitted.load(Ordering::Relaxed) >= 1,
            "expected separate() to emit fractional cut with presolve={presolve:?}"
        );
    }
}

#[test]
fn root_cuts_captures_all_int_lazy_rejection_and_resolves_cleanly() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Optimal case (Presolve::Disabled + Presolve::Enabled):
    //    - With Presolve::Disabled: 2x + 2y <= 3 gives fractional LP (1, 0.5, 1) -> root_cuts
    //      separates x + y <= 1 -> step.all_int at (1, 0, 1) -> lazy check rejects -> lifts x + z <= 1.
    //    - With Presolve::Enabled: 2u + 3v <= 7, 3u + 2v <= 7 (u,v in [0,2]) stays fractional
    //      at (1.4, 1.4, 1) -> root_cuts cuts -> step.all_int -> lazy check rejects iteratively.
    struct NoBothWithZ {
        x: model::Var,
        y: model::Var,
        z: model::Var,
        support: Vec<model::Var>,
        checks: Arc<AtomicUsize>,
    }

    impl lazy::LazyFamily for NoBothWithZ {
        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::IntegralOnly
        }

        fn support(&self) -> &[model::Var] {
            &self.support
        }

        fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
            self.checks.fetch_add(1, Ordering::Relaxed);
            let xv = point.int_value(self.x).unwrap_or(0);
            let yv = point.int_value(self.y).unwrap_or(0);
            let zv = point.int_value(self.z).unwrap_or(0);
            let mut cuts = Vec::new();
            if xv + zv > 1 {
                cuts.push(lazy::LazyCut::le([(self.x, 1), (self.z, 1)], 1));
            }
            if yv + zv > 1 {
                cuts.push(lazy::LazyCut::le([(self.y, 1), (self.z, 1)], 1));
            }
            if cuts.is_empty() {
                lazy::LazyVerdict::Accept
            } else {
                lazy::LazyVerdict::Reject(cuts)
            }
        }
    }

    for presolve in [options::Presolve::Disabled, options::Presolve::Enabled] {
        let mut b = model::Builder::new();
        let x = b.add_binary().unwrap();
        let y = b.add_binary().unwrap();
        let z = b.add_binary().unwrap();
        b.add_le([(x, 2), (y, 2)], 3).unwrap();
        b.set_objective(model::Sense::Maximize, [(x, 6), (y, 4), (z, 5)])
            .unwrap();
        let checks = Arc::new(AtomicUsize::new(0));
        b.add_lazy_family(NoBothWithZ {
            x,
            y,
            z,
            support: vec![x, y, z],
            checks: Arc::clone(&checks),
        })
        .unwrap();
        let mdl = b.build().unwrap();
        let out = mdl
            .solve(&options::Options::default().with_presolve(presolve))
            .unwrap();
        assert_eq!(out.status(), solve::Status::Optimal);
        assert_eq!(out.objective(), Some(&exact::Rational::from(6)));
        let sol = out.solution().unwrap();
        assert_eq!(sol.int_value(x), Some(1));
        assert_eq!(sol.int_value(y), Some(0));
        assert_eq!(sol.int_value(z), Some(0));
        assert!(checks.load(Ordering::Relaxed) >= 1);
    }

    // Multi-round step.all_int lazy rejection under full presolve (coprime fractional initial LP).
    struct IterativeCutFamily {
        u: model::Var,
        v: model::Var,
        z: model::Var,
        support: Vec<model::Var>,
        checks: Arc<AtomicUsize>,
    }

    impl lazy::LazyFamily for IterativeCutFamily {
        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::IntegralOnly
        }

        fn support(&self) -> &[model::Var] {
            &self.support
        }

        fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
            self.checks.fetch_add(1, Ordering::Relaxed);
            let uv = point.int_value(self.u).unwrap_or(0);
            let vv = point.int_value(self.v).unwrap_or(0);
            let zv = point.int_value(self.z).unwrap_or(0);
            let mut cuts = Vec::new();
            if uv + vv > 1 {
                cuts.push(lazy::LazyCut::le([(self.u, 1), (self.v, 1)], 1));
            }
            if vv + zv > 1 {
                cuts.push(lazy::LazyCut::le([(self.v, 1), (self.z, 1)], 1));
            }
            if cuts.is_empty() {
                lazy::LazyVerdict::Accept
            } else {
                lazy::LazyVerdict::Reject(cuts)
            }
        }
    }

    let mut b_iter = model::Builder::new();
    let u = b_iter.add_integer(0, 2).unwrap();
    let v = b_iter.add_integer(0, 2).unwrap();
    let z = b_iter.add_binary().unwrap();
    b_iter.add_le([(u, 2), (v, 3)], 7).unwrap();
    b_iter.add_le([(u, 3), (v, 2)], 7).unwrap();
    b_iter
        .set_objective(model::Sense::Maximize, [(u, 10), (v, 11), (z, 5)])
        .unwrap();
    let iter_checks = Arc::new(AtomicUsize::new(0));
    b_iter
        .add_lazy_family(IterativeCutFamily {
            u,
            v,
            z,
            support: vec![u, v, z],
            checks: Arc::clone(&iter_checks),
        })
        .unwrap();
    let mdl_iter = b_iter.build().unwrap();
    let out_iter = mdl_iter.solve(&options::Options::default()).unwrap();
    assert_eq!(out_iter.status(), solve::Status::Optimal);
    // (u=1, v=0, z=1) gives 10 + 0 + 5 = 15, vs (u=0, v=1, z=0) = 11.
    assert_eq!(out_iter.objective(), Some(&exact::Rational::from(15)));
    let sol_iter = out_iter.solution().unwrap();
    assert_eq!(sol_iter.int_value(u), Some(1));
    assert_eq!(sol_iter.int_value(v), Some(0));
    assert_eq!(sol_iter.int_value(z), Some(1));
    assert!(iter_checks.load(Ordering::Relaxed) >= 1);

    // 2. Infeasible case: root_cuts turns LP all_int at (1, 0, 1), lazy cut x + y + z >= 3 is
    //    contradicted by x + y <= 1, proving infeasibility cleanly inside run_root_cuts.
    struct RequireAllThree {
        x: model::Var,
        y: model::Var,
        z: model::Var,
        support: Vec<model::Var>,
    }

    impl lazy::LazyFamily for RequireAllThree {
        fn support(&self) -> &[model::Var] {
            &self.support
        }

        fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
            let sum = point.int_value(self.x).unwrap_or(0)
                + point.int_value(self.y).unwrap_or(0)
                + point.int_value(self.z).unwrap_or(0);
            if sum >= 3 {
                lazy::LazyVerdict::Accept
            } else {
                lazy::LazyVerdict::Reject(vec![lazy::LazyCut::ge(
                    [(self.x, 1), (self.y, 1), (self.z, 1)],
                    3,
                )])
            }
        }
    }

    for presolve in [options::Presolve::Disabled, options::Presolve::Enabled] {
        let mut b_inf = model::Builder::new();
        let xi = b_inf.add_binary().unwrap();
        let yi = b_inf.add_binary().unwrap();
        let zi = b_inf.add_binary().unwrap();
        b_inf.add_le([(xi, 2), (yi, 2)], 3).unwrap();
        b_inf
            .set_objective(model::Sense::Maximize, [(xi, 6), (yi, 4), (zi, 5)])
            .unwrap();
        b_inf
            .add_lazy_family(RequireAllThree {
                x: xi,
                y: yi,
                z: zi,
                support: vec![xi, yi, zi],
            })
            .unwrap();
        let out_inf = b_inf
            .build()
            .unwrap()
            .solve(&options::Options::default().with_presolve(presolve))
            .unwrap();
        assert_eq!(out_inf.status(), solve::Status::Infeasible);
    }
}

#[test]
fn tree_cuts_fractional_lazy_separation_runs_in_branching_nodes() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    struct TreeFractionalSep {
        b0: model::Var,
        x: model::Var,
        y: model::Var,
        support: Vec<model::Var>,
        tree_frac_seen: Arc<Mutex<Vec<(f64, f64, f64)>>>,
        cuts_emitted: Arc<AtomicUsize>,
    }

    impl lazy::LazyFamily for TreeFractionalSep {
        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::Fractional
        }

        fn support(&self) -> &[model::Var] {
            &self.support
        }

        fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
            let xv = point.int_value(self.x).unwrap_or(0);
            let yv = point.int_value(self.y).unwrap_or(0);
            if xv + yv <= 1 {
                lazy::LazyVerdict::Accept
            } else {
                lazy::LazyVerdict::Reject(vec![lazy::LazyCut::le([(self.x, 1), (self.y, 1)], 1)])
            }
        }

        fn separate(&self, point: &lazy::RelaxedPoint, out: &mut Vec<lazy::LazyCut>) {
            let b0v = point.value(self.b0).unwrap_or(0.0);
            let xv = point.value(self.x).unwrap_or(0.0);
            let yv = point.value(self.y).unwrap_or(0.0);
            if b0v < 0.1
                && xv > 0.05
                && xv < 0.95
                && yv > 0.05
                && yv < 0.95
                && let Ok(mut g) = self.tree_frac_seen.lock()
            {
                g.push((b0v, xv, yv));
            }
            if xv + yv > 1.0 + 1e-6 {
                self.cuts_emitted.fetch_add(1, Ordering::Relaxed);
                out.push(lazy::LazyCut::le([(self.x, 1), (self.y, 1)], 1));
            }
        }
    }

    // Build a problem where root LP prefers b0 = 1 (keeping x = y = 0 at root), while a non-tight
    // multi-item knapsack forces >= 8 nodes to close b0 = 1 before branching into b0 = 0 where
    // (x, y) becomes strictly fractional in tree_cuts.
    let mut b = model::Builder::new();
    let b0 = b.add_binary().unwrap();
    let x = b.add_binary().unwrap();
    let y = b.add_binary().unwrap();
    let a = b.add_continuous(0, 1).unwrap();
    // Odd weights modulo 4 (5, 9, 13, 17, 21, 25): no subset of <= 3 sums to >= 62? Wait: 17+21+25=63.
    // Instead: weights [11, 13, 17, 19, 23, 29], cap 50 -> max integer sum < 50 (e.g. 29+19=48).
    // Give b0 a requirement: 50*b0 <= sum w_i z_i where z_i in [0, 1] are integer vars with
    // cap 50 on a single-row knapsack? Wait: use general integers z_i in [0, 3] with distinct
    // weights [100, 101, 103, 107, 109, 113] and cap 250 -> integer max is 226 < 250!
    // Because z_i in [0, 3], 250*b0 <= sum w_i z_i allows b0 = 1 at root LP (sum = 250) while no
    // integer assignment reaches 250, forcing tree exploration before settling b0 = 0!
    let weights = [100_i64, 101, 103, 107, 109, 113];
    let zs: Vec<model::Var> = (0..weights.len())
        .map(|_| b.add_integer(0, 3).unwrap())
        .collect();
    b.add_le(zs.iter().copied().zip(weights), 250).unwrap();
    let mut b0_terms: Vec<(model::Var, i64)> = zs.iter().copied().zip(weights).collect();
    b0_terms.push((b0, -250));
    b.add_ge(b0_terms, 0).unwrap();

    // When b0 = 1, x = 0 and y = 0; when b0 = 0, (x, y, a) has fractional relaxation (2/3, 2/3, 0).
    b.add_le([(x, 1), (b0, 1)], 1).unwrap();
    b.add_le([(y, 1), (b0, 1)], 1).unwrap();
    b.add_le([(x, 3), (a, -1)], 2).unwrap();
    b.add_le([(y, 3), (a, -1)], 2).unwrap();

    let mut obj_terms: Vec<(model::Var, i64)> = zs.iter().copied().zip(weights).collect();
    obj_terms.extend([(b0, 100), (x, 9), (y, 9), (a, -8)]);
    b.set_objective(model::Sense::Maximize, obj_terms).unwrap();

    let tree_frac_seen = Arc::new(Mutex::new(Vec::new()));
    let cuts_emitted = Arc::new(AtomicUsize::new(0));
    b.add_lazy_family(TreeFractionalSep {
        b0,
        x,
        y,
        support: vec![b0, x, y],
        tree_frac_seen: Arc::clone(&tree_frac_seen),
        cuts_emitted: Arc::clone(&cuts_emitted),
    })
    .unwrap();

    let mdl = b.build().unwrap();
    let out = mdl.solve(&options::Options::default()).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    // Max z sum is 113 * 2 = 226, b0 = 0, x + y = 1, a = 1 => 226 + 1 = 227.
    assert_eq!(out.objective(), Some(&exact::Rational::from(227)));
    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(b0), Some(0));
    assert_eq!(sol.int_value(x).unwrap() + sol.int_value(y).unwrap(), 1);
    assert_eq!(
        check::check_model(&mdl, sol, check::CheckMode::Integral).unwrap(),
        vec![exact::Rational::from(227)]
    );
    assert!(
        !tree_frac_seen.lock().unwrap().is_empty(),
        "expected separate() to run on fractional tree node when b0 = 0"
    );
    assert!(cuts_emitted.load(Ordering::Relaxed) >= 1);
}
