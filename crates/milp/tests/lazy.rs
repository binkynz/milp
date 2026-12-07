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
