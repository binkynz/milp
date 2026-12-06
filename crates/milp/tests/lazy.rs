#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use milp::{exact, lazy, model, options, solve};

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
        .with_budget(options::Budget::Ticks(options::work_ticks!(5_000)));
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
    assert_eq!(out.verdict(), solve::Verdict::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(3)));
}
