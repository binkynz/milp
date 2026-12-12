//! Primal-dual and primal integrals over deterministic work, recorded from solver progress events.
//!
//! Berthold, T. (2013). Measuring the impact of primal heuristics. Operations Research Letters
//! 41(6). The gap function is `γ(p, d) = 0` if `p = d`, `1` if either side is missing or
//! `p · d < 0`, and `|p − d| / max(|p|, |d|)` otherwise. The gap integral pairs the incumbent `p`
//! with the committed dual bound `d`; the primal integral pairs it with the published reference
//! value. Both run over `[0, W]` with `W = max(budget, work used)` and are divided by `W`: the
//! state at stop holds until `W`, except that a proof (optimal, infeasible, unbounded) sets the
//! gap to `0` from the stop onward. Dual bounds arrive with root bound improvements (root LP, cut
//! rounds, restarts) and epoch commits. Each `γ` is exact; only the area accumulates in `f64`,
//! which is fine for a report that never steers the solver. Single-objective runs only.

use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp::outcome;

/// Whether the run ended with a proof that closes the primal-dual gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Closure {
    /// Optimality, infeasibility, or unboundedness was proven.
    Proven,
    /// The run stopped with the gap still open.
    Open,
}

/// Final state of a run, applied at `work_used` before extending to the budget.
#[derive(Clone, Copy, Debug)]
pub struct Terminal<'a> {
    /// Reported incumbent objective, if any.
    pub objective: Option<&'a BigRational>,
    /// Reported dual bound, if any.
    pub bound: Option<&'a BigRational>,
    /// Proof status at stop.
    pub closure: Closure,
    /// Deterministic work units used by the run.
    pub work_used: u64,
    /// Deterministic work-unit budget.
    pub budget: u64,
}

/// Normalized integrals of one run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Integrals {
    /// Primal-dual gap integral divided by `W`.
    pub gap: f64,
    /// Primal gap integral against the reference divided by `W` (`None` without a reference).
    pub primal: Option<f64>,
}

/// Berthold gap function `γ(p, d)` evaluated exactly, rounded to `f64` for reporting.
#[must_use]
pub fn gap_function(primal: Option<&BigRational>, dual: Option<&BigRational>) -> f64 {
    let (Some(p), Some(d)) = (primal, dual) else {
        return 1.0;
    };
    if p == d {
        return 0.0;
    }
    if (p * d).is_negative() {
        return 1.0;
    }
    let denom = p.abs().max(d.abs());
    if denom.is_zero() {
        return 0.0;
    }
    ((p - d).abs() / denom).to_f64().unwrap_or(1.0)
}

/// [`outcome::Observer`] accumulating both integrals online in `O(1)` memory per run.
#[derive(Clone, Debug)]
pub struct GapRecorder {
    reference: Option<BigRational>,
    work: u64,
    primal: Option<BigRational>,
    dual: Option<BigRational>,
    gap: f64,
    primal_gap: f64,
    gap_area: f64,
    primal_area: f64,
}

impl GapRecorder {
    /// Starts at work `0` with no incumbent and no bound, against optional `reference`.
    #[must_use]
    pub const fn new(reference: Option<BigRational>) -> Self {
        Self {
            reference,
            work: 0,
            primal: None,
            dual: None,
            gap: 1.0,
            primal_gap: 1.0,
            gap_area: 0.0,
            primal_area: 0.0,
        }
    }

    fn advance(&mut self, work: u64) {
        if let Some(dw) = work.checked_sub(self.work).filter(|dw| *dw > 0) {
            let dw = dw as f64;
            self.gap_area += self.gap * dw;
            self.primal_area += self.primal_gap * dw;
            self.work = work;
        }
    }

    fn refresh(&mut self) {
        self.gap = gap_function(self.primal.as_ref(), self.dual.as_ref());
        self.primal_gap = gap_function(self.primal.as_ref(), self.reference.as_ref());
    }

    fn set(&mut self, primal: Option<&BigRational>, dual: Option<&BigRational>) {
        let mut changed = false;
        if let Some(p) = primal.filter(|p| self.primal.as_ref() != Some(*p)) {
            self.primal = Some(p.clone());
            changed = true;
        }
        if let Some(d) = dual.filter(|d| self.dual.as_ref() != Some(*d)) {
            self.dual = Some(d.clone());
            changed = true;
        }
        if changed {
            self.refresh();
        }
    }

    /// Applies `end` at its work, extends to `W = max(budget, work used)`, and normalizes.
    #[must_use]
    pub fn finish(mut self, end: &Terminal<'_>) -> Integrals {
        self.advance(end.work_used);
        self.set(end.objective, end.bound);
        if end.closure == Closure::Proven {
            self.gap = 0.0;
        }
        let horizon = end.budget.max(end.work_used).max(self.work).max(1);
        self.advance(horizon);
        let w = horizon as f64;
        Integrals {
            gap: (self.gap_area / w).clamp(0.0, 1.0),
            primal: self
                .reference
                .is_some()
                .then(|| (self.primal_area / w).clamp(0.0, 1.0)),
        }
    }
}

impl outcome::Observer for GapRecorder {
    fn on_event(&mut self, event: &outcome::ProgressEvent) {
        match event {
            outcome::ProgressEvent::IncumbentAccepted {
                level,
                objective,
                work_units,
            } if level.index() == 0 => {
                self.advance(*work_units);
                self.set(Some(&objective.to_big()), None);
            }
            outcome::ProgressEvent::DualBoundImproved {
                level,
                dual_bound,
                work_units,
            } if level.index() == 0 => {
                self.advance(*work_units);
                self.set(None, Some(&dual_bound.to_big()));
            }
            outcome::ProgressEvent::EpochCommitted {
                dual_bound,
                work_units,
                ..
            } => {
                self.advance(*work_units);
                let bound = dual_bound.as_ref().map(milp::exact::Rational::to_big);
                self.set(None, bound.as_ref());
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp::{exact, model, outcome};

    use crate::integral;

    fn q(n: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(n))
    }

    fn inc(rec: &mut integral::GapRecorder, value: i64, work: u64) {
        outcome::Observer::on_event(
            rec,
            &outcome::ProgressEvent::IncumbentAccepted {
                level: first_level(),
                objective: exact::Rational::from(value),
                work_units: work,
            },
        );
    }

    fn epoch(rec: &mut integral::GapRecorder, bound: i64, work: u64) {
        outcome::Observer::on_event(
            rec,
            &outcome::ProgressEvent::EpochCommitted {
                epoch: 0,
                nodes_explored: 0,
                dual_bound: Some(exact::Rational::from(bound)),
                work_units: work,
                tree_progress_ppm: 0,
                tree_remaining_work_units: None,
            },
        );
    }

    fn root_bound(rec: &mut integral::GapRecorder, level: model::LevelId, bound: i64, work: u64) {
        outcome::Observer::on_event(
            rec,
            &outcome::ProgressEvent::DualBoundImproved {
                level,
                dual_bound: exact::Rational::from(bound),
                work_units: work,
            },
        );
    }

    fn first_level() -> model::LevelId {
        let mut m = model::Model::new();
        let x = m.bin_var().unwrap();
        m.minimize(x).unwrap()
    }

    fn open_end(work_used: u64, budget: u64) -> integral::Terminal<'static> {
        integral::Terminal {
            objective: None,
            bound: None,
            closure: integral::Closure::Open,
            work_used,
            budget,
        }
    }

    #[test]
    fn gap_function_matches_definition() {
        assert!((integral::gap_function(None, Some(&q(1))) - 1.0).abs() < 1e-15);
        assert!((integral::gap_function(Some(&q(0)), Some(&q(0)))).abs() < 1e-15);
        assert!((integral::gap_function(Some(&q(-2)), Some(&q(3))) - 1.0).abs() < 1e-15);
        assert!((integral::gap_function(Some(&q(10)), Some(&q(8))) - 0.2).abs() < 1e-15);
        assert!((integral::gap_function(Some(&q(-8)), Some(&q(-10))) - 0.2).abs() < 1e-15);
        assert!((integral::gap_function(Some(&q(5)), Some(&q(0))) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn no_incumbent_integrates_to_one() {
        let mut rec = integral::GapRecorder::new(Some(q(7)));
        epoch(&mut rec, 3, 40);
        let got = rec.finish(&open_end(100, 100));
        assert!((got.gap - 1.0).abs() < 1e-12);
        assert_eq!(got.primal.map(|p| (p - 1.0).abs() < 1e-12), Some(true));
    }

    #[test]
    fn incumbent_then_proof_closes_gap_until_budget() {
        // Incumbent 10 at 20, bound 8 at 40 (γ = 0.2), proof at 60 of budget 100.
        let mut rec = integral::GapRecorder::new(Some(q(10)));
        inc(&mut rec, 10, 20);
        epoch(&mut rec, 8, 40);
        let ten = q(10);
        let got = rec.finish(&integral::Terminal {
            objective: Some(&ten),
            bound: Some(&ten),
            closure: integral::Closure::Proven,
            work_used: 60,
            budget: 100,
        });
        let expect_gap = (20.0 + 20.0 + 20.0 * 0.2) / 100.0;
        assert!((got.gap - expect_gap).abs() < 1e-12, "{got:?}");
        assert_eq!(got.primal.map(|p| (p - 0.2).abs() < 1e-12), Some(true));
    }

    #[test]
    fn sign_change_and_zero_objective() {
        // Bound -4 from work 10, incumbent 6 at 30 (signs differ, γ = 1), incumbent 0 at 50
        // (|0 − (−4)| / 4 = 1), bound 0 at 70 closes; reference 0.
        let mut rec = integral::GapRecorder::new(Some(q(0)));
        epoch(&mut rec, -4, 10);
        inc(&mut rec, 6, 30);
        inc(&mut rec, 0, 50);
        epoch(&mut rec, 0, 70);
        let got = rec.finish(&open_end(100, 100));
        assert!((got.gap - 0.7).abs() < 1e-12, "{got:?}");
        assert_eq!(got.primal.map(|p| (p - 0.5).abs() < 1e-12), Some(true));
    }

    #[test]
    fn root_bounds_count_before_any_epoch_across_budgets() {
        // Incumbent 10 at 10 %, root bounds 5 then 8 at 20 % and 40 %, proof at 60 %, no epoch.
        for budget in [10_u64, 1_000, 1_000_000] {
            let at = |pct: u64| budget * pct / 100;
            let mut rec = integral::GapRecorder::new(None);
            inc(&mut rec, 10, at(10));
            root_bound(&mut rec, first_level(), 5, at(20));
            root_bound(&mut rec, first_level(), 8, at(40));
            let ten = q(10);
            let got = rec.finish(&integral::Terminal {
                objective: Some(&ten),
                bound: Some(&ten),
                closure: integral::Closure::Proven,
                work_used: at(60),
                budget,
            });
            let expect = 0.2 + 0.2 * 0.5 + 0.2 * 0.2;
            assert!((got.gap - expect).abs() < 1e-12, "{budget}: {got:?}");
        }
    }

    #[test]
    fn root_bounds_of_later_levels_are_ignored() {
        let mut m = model::Model::new();
        let x = m.bin_var().unwrap();
        let _ = m.minimize_held(x, model::HoldRule::Exact).unwrap();
        let second = m
            .add_level(model::Sense::Minimize, x, model::HoldRule::Exact)
            .unwrap();
        let mut rec = integral::GapRecorder::new(None);
        inc(&mut rec, 10, 0);
        root_bound(&mut rec, second, 10, 0);
        let got = rec.finish(&open_end(100, 100));
        assert!((got.gap - 1.0).abs() < 1e-12, "{got:?}");
    }

    #[test]
    fn overshoot_normalizes_by_work_used_and_missing_reference_is_none() {
        let mut rec = integral::GapRecorder::new(None);
        inc(&mut rec, 2, 50);
        epoch(&mut rec, 1, 150);
        let got = rec.finish(&open_end(200, 100));
        assert!(
            (got.gap - (150.0 + 50.0 * 0.5) / 200.0).abs() < 1e-12,
            "{got:?}"
        );
        assert_eq!(got.primal, None);
    }

    #[test]
    fn integrals_are_deterministic_and_continuous_across_budget_ladder() {
        for budget in [1_u64, 10, 1_000, 1_000_000] {
            let run = || {
                let mut rec = integral::GapRecorder::new(Some(q(100)));
                for k in 1..=budget.min(64) {
                    let w = k * budget / 64;
                    inc(&mut rec, 200 - i64::try_from(k).unwrap_or(0), w);
                    epoch(&mut rec, i64::try_from(k).unwrap_or(0), w);
                }
                rec.finish(&open_end(budget, budget))
            };
            let a = run();
            assert_eq!(a, run());
            assert!((0.0..=1.0).contains(&a.gap));
            assert!(a.primal.is_some_and(|p| (0.0..=1.0).contains(&p)));
        }
    }
}
