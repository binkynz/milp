//! Primal-dual and primal integrals over deterministic work, recorded from solver progress events.
//!
//! Berthold, T. (2013). Measuring the impact of primal heuristics. Operations Research Letters
//! 41(6). The gap function is `γ(p, d) = 0` if `p = d`, `1` if either side is missing or
//! `p · d < 0`, and `|p − d| / max(|p|, |d|)` otherwise. The gap integral pairs the incumbent `p`
//! with the committed dual bound `d`; the primal integral pairs it with the published reference
//! value (treating incumbents equal to or better than a `best` bound in the objective's sense as
//! zero gap). When `budget > 0`, both run over `[0, budget]` and are divided by `budget`, clamping
//! any work overrun so post-budget work cannot dilute or earn credit; when `budget == 0`, they run
//! over `[0, work used]`. The state at stop holds until `W`, except that a proof (optimal,
//! infeasible, unbounded) sets the gap to `0` from the stop onward. Dual bounds arrive with root
//! bound improvements (root LP, cut rounds, restarts) and epoch commits. Each `γ` is exact; only
//! the area accumulates in `f64`, which is fine for a report that never steers the solver.
//! Single-objective runs only.

use std::num::NonZeroU64;

use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp::outcome;

/// Work-axis horizon over which gap and primal integrals are integrated and normalized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Horizon {
    /// Fixed deterministic work budget; post-budget events and overruns are clamped to this cap.
    Budget(NonZeroU64),
    /// Unbounded run; the integral spans `[0, max(work_used, 1)]`.
    WorkUsed,
}

impl Horizon {
    /// Constructs [`Horizon::Budget`] when `budget > 0`, or [`Horizon::WorkUsed`] when `budget == 0`.
    #[must_use]
    pub const fn from_budget(budget: u64) -> Self {
        match NonZeroU64::new(budget) {
            Some(cap) => Self::Budget(cap),
            None => Self::WorkUsed,
        }
    }

    const fn cap(self) -> Option<u64> {
        match self {
            Self::Budget(cap) => Some(cap.get()),
            Self::WorkUsed => None,
        }
    }
}

/// Optimization sense used when comparing an incumbent against a [`ReferenceBound::BestKnown`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sense {
    /// Lower objective values are better.
    Minimize,
    /// Higher objective values are better.
    Maximize,
}

/// Published reference objective for computing the primal integral.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReferenceBound {
    /// Proven optimal objective; any deviation uses the symmetric Berthold gap.
    Optimal(num_rational::BigRational),
    /// Best known feasible objective in `sense`; incumbents equal to or better than `value` score `0`.
    BestKnown {
        /// Reference objective value in original problem coordinates.
        value: num_rational::BigRational,
        /// Optimization sense of the primary objective.
        sense: Sense,
    },
}

/// Whether the run ended with a proof that closes the primal-dual gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Closure {
    /// Optimality, infeasibility, or unboundedness was proven.
    Proven,
    /// The run stopped with the gap still open.
    Open,
}

/// Final state of a run, applied at `work_used` before extending to the [`Horizon`].
#[derive(Clone, Copy, Debug)]
pub struct Terminal<'a> {
    /// Reported incumbent objective, if any.
    pub objective: Option<&'a num_rational::BigRational>,
    /// Reported dual bound, if any.
    pub bound: Option<&'a num_rational::BigRational>,
    /// Proof status at stop.
    pub closure: Closure,
    /// Deterministic work units used by the run.
    pub work_used: u64,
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
pub fn gap_function(
    primal: Option<&num_rational::BigRational>,
    dual: Option<&num_rational::BigRational>,
) -> f64 {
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

/// Primal gap against a [`ReferenceBound`], returning `0.0` when meeting or beating a
/// [`ReferenceBound::BestKnown`] bound in the problem's optimization sense.
#[must_use]
pub fn primal_gap_function(
    primal: Option<&num_rational::BigRational>,
    reference: Option<&ReferenceBound>,
) -> f64 {
    let (Some(p), Some(ref_bnd)) = (primal, reference) else {
        return 1.0;
    };
    match ref_bnd {
        ReferenceBound::Optimal(v) => gap_function(Some(p), Some(v)),
        ReferenceBound::BestKnown { value, sense } => {
            let beats_or_meets = match sense {
                Sense::Minimize => p <= value,
                Sense::Maximize => p >= value,
            };
            if beats_or_meets {
                0.0
            } else {
                gap_function(Some(p), Some(value))
            }
        }
    }
}

/// [`outcome::Observer`] accumulating both integrals online in `O(1)` memory per run.
#[derive(Clone, Debug)]
pub struct GapRecorder {
    reference: Option<ReferenceBound>,
    horizon: Horizon,
    work: u64,
    primal: Option<num_rational::BigRational>,
    dual: Option<num_rational::BigRational>,
    gap: f64,
    primal_gap: f64,
    gap_area: f64,
    primal_area: f64,
}

impl GapRecorder {
    /// Starts at work `0` with no incumbent and no bound, against optional `reference` and `horizon`.
    #[must_use]
    pub const fn new(reference: Option<ReferenceBound>, horizon: Horizon) -> Self {
        Self {
            reference,
            horizon,
            work: 0,
            primal: None,
            dual: None,
            gap: 1.0,
            primal_gap: 1.0,
            gap_area: 0.0,
            primal_area: 0.0,
        }
    }

    const fn clamp_work(&self, work: u64) -> u64 {
        match self.horizon.cap() {
            Some(cap) if work > cap => cap,
            _ => work,
        }
    }

    const fn within_horizon(&self, work: u64) -> bool {
        match self.horizon.cap() {
            Some(cap) => work <= cap,
            None => true,
        }
    }

    fn advance(&mut self, work: u64) {
        let target = self.clamp_work(work);
        if let Some(dw) = target.checked_sub(self.work).filter(|dw| *dw > 0) {
            let dw = dw as f64;
            self.gap_area += self.gap * dw;
            self.primal_area += self.primal_gap * dw;
            self.work = target;
        }
    }

    fn refresh(&mut self) {
        self.gap = gap_function(self.primal.as_ref(), self.dual.as_ref());
        self.primal_gap = primal_gap_function(self.primal.as_ref(), self.reference.as_ref());
    }

    fn set(
        &mut self,
        primal: Option<&num_rational::BigRational>,
        dual: Option<&num_rational::BigRational>,
    ) {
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

    /// Applies `end` at its clamped work, extends to the [`Horizon`], and normalizes.
    #[must_use]
    pub fn finish(mut self, end: &Terminal<'_>) -> Integrals {
        self.advance(end.work_used);
        if self.within_horizon(end.work_used) {
            self.set(end.objective, end.bound);
            if end.closure == Closure::Proven {
                self.gap = 0.0;
            }
        }
        let horizon = match self.horizon.cap() {
            Some(cap) => cap,
            None => end.work_used.max(self.work).max(1),
        };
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
                if self.within_horizon(*work_units) {
                    self.set(Some(&objective.to_big()), None);
                }
            }
            outcome::ProgressEvent::DualBoundImproved {
                level,
                dual_bound,
                work_units,
            } if level.index() == 0 => {
                self.advance(*work_units);
                if self.within_horizon(*work_units) {
                    self.set(None, Some(&dual_bound.to_big()));
                }
            }
            outcome::ProgressEvent::EpochCommitted {
                level,
                dual_bound,
                work_units,
                ..
            } if level.index() == 0 => {
                self.advance(*work_units);
                if self.within_horizon(*work_units) {
                    let bound = dual_bound.as_ref().map(milp::exact::Rational::to_big);
                    self.set(None, bound.as_ref());
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {

    use milp::{exact, model, outcome};

    use crate::integral;

    fn q(n: i64) -> num_rational::BigRational {
        num_rational::BigRational::from_integer(num_bigint::BigInt::from(n))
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
                level: first_level(),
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

    fn open_end(work_used: u64) -> integral::Terminal<'static> {
        integral::Terminal {
            objective: None,
            bound: None,
            closure: integral::Closure::Open,
            work_used,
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
        let mut rec = integral::GapRecorder::new(
            Some(integral::ReferenceBound::Optimal(q(7))),
            integral::Horizon::from_budget(100),
        );
        epoch(&mut rec, 3, 40);
        let got = rec.finish(&open_end(100));
        assert!((got.gap - 1.0).abs() < 1e-12);
        assert_eq!(got.primal.map(|p| (p - 1.0).abs() < 1e-12), Some(true));
    }

    #[test]
    fn incumbent_then_proof_closes_gap_until_budget() {
        // Incumbent 10 at 20, bound 8 at 40 (γ = 0.2), proof at 60 of budget 100.
        let mut rec = integral::GapRecorder::new(
            Some(integral::ReferenceBound::Optimal(q(10))),
            integral::Horizon::from_budget(100),
        );
        inc(&mut rec, 10, 20);
        epoch(&mut rec, 8, 40);
        let ten = q(10);
        let got = rec.finish(&integral::Terminal {
            objective: Some(&ten),
            bound: Some(&ten),
            closure: integral::Closure::Proven,
            work_used: 60,
        });
        let expect_gap = (20.0 + 20.0 + 20.0 * 0.2) / 100.0;
        assert!((got.gap - expect_gap).abs() < 1e-12, "{got:?}");
        assert_eq!(got.primal.map(|p| (p - 0.2).abs() < 1e-12), Some(true));
    }

    #[test]
    fn sign_change_and_zero_objective() {
        // Bound -4 from work 10, incumbent 6 at 30 (signs differ, γ = 1), incumbent 0 at 50
        // (|0 − (−4)| / 4 = 1), bound 0 at 70 closes; reference 0.
        let mut rec = integral::GapRecorder::new(
            Some(integral::ReferenceBound::Optimal(q(0))),
            integral::Horizon::from_budget(100),
        );
        epoch(&mut rec, -4, 10);
        inc(&mut rec, 6, 30);
        inc(&mut rec, 0, 50);
        epoch(&mut rec, 0, 70);
        let got = rec.finish(&open_end(100));
        assert!((got.gap - 0.7).abs() < 1e-12, "{got:?}");
        assert_eq!(got.primal.map(|p| (p - 0.5).abs() < 1e-12), Some(true));
    }

    #[test]
    fn root_bounds_count_before_any_epoch_across_budgets() {
        // Incumbent 10 at 10 %, root bounds 5 then 8 at 20 % and 40 %, proof at 60 %, no epoch.
        for budget in [10_u64, 1_000, 1_000_000] {
            let at = |pct: u64| budget * pct / 100;
            let mut rec = integral::GapRecorder::new(None, integral::Horizon::from_budget(budget));
            inc(&mut rec, 10, at(10));
            root_bound(&mut rec, first_level(), 5, at(20));
            root_bound(&mut rec, first_level(), 8, at(40));
            let ten = q(10);
            let got = rec.finish(&integral::Terminal {
                objective: Some(&ten),
                bound: Some(&ten),
                closure: integral::Closure::Proven,
                work_used: at(60),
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
        let mut rec = integral::GapRecorder::new(None, integral::Horizon::from_budget(100));
        inc(&mut rec, 10, 0);
        root_bound(&mut rec, second, 10, 0);
        let got = rec.finish(&open_end(100));
        assert!((got.gap - 1.0).abs() < 1e-12, "{got:?}");
    }

    #[test]
    fn unbounded_run_normalizes_by_work_used_and_missing_reference_is_none() {
        let mut rec = integral::GapRecorder::new(None, integral::Horizon::WorkUsed);
        inc(&mut rec, 2, 50);
        epoch(&mut rec, 1, 150);
        let got = rec.finish(&open_end(200));
        assert!(
            (got.gap - (150.0 + 50.0 * 0.5) / 200.0).abs() < 1e-12,
            "{got:?}"
        );
        assert_eq!(got.primal, None);
    }

    #[test]
    fn budget_overrun_cannot_improve_gap_integral_over_stopping_at_budget() {
        // Exact post-budget proof clamp check: inc(10) at 20, epoch(8) at 150 > budget 100 => 1.0,
        // and inc(10) at 20, epoch(8) at 40, post-budget proof at 150 => 0.4 + 0.6*0.2 = 0.52.
        let mut post_epoch = integral::GapRecorder::new(None, integral::Horizon::from_budget(100));
        inc(&mut post_epoch, 10, 20);
        epoch(&mut post_epoch, 8, 150);
        let got_post_epoch = post_epoch.finish(&integral::Terminal {
            objective: Some(&q(8)),
            bound: Some(&q(8)),
            closure: integral::Closure::Proven,
            work_used: 200,
        });
        assert!(
            (got_post_epoch.gap - 1.0).abs() < 1e-12,
            "{got_post_epoch:?}"
        );

        for budget in [100_u64, 10_000, 1_000_000] {
            let at = |pct: u64| budget * pct / 100;
            let ref_bnd = Some(integral::ReferenceBound::Optimal(q(8)));
            let horizon = integral::Horizon::from_budget(budget);

            // Baseline run that stops cleanly at `budget` while still open at gap = 0.2.
            let mut stopped = integral::GapRecorder::new(ref_bnd.clone(), horizon);
            inc(&mut stopped, 10, at(20));
            epoch(&mut stopped, 8, at(40));
            let stopped_res = stopped.finish(&open_end(budget));
            let expected_gap = 0.4 + 0.6 * 0.2;
            assert!((stopped_res.gap - expected_gap).abs() < 1e-12);

            // 5x overrun run with post-budget incumbent improvement & proof must not score better.
            let mut overrun = integral::GapRecorder::new(ref_bnd, horizon);
            inc(&mut overrun, 10, at(20));
            epoch(&mut overrun, 8, at(40));
            inc(&mut overrun, 8, budget.saturating_mul(2));
            let eight = q(8);
            let overrun_res = overrun.finish(&integral::Terminal {
                objective: Some(&eight),
                bound: Some(&eight),
                closure: integral::Closure::Proven,
                work_used: budget.saturating_mul(5),
            });
            assert!((overrun_res.gap - stopped_res.gap).abs() < 1e-12);
            assert_eq!(
                overrun_res
                    .primal
                    .map(|p| (p - stopped_res.primal.unwrap()).abs() < 1e-12),
                Some(true)
            );

            // 5x overrun before finding any incumbent at all still scores gap == 1.0.
            let mut late_inc = integral::GapRecorder::new(None, horizon);
            inc(&mut late_inc, 10, budget.saturating_add(budget / 2));
            epoch(&mut late_inc, 10, budget.saturating_mul(2));
            let ten = q(10);
            let late_res = late_inc.finish(&integral::Terminal {
                objective: Some(&ten),
                bound: Some(&ten),
                closure: integral::Closure::Proven,
                work_used: budget.saturating_mul(5),
            });
            assert!((late_res.gap - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn best_known_reference_scores_zero_when_equal_or_better_in_either_sense() {
        let min_best = integral::ReferenceBound::BestKnown {
            value: q(100),
            sense: integral::Sense::Minimize,
        };
        assert!((integral::primal_gap_function(Some(&q(90)), Some(&min_best))).abs() < 1e-15);
        assert!((integral::primal_gap_function(Some(&q(100)), Some(&min_best))).abs() < 1e-15);
        assert!(
            (integral::primal_gap_function(Some(&q(125)), Some(&min_best)) - 0.2).abs() < 1e-15
        );

        let max_best = integral::ReferenceBound::BestKnown {
            value: q(100),
            sense: integral::Sense::Maximize,
        };
        assert!((integral::primal_gap_function(Some(&q(120)), Some(&max_best))).abs() < 1e-15);
        assert!((integral::primal_gap_function(Some(&q(100)), Some(&max_best))).abs() < 1e-15);
        assert!((integral::primal_gap_function(Some(&q(80)), Some(&max_best)) - 0.2).abs() < 1e-15);

        // End-to-end recorder: beating a `BestKnown` bound from work 25 of 100 yields primal 0.25.
        let mut rec =
            integral::GapRecorder::new(Some(min_best), integral::Horizon::from_budget(100));
        inc(&mut rec, 80, 25);
        let got = rec.finish(&open_end(100));
        assert!((got.primal.unwrap() - 0.25).abs() < 1e-12, "{got:?}");
    }

    #[test]
    fn integrals_are_deterministic_and_continuous_across_budget_ladder() {
        for budget in [1_u64, 10, 1_000, 1_000_000] {
            let run = || {
                let mut rec = integral::GapRecorder::new(
                    Some(integral::ReferenceBound::Optimal(q(100))),
                    integral::Horizon::from_budget(budget),
                );
                for k in 1..=budget.min(64) {
                    let w = k * budget / 64;
                    inc(&mut rec, 200 - i64::try_from(k).unwrap_or(0), w);
                    epoch(&mut rec, i64::try_from(k).unwrap_or(0), w);
                }
                rec.finish(&open_end(budget))
            };
            let a = run();
            assert_eq!(a, run());
            assert!((0.0..=1.0).contains(&a.gap));
            assert!(a.primal.is_some_and(|p| (0.0..=1.0).contains(&p)));
        }
    }
}
