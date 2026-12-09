//! Bounded Phase-II primal simplex fallback for unperturbed dual cleanup.
//!
//! When unperturbed dual-cleanup rounds exhaust, stepping dual-infeasible nonbasics while
//! preserving primal feasibility avoids repeated dual-cleanup flips.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::dual::{basis, iteration};
use crate::engine::{self, tolerance};
use crate::factor::policy;
use crate::index::Key as _;
use crate::state::{self, domain, partition};
use crate::{counter, scale, slot};

// Deterministic pivot budget per cleanup attempt (`rows.clamp(MIN_PIVOTS, MAX_PIVOTS)`), plus
// the consecutive-degenerate-pivot threshold after which Bland's rule breaks cycles.
const MIN_PIVOTS: u32 = 64;
const MAX_PIVOTS: u32 = 4_096;
const BLAND_STREAK: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    Optimal,
    Cancelled,
    Trouble,
}

#[derive(Clone, Copy, Debug)]
struct Entering {
    var: slot::Var,
    side: partition::Status,
    reduced: f64,
    direction: f64,
}

#[derive(Clone, Copy, Debug)]
struct Leaving {
    position: slot::Position,
    var: slot::Var,
    side: partition::Status,
    alpha: f64,
    step: f64,
}

#[derive(Clone, Copy, Debug)]
enum StepChoice {
    Flip(f64),
    Pivot(Leaving),
    Unbounded,
}

#[inline]
fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

pub(super) fn solve(
    basis: &mut basis::Basis,
    step: &mut iteration::StepState,
    (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
    allowance: domain::Allowance,
    cancel: Option<&AtomicBool>,
) -> Result<Outcome, engine::InvariantError> {
    if basis.recompute_duals(state, scaling)? != super::recompute::Residual::Within {
        return Ok(Outcome::Trouble);
    }
    let tolerances = basis.tolerances();
    let dual_tol = tolerances.feasibility.dual;
    let primal_tol = tolerances.feasibility.primal;
    let pivot_limit = scaling.rows().clamp(MIN_PIVOTS, MAX_PIVOTS);
    let mut degenerate_streak: u32 = 0;

    for _ in 0..pivot_limit {
        if cancelled(cancel) {
            return Ok(Outcome::Cancelled);
        }
        let bland = degenerate_streak >= BLAND_STREAK;
        let Some(entering) = find_entering(state, dual_tol, bland)? else {
            return finish_verified(basis, (state, scaling, counters), (step, allowance, cancel));
        };

        basis.pivoting().ftran_column(scaling, entering.var)?;
        let pivot_tol = basis.inverse().pivot_tolerance();
        let choice = choose_leaving(basis, state, entering, (primal_tol, pivot_tol, bland))?;

        match choice {
            StepChoice::Unbounded => return Ok(Outcome::Trouble),
            StepChoice::Flip(box_step) => {
                basis.pivoting().ftran_flip(scaling, state, entering.var)?;
                let flipped = state
                    .placement()
                    .flip(&[entering.var], basis.workspace().flip())?;
                counters.flipped(flipped);
                counters.pivoted();
                step.budget.charge(iteration::Work::PIVOT);
                degenerate_streak = if box_step <= primal_tol {
                    degenerate_streak.saturating_add(1)
                } else {
                    0
                };
            }
            StepChoice::Pivot(leaving) => {
                let outcome = apply_pivot(
                    basis,
                    step,
                    (state, scaling, counters),
                    entering,
                    leaving,
                    cancel,
                )?;
                match outcome {
                    PivotOutcome::Applied => {
                        degenerate_streak = if leaving.step <= primal_tol {
                            degenerate_streak.saturating_add(1)
                        } else {
                            0
                        };
                    }
                    PivotOutcome::Refactored => {
                        if basis.recompute_duals(state, scaling)?
                            != super::recompute::Residual::Within
                            || !basis.feasible(state, allowance)?
                        {
                            return Ok(Outcome::Trouble);
                        }
                        degenerate_streak = 0;
                    }
                    PivotOutcome::Cancelled => return Ok(Outcome::Cancelled),
                    PivotOutcome::Trouble => return Ok(Outcome::Trouble),
                }
            }
        }
    }

    if find_entering(state, dual_tol, true)?.is_none() {
        return finish_verified(basis, (state, scaling, counters), (step, allowance, cancel));
    }
    Ok(Outcome::Trouble)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PivotOutcome {
    Applied,
    Refactored,
    Cancelled,
    Trouble,
}

fn finish_verified(
    basis: &mut basis::Basis,
    (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
    (step, allowance, cancel): (
        &mut iteration::StepState,
        domain::Allowance,
        Option<&AtomicBool>,
    ),
) -> Result<Outcome, engine::InvariantError> {
    if !basis.feasible(state, allowance)? {
        return Ok(Outcome::Trouble);
    }
    if basis.inverse().status() != super::inverse::Status::Factored {
        let Some(work) = basis.refactor(state, scaling, counters, None, cancel)? else {
            return Ok(Outcome::Cancelled);
        };
        step.budget.charge(work);
    }
    basis.primal(state, scaling)?;
    if basis.recompute_duals(state, scaling)? != super::recompute::Residual::Within {
        return Ok(Outcome::Trouble);
    }
    if !basis.feasible(state, allowance)? {
        return Ok(Outcome::Trouble);
    }
    let dual_tol = basis.tolerances().feasibility.dual;
    if find_entering(state, dual_tol, true)?.is_some() {
        return Ok(Outcome::Trouble);
    }
    basis.distrust();
    basis.mark_unweighed();
    step.recovery.begin(state.partition());
    Ok(Outcome::Optimal)
}

fn apply_pivot(
    basis: &mut basis::Basis,
    step: &mut iteration::StepState,
    (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
    entering: Entering,
    leaving: Leaving,
    cancel: Option<&AtomicBool>,
) -> Result<PivotOutcome, engine::InvariantError> {
    basis
        .pivoting()
        .pivot_row(scaling, state, leaving.position)?;
    let priced = basis
        .workspace()
        .row()
        .value(entering.var)
        .ok_or(engine::InvariantError {
            at: "cleanup::apply_pivot",
        })?;
    let agreement = basis.inverse().agreement(priced, leaving.alpha);
    if agreement == tolerance::Agreement::Reject {
        let Some(work) = basis.refactor(
            state,
            scaling,
            counters,
            Some(policy::Reason::PivotMismatch),
            cancel,
        )?
        else {
            return Ok(PivotOutcome::Cancelled);
        };
        step.budget.charge(work);
        basis.primal(state, scaling)?;
        return Ok(PivotOutcome::Refactored);
    }

    state.placement().pivot(
        leaving.position,
        entering.var,
        basis.workspace().column(),
        leaving.side,
    )?;
    let theta = entering.reduced / leaving.alpha;
    if !theta.is_finite() {
        return Ok(PivotOutcome::Trouble);
    }
    let dual_tol = basis.tolerances().feasibility.dual;
    {
        let workspace = basis.workspace();
        state.step_duals(
            theta,
            workspace.rho(),
            workspace.row(),
            (leaving.var, dual_tol),
        )?;
    }

    let refactor_reason =
        basis
            .pivoting()
            .primal_exchange(leaving.position, leaving.var, entering.var)?;
    counters.pivoted();
    step.budget.charge(iteration::Work::PIVOT);

    if agreement == tolerance::Agreement::Drifting || refactor_reason.is_some() {
        let reason = refactor_reason.or(Some(policy::Reason::PivotMismatch));
        let Some(work) = basis.refactor(state, scaling, counters, reason, cancel)? else {
            return Ok(PivotOutcome::Cancelled);
        };
        step.budget.charge(work);
        basis.primal(state, scaling)?;
        return Ok(PivotOutcome::Refactored);
    }

    Ok(PivotOutcome::Applied)
}

fn find_entering(
    state: &state::State,
    dual_tol: f64,
    bland: bool,
) -> Result<Option<Entering>, engine::InvariantError> {
    let missing = engine::InvariantError {
        at: "cleanup::find_entering",
    };
    let partition = state.partition();
    let sides = partition.side_slice();
    let reduced = state.price().reduced_slice();
    let (fixed, fixed_count) = state.domain().fixed_bitmap();
    let total = partition.vars();

    let mut best: Option<(Entering, f64)> = None;
    for slot in 0..total {
        let side = *sides.get(slot as usize).ok_or(missing)?;
        if side == 0 {
            continue;
        }
        if fixed_count > 0 && fixed.contains(slot) {
            continue;
        }
        let d = *reduced.get(slot as usize).ok_or(missing)?;
        if !d.is_finite() {
            return Err(missing);
        }
        let var = slot::Var::from_slot(slot);
        let status = partition.status(var)?;
        let Some(rest) = state.domain().rest(var, status)? else {
            return Err(missing);
        };
        if !rest.is_finite() {
            continue;
        }
        let direction = f64::from(side);
        let violation = -direction * d;
        if violation <= dual_tol {
            continue;
        }

        let cand = Entering {
            var,
            side: status,
            reduced: d,
            direction,
        };
        if bland {
            return Ok(Some(cand));
        }
        let replace = match best {
            None => true,
            Some((prev, prev_viol)) => violation
                .total_cmp(&prev_viol)
                .then_with(|| prev.var.cmp(&cand.var))
                .is_gt(),
        };
        if replace {
            best = Some((cand, violation));
        }
    }

    Ok(best.map(|(cand, _)| cand))
}

fn choose_leaving(
    basis: &basis::Basis,
    state: &state::State,
    entering: Entering,
    (primal_tol, pivot_tol, bland): (f64, f64, bool),
) -> Result<StepChoice, engine::InvariantError> {
    let column = basis.workspace().column();
    let (low_e, up_e) = state.domain().get(entering.var)?;
    let box_step = if entering.side == partition::Status::Lower {
        if up_e.is_finite() {
            (up_e - low_e).max(0.0)
        } else {
            f64::INFINITY
        }
    } else if low_e.is_finite() {
        (up_e - low_e).max(0.0)
    } else {
        f64::INFINITY
    };

    let partition = state.partition();
    let mut min_relaxed = if box_step.is_finite() {
        box_step + primal_tol
    } else {
        f64::INFINITY
    };
    let mut min_exact = box_step;

    for (position, alpha) in column.entries() {
        let rate = entering.direction * alpha;
        if alpha.abs() < pivot_tol {
            continue;
        }
        let basic = partition.basic_at(position)?;
        let x_b = state.primal().value(basic)?;
        let (low_b, up_b) = state.domain().get(basic)?;
        let raw_slack = if rate > 0.0 {
            if !low_b.is_finite() {
                continue;
            }
            x_b - low_b
        } else if up_b.is_finite() {
            up_b - x_b
        } else {
            continue;
        };
        let exact = raw_slack.max(0.0) / rate.abs();
        let relaxed = (raw_slack + primal_tol).max(0.0) / rate.abs();
        if exact < min_exact {
            min_exact = exact;
        }
        if relaxed < min_relaxed {
            min_relaxed = relaxed;
        }
    }

    let step_cap = if bland { min_exact } else { min_relaxed };
    if !step_cap.is_finite() {
        return Ok(StepChoice::Unbounded);
    }

    let mut chosen: Option<Leaving> = None;
    for (position, alpha) in column.entries() {
        let rate = entering.direction * alpha;
        if alpha.abs() < pivot_tol {
            continue;
        }
        let basic = partition.basic_at(position)?;
        let x_b = state.primal().value(basic)?;
        let (low_b, up_b) = state.domain().get(basic)?;
        let (slack, out_side) = if rate > 0.0 {
            if !low_b.is_finite() {
                continue;
            }
            ((x_b - low_b).max(0.0), partition::Status::Lower)
        } else if up_b.is_finite() {
            ((up_b - x_b).max(0.0), partition::Status::Upper)
        } else {
            continue;
        };
        let ratio = slack / rate.abs();
        if ratio > step_cap {
            continue;
        }
        let cand = Leaving {
            position,
            var: basic,
            side: out_side,
            alpha,
            step: ratio,
        };
        let replace = match chosen {
            None => true,
            Some(prev) => {
                if bland {
                    cand.var < prev.var
                } else {
                    cand.alpha
                        .abs()
                        .total_cmp(&prev.alpha.abs())
                        .then_with(|| prev.var.cmp(&cand.var))
                        .is_gt()
                }
            }
        };
        if replace {
            chosen = Some(cand);
        }
    }

    if box_step.is_finite() && (box_step <= min_exact || chosen.is_none()) {
        return Ok(StepChoice::Flip(box_step));
    }
    match chosen {
        Some(leaving) => Ok(StepChoice::Pivot(leaving)),
        None => Ok(StepChoice::Unbounded),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::dual::{acceptance, iteration, perturbation, ratio, recovery};
    use crate::engine::{settings, tolerance};
    use crate::index::Key as _;
    use crate::model::{builder, fixture, row};
    use crate::{counter, scale, slot, solve, state};

    #[test]
    fn primal_cleanup_recovers_optimal_when_altered_costs_exhaust_cleanup_rounds() {
        // Minimize -2x_0 + x_1 s.t. x_0 + x_1 <= 4, x_0 <= 2, x >= 0.
        // True optimum is at x = (2, 0), obj = -4. Start from primal-feasible slack/alt-perturbed
        // basis at (0, 0) where reduced costs under restored true costs are negative (-2), after
        // exhausting `cleanup_rounds` so Acceptance runs primal Phase-II cleanup instead of failing.
        let mut build = builder::Builder::new();
        let x0 = build.column(fixture::bounds(0, 10)).unwrap();
        let x1 = build.column(fixture::bounds(0, 10)).unwrap();
        build
            .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtMost(4))
            .unwrap();
        build
            .row(fixture::terms([(x0, 1)]), row::Range::AtMost(2))
            .unwrap();
        let (build, _) = build
            .objective(fixture::terms([(x0, -2), (x1, 1)]))
            .unwrap();
        let model = Arc::new(build.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let defaults = settings::Settings::default();
        let mut basis = super::super::basis::Basis::new(
            &scaling,
            tolerance::Tolerances::default(),
            (defaults.hypersparsity, defaults.dual.refactor),
            (settings::Devex::Off, settings::Chuzr::Gauged),
        );
        let mut counters = counter::Counters::default();
        let mut step = iteration::StepState {
            ratio: ratio::Ratio::default(),
            perturbation: perturbation::Perturbation::new(
                defaults.perturbation,
                defaults.dual.raise,
            ),
            recovery: recovery::Recovery::new(defaults.dual.cycle),
            budget: iteration::Budget::new(solve::Pivots::new(1_000), iteration::Work::NONE),
            progress: iteration::Progress::new(),
        };

        assert!(
            basis
                .refactor(&mut st, &scaling, &mut counters, None, None)
                .unwrap()
                .is_some()
        );
        basis.primal(&mut st, &scaling).unwrap();

        // Alter costs (`x0` shifted positively) so the slack point x=(0,0) looks optimal under
        // altered costs while `cleanup_rounds` has hit its limit (`rounds == 0`).
        st.perturb(x0.into(), 10.0).unwrap();
        let mut acc = acceptance::Acceptance::new(0);
        let allowance =
            state::domain::Allowance::Loose(tolerance::Tolerances::default().feasibility.primal);

        let verdict = acc
            .accept(
                &mut basis,
                &mut step,
                (&mut st, &scaling, &mut counters),
                allowance,
                None,
            )
            .unwrap();
        assert_eq!(verdict, acceptance::Verdict::Optimal);
        assert!(basis.feasible(&st, allowance).unwrap());
        assert!((st.primal().value(x0.into()).unwrap() - 2.0).abs() <= 1e-9);
    }

    #[test]
    fn find_entering_prefers_largest_violation_then_lowest_var() {
        let mut build = builder::Builder::new();
        let x0 = build.column(fixture::bounds(0, 10)).unwrap();
        let x1 = build.column(fixture::bounds(0, 10)).unwrap();
        let x2 = build.column(fixture::bounds(0, 10)).unwrap();
        build
            .row(fixture::terms([(x0, 1)]), row::Range::AtMost(5))
            .unwrap();
        let (build, _) = build
            .objective(fixture::terms([(x0, -1), (x1, -4), (x2, -4)]))
            .unwrap();
        let model = Arc::new(build.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let defaults = settings::Settings::default();
        let mut basis = super::super::basis::Basis::new(
            &scaling,
            tolerance::Tolerances::default(),
            (defaults.hypersparsity, defaults.dual.refactor),
            (settings::Devex::Off, settings::Chuzr::Gauged),
        );
        let mut counters = counter::Counters::default();
        assert!(
            basis
                .refactor(&mut st, &scaling, &mut counters, None, None)
                .unwrap()
                .is_some()
        );
        basis.recompute_duals(&mut st, &scaling).unwrap();

        // Violation magnitudes: x0 = 1.0, x1 = 4.0, x2 = 4.0 -> x1 wins largest violation,
        // and ties between x1 and x2 break in favor of lower canonical var index x1.
        let picked = super::find_entering(&st, 1e-7, false).unwrap().unwrap();
        assert_eq!(picked.var, slot::Var::from(x1));
        assert!((picked.reduced - (-4.0)).abs() <= 1e-12);

        st.perturb(x1.into(), 4.0).unwrap();
        let next = super::find_entering(&st, 1e-7, false).unwrap().unwrap();
        assert_eq!(next.var, slot::Var::from(x2));
    }

    #[test]
    fn choose_leaving_prefers_largest_pivot_within_harris_cap() {
        // Two rows give identical step ratios (s0/1.0 = 1.0, s1/3.0 = 1.0) on x0 entering (+1):
        // x0 + s0 <= 1 vs 3*x0 + s1 <= 3 (power-of-two scaling preserves distinct |alpha| mantissas).
        let mut build = builder::Builder::new();
        let x0 = build.column(fixture::bounds(0, 10)).unwrap();
        build
            .row(fixture::terms([(x0, 1)]), row::Range::AtMost(1))
            .unwrap();
        build
            .row(fixture::terms([(x0, 3)]), row::Range::AtMost(3))
            .unwrap();
        let (build, _) = build.objective(fixture::terms([(x0, -1)])).unwrap();
        let model = Arc::new(build.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let defaults = settings::Settings::default();
        let mut basis = super::super::basis::Basis::new(
            &scaling,
            tolerance::Tolerances::default(),
            (defaults.hypersparsity, defaults.dual.refactor),
            (settings::Devex::Off, settings::Chuzr::Gauged),
        );
        let mut counters = counter::Counters::default();
        assert!(
            basis
                .refactor(&mut st, &scaling, &mut counters, None, None)
                .unwrap()
                .is_some()
        );
        basis.primal(&mut st, &scaling).unwrap();
        basis.recompute_duals(&mut st, &scaling).unwrap();

        let entering = super::find_entering(&st, 1e-7, false).unwrap().unwrap();
        assert_eq!(entering.var, slot::Var::from(x0));
        basis
            .pivoting()
            .ftran_column(&scaling, entering.var)
            .unwrap();

        let pos0 = slot::Position::from_slot(0);
        let pos1 = slot::Position::from_slot(1);
        let alpha0 = basis
            .workspace()
            .column()
            .entries()
            .find(|&(pos, _)| pos == pos0)
            .map(|(_, a)| a.abs())
            .unwrap();
        let alpha1 = basis
            .workspace()
            .column()
            .entries()
            .find(|&(pos, _)| pos == pos1)
            .map(|(_, a)| a.abs())
            .unwrap();
        assert!(alpha1 > alpha0);

        let choice = super::choose_leaving(&basis, &st, entering, (1e-7, 1e-9, false)).unwrap();
        let super::StepChoice::Pivot(leaving) = choice else {
            panic!("expected Pivot choice");
        };
        assert_eq!(leaving.position, pos1);
        assert!((leaving.alpha.abs() - alpha1).abs() <= 1e-12);
    }
}
