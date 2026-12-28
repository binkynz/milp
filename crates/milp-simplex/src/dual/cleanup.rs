//! Bounded Phase-II primal simplex fallback for unperturbed dual cleanup.
//!
//! When unperturbed dual-cleanup rounds exhaust, stepping dual-infeasible nonbasics while
//! preserving primal feasibility avoids repeated dual-cleanup flips.

use milp_core::clock;
use milp_core::index::Key as _;

use crate::basis::{self, inverse, maintenance, sharpness, unscaled};
use crate::dual::basis as dual_basis;
use crate::dual::iteration;
use crate::factor::policy as factor_policy;
use crate::primal::ratio as primal_ratio;
use crate::state::{self, domain, partition};
use crate::{counter, scale, slot};
use crate::{policy, session};

// Deterministic pivot budget per cleanup attempt (`rows.clamp(MIN_PIVOTS, MAX_PIVOTS)`), plus
// the consecutive-degenerate-pivot threshold after which Bland's rule breaks cycles.
const MIN_PIVOTS: u32 = 64;
const MAX_PIVOTS: u32 = 4_096;
const BLAND_STREAK: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    Optimal,
    Budget,
    Cancelled,
    Trouble,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Progress {
    active: bool,
    remaining: u32,
    degenerate_streak: u32,
    // Pivots in a row that gained the objective nothing.
    idle: u32,
    target: Target,
}

/// The reduced costs a cleanup pivots on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Target {
    /// Those of the wrong sign beyond the scaled dual tolerance.
    #[default]
    Scaled,
    /// Also those beyond it only in model units, read from refined duals.
    ModelUnits,
}

impl Progress {
    /// A cleanup not yet started that is to pivot on `target`.
    pub(crate) fn toward(target: Target) -> Progress {
        Progress {
            target,
            ..Progress::default()
        }
    }

    pub(crate) fn is_active(self) -> bool {
        self.active
    }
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

impl StepChoice {
    fn length(self) -> f64 {
        match self {
            StepChoice::Unbounded => f64::INFINITY,
            StepChoice::Flip(length) => length,
            StepChoice::Pivot(leaving) => leaving.step,
        }
    }
}

pub(crate) fn solve(
    basis: &mut dual_basis::DualBasis<'_>,
    step: &mut iteration::StepState,
    (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
    progress: &mut Progress,
    allowance: domain::Allowance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Outcome, session::InvariantError> {
    if !progress.active {
        if price(basis, state, scaling, progress.target)? != maintenance::Residual::Within {
            *progress = Progress::default();
            return Ok(Outcome::Trouble);
        }
        *progress = Progress {
            active: true,
            remaining: scaling.rows().clamp(MIN_PIVOTS, MAX_PIVOTS),
            ..Progress::toward(progress.target)
        };
    }
    let target = progress.target;
    let idle_gain = basis.shared.idle_gain(state)?;
    let tolerances = basis.tolerances();
    let mut dual_tol = tolerances.numerical.feasibility.dual;
    let mut primal_tol = tolerances.numerical.feasibility.primal;
    let mut allowance = allowance;

    while progress.remaining > 0 {
        if clock::CancelToken::any_cancelled(cancel) {
            *progress = Progress::default();
            return Ok(Outcome::Cancelled);
        }
        if step.budget.poll_clock(clock) {
            return Ok(Outcome::Budget);
        }
        if progress.idle >= sharpness::PATIENCE && basis.shared.settle() {
            let relaxed = basis.tolerances().numerical.feasibility;
            (dual_tol, primal_tol) = (relaxed.dual, relaxed.primal);
            allowance = allowance.at(primal_tol);
        }
        progress.remaining = progress.remaining.saturating_sub(1);
        let bland = progress.degenerate_streak >= BLAND_STREAK;
        let Some(entering) = find_entering(state, scaling, (dual_tol, target), bland)? else {
            *progress = Progress::default();
            let run = (step, allowance, cancel);
            return finish_verified(basis, (state, scaling, counters), run, target);
        };

        basis.pivoting().ftran_column(scaling, entering.var)?;
        let pivot_tol = basis.inverse().pivot_tolerance();
        let choice = choose_leaving(
            basis.shared,
            state,
            entering,
            (primal_tol, pivot_tol, bland),
        )?;

        let gain = entering.reduced.abs() * choice.length();
        progress.idle = streak(progress.idle, idle_gain.is_some_and(|least| gain <= least));
        match choice {
            StepChoice::Unbounded => {
                *progress = Progress::default();
                return Ok(Outcome::Trouble);
            }
            StepChoice::Flip(box_step) => {
                apply_flip(basis, step, (state, scaling, counters), entering.var)?;
                progress.degenerate_streak =
                    streak(progress.degenerate_streak, box_step <= primal_tol);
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
                if let Some(done) = handle_pivot_outcome(
                    basis,
                    state,
                    scaling,
                    progress,
                    (allowance, primal_tol, leaving.step),
                    outcome,
                )? {
                    return Ok(done);
                }
            }
        }
    }

    if progress.idle >= sharpness::PATIENCE && basis.shared.settle() {
        let relaxed = basis.tolerances().numerical.feasibility;
        dual_tol = relaxed.dual;
        allowance = allowance.at(relaxed.primal);
    }
    if find_entering(state, scaling, (dual_tol, target), true)?.is_none() {
        *progress = Progress::default();
        let run = (step, allowance, cancel);
        return finish_verified(basis, (state, scaling, counters), run, target);
    }
    if step.budget.poll_clock(clock) {
        return Ok(Outcome::Budget);
    }
    *progress = Progress::default();
    Ok(Outcome::Trouble)
}

// Moves the entering variable to its other bound without a basis change.
fn apply_flip(
    basis: &mut dual_basis::DualBasis<'_>,
    step: &mut iteration::StepState,
    (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
    var: slot::Var,
) -> Result<(), session::InvariantError> {
    basis.pivoting().ftran_flip(scaling, state, var)?;
    let flipped = state.placement().flip(&[var], basis.workspace().flip())?;
    counters.flipped(flipped);
    counters.pivoted();
    step.budget.charge(crate::basis::work::Work::PIVOT);
    Ok(())
}

// `count` with one more in a row, or none once the run ends.
fn streak(count: u32, goes_on: bool) -> u32 {
    if goes_on { count.saturating_add(1) } else { 0 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PivotOutcome {
    Applied,
    Refactored,
    Cancelled,
    Trouble,
}

fn handle_pivot_outcome(
    basis: &mut dual_basis::DualBasis<'_>,
    state: &mut state::State,
    scaling: &scale::Scaling,
    progress: &mut Progress,
    (allowance, primal_tol, leaving_step): (domain::Allowance, f64, f64),
    outcome: PivotOutcome,
) -> Result<Option<Outcome>, session::InvariantError> {
    match outcome {
        PivotOutcome::Applied => {
            progress.degenerate_streak =
                streak(progress.degenerate_streak, leaving_step <= primal_tol);
            Ok(None)
        }
        PivotOutcome::Refactored => {
            if price(basis, state, scaling, progress.target)? != maintenance::Residual::Within
                || !basis.feasible(state, allowance)?
            {
                *progress = Progress::default();
                return Ok(Some(Outcome::Trouble));
            }
            progress.degenerate_streak = 0;
            Ok(None)
        }
        PivotOutcome::Cancelled => {
            *progress = Progress::default();
            Ok(Some(Outcome::Cancelled))
        }
        PivotOutcome::Trouble => {
            *progress = Progress::default();
            Ok(Some(Outcome::Trouble))
        }
    }
}

fn finish_verified(
    basis: &mut dual_basis::DualBasis<'_>,
    (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
    (step, allowance, cancel): (
        &mut iteration::StepState,
        domain::Allowance,
        Option<&clock::CancelToken>,
    ),
    target: Target,
) -> Result<Outcome, session::InvariantError> {
    if !basis.feasible(state, allowance)? {
        return Ok(Outcome::Trouble);
    }
    if basis.inverse().status() != inverse::Status::Factored {
        let Some(work) = basis.refactor(state, scaling, counters, None, cancel)? else {
            return Ok(Outcome::Cancelled);
        };
        step.budget.charge(work);
    }
    basis.primal(state, scaling)?;
    if price(basis, state, scaling, target)? != maintenance::Residual::Within {
        return Ok(Outcome::Trouble);
    }
    if !basis.feasible(state, allowance)? {
        return Ok(Outcome::Trouble);
    }
    let dual_tol = basis.tolerances().numerical.feasibility.dual;
    if find_entering(state, scaling, (dual_tol, target), true)?.is_some() {
        return Ok(Outcome::Trouble);
    }
    basis.distrust();
    basis.mark_unweighed();
    basis.recovery_mut().begin(state.partition());
    Ok(Outcome::Optimal)
}

fn apply_pivot(
    basis: &mut dual_basis::DualBasis<'_>,
    step: &mut iteration::StepState,
    (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
    entering: Entering,
    leaving: Leaving,
    cancel: Option<&clock::CancelToken>,
) -> Result<PivotOutcome, session::InvariantError> {
    basis
        .pivoting()
        .pivot_row(scaling, state, leaving.position)?;
    let priced = basis
        .workspace()
        .row()
        .value(entering.var)
        .ok_or(session::InvariantError {
            at: &"cleanup::apply_pivot",
        })?;
    let agreement = basis.inverse().agreement(priced, leaving.alpha);
    if agreement == policy::numerical::Agreement::Reject {
        let Some(work) = basis.refactor(
            state,
            scaling,
            counters,
            Some(factor_policy::Reason::PivotMismatch),
            cancel,
        )?
        else {
            return Ok(PivotOutcome::Cancelled);
        };
        step.budget.charge(work);
        basis.primal(state, scaling)?;
        return Ok(PivotOutcome::Refactored);
    }

    let theta = entering.reduced / leaving.alpha;
    if !theta.is_finite() {
        return Ok(PivotOutcome::Trouble);
    }
    state.placement().pivot(
        leaving.position,
        entering.var,
        basis.workspace().column(),
        leaving.side,
    )?;
    let dual_tol = basis.tolerances().numerical.feasibility.dual;
    {
        let workspace = basis.workspace();
        state.step_duals(
            theta,
            workspace.rho(),
            workspace.row(),
            (leaving.var, dual_tol),
        )?;
    }

    let refactor_reason = basis
        .pivoting()
        .primal_exchange(leaving.position, entering.var)?;
    counters.pivoted();
    step.budget.charge(crate::basis::work::Work::PIVOT);

    if agreement == policy::numerical::Agreement::Drifting || refactor_reason.is_some() {
        let reason = refactor_reason.or(Some(factor_policy::Reason::PivotMismatch));
        let Some(work) = basis.refactor(state, scaling, counters, reason, cancel)? else {
            return Ok(PivotOutcome::Cancelled);
        };
        step.budget.charge(work);
        basis.primal(state, scaling)?;
        return Ok(PivotOutcome::Refactored);
    }

    Ok(PivotOutcome::Applied)
}

// `y` and `d` afresh on the current factor, refined where the model units are to be read from them.
fn price(
    basis: &mut dual_basis::DualBasis<'_>,
    state: &mut state::State,
    scaling: &scale::Scaling,
    target: Target,
) -> Result<maintenance::Residual, session::InvariantError> {
    let residual = basis.recompute_duals(state, scaling)?;
    match target {
        Target::Scaled => Ok(residual),
        Target::ModelUnits => basis.shared.refine_duals(scaling, state),
    }
}

fn find_entering(
    state: &state::State,
    scaling: &scale::Scaling,
    (dual_tol, target): (f64, Target),
    bland: bool,
) -> Result<Option<Entering>, session::InvariantError> {
    let guard = match target {
        Target::Scaled => None,
        Target::ModelUnits => Some(unscaled::RetryDualGuard::new(state, scaling)),
    };
    let missing = session::InvariantError {
        at: &"cleanup::find_entering",
    };
    let partition = state.partition();
    let sides = partition.side_slice();
    let reduced = state.price().reduced_slice();
    let (fixed, fixed_count) = state.domain().fixed_bitmap();
    let has_fixed = fixed_count > 0;
    let total = partition.vars();
    let total_usize = total as usize;
    let sides = sides.get(..total_usize).ok_or(missing)?;
    let reduced = reduced.get(..total_usize).ok_or(missing)?;

    let mut best: Option<(Entering, f64)> = None;
    for (slot, (&side, &d)) in (0_u32..).zip(sides.iter().zip(reduced)) {
        if side == 0 {
            continue;
        }
        if has_fixed && fixed.contains(slot) {
            continue;
        }
        if !d.is_finite() {
            return Err(missing);
        }
        let direction = f64::from(side);
        let violation = -direction * d;
        if violation <= 0.0 || (guard.is_none() && violation <= dual_tol) {
            continue;
        }
        let var = slot::Var::from_slot(slot);
        if violation <= dual_tol
            && let Some(guard) = guard
            && (violation <= guard.effective_tolerance(var, dual_tol)
                || !guard.is_acting(state, var, violation)?)
        {
            continue;
        }
        let status = partition.status(var)?;
        let Some(rest) = state.domain().rest(var, status)? else {
            return Err(missing);
        };
        if !rest.is_finite() {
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
) -> Result<StepChoice, session::InvariantError> {
    let sign = if entering.direction >= 0.0 {
        primal_ratio::MovementSign::Increase
    } else {
        primal_ratio::MovementSign::Decrease
    };
    let (outcome, _) = primal_ratio::choose_phase2_unmodeled(
        basis,
        state,
        primal_ratio::EnteringInfo {
            var: entering.var,
            side: entering.side,
            sign,
            reduced: entering.reduced,
        },
        primal_ratio::RatioParams {
            primal_tol,
            dual_tol: primal_tol,
            pivot_tol,
            pivot_rel: 0.0,
            expand_delta: primal_tol,
            polish: if bland {
                primal_ratio::PolishMode::BlandStrict
            } else {
                primal_ratio::PolishMode::Standard
            },
        },
    )?;
    Ok(match outcome {
        primal_ratio::StepOutcome::FlipEntering { step, .. } => StepChoice::Flip(step),
        primal_ratio::StepOutcome::Pivot(leaving) => StepChoice::Pivot(Leaving {
            position: leaving.position,
            var: leaving.var,
            side: leaving.side,
            alpha: leaving.alpha,
            step: leaving.step,
        }),
        primal_ratio::StepOutcome::SteeredUnbounded
        | primal_ratio::StepOutcome::TabuBlocked
        | primal_ratio::StepOutcome::RefactorNeeded => StepChoice::Unbounded,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::index::Key as _;

    use crate::basis::{self, sharpness};
    use crate::dual::basis as dual_basis;
    use crate::dual::cleanup;
    use crate::dual::iteration;
    use crate::dual::pricing;
    use crate::dual::ratio;
    use crate::dual::{acceptance, perturbation};
    use crate::model::{builder, fixture, row};
    use crate::policy;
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
        let defaults = policy::SimplexPolicy::default();
        let test_policy = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Off,
                chuzr: policy::Chuzr::Gauged,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut shared = basis::Basis::new(&scaling, test_policy);
        let mut pricing = pricing::Pricing::new(
            (scaling.rows(), scaling.structurals()),
            (test_policy.pricing.devex, test_policy.pricing.chuzr),
        );
        let mut counters = counter::Counters::default();
        let mut step = iteration::StepState {
            ratio: ratio::Ratio::default(),
            perturbation: perturbation::Perturbation::new(
                defaults.perturbation.mode,
                defaults.perturbation.raise,
            ),
            budget: crate::basis::work::Budget::new(
                solve::Pivots::new(1_000),
                crate::basis::work::Work::NONE,
            ),
            progress: iteration::Progress::new(),
        };

        assert!(
            dual_basis::DualBasis::new(&mut shared, &mut pricing)
                .refactor(&mut st, &scaling, &mut counters, None, None)
                .unwrap()
                .is_some()
        );
        dual_basis::DualBasis::new(&mut shared, &mut pricing)
            .primal(&mut st, &scaling)
            .unwrap();

        // Alter costs (`x0` shifted positively) so the slack point x=(0,0) looks optimal under
        // altered costs while `cleanup_rounds` has hit its limit (`rounds == 0`).
        st.perturb(x0.into(), 10.0).unwrap();
        let mut acc = acceptance::Acceptance::new(0);
        let allowance = state::domain::Allowance::Loose(policy::Feasibility::default().primal);

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let verdict = acc
            .accept(
                dual_basis::DualBasis::new(&mut shared, &mut pricing),
                &mut step,
                (&mut st, &scaling, &mut counters),
                allowance,
                None,
                &mut clk,
            )
            .unwrap();
        assert_eq!(verdict, acceptance::Verdict::Optimal);
        assert!(
            dual_basis::DualBasis::new(&mut shared, &mut pricing)
                .feasible(&st, allowance)
                .unwrap()
        );
        assert!((st.primal().value(x0.into()).unwrap() - 2.0).abs() <= 1e-9);
    }

    #[test]
    fn exhausted_cleanup_rounds_skip_primal_cleanup_when_restored_costs_are_dual_feasible() {
        // Minimize 2*x0 + x1 s.t. x0 + x1 <= 4, x0 >= 0, x1 >= 0.
        // Slack basis (0, 0) is already optimal under true costs; perturbing x0 positively keeps
        // the restored basis dual-feasible, so acceptance skips cleanup::solve and keeps trust.
        let mut build = builder::Builder::new();
        let x0 = build.column(fixture::bounds(0, 10)).unwrap();
        let x1 = build.column(fixture::bounds(0, 10)).unwrap();
        build
            .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtMost(4))
            .unwrap();
        let (build, _) = build.objective(fixture::terms([(x0, 2), (x1, 1)])).unwrap();
        let model = Arc::new(build.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let defaults = policy::SimplexPolicy::default();
        let test_policy = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Off,
                chuzr: policy::Chuzr::Gauged,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut shared = basis::Basis::new(&scaling, test_policy);
        let mut pricing = pricing::Pricing::new(
            (scaling.rows(), scaling.structurals()),
            (test_policy.pricing.devex, test_policy.pricing.chuzr),
        );
        let mut counters = counter::Counters::default();
        let mut step = iteration::StepState {
            ratio: ratio::Ratio::default(),
            perturbation: perturbation::Perturbation::new(
                defaults.perturbation.mode,
                defaults.perturbation.raise,
            ),
            budget: crate::basis::work::Budget::new(
                solve::Pivots::new(1_000),
                crate::basis::work::Work::NONE,
            ),
            progress: iteration::Progress::new(),
        };

        assert!(
            dual_basis::DualBasis::new(&mut shared, &mut pricing)
                .refactor(&mut st, &scaling, &mut counters, None, None)
                .unwrap()
                .is_some()
        );
        dual_basis::DualBasis::new(&mut shared, &mut pricing)
            .primal(&mut st, &scaling)
            .unwrap();

        st.perturb(x0.into(), 1.0).unwrap();
        let mut acc = acceptance::Acceptance::new(0);
        let allowance = state::domain::Allowance::Loose(policy::Feasibility::default().primal);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let verdict = acc
            .accept(
                dual_basis::DualBasis::new(&mut shared, &mut pricing),
                &mut step,
                (&mut st, &scaling, &mut counters),
                allowance,
                None,
                &mut clk,
            )
            .unwrap();

        assert_eq!(verdict, acceptance::Verdict::Optimal);
        assert_eq!(acc.branch(), acceptance::Branch::Altered);
        assert_eq!(counters.pivots, 0);
        assert!(matches!(
            shared.trust().standing(),
            basis::maintenance::Standing::Verified(_)
        ));
        assert!(shared.maintenance.recompute.take_passed() > 0);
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
        let _defaults = policy::SimplexPolicy::default();
        let test_policy = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Off,
                chuzr: policy::Chuzr::Gauged,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut shared = basis::Basis::new(&scaling, test_policy);
        let mut pricing = pricing::Pricing::new(
            (scaling.rows(), scaling.structurals()),
            (test_policy.pricing.devex, test_policy.pricing.chuzr),
        );
        let mut counters = counter::Counters::default();
        assert!(
            dual_basis::DualBasis::new(&mut shared, &mut pricing)
                .refactor(&mut st, &scaling, &mut counters, None, None)
                .unwrap()
                .is_some()
        );
        shared.recompute_duals(&mut st, &scaling).unwrap();

        // Violation magnitudes: x0 = 1.0, x1 = 4.0, x2 = 4.0 -> x1 wins largest violation,
        // and ties between x1 and x2 break in favor of lower canonical var index x1.
        let picked = cleanup::find_entering(&st, &scaling, (1e-7, cleanup::Target::Scaled), false)
            .unwrap()
            .unwrap();
        assert_eq!(picked.var, slot::Var::from(x1));
        assert!((picked.reduced - (-4.0)).abs() <= 1e-12);

        st.perturb(x1.into(), 4.0).unwrap();
        let next = cleanup::find_entering(&st, &scaling, (1e-7, cleanup::Target::Scaled), false)
            .unwrap()
            .unwrap();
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
        let _defaults = policy::SimplexPolicy::default();
        let test_policy = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Off,
                chuzr: policy::Chuzr::Gauged,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut shared = basis::Basis::new(&scaling, test_policy);
        let mut pricing = pricing::Pricing::new(
            (scaling.rows(), scaling.structurals()),
            (test_policy.pricing.devex, test_policy.pricing.chuzr),
        );
        let mut counters = counter::Counters::default();
        assert!(
            dual_basis::DualBasis::new(&mut shared, &mut pricing)
                .refactor(&mut st, &scaling, &mut counters, None, None)
                .unwrap()
                .is_some()
        );
        dual_basis::DualBasis::new(&mut shared, &mut pricing)
            .primal(&mut st, &scaling)
            .unwrap();
        shared.recompute_duals(&mut st, &scaling).unwrap();

        let entering =
            cleanup::find_entering(&st, &scaling, (1e-7, cleanup::Target::Scaled), false)
                .unwrap()
                .unwrap();
        assert_eq!(entering.var, slot::Var::from(x0));
        dual_basis::DualBasis::new(&mut shared, &mut pricing)
            .pivoting()
            .ftran_column(&scaling, entering.var)
            .unwrap();

        let pos0 = slot::Position::from_slot(0);
        let pos1 = slot::Position::from_slot(1);
        let alpha0 = shared
            .workspace()
            .column()
            .entries()
            .find(|&(pos, _)| pos == pos0)
            .map(|(_, a)| a.abs())
            .unwrap();
        let alpha1 = shared
            .workspace()
            .column()
            .entries()
            .find(|&(pos, _)| pos == pos1)
            .map(|(_, a)| a.abs())
            .unwrap();
        assert!(alpha1 > alpha0);

        let choice = cleanup::choose_leaving(&shared, &st, entering, (1e-7, 1e-9, false)).unwrap();
        let cleanup::StepChoice::Pivot(leaving) = choice else {
            panic!("expected Pivot choice");
        };
        assert_eq!(leaving.position, pos1);
        assert!((leaving.alpha.abs() - alpha1).abs() <= 1e-12);
    }

    #[test]
    fn cleanup_polls_budget_and_matches_unchunked_solve() {
        let build_problem = || {
            let mut build = builder::Builder::new();
            let x0 = build.column(fixture::bounds(0, 10)).unwrap();
            let x1 = build.column(fixture::bounds(0, 10)).unwrap();
            let x2 = build.column(fixture::bounds(0, 10)).unwrap();
            build
                .row(
                    fixture::terms([(x0, 1), (x1, 1), (x2, 1)]),
                    row::Range::AtMost(6),
                )
                .unwrap();
            build
                .row(fixture::terms([(x0, 1)]), row::Range::AtMost(2))
                .unwrap();
            build
                .row(fixture::terms([(x1, 1)]), row::Range::AtMost(2))
                .unwrap();
            let (build, _) = build
                .objective(fixture::terms([(x0, -3), (x1, -2), (x2, -1)]))
                .unwrap();
            let model = Arc::new(build.build());
            let scaling = scale::Scaling::new(&model);
            let mut st = state::State::slack(&model, &scaling);
            let test_policy = policy::SimplexPolicy {
                pricing: policy::PricingPolicy {
                    devex: policy::Devex::Off,
                    chuzr: policy::Chuzr::Gauged,
                    ..policy::PricingPolicy::default()
                },
                ..policy::SimplexPolicy::default()
            };
            let mut shared = basis::Basis::new(&scaling, test_policy);
            let mut pricing = pricing::Pricing::new(
                (scaling.rows(), scaling.structurals()),
                (test_policy.pricing.devex, test_policy.pricing.chuzr),
            );
            let mut counters = counter::Counters::default();
            assert!(
                dual_basis::DualBasis::new(&mut shared, &mut pricing)
                    .refactor(&mut st, &scaling, &mut counters, None, None)
                    .unwrap()
                    .is_some()
            );
            dual_basis::DualBasis::new(&mut shared, &mut pricing)
                .primal(&mut st, &scaling)
                .unwrap();
            (scaling, st, shared, pricing, counters, (x0, x1, x2))
        };

        let defaults = policy::SimplexPolicy::default();
        let allowance = state::domain::Allowance::Loose(policy::Feasibility::default().primal);

        let (
            scaling_full,
            mut st_full,
            mut shared_full,
            mut pricing_full,
            mut counters_full,
            vars_full,
        ) = build_problem();
        let mut step_full = iteration::StepState {
            ratio: ratio::Ratio::default(),
            perturbation: perturbation::Perturbation::new(
                defaults.perturbation.mode,
                defaults.perturbation.raise,
            ),
            budget: crate::basis::work::Budget::new(
                solve::Pivots::new(1_000),
                crate::basis::work::Work::NONE,
            ),
            progress: iteration::Progress::new(),
        };
        let mut progress_full = cleanup::Progress::default();
        let mut clk_full =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        assert_eq!(
            cleanup::solve(
                &mut dual_basis::DualBasis::new(&mut shared_full, &mut pricing_full),
                &mut step_full,
                (&mut st_full, &scaling_full, &mut counters_full),
                &mut progress_full,
                allowance,
                None,
                &mut clk_full,
            )
            .unwrap(),
            cleanup::Outcome::Optimal
        );

        let (
            scaling_chunk,
            mut st_chunk,
            mut shared_chunk,
            mut pricing_chunk,
            mut counters_chunk,
            vars_chunk,
        ) = build_problem();
        let mut step_chunk = iteration::StepState {
            ratio: ratio::Ratio::default(),
            perturbation: perturbation::Perturbation::new(
                defaults.perturbation.mode,
                defaults.perturbation.raise,
            ),
            budget: crate::basis::work::Budget::new(
                solve::Pivots::new(1),
                crate::basis::work::Work::NONE,
            ),
            progress: iteration::Progress::new(),
        };
        let mut progress_chunk = cleanup::Progress::default();
        let mut clk_chunk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut budget_stops = 0_u32;
        loop {
            match cleanup::solve(
                &mut dual_basis::DualBasis::new(&mut shared_chunk, &mut pricing_chunk),
                &mut step_chunk,
                (&mut st_chunk, &scaling_chunk, &mut counters_chunk),
                &mut progress_chunk,
                allowance,
                None,
                &mut clk_chunk,
            )
            .unwrap()
            {
                cleanup::Outcome::Budget => {
                    assert!(progress_chunk.is_active());
                    budget_stops += 1;
                    step_chunk.budget = crate::basis::work::Budget::new(
                        solve::Pivots::new(1),
                        crate::basis::work::Work::NONE,
                    );
                }
                cleanup::Outcome::Optimal => break,
                other => panic!("unexpected cleanup outcome: {other:?}"),
            }
        }
        assert!(budget_stops >= 1);
        assert_eq!(
            [vars_chunk.0, vars_chunk.1, vars_chunk.2].map(|v| st_chunk
                .primal()
                .value(v.into())
                .unwrap()
                .to_bits()),
            [vars_full.0, vars_full.1, vars_full.2].map(|v| st_full
                .primal()
                .value(v.into())
                .unwrap()
                .to_bits())
        );
    }

    #[test]
    fn apply_pivot_leaves_partition_unchanged_on_non_finite_theta() {
        let mut build = builder::Builder::new();
        let x0 = build.column(fixture::bounds(0, 10)).unwrap();
        let r0 = build
            .row(fixture::terms([(x0, 1)]), row::Range::AtMost(5))
            .unwrap();
        let (build, _) = build.objective(fixture::terms([(x0, -1)])).unwrap();
        let model = Arc::new(build.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let test_policy = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Off,
                chuzr: policy::Chuzr::Gauged,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut shared = basis::Basis::new(&scaling, test_policy);
        let mut pricing = pricing::Pricing::new(
            (scaling.rows(), scaling.structurals()),
            (test_policy.pricing.devex, test_policy.pricing.chuzr),
        );
        let mut counters = counter::Counters::default();
        let mut step = iteration::StepState {
            ratio: ratio::Ratio::default(),
            perturbation: perturbation::Perturbation::new(
                test_policy.perturbation.mode,
                test_policy.perturbation.raise,
            ),
            budget: crate::basis::work::Budget::new(
                solve::Pivots::new(100),
                crate::basis::work::Work::NONE,
            ),
            progress: iteration::Progress::new(),
        };
        let mut db = dual_basis::DualBasis::new(&mut shared, &mut pricing);
        assert!(
            db.refactor(&mut st, &scaling, &mut counters, None, None)
                .unwrap()
                .is_some()
        );
        db.primal(&mut st, &scaling).unwrap();
        db.recompute_duals(&mut st, &scaling).unwrap();

        let entering_var = slot::Var::from(x0);
        let pos0 = slot::Position::from_slot(0);
        let leaving_var = scaling.logical_of(r0.into()).unwrap();
        db.pivoting().ftran_column(&scaling, entering_var).unwrap();
        let alpha = db
            .workspace()
            .column()
            .entries()
            .find(|&(pos, _)| pos == pos0)
            .map(|(_, a)| a)
            .unwrap();
        let partition_before = st.partition().clone();
        let entering = cleanup::Entering {
            var: entering_var,
            side: state::partition::Status::Lower,
            reduced: f64::INFINITY,
            direction: 1.0,
        };
        let leaving = cleanup::Leaving {
            position: pos0,
            var: leaving_var,
            side: state::partition::Status::Upper,
            alpha,
            step: 5.0,
        };

        let outcome = cleanup::apply_pivot(
            &mut db,
            &mut step,
            (&mut st, &scaling, &mut counters),
            entering,
            leaving,
            None,
        )
        .unwrap();
        assert_eq!(outcome, cleanup::PivotOutcome::Trouble);
        assert_eq!(st.partition(), &partition_before);
    }

    // Each of 100 columns gains 1 of 5·2^30 by its flip, far under the share that counts, where the
    // pivots allowed are just as many as the patience, and where they are more. The last row's
    // logical starts and stays 2^-15 outside its bound, which only the tolerance given up minds.
    #[test]
    fn a_strict_tolerance_is_given_up_once_pivots_gain_nothing() {
        for rows in [1, 100] {
            let mut build = builder::Builder::new();
            let large = build.column(fixture::bounds(5, 6)).unwrap();
            let small: Vec<_> = (0..100)
                .map(|_| build.column(fixture::bounds(0, 1)).unwrap())
                .collect();
            for _ in 0..rows {
                let terms = fixture::terms(small.iter().map(|&column| (column, 1)));
                build.row(terms, row::Range::AtMost(1_000)).unwrap();
            }
            let near = build.column(fixture::bounds(0, 1)).unwrap();
            build
                .row(
                    fixture::terms([(large, 1 << 30), (near, -1)]),
                    row::Range::AtMost((5 << 30) - 1),
                )
                .unwrap();
            let costs = small.iter().map(|&column| (column, -1));
            let costs = fixture::terms(costs.chain([(large, 1 << 30)]));
            let (build, _) = build.objective(costs).unwrap();
            let model = Arc::new(build.build());
            let scaling = scale::Scaling::new(&model);
            let mut st = state::State::slack(&model, &scaling);
            let mut defaults = policy::SimplexPolicy::default();
            defaults.numerical.feasibility.dual = 1e-5;
            defaults.numerical.feasibility.primal = 1e-4;
            let mut shared = basis::Basis::new(&scaling, defaults);
            let mut pricing = pricing::Pricing::new(
                (scaling.rows(), scaling.structurals()),
                (defaults.pricing.devex, defaults.pricing.chuzr),
            );
            let mut counters = counter::Counters::default();
            let mut dual = dual_basis::DualBasis::new(&mut shared, &mut pricing);
            let factored = dual.refactor(&mut st, &scaling, &mut counters, None, None);
            assert!(factored.unwrap().is_some());
            dual.primal(&mut st, &scaling).unwrap();
            let mut step = iteration::StepState {
                ratio: ratio::Ratio::default(),
                perturbation: perturbation::Perturbation::new(
                    defaults.perturbation.mode,
                    defaults.perturbation.raise,
                ),
                budget: basis::work::Budget::new(
                    solve::Pivots::new(1_000),
                    basis::work::Work::NONE,
                ),
                progress: iteration::Progress::new(),
            };
            assert!(dual.shared.sharpen(sharpness::Doubt::Primal(1e-12)));
            assert!(dual.shared.sharpen(sharpness::Doubt::Dual));
            let outcome = cleanup::solve(
                &mut dual,
                &mut step,
                (&mut st, &scaling, &mut counters),
                &mut cleanup::Progress::default(),
                state::domain::Allowance::Loose(1e-12),
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            );
            assert_eq!(outcome.unwrap(), cleanup::Outcome::Optimal, "{rows}");
            assert_eq!(
                counters.search.flips,
                u64::from(sharpness::PATIENCE),
                "{rows}"
            );
            assert!(!shared.sharpen(sharpness::Doubt::Dual));
        }
    }

    // Minimise 2^40 z − x with x ≤ 5 from the slack basis, where x has d = −1. The exponent that a
    // cost of 2^40 calls for hides it under the scaled tolerance, so only a cleanup in model units
    // takes x up.
    #[test]
    fn only_a_cleanup_in_model_units_pivots_on_what_the_exponent_hides() {
        let mut build = builder::Builder::new();
        let x = build.column(fixture::bounds(0, 10)).unwrap();
        let z = build.column(fixture::bounds(0, 10)).unwrap();
        build
            .row(fixture::terms([(x, 1)]), row::Range::AtMost(5))
            .unwrap();
        let (build, _) = build
            .objective(fixture::terms([(x, -1), (z, 1 << 40)]))
            .unwrap();
        let model = Arc::new(build.build());
        let scaling = scale::Scaling::new(&model);
        let settings = policy::SimplexPolicy::default();
        for (target, value) in [
            (cleanup::Target::Scaled, 0.0),
            (cleanup::Target::ModelUnits, 5.0),
        ] {
            let mut st = state::State::slack(&model, &scaling);
            let mut shared = basis::Basis::new(&scaling, settings);
            let mut pricing = pricing::Pricing::new(
                (scaling.rows(), scaling.structurals()),
                (settings.pricing.devex, settings.pricing.chuzr),
            );
            let mut counters = counter::Counters::default();
            let mut dual = dual_basis::DualBasis::new(&mut shared, &mut pricing);
            let factored = dual.refactor(&mut st, &scaling, &mut counters, None, None);
            assert!(factored.unwrap().is_some());
            dual.primal(&mut st, &scaling).unwrap();
            let mut step = iteration::StepState {
                ratio: ratio::Ratio::default(),
                perturbation: perturbation::Perturbation::new(
                    settings.perturbation.mode,
                    settings.perturbation.raise,
                ),
                budget: basis::work::Budget::new(
                    solve::Pivots::new(1_000),
                    basis::work::Work::NONE,
                ),
                progress: iteration::Progress::new(),
            };
            let outcome = cleanup::solve(
                &mut dual,
                &mut step,
                (&mut st, &scaling, &mut counters),
                &mut cleanup::Progress::toward(target),
                state::domain::Allowance::Loose(policy::Feasibility::default().primal),
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            );
            assert_eq!(outcome.unwrap(), cleanup::Outcome::Optimal, "{target:?}");
            let taken = st.primal().value(x.into()).unwrap() / scaling.box_factor(x.into());
            assert!((taken - value).abs() <= 1e-9, "{target:?}: {taken}");
        }
    }

    #[test]
    fn cleanup_resets_progress_on_cancelled_and_trouble() {
        let mut build = builder::Builder::new();
        let x0 = build.column(fixture::bounds(0, 10)).unwrap();
        build
            .row(fixture::terms([(x0, 1)]), row::Range::AtMost(5))
            .unwrap();
        let (build, _) = build.objective(fixture::terms([(x0, -2)])).unwrap();
        let model = Arc::new(build.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let test_policy = policy::SimplexPolicy::default();
        let mut shared = basis::Basis::new(&scaling, test_policy);
        let mut pricing = pricing::Pricing::new(
            (scaling.rows(), scaling.structurals()),
            (test_policy.pricing.devex, test_policy.pricing.chuzr),
        );
        let mut counters = counter::Counters::default();
        let mut db = dual_basis::DualBasis::new(&mut shared, &mut pricing);
        assert!(
            db.refactor(&mut st, &scaling, &mut counters, None, None)
                .unwrap()
                .is_some()
        );
        db.primal(&mut st, &scaling).unwrap();
        let primal_tol = policy::Feasibility::default().primal;
        let allowance = state::domain::Allowance::Loose(primal_tol);

        let active = || cleanup::Progress {
            active: true,
            remaining: 10,
            degenerate_streak: 3,
            ..cleanup::Progress::default()
        };

        // Clean Refactored keeps progress active and clears the degenerate streak.
        let mut progress = active();
        let done = cleanup::handle_pivot_outcome(
            &mut db,
            &mut st,
            &scaling,
            &mut progress,
            (allowance, primal_tol, 0.0),
            cleanup::PivotOutcome::Refactored,
        )
        .unwrap();
        assert_eq!(done, None);
        assert!(progress.is_active());
        assert_eq!(progress.remaining, 10);
        assert_eq!(progress.degenerate_streak, 0);

        // Cancelled resets active progress.
        let mut progress = active();
        let done = cleanup::handle_pivot_outcome(
            &mut db,
            &mut st,
            &scaling,
            &mut progress,
            (allowance, primal_tol, 0.0),
            cleanup::PivotOutcome::Cancelled,
        )
        .unwrap();
        assert_eq!(done, Some(cleanup::Outcome::Cancelled));
        assert_eq!(progress, cleanup::Progress::default());

        // Trouble resets active progress.
        let mut progress = active();
        let done = cleanup::handle_pivot_outcome(
            &mut db,
            &mut st,
            &scaling,
            &mut progress,
            (allowance, primal_tol, 0.0),
            cleanup::PivotOutcome::Trouble,
        )
        .unwrap();
        assert_eq!(done, Some(cleanup::Outcome::Trouble));
        assert_eq!(progress, cleanup::Progress::default());

        // Refactored with violated primal feasibility resets active progress and returns Trouble.
        st.placement()
            .rest(x0.into(), state::partition::Status::Upper)
            .unwrap();
        db.primal(&mut st, &scaling).unwrap();
        let mut progress = active();
        let done = cleanup::handle_pivot_outcome(
            &mut db,
            &mut st,
            &scaling,
            &mut progress,
            (allowance, primal_tol, 0.0),
            cleanup::PivotOutcome::Refactored,
        )
        .unwrap();
        assert_eq!(done, Some(cleanup::Outcome::Trouble));
        assert_eq!(progress, cleanup::Progress::default());
    }
}
