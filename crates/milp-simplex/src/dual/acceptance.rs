//! Removing the perturbation and cleaning up before optimality.
//!
//! Cleanup by flips and the dual simplex instead of a primal simplex, a CLEANUP_ROUNDS limit, no refactorisation unless a check fails, incremental nonbasic-only restoration on carried acceptances, dual-only post-restore verification when no nonbasic flips, the textbook ratio test from round two.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use std::sync::atomic::AtomicBool;

use milp_core::clock;

use crate::basis::{self, maintenance, recovery};
use crate::dual::basis as dual_basis;
use crate::dual::iteration;
use crate::dual::ratio;
use crate::factor::policy as factor_policy;
use crate::state::{self, domain};
use crate::{counter, scale, session, solve};

// How many times a solve has gone back to the dual simplex after dropping the perturbation and
// shifts broke primal feasibility.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Acceptance {
    rounds: u32,
    limit: u32,
    cleanup: cleanup::Progress,
    // How the last optimum was accepted; a measurement only.
    branch: Branch,
}

impl Acceptance {
    pub(crate) fn new(limit: u32) -> Acceptance {
        Acceptance {
            rounds: 0,
            limit,
            cleanup: cleanup::Progress::default(),
            branch: Branch::Full,
        }
    }

    pub(crate) fn begin(&mut self) {
        self.rounds = 0;
        self.cleanup = cleanup::Progress::default();
        self.branch = Branch::Full;
    }

    pub(crate) fn branch(&self) -> Branch {
        self.branch
    }

    // Once a second round has gone back to the dual simplex, the rest of the solve, its
    // continuations after a budget stop included, takes every breakpoint as it is: its only
    // shifts zero the entering variable and group members already wrong-signed within the dual
    // tolerance, not a fresh relaxed set for the next acceptance to drop. The first round keeps
    // the relaxation: without it a degenerate LP whose perturbation that acceptance removed can
    // stall for a million pivots, and one round mostly settles by itself.
    pub(crate) fn relaxation(&self) -> ratio::Relaxation {
        if self.rounds < 2 {
            ratio::Relaxation::Harris
        } else {
            ratio::Relaxation::Textbook
        }
    }

    // A primal feasible basis is optimal only under the true costs. Unless the iterate can be
    // trusted as carried on a factor that passes its test solve, verify it on the current factor,
    // drop the perturbation and shifts, verify again under the true costs, which flips what they
    // left dual infeasible, and go back to the dual simplex, unperturbed, when the flips broke
    // primal feasibility.
    pub(crate) fn accept(
        &mut self,
        mut basis: dual_basis::DualBasis<'_>,
        step: &mut iteration::StepState,
        (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
        allowance: domain::Allowance,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<Verdict, session::InvariantError> {
        if self.cleanup.is_active() {
            return Ok(
                match cleanup::solve(
                    &mut basis,
                    step,
                    (state, scaling, counters),
                    &mut self.cleanup,
                    allowance,
                    cancel,
                    clock,
                )? {
                    cleanup::Outcome::Optimal => {
                        self.branch = Branch::Altered;
                        Verdict::Optimal
                    }
                    cleanup::Outcome::Budget => Verdict::Budget,
                    cleanup::Outcome::Cancelled => Verdict::Cancelled,
                    cleanup::Outcome::Trouble => Verdict::Trouble(solve::Trouble::Cleanup),
                },
            );
        }
        if self.rounds < self.limit && basis.trust().accept() == maintenance::Accept::Carry {
            if basis.test_factor(state, scaling)? == maintenance::Residual::Within {
                return self.carry(
                    &mut basis,
                    &mut step.perturbation,
                    state,
                    scaling,
                    counters,
                    allowance,
                );
            }
            basis.distrust();
        }
        let reason = factor_policy::Reason::PossiblyOptimal;

        let verified = basis.rebuild(
            basis::VerifyEnv {
                state,
                scaling,
                counters,
                cancel,
            },
            &mut step.budget,
            reason,
        )?;
        if let Some(stop) = basis.recovery_mut().rebuilt(verified, state.partition()) {
            return Ok(Verdict::from_stop(stop));
        }
        if !basis.feasible(state, allowance)? {
            return Ok(Verdict::Continue);
        }
        if !state.costs().altered() {
            self.branch = Branch::Full;
            return Ok(Verdict::Optimal);
        }

        if self.rounds >= self.limit {
            step.perturbation.stop();
            state.restore_costs();
            return Ok(
                match cleanup::solve(
                    &mut basis,
                    step,
                    (state, scaling, counters),
                    &mut self.cleanup,
                    allowance,
                    cancel,
                    clock,
                )? {
                    cleanup::Outcome::Optimal => {
                        self.branch = Branch::Altered;
                        Verdict::Optimal
                    }
                    cleanup::Outcome::Budget => Verdict::Budget,
                    cleanup::Outcome::Cancelled => Verdict::Cancelled,
                    cleanup::Outcome::Trouble => Verdict::Trouble(solve::Trouble::Cleanup),
                },
            );
        }

        state.restore_costs();
        step.perturbation.stop();
        let verified = basis.verify_duals(
            basis::VerifyEnv {
                state,
                scaling,
                counters,
                cancel,
            },
            &mut step.budget,
            reason,
        )?;
        if let Some(stop) = basis.recovery_mut().rebuilt(verified, state.partition()) {
            return Ok(Verdict::from_stop(stop));
        }
        if basis.feasible(state, allowance)? {
            self.branch = Branch::Altered;
            return Ok(Verdict::Optimal);
        }

        counters.cleaned_up();
        Ok(self.cleanup())
    }

    // The solve started from a checked iterate and has carried it only a few updates since, as
    // the pivots and bound moves computed them on a factor that passes its test solve: x_B is
    // primal feasible on the list CHUZR keeps, and under unaltered costs y and d are dual
    // feasible as the ratio tests kept them, but for the nonbasics a step carried beyond the dual
    // tolerance through a pivot-row entry too small to be a candidate. Altered working costs
    // without a crossed variable are restored incrementally without a BTRAN or full matrix pass
    // whenever no basic cost was altered (y stays unchanged, altered nonbasics recompute
    // d_j = c_j - a_j^T y and flip if wrong-signed), falling back to full recomputation whenever
    // any basic cost was altered or a value is not finite; what flips moves x_B through one
    // solve, and a row left infeasible sends the solve back to the dual simplex.
    fn carry(
        &mut self,
        basis: &mut dual_basis::DualBasis<'_>,
        perturbation: &mut perturbation::Perturbation,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        allowance: domain::Allowance,
    ) -> Result<Verdict, session::InvariantError> {
        counters.carried();
        let crossed = state.crossed(basis.tolerances().numerical.feasibility.dual)?;
        let altered = state.costs().altered();
        let mut repriced = false;
        if altered || crossed {
            perturbation.stop();
            let carried =
                !crossed && basis.restore_carried(state, scaling)? == dual_basis::Restored::Carried;
            if !carried {
                state.restore_costs();
                basis.reprice(state, scaling)?;
                repriced = true;
            }
            basis.primal(state, scaling)?;
        }

        if !basis.feasible(state, allowance)? {
            counters.cleaned_up();
            return Ok(self.cleanup());
        }
        #[cfg(debug_assertions)]
        {
            let _ = state.price().ensure_feasible(
                state.partition(),
                state.domain(),
                basis.tolerances().numerical.feasibility.dual,
            )?;
            basis.audit(state, scaling)?;
        }
        self.branch = if repriced {
            Branch::Repriced
        } else {
            Branch::Carried
        };
        Ok(Verdict::Optimal)
    }

    // A few rounds without converging is numerical trouble, not optimality.
    fn cleanup(&mut self) -> Verdict {
        self.rounds = self.rounds.saturating_add(1);

        if self.rounds > self.limit {
            Verdict::Trouble(solve::Trouble::Cleanup)
        } else {
            Verdict::Continue
        }
    }
}

// Which way an acceptance reached its optimum: by recomputing y and d under unaltered costs, by
// recomputing them again after restoring altered ones, or on the carried iterate, recomputed
// there only when its costs were altered or a nonbasic was still listed beyond the tolerance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Branch {
    #[default]
    Full,
    Altered,
    Carried,
    Repriced,
}

// What the acceptance of a primal feasible basis concluded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Optimal,
    Continue,
    Budget,
    Cancelled,
    Trouble(solve::Trouble),
}

impl Verdict {
    fn from_stop(stop: recovery::RebuildStop) -> Verdict {
        match stop {
            recovery::RebuildStop::Cancelled => Verdict::Cancelled,
            recovery::RebuildStop::Trouble(trouble) => Verdict::Trouble(trouble),
        }
    }

    // None when the iterations go on.
    pub(crate) fn exit(self) -> Option<iteration::Exit> {
        match self {
            Verdict::Optimal => Some(iteration::Exit::Optimal),
            Verdict::Continue => None,
            Verdict::Budget => Some(iteration::Exit::Budget),
            Verdict::Cancelled => Some(iteration::Exit::Cancelled),
            Verdict::Trouble(trouble) => Some(iteration::Exit::Trouble(trouble)),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::dual::acceptance;
    use crate::dual::ratio;
    use crate::solve;

    #[test]
    fn a_solve_drops_the_relaxation_after_its_second_round_until_the_next_begins() {
        let mut acceptance = acceptance::Acceptance::new(3);
        assert_eq!(acceptance.relaxation(), ratio::Relaxation::Harris);

        assert_eq!(acceptance.cleanup(), acceptance::Verdict::Continue);
        assert_eq!(acceptance.relaxation(), ratio::Relaxation::Harris);
        assert_eq!(acceptance.cleanup(), acceptance::Verdict::Continue);
        assert_eq!(acceptance.relaxation(), ratio::Relaxation::Textbook);
        assert_eq!(acceptance.cleanup(), acceptance::Verdict::Continue);
        assert_eq!(acceptance.relaxation(), ratio::Relaxation::Textbook);
        assert_eq!(
            acceptance.cleanup(),
            acceptance::Verdict::Trouble(solve::Trouble::Cleanup)
        );

        acceptance.begin();
        assert_eq!(acceptance.relaxation(), ratio::Relaxation::Harris);
    }
}

/// Bounded Phase-II primal simplex fallback for unperturbed dual cleanup.
///
/// When unperturbed dual-cleanup rounds exhaust, stepping dual-infeasible nonbasics while
/// preserving primal feasibility avoids repeated dual-cleanup flips.
pub(crate) mod cleanup {
    use std::sync::atomic::{AtomicBool, Ordering};

    use milp_core::clock;

    use crate::basis::{self, inverse, maintenance};
    use crate::dual::basis as dual_basis;
    use crate::dual::iteration;
    use crate::factor::policy as factor_policy;
    use crate::index::Key as _;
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
    }

    impl Progress {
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

    #[inline]
    fn cancelled(cancel: Option<&AtomicBool>) -> bool {
        cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    pub(crate) fn solve(
        basis: &mut dual_basis::DualBasis<'_>,
        step: &mut iteration::StepState,
        (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
        progress: &mut Progress,
        allowance: domain::Allowance,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<Outcome, session::InvariantError> {
        if !progress.active {
            if basis.recompute_duals(state, scaling)? != maintenance::Residual::Within {
                return Ok(Outcome::Trouble);
            }
            *progress = Progress {
                active: true,
                remaining: scaling.rows().clamp(MIN_PIVOTS, MAX_PIVOTS),
                degenerate_streak: 0,
            };
        }
        let tolerances = basis.tolerances();
        let dual_tol = tolerances.numerical.feasibility.dual;
        let primal_tol = tolerances.numerical.feasibility.primal;

        while progress.remaining > 0 {
            if cancelled(cancel) {
                *progress = Progress::default();
                return Ok(Outcome::Cancelled);
            }
            if step.budget.poll_clock(clock) {
                return Ok(Outcome::Budget);
            }
            progress.remaining = progress.remaining.saturating_sub(1);
            let bland = progress.degenerate_streak >= BLAND_STREAK;
            let Some(entering) = find_entering(state, dual_tol, bland)? else {
                *progress = Progress::default();
                return finish_verified(
                    basis,
                    (state, scaling, counters),
                    (step, allowance, cancel),
                );
            };

            basis.pivoting().ftran_column(scaling, entering.var)?;
            let pivot_tol = basis.inverse().pivot_tolerance();
            let choice = choose_leaving(
                basis.shared,
                state,
                entering,
                (primal_tol, pivot_tol, bland),
            )?;

            match choice {
                StepChoice::Unbounded => {
                    *progress = Progress::default();
                    return Ok(Outcome::Trouble);
                }
                StepChoice::Flip(box_step) => {
                    basis.pivoting().ftran_flip(scaling, state, entering.var)?;
                    let flipped = state
                        .placement()
                        .flip(&[entering.var], basis.workspace().flip())?;
                    counters.flipped(flipped);
                    counters.pivoted();
                    step.budget.charge(iteration::Work::PIVOT);
                    progress.degenerate_streak = if box_step <= primal_tol {
                        progress.degenerate_streak.saturating_add(1)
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
                            progress.degenerate_streak = if leaving.step <= primal_tol {
                                progress.degenerate_streak.saturating_add(1)
                            } else {
                                0
                            };
                        }
                        PivotOutcome::Refactored => {
                            if basis.recompute_duals(state, scaling)?
                                != maintenance::Residual::Within
                                || !basis.feasible(state, allowance)?
                            {
                                return Ok(Outcome::Trouble);
                            }
                            progress.degenerate_streak = 0;
                        }
                        PivotOutcome::Cancelled => return Ok(Outcome::Cancelled),
                        PivotOutcome::Trouble => return Ok(Outcome::Trouble),
                    }
                }
            }
        }

        if find_entering(state, dual_tol, true)?.is_none() {
            *progress = Progress::default();
            return finish_verified(basis, (state, scaling, counters), (step, allowance, cancel));
        }
        if step.budget.poll_clock(clock) {
            return Ok(Outcome::Budget);
        }
        *progress = Progress::default();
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
        basis: &mut dual_basis::DualBasis<'_>,
        (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
        (step, allowance, cancel): (
            &mut iteration::StepState,
            domain::Allowance,
            Option<&AtomicBool>,
        ),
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
        if basis.recompute_duals(state, scaling)? != maintenance::Residual::Within {
            return Ok(Outcome::Trouble);
        }
        if !basis.feasible(state, allowance)? {
            return Ok(Outcome::Trouble);
        }
        let dual_tol = basis.tolerances().numerical.feasibility.dual;
        if find_entering(state, dual_tol, true)?.is_some() {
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
        cancel: Option<&AtomicBool>,
    ) -> Result<PivotOutcome, session::InvariantError> {
        basis
            .pivoting()
            .pivot_row(scaling, state, leaving.position)?;
        let priced =
            basis
                .workspace()
                .row()
                .value(entering.var)
                .ok_or(session::InvariantError {
                    at: "cleanup::apply_pivot",
                })?;
        let agreement = basis.inverse().agreement(priced, leaving.alpha);
        if agreement == policy::Agreement::Reject {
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

        let refactor_reason =
            basis
                .pivoting()
                .primal_exchange(leaving.position, leaving.var, entering.var)?;
        counters.pivoted();
        step.budget.charge(iteration::Work::PIVOT);

        if agreement == policy::Agreement::Drifting || refactor_reason.is_some() {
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

    fn find_entering(
        state: &state::State,
        dual_tol: f64,
        bland: bool,
    ) -> Result<Option<Entering>, session::InvariantError> {
        let missing = session::InvariantError {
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
    ) -> Result<StepChoice, session::InvariantError> {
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

        use milp_core::clock;

        use crate::basis;
        use crate::dual::acceptance::{self, perturbation};
        use crate::dual::basis as dual_basis;
        use crate::dual::iteration;
        use crate::dual::pricing;
        use crate::dual::ratio;
        use crate::index::Key as _;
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
                budget: iteration::Budget::new(solve::Pivots::new(1_000), iteration::Work::NONE),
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

            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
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

            let entering = super::find_entering(&st, 1e-7, false).unwrap().unwrap();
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

            let choice =
                super::choose_leaving(&shared, &st, entering, (1e-7, 1e-9, false)).unwrap();
            let super::StepChoice::Pivot(leaving) = choice else {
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
                budget: iteration::Budget::new(solve::Pivots::new(1_000), iteration::Work::NONE),
                progress: iteration::Progress::new(),
            };
            let mut progress_full = super::Progress::default();
            let mut clk_full =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            assert_eq!(
                super::solve(
                    &mut dual_basis::DualBasis::new(&mut shared_full, &mut pricing_full),
                    &mut step_full,
                    (&mut st_full, &scaling_full, &mut counters_full),
                    &mut progress_full,
                    allowance,
                    None,
                    &mut clk_full,
                )
                .unwrap(),
                super::Outcome::Optimal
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
                budget: iteration::Budget::new(solve::Pivots::new(1), iteration::Work::NONE),
                progress: iteration::Progress::new(),
            };
            let mut progress_chunk = super::Progress::default();
            let mut clk_chunk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let mut budget_stops = 0_u32;
            loop {
                match super::solve(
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
                    super::Outcome::Budget => {
                        assert!(progress_chunk.is_active());
                        budget_stops += 1;
                        step_chunk.budget =
                            iteration::Budget::new(solve::Pivots::new(1), iteration::Work::NONE);
                    }
                    super::Outcome::Optimal => break,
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
    }
}

/// Cost perturbation against dual degeneracy. Check the reduced costs' signs after each change of spread in debug builds only, so the check guards the perturbation without costing a release solve.
///
/// Nonbasic structurals only, in status direction, so no repair pass; SplitMix64 keys; size from per-objective scaled maximum cost with fourth-root damping; deferred on a verified warm start; one tenfold raise per solve, waited for on degenerate pivots (`settings::Raise::Steps`, default) or, under `settings::Raise::Objective`, on the working objective.
///
/// # References
///
/// - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
pub(crate) mod perturbation {
    use crate::counter::{self, diagnostics as counter_diag};
    use crate::index::Key as _;
    use crate::state::{self, partition};
    use crate::{policy, session};
    use crate::{scale, slot};

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Perturbation {
        setting: policy::Perturbation,
        rule: policy::Raise,
        mode: Mode,
        multiplier: f64,
        raise: Raise,
    }

    impl Perturbation {
        const LARGE_COST: f64 = 100.0;
        const RAISE: f64 = 10.0;
        // The entries perturbing one variable writes: its perturbation, its working cost, its
        // listing among the altered costs and its reduced cost.
        const PERTURBED_ENTRIES: u64 = 4;

        pub(crate) fn new(setting: policy::Perturbation, rule: policy::Raise) -> Perturbation {
            Perturbation {
                setting,
                rule,
                mode: Mode::Stopped,
                multiplier: 1.0,
                raise: Raise::None,
            }
        }

        // The same spread waiting for its raise by `rule`: the rule only schedules the raise.
        pub(crate) fn ruled(self, rule: policy::Raise) -> Perturbation {
            Perturbation { rule, ..self }
        }

        pub(crate) fn rule(&self) -> policy::Raise {
            self.rule
        }

        // A solve starts from the base spread.
        pub(crate) fn begin(&mut self) {
            *self = Perturbation {
                mode: Mode::from(self.setting),
                ..Perturbation::new(self.setting, self.rule)
            };
        }

        pub(crate) fn stop(&mut self) {
            self.mode = Mode::Stopped;
        }

        // A solve from a verified optimum a few bound changes away starts unperturbed: it usually
        // needs a handful of pivots, and unperturbed costs need no restoring at acceptance. A stall
        // applies the perturbation then.
        pub(crate) fn defer(&mut self) {
            if self.mode == Mode::Active {
                self.mode = Mode::Deferred;
            }
        }

        // Spreads the costs of non-fixed nonbasic structurals so that price ties stop producing
        // zero-length dual steps. Each moves in the direction its bound already makes feasible, so
        // d_j only moves away from infeasibility; basic costs stay true, so y is unchanged and no
        // repair pass is needed. Replaces any earlier perturbation of the same nonbasics. The pass
        // counts each structural's status read and each perturbed one's written entries.
        pub(crate) fn apply(
            &self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            tolerances: policy::PerturbationPolicy,
        ) -> Result<counter::Pass, session::InvariantError> {
            if self.mode != Mode::Active {
                return Ok(counter::Pass::NONE);
            }

            let largest = state.costs().largest();
            // Large costs are damped by a fourth root so the spread stays near the dual tolerance.
            // IEEE square roots are correctly rounded, so this is as deterministic as the scaling.
            let damped = if largest > Perturbation::LARGE_COST {
                largest.sqrt().sqrt()
            } else {
                largest
            };
            let base = tolerances.base * damped * self.multiplier;

            let mut perturbed: u64 = 0;
            for slot in 0..scaling.structurals() {
                let var = slot::Var::from_slot(slot);
                let sign = match state.partition().status(var)? {
                    partition::Status::Basic(_) => continue,
                    _ if state.domain().fixed(var)? => continue,
                    partition::Status::Lower => 1.0,
                    partition::Status::Upper => -1.0,
                };

                let cost = state.costs().base(var)?;
                let key = Perturbation::key(tolerances.seed, slot);
                state.perturb(var, sign * (1.0 + key) * (cost.abs() + 1.0) * base)?;
                perturbed = perturbed.saturating_add(1);
            }
            Ok(counter::Pass::over(
                u64::from(scaling.structurals())
                    .saturating_add(perturbed.saturating_mul(Perturbation::PERTURBED_ENTRIES)),
            ))
        }

        // A deferred spread waits for a few degenerate pivots in a row, which the step alone shows;
        // the one raise for the working objective to stall over many, or under the steps rule for
        // as many degenerate pivots in a row.
        pub(crate) fn stall(&self, tolerances: policy::PerturbationPolicy) -> Stall {
            match (self.mode, self.rule) {
                (Mode::Deferred, _) => Stall::Deferred(tolerances.deferred_stall_pivots),
                (Mode::Active, policy::Raise::Objective) if !self.raise.spent() => {
                    Stall::Objective(tolerances.stall_pivots)
                }
                (Mode::Active, policy::Raise::Steps) if !self.raise.spent() => {
                    Stall::Steps(tolerances.stall_pivots)
                }
                (Mode::Active | Mode::Stopped, _) => Stall::Never,
            }
        }

        // On a stall: the deferred spread, or once per solve ten times the spread, re-applied over
        // the current nonbasics.
        pub(crate) fn respond(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            tolerances: policy::PerturbationPolicy,
        ) -> Result<Response, session::InvariantError> {
            match self.mode {
                Mode::Stopped => Ok(Response::Unchanged),
                Mode::Active if self.raise.spent() => Ok(Response::Unchanged),
                Mode::Deferred => {
                    self.mode = Mode::Active;
                    Ok(Response::Applied(self.apply(state, scaling, tolerances)?))
                }
                Mode::Active => {
                    self.multiplier *= Perturbation::RAISE;
                    self.raise = Raise::Spent;
                    Ok(Response::Raised(self.apply(state, scaling, tolerances)?))
                }
            }
        }

        // SplitMix64 of the column index, as a fraction in [0, 1): the same spread on every run.
        fn key(seed: u64, slot: u32) -> f64 {
            let z = partition::SplitMix::mix(seed ^ u64::from(slot));

            (z >> 11) as f64 / (1_u64 << 53) as f64
        }
    }

    // The perturbation's own measurement work: the read-only check of the reduced costs' signs after
    // each change of spread mid-solve, which only a debug build makes. It is not charged to the
    // counters' work or the budget.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Tally {
        checks: u64,
    }

    impl Tally {
        // Every non-fixed nonbasic's d_j has the sign its bound needs, within `tolerance`, or the
        // solve ends with an invariant error. Debug builds only: a release build reads nothing here.
        #[cfg(debug_assertions)]
        pub(crate) fn check(
            &mut self,
            state: &state::State,
            tolerance: f64,
        ) -> Result<(), session::InvariantError> {
            let pass =
                state
                    .price()
                    .ensure_feasible(state.partition(), state.domain(), tolerance)?;

            self.checks = self.checks.saturating_add(pass.count());
            Ok(())
        }

        #[cfg(not(debug_assertions))]
        pub(crate) fn check(
            &mut self,
            _state: &state::State,
            _tolerance: f64,
        ) -> Result<(), session::InvariantError> {
            Ok(())
        }

        pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
            diagnostics.search.perturbation_checks = diagnostics
                .search
                .perturbation_checks
                .saturating_add(self.checks);
            *self = Tally::default();
        }
    }

    // What a stall did to the perturbation: applied the deferred spread, raised the applied one, or
    // left it as it was, with the pass over the nonbasics a change made.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Response {
        Applied(counter::Pass),
        Raised(counter::Pass),
        Unchanged,
    }

    // How a solve tells that its pivots have stopped making progress, which is what applies or
    // raises the perturbation: by dual steps of length zero while the perturbation waits on a verified
    // start or until the one raise under the default steps rule (or by the working objective under the
    // objective rule), and not at all once it can no longer change.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Stall {
        Deferred(u32),
        Steps(u32),
        Objective(u32),
        Never,
    }

    // Whether the perturbation is applied in this solve: from its start, only once a verified start
    // takes dual steps of length zero, off by setting, or stopped once the iterations reach the true
    // costs.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Mode {
        Active,
        Deferred,
        Stopped,
    }

    impl From<policy::Perturbation> for Mode {
        fn from(setting: policy::Perturbation) -> Mode {
            match setting {
                policy::Perturbation::On => Mode::Active,
                policy::Perturbation::Auto => Mode::Deferred,
                policy::Perturbation::Off => Mode::Stopped,
            }
        }
    }

    // Whether this solve has raised its spread after a stall, which it does once at most.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Raise {
        None,
        Spent,
    }

    impl Raise {
        fn spent(self) -> bool {
            self == Raise::Spent
        }
    }
}

#[cfg(test)]
mod tests_remedies {
    use milp_core::clock;

    use crate::basis::{self, recovery, verification};
    use crate::dual;
    use crate::dual::acceptance::perturbation;
    use crate::dual::devex::weight;
    use crate::dual::iteration;
    use crate::dual::pricing;
    use crate::dual::tests as core;
    use crate::index::Key as _;
    use crate::model::{
        column, row, {builder, fixture},
    };
    use crate::policy;
    use crate::state::{self, partition};
    use crate::{bound, counter, scale, slot, solve};

    fn started() -> perturbation::Perturbation {
        ruled(policy::Raise::default())
    }

    fn ruled(rule: policy::Raise) -> perturbation::Perturbation {
        let mut perturbation = perturbation::Perturbation::new(policy::Perturbation::On, rule);
        perturbation.begin();
        perturbation
    }

    // A solve raises its spread once and never again.
    #[test]
    fn the_default_rule_raises_once() {
        let (mut state, scaling) = core::covering();
        let spread = policy::PerturbationPolicy::default();
        let mut perturbation = started();

        assert_eq!(
            perturbation.stall(spread),
            perturbation::Stall::Steps(spread.stall_pivots)
        );
        let first = perturbation.respond(&mut state, &scaling, spread).unwrap();
        let second = perturbation.respond(&mut state, &scaling, spread).unwrap();

        assert!(matches!(first, perturbation::Response::Raised(_)));
        assert_eq!(second, perturbation::Response::Unchanged);
        assert_eq!(perturbation.stall(spread), perturbation::Stall::Never);
    }

    // Under the steps rule the raise waits for as many degenerate pivots in a row as the objective
    // rule waits for pivots with no rise, and no pivot reads the working objective: only the raise's
    // own pass and the objective it rebases on are charged. The objective rule reads the working
    // objective on every pivot until it raises once, and stops reading it afterwards.
    #[test]
    fn the_steps_rule_raises_on_degenerate_pivots_without_reading_the_objective() {
        let (mut state, scaling) = core::covering();
        let tolerances = policy::SimplexPolicy::default();
        let limit = tolerances.perturbation.stall_pivots;
        let mut tally = perturbation::Tally::default();
        let mut counters = crate::counter::Counters::default();
        let mut perturbation = started();
        assert_eq!(
            perturbation.stall(tolerances.perturbation),
            perturbation::Stall::Steps(limit)
        );
        let mut progress = iteration::Progress::new();
        progress.begin(None);
        let mut watch = |counters: &mut crate::counter::Counters, step: f64| {
            progress
                .watch(
                    (&mut perturbation, &mut tally),
                    &mut state,
                    &scaling,
                    counters,
                    tolerances,
                    step > policy::ZERO,
                )
                .unwrap()
                .0
        };

        for _ in 0..limit {
            assert_eq!(watch(&mut counters, 1.0), None);
        }
        for _ in 1..limit {
            assert_eq!(watch(&mut counters, 0.0), None);
        }
        let waiting = counters;
        assert_eq!(watch(&mut counters, 0.0), None);

        assert_eq!(waiting.search.perturbation_raises, 0);
        assert_eq!(waiting.touched.passes.recomputed, 0);
        // The spread reads 3 structurals and writes 4 entries for each of the 3 it perturbs.
        assert_eq!(counters.search.perturbation_raises, 1);
        assert_eq!(counters.touched.passes.recomputed, 3 + 3 * 4 + 4);
        assert_eq!(watch(&mut counters, 0.0), None);
        assert_eq!(counters.search.perturbation_raises, 1);
        assert_eq!(counters.touched.passes.recomputed, 3 + 3 * 4 + 4);
        assert_eq!(
            perturbation.stall(tolerances.perturbation),
            perturbation::Stall::Never
        );
    }

    #[test]
    fn the_objective_rule_raises_once_the_working_objective_stalls() {
        let (mut state, scaling) = core::covering();
        let tolerances = policy::SimplexPolicy::default();
        let limit = tolerances.perturbation.stall_pivots;
        let mut tally = perturbation::Tally::default();
        let mut counters = crate::counter::Counters::default();
        let mut objective = ruled(policy::Raise::Objective);
        assert_eq!(
            objective.stall(tolerances.perturbation),
            perturbation::Stall::Objective(limit)
        );
        let mut progress = iteration::Progress::new();
        progress.begin(None);
        let mut watch = |counters: &mut crate::counter::Counters| {
            progress
                .watch(
                    (&mut objective, &mut tally),
                    &mut state,
                    &scaling,
                    counters,
                    tolerances,
                    true,
                )
                .unwrap()
                .0
        };

        // First watch establishes the initial best objective; the next `limit - 1` pivots fail to
        // improve it without yet reaching `limit`.
        assert_eq!(watch(&mut counters), None);
        assert_eq!(counters.touched.passes.recomputed, 4);
        for _ in 1..limit {
            assert_eq!(watch(&mut counters), None);
        }
        let waiting = counters;
        assert_eq!(watch(&mut counters), None);

        let per_pivot_reads = (u64::from(limit) + 1) * 4;
        assert_eq!(waiting.search.perturbation_raises, 0);
        assert_eq!(waiting.touched.passes.recomputed, u64::from(limit) * 4);
        assert_eq!(counters.search.perturbation_raises, 1);
        // The spread reads 3 structurals and writes 4 entries for each of the 3 it perturbs.
        assert_eq!(
            counters.touched.passes.recomputed,
            per_pivot_reads + 3 + 3 * 4 + 4
        );

        // Once raised, further pivots neither raise again nor read the working objective.
        assert_eq!(watch(&mut counters), None);
        assert_eq!(counters.search.perturbation_raises, 1);
        assert_eq!(
            counters.touched.passes.recomputed,
            per_pivot_reads + 3 + 3 * 4 + 4
        );
        assert_eq!(
            objective.stall(tolerances.perturbation),
            perturbation::Stall::Never
        );
    }

    // In a debug build a d_j left with the wrong sign at a change of spread is an invariant error,
    // not a pivot.
    #[cfg(debug_assertions)]
    #[test]
    fn a_change_of_spread_mid_solve_checks_the_reduced_costs() {
        let (mut state, scaling) = core::covering();
        core::reduced(&mut state, [1.0, 2.0, -1.0, 0.0]);
        let tolerances = policy::SimplexPolicy::default();
        let mut tally = perturbation::Tally::default();
        let mut counters = crate::counter::Counters::default();
        let mut perturbation = started();
        perturbation.defer();
        let mut progress = iteration::Progress::new();
        progress.begin(None);

        let mut watched = Ok(None);
        for _ in 0..tolerances.perturbation.deferred_stall_pivots {
            watched = progress
                .watch(
                    (&mut perturbation, &mut tally),
                    &mut state,
                    &scaling,
                    &mut counters,
                    tolerances,
                    false,
                )
                .map(|(exit, _)| exit);
        }

        assert_eq!(watched.unwrap_err().at, "price::ensure_feasible");
    }

    // x1 + x2 ≥ 2 and x1 + x2 ≥ 1 over unit boxes at costs 1 and 2, on the slack basis: both
    // logicals are below their lower bounds, by 2 and by 1, with exact weights 1.
    fn two_rows() -> (state::State, scale::Scaling) {
        let mut builder = builder::Builder::new();
        let columns: Vec<_> = (0..2)
            .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
            .collect();
        for lower in [2, 1] {
            builder
                .row(
                    fixture::terms(columns.iter().map(|&column| (column, 1))),
                    row::Range::AtLeast(lower),
                )
                .unwrap();
        }
        let (builder, _) = builder
            .objective(fixture::terms(
                columns
                    .iter()
                    .zip(1..)
                    .map(|(&column, cost)| (column, cost)),
            ))
            .unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let state = state::State::slack(&model, &scaling);
        (state, scaling)
    }

    // Steepest edge recalled from Devex weights weighs every position exactly at the top of the
    // next pivot, whatever the weights were, and leaves them exact.
    #[test]
    fn a_recall_from_devex_weighs_every_position_afresh() {
        let (mut state, scaling) = two_rows();
        let settings = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Account,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut basis = basis::Basis::new(&scaling, settings);
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual.begin(&mut basis, solve::Pivots::new(1_000), None);
        dual.start(
            &mut basis,
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();

        let weights = dual.pricing_mut();
        weights.switch(pricing::Mode::Devex);
        weights
            .restore((&[7.0, 9.0], weight::Provenance::Reference))
            .unwrap();
        weights.recall();
        assert_eq!(dual.pricing().mode(), pricing::Mode::Dse);
        assert_ne!(
            dual.dual_basis(&mut basis).pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(dual.pricing().weights().values(), &[1.0, 1.0]);
        assert_eq!(
            dual.pricing().weights().provenance(),
            weight::Provenance::Exact
        );
        assert_eq!(dual.take_diagnostics(&mut basis).devex.devex_recalls, 1);
        assert_eq!(
            dual.dual_basis(&mut basis).pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
    }

    // Weights put back exact by a backtrack, or loaded, after a recall stand: the reweigh recalled for the weights
    // they replace is no longer due.
    #[test]
    fn exact_weights_put_back_after_a_recall_are_not_weighed_again() {
        let (mut state, scaling) = two_rows();
        let settings = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Account,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut basis = basis::Basis::new(&scaling, settings);
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual.begin(&mut basis, solve::Pivots::new(1_000), None);
        dual.start(
            &mut basis,
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();

        let weights = dual.pricing_mut();
        weights.switch(pricing::Mode::Devex);
        weights.recall();
        weights
            .restore((&[7.0, 9.0], weight::Provenance::Exact))
            .unwrap();
        assert_eq!(
            dual.dual_basis(&mut basis).pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(dual.pricing().weights().values(), &[7.0, 9.0]);

        let weights = dual.pricing_mut();
        weights.recall();
        let _ = weights.load(None);
        assert_eq!(
            dual.dual_basis(&mut basis).pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(dual.pricing().weights().values(), &[1.0, 1.0]);
    }

    // Nonbasics stranded on a single steering stand-in side with dual-feasible opposite reduced cost
    // retreat to their finite bound once when strict tolerances still fail exact vertex confirmation,
    // but caller-tightened bounds are not treated as steering sides and a second failure still stops.
    #[test]
    fn unconfirmed_retreats_steering_nonbasics_once_when_strict_check_fails() {
        let mut builder = builder::Builder::new();
        let steer = column::Steering::of(column::SideRole::Owned, column::SideRole::Steering);
        let open = fixture::bounds(0, 1_i64 << 53);
        let x0 = builder.steered(open, steer).unwrap();
        let x1 = builder.steered(open, steer).unwrap();
        let x2 = builder.column(fixture::bounds(0, 1)).unwrap();
        builder
            .row(fixture::terms([(x2, 3)]), row::Range::Equal(1))
            .unwrap();
        builder
            .row(
                fixture::terms([(x0, -1), (x1, 1), (x2, -1)]),
                row::Range::Equal(0),
            )
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms([(x0, -1), (x1, 1), (x2, 1)]))
            .unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::equilibrated(&model);
        let mut state = state::State::slack(&model, &scaling);
        let settings = policy::SimplexPolicy::default();
        let mut basis = basis::Basis::new(&scaling, settings);
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();

        dual.begin(&mut basis, solve::Pivots::new(1_000), None);
        dual.start(
            &mut basis,
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();

        // Place x0 at its steering upper bound with zero reduced cost (opposing basic x1).
        let v0 = slot::Var::from_slot(0);
        let v1 = slot::Var::from_slot(1);
        let v2 = slot::Var::from_slot(2);
        let mut dummy_col = crate::sparse::scattered::Scattered::new(2);
        dummy_col
            .add(
                slot::Position::from_slot(0),
                3.0,
                crate::sparse::scattered::Mode::Sparse,
            )
            .unwrap();
        state
            .placement()
            .pivot(
                slot::Position::from_slot(0),
                v2,
                &dummy_col,
                partition::Status::Lower,
            )
            .unwrap();
        dummy_col.clear();
        dummy_col
            .add(
                slot::Position::from_slot(1),
                1.0,
                crate::sparse::scattered::Mode::Sparse,
            )
            .unwrap();
        state
            .placement()
            .pivot(
                slot::Position::from_slot(1),
                v1,
                &dummy_col,
                partition::Status::Lower,
            )
            .unwrap();
        state
            .placement()
            .rest(v0, partition::Status::Upper)
            .unwrap();
        state.set_reduced(v0, 0.0).unwrap();
        dual.dual_basis(&mut basis)
            .refactor(&mut state, &scaling, &mut counters, None, None)
            .unwrap();
        state.lose_moved();
        dual.dual_basis(&mut basis)
            .primal(&mut state, &scaling)
            .unwrap();

        let mut vertex = bound::kernel::vertex::Vertex::new();
        assert_eq!(
            vertex.check(&model, &scaling, &state).unwrap(),
            bound::kernel::vertex::Fit::Outside
        );

        // First failure switches Loose -> Strict without retreating.
        assert_eq!(
            dual.unconfirmed(
                &mut basis,
                &model,
                &mut state,
                &scaling,
                &mut counters,
                None
            )
            .unwrap(),
            verification::Settlement::Continue
        );
        assert_eq!(
            state.partition().status(v0).unwrap(),
            partition::Status::Upper
        );

        // Second failure retreats v0 off its steering upper bound to Lower and recomputes x_B.
        assert_eq!(
            dual.unconfirmed(
                &mut basis,
                &model,
                &mut state,
                &scaling,
                &mut counters,
                None
            )
            .unwrap(),
            verification::Settlement::Continue
        );
        assert_eq!(
            state.partition().status(v0).unwrap(),
            partition::Status::Lower
        );
        let x1 = state.primal().value(v1).unwrap() * scaling.column_factor(v1);
        assert!((x1 - (1.0 / 3.0)).abs() < 1e-12, "unexpected x1={x1}");
        assert_eq!(
            vertex.check(&model, &scaling, &state).unwrap(),
            bound::kernel::vertex::Fit::Within
        );

        // Third failure stops with Numerical(Vertex).
        assert_eq!(
            dual.unconfirmed(
                &mut basis,
                &model,
                &mut state,
                &scaling,
                &mut counters,
                None
            )
            .unwrap(),
            verification::Settlement::Stop(solve::Cause::Numerical(solve::Trouble::Vertex))
        );

        // If the bound was narrowed away from the built steering bound, it is not retreated.
        let mut narrowed = state::State::slack(&model, &scaling);
        narrowed
            .placement()
            .reshape(v0, fixture::bounds(0, (1_i64 << 53) - 1), &scaling)
            .unwrap();
        narrowed
            .placement()
            .rest(v0, partition::Status::Upper)
            .unwrap();
        narrowed.set_reduced(v0, 0.0).unwrap();
        let mut basis2 = basis::Basis::new(&scaling, settings);
        let mut dual2 = dual::Dual::new(&scaling, settings);
        dual2.begin(&mut basis2, solve::Pivots::new(1_000), None);
        dual2
            .start(
                &mut basis2,
                &mut narrowed,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        assert_eq!(
            dual2
                .unconfirmed(
                    &mut basis2,
                    &model,
                    &mut narrowed,
                    &scaling,
                    &mut counters,
                    None
                )
                .unwrap(),
            verification::Settlement::Continue
        );
        assert_eq!(
            dual2
                .unconfirmed(
                    &mut basis2,
                    &model,
                    &mut narrowed,
                    &scaling,
                    &mut counters,
                    None
                )
                .unwrap(),
            verification::Settlement::Stop(solve::Cause::Numerical(solve::Trouble::Vertex))
        );
    }

    // Entering Strict vertex recovery under adaptive Devex recalls exact steepest-edge weights and
    // bars further adaptive switches to Devex, while Devex::Always and Devex::Off stay untouched.
    #[test]
    fn unconfirmed_recalls_steepest_edge_and_bars_adaptive_devex() {
        let mut builder = builder::Builder::new();
        let cols: Vec<_> = (0..2)
            .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
            .collect();
        for lower in [2, 1] {
            builder
                .row(
                    fixture::terms(cols.iter().map(|&column| (column, 1))),
                    row::Range::AtLeast(lower),
                )
                .unwrap();
        }
        let (builder, _) = builder
            .objective(fixture::terms(
                cols.iter().zip(1..).map(|(&col, cost)| (col, cost)),
            ))
            .unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        let settings = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Account,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut basis = basis::Basis::new(&scaling, settings);
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual.begin(&mut basis, solve::Pivots::new(1_000), None);
        dual.start(
            &mut basis,
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();

        dual.pricing_mut().switch(pricing::Mode::Devex);
        dual.pricing_mut()
            .restore((&[5.0, 7.0], weight::Provenance::Reference))
            .unwrap();
        assert_eq!(dual.pricing().mode(), pricing::Mode::Devex);

        assert_eq!(
            dual.unconfirmed(
                &mut basis,
                &model,
                &mut state,
                &scaling,
                &mut counters,
                None
            )
            .unwrap(),
            verification::Settlement::Continue
        );
        assert_eq!(dual.pricing().mode(), pricing::Mode::Dse);
        assert_ne!(
            dual.dual_basis(&mut basis).pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(
            dual.pricing().weights().provenance(),
            weight::Provenance::Exact
        );
        assert_eq!(dual.take_diagnostics(&mut basis).devex.devex_recalls, 1);

        // Further refactor boundaries stay barred from switching back to Devex.
        for _ in 0..8 {
            for _ in 0..50 {
                dual.pricing_mut().record_entering(100);
                dual.pricing_mut().record_update_columns(2_000, 60, 0, 0);
                dual.pricing_mut().record_price(100, 10, 0);
                dual.pricing_mut().pivoted(20, 1.0e6);
            }
            dual.pricing_mut().refactor_boundary();
        }
        assert_eq!(dual.pricing().mode(), pricing::Mode::Dse);

        // If the work account already switched back Devex -> DSE (leaving Reference provenance in DSE
        // mode), entering strict recovery schedules exact reweighing without double-counting
        // dse_switches.
        let mut state2 = state::State::slack(&model, &scaling);
        let mut basis2 = basis::Basis::new(&scaling, settings);
        let mut dual2 = dual::Dual::new(&scaling, settings);
        dual2.begin(&mut basis2, solve::Pivots::new(1_000), None);
        dual2
            .start(
                &mut basis2,
                &mut state2,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        dual2.pricing_mut().switch(pricing::Mode::Devex);
        dual2
            .pricing_mut()
            .restore((&[5.0, 7.0], weight::Provenance::Reference))
            .unwrap();
        dual2.pricing_mut().switch(pricing::Mode::Dse);
        assert_eq!(dual2.pricing().mode(), pricing::Mode::Dse);
        assert_eq!(
            dual2.pricing().weights().provenance(),
            weight::Provenance::Reference
        );
        let _ = dual2.take_diagnostics(&mut basis2);

        assert_eq!(
            dual2
                .unconfirmed(
                    &mut basis2,
                    &model,
                    &mut state2,
                    &scaling,
                    &mut counters,
                    None
                )
                .unwrap(),
            verification::Settlement::Continue
        );
        assert_eq!(dual2.pricing().mode(), pricing::Mode::Dse);
        assert_eq!(
            dual2.pricing().weights().pending(),
            weight::Pending::Reweigh
        );
        let recovery_diag = dual2.take_diagnostics(&mut basis2);
        assert_eq!(recovery_diag.devex.dse_switches, 0);
        assert_eq!(recovery_diag.devex.devex_recalls, 0);
        assert_ne!(
            dual2.dual_basis(&mut basis2).pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(
            dual2.pricing().weights().provenance(),
            weight::Provenance::Exact
        );
    }

    // Severely underestimated DSE weights trigger leaving-row repick after refreshing w_r (capped at
    // DSE_MAX_REPICKS per pivot), whereas certificate retries never repick away from the retried row.
    #[test]
    fn severely_underestimated_dse_weight_repicks_leaving_row_up_to_cap() {
        let mut builder = builder::Builder::new();
        let cols: Vec<_> = (0..4)
            .map(|_| builder.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        // Four independent infeasible rows: violations 1, 2, 3, 4 on the slack basis.
        for (idx, &col) in cols.iter().enumerate() {
            let lower = i64::try_from(idx + 1).unwrap();
            builder
                .row(fixture::terms([(col, 1)]), row::Range::AtLeast(lower))
                .unwrap();
        }
        let (builder, _) = builder
            .objective(fixture::terms(cols.iter().map(|&col| (col, 1))))
            .unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        let settings = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Off,
                chuzr: policy::Chuzr::Ranked,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut basis = basis::Basis::new(&scaling, settings);
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual.begin(&mut basis, solve::Pivots::new(1_000), None);
        dual.start(
            &mut basis,
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();

        // Row 0 has tiny drifted weight 0.001 (score 1/0.001 = 1000) while row 3 has exact weight 1.0
        // (score 16/1 = 16). Exact ||rho_0||^2 = 1.0 > 4 * 0.001, so refresh demotes row 0 and
        // repicks row 3.
        dual.pricing_mut()
            .restore((&[0.001, 1.0, 1.0, 1.0], weight::Provenance::Exact))
            .unwrap();
        let allowance = crate::state::domain::Allowance::Loose(
            crate::policy::NumericalPolicy::default().feasibility.primal,
        );
        let initial = dual
            .dual_basis(&mut basis)
            .leaving(&state, allowance, |_| false)
            .unwrap()
            .unwrap();
        assert_eq!(initial.position, slot::Position::from_slot(0));

        let _ = dual
            .iteration(&mut basis)
            .run(
                &mut state,
                &scaling,
                &mut counters,
                initial,
                recovery::Attempt::First,
                None,
            )
            .unwrap();
        // Row 0 was refreshed to exact weight 1.0 and stayed unpivoted (still logical); row 3 pivoted.
        assert_eq!(
            dual.pricing()
                .weights()
                .get(slot::Position::from_slot(0))
                .unwrap(),
            1.0
        );
        assert_eq!(
            state
                .partition()
                .basic_at(slot::Position::from_slot(0))
                .unwrap(),
            slot::Var::from_slot(4)
        );
        assert_eq!(
            state
                .partition()
                .basic_at(slot::Position::from_slot(3))
                .unwrap(),
            slot::Var::from_slot(3)
        );

        // When 3 remaining rows are all severely underestimated, repicks stop at DSE_MAX_REPICKS = 2.
        let mut state2 = state::State::slack(&model, &scaling);
        let mut basis2 = basis::Basis::new(&scaling, settings);
        let mut dual2 = dual::Dual::new(&scaling, settings);
        dual2.begin(&mut basis2, solve::Pivots::new(1_000), None);
        dual2
            .start(
                &mut basis2,
                &mut state2,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        // Scores: row 0 (1/0.0001 = 10000), row 1 (4/0.001 = 4000), row 2 (9/0.01 = 900), row 3 (16/1 = 16).
        // Initial: row 0 -> repick 1: row 1 -> repick 2: row 2 (stops at cap = 2, pivots row 2!).
        dual2
            .pricing_mut()
            .restore((&[0.0001, 0.001, 0.01, 1.0], weight::Provenance::Exact))
            .unwrap();
        let initial2 = dual2
            .dual_basis(&mut basis2)
            .leaving(&state2, allowance, |_| false)
            .unwrap()
            .unwrap();
        assert_eq!(initial2.position, slot::Position::from_slot(0));
        let _ = dual2
            .iteration(&mut basis2)
            .run(
                &mut state2,
                &scaling,
                &mut counters,
                initial2,
                recovery::Attempt::First,
                None,
            )
            .unwrap();
        assert_eq!(
            state2
                .partition()
                .basic_at(slot::Position::from_slot(2))
                .unwrap(),
            slot::Var::from_slot(2)
        );
        // Row 3 was not reached due to DSE_MAX_REPICKS = 2 cap.
        assert_eq!(
            state2
                .partition()
                .basic_at(slot::Position::from_slot(3))
                .unwrap(),
            slot::Var::from_slot(7)
        );

        // Certificate retries (Attempt::Retry) never repick away from the retried row.
        let mut state3 = state::State::slack(&model, &scaling);
        let mut basis3 = basis::Basis::new(&scaling, settings);
        let mut dual3 = dual::Dual::new(&scaling, settings);
        dual3.begin(&mut basis3, solve::Pivots::new(1_000), None);
        dual3
            .start(
                &mut basis3,
                &mut state3,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        dual3
            .pricing_mut()
            .restore((&[0.001, 1.0, 1.0, 1.0], weight::Provenance::Exact))
            .unwrap();
        let initial3 = dual3
            .dual_basis(&mut basis3)
            .leaving(&state3, allowance, |_| false)
            .unwrap()
            .unwrap();
        let _ = dual3
            .iteration(&mut basis3)
            .run(
                &mut state3,
                &scaling,
                &mut counters,
                initial3,
                recovery::Attempt::Retry,
                None,
            )
            .unwrap();
        assert_eq!(
            state3
                .partition()
                .basic_at(slot::Position::from_slot(0))
                .unwrap(),
            slot::Var::from_slot(0)
        );
    }

    // A resume copies the retry state with the rest of what a hold keeps, and an engine resumes as
    // the held one only with the same retry state.
    #[test]
    fn a_resume_carries_the_retry_state() {
        let (_, scaling) = core::covering();
        let settings = policy::SimplexPolicy::default();
        let mut held = dual::Dual::new(&scaling, settings);
        held.session.retry = verification::Retry::default().pivoted(40).round(17);

        let mut resumed = dual::Dual::new(&scaling, settings);
        assert!(!resumed.resumes_as(&held));
        resumed.resume(&held);
        assert!(resumed.resumes_as(&held));
        assert!(resumed.retrying());

        resumed.session.retry = verification::Retry::default().pivoted(40).round(16);
        assert!(!resumed.resumes_as(&held));
    }

    // A retry's round leaves the stall watch's best objective scaled with the costs: the first pivot
    // at the lower exponent that gains on the rescaled best has not stalled, and the next, which
    // gains nothing, has. Leaving scales y and d back by the same power of two.
    #[test]
    fn a_round_rescales_the_best_objective_with_the_costs() {
        let (mut state, scaling) = core::covering();
        let settings = policy::SimplexPolicy::default();
        let mut basis = basis::Basis::new(&scaling, settings);
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = crate::counter::Counters::default();
        dual.begin(&mut basis, crate::solve::Pivots::new(1_000), None);
        dual.start(
            &mut basis,
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();
        dual.step.progress.rebase(-3.0);

        let exponent = state.costs().exponent();
        dual.retry(
            &mut basis,
            (&mut state, &scaling, &mut counters),
            exponent - 2,
            None,
            None,
        )
        .unwrap();
        assert_eq!(state.costs().exponent(), exponent - 2);
        assert!(!dual.step.progress.stalled(-11.5, 1));
        assert!(dual.step.progress.stalled(-11.5, 1));

        // Leaving goes back to the activated exponent and scales y and d exactly.
        let before: state::price::Price = state.price().clone();
        dual.leave(
            &mut basis,
            &mut state,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        );
        assert_eq!(state.costs().exponent(), state.costs().activated());
        for (now, was) in state.price().y().values().iter().zip(before.y().values()) {
            assert_eq!(*now, *was * 0.25);
        }
    }

    // Escalating from Loose to Strict confirmation with a stale Forrest-Tomlin update chain refactors
    // the basis before running Strict confirmation so stale LU drift does not trigger a false fault.
    #[test]
    fn escalating_to_strict_refactors_stale_inverse() {
        let mut builder = builder::Builder::new();
        let cols: Vec<_> = (0..16)
            .map(|_| builder.column(fixture::bounds(0, 100)).unwrap())
            .collect();
        for (idx, &col) in cols.iter().enumerate() {
            let lower = i64::try_from(idx + 1).unwrap();
            builder
                .row(fixture::terms([(col, 1)]), row::Range::AtLeast(lower))
                .unwrap();
        }
        let (builder, _) = builder
            .objective(fixture::terms(cols.iter().map(|&col| (col, 1))))
            .unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        let settings = policy::SimplexPolicy::default();
        let mut basis = basis::Basis::new(&scaling, settings);
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = crate::counter::Counters::default();
        dual.begin(&mut basis, crate::solve::Pivots::new(1_000), None);
        dual.start(
            &mut basis,
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();
        dual.dual_basis(&mut basis)
            .refactor(&mut state, &scaling, &mut counters, None, None)
            .unwrap();

        let allowance = crate::state::domain::Allowance::Loose(
            crate::policy::NumericalPolicy::default().feasibility.primal,
        );
        while !basis.inverse().stale() {
            let row = dual
                .dual_basis(&mut basis)
                .leaving(&state, allowance, |_| false)
                .unwrap()
                .unwrap();
            let _ = dual
                .iteration(&mut basis)
                .run(
                    &mut state,
                    &scaling,
                    &mut counters,
                    row,
                    recovery::Attempt::First,
                    None,
                )
                .unwrap();
        }
        assert!(basis.inverse().stale());

        let outcome = dual
            .unconfirmed(
                &mut basis,
                &model,
                &mut state,
                &scaling,
                &mut counters,
                None,
            )
            .unwrap();
        assert_eq!(outcome, verification::Settlement::Continue);
        assert!(!basis.inverse().stale());
        assert_eq!(dual.session.strictness, verification::Strictness::Strict);
    }

    #[test]
    fn tabu_clear_once_and_start_after_blocked_shortlist_never_trip_pricing_choose_list() {
        const ROWS: usize = 300;
        let mut builder = builder::Builder::new();
        let cols: Vec<_> = (0..ROWS)
            .map(|_| builder.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        for (idx, &col) in cols.iter().enumerate() {
            let lower = if idx == 0 {
                10
            } else {
                i64::try_from(1 + (idx % 5)).unwrap()
            };
            builder
                .row(fixture::terms([(col, 1)]), row::Range::AtLeast(lower))
                .unwrap();
        }
        let (builder, _) = builder
            .objective(fixture::terms(cols.iter().map(|&col| (col, 1))))
            .unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let settings = policy::SimplexPolicy {
            perturbation: policy::PerturbationPolicy {
                mode: policy::Perturbation::Off,
                ..policy::PerturbationPolicy::default()
            },
            pricing: policy::PricingPolicy {
                chuzr: policy::Chuzr::Gauged,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let allowance =
            crate::state::domain::Allowance::Loose(policy::Feasibility::default().primal);

        // Scenario 1: Block the highest-scoring row (row 0), build a shortlist over rows 1..300
        // excluding row 0, then reset recovery via `Dual::start` and `Dual::resume`.
        let mut state1 = state::State::slack(&model, &scaling);
        let mut basis1 = basis::Basis::new(&scaling, settings);
        let mut dual1 = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual1.begin(&mut basis1, solve::Pivots::new(1_000), None);
        dual1
            .start(
                &mut basis1,
                &mut state1,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        let pos0 = slot::Position::from_slot(0);
        basis1
            .recovery_mut()
            .forbid(recovery::Change::new(pos0, slot::Var::from_slot(0)));
        let first = match dual1
            .dual_basis(&mut basis1)
            .next_leaving(&state1, allowance)
            .unwrap()
        {
            dual::basis::Next::Leave { leaving, .. } => leaving,
            dual::basis::Next::Stop => panic!("expected row 0 to leave before blocking"),
        };
        assert_eq!(first.position, pos0);
        // Running the iteration blocks row 0 because its sole entering choice is tabu.
        assert_eq!(
            dual1
                .iteration(&mut basis1)
                .run(
                    &mut state1,
                    &scaling,
                    &mut counters,
                    first,
                    recovery::Attempt::First,
                    None,
                )
                .unwrap(),
            None
        );
        assert!(basis1.recovery().blocked());
        // Next `choose` builds the CHUZR shortlist while row 0 is excluded, picking a lower-score row.
        let second = match dual1
            .dual_basis(&mut basis1)
            .next_leaving(&state1, allowance)
            .unwrap()
        {
            dual::basis::Next::Leave { leaving, .. } => leaving,
            dual::basis::Next::Stop => panic!("expected non-blocked row to leave"),
        };
        assert_ne!(second.position, pos0);

        // Simulating a held basis resumed on a fresh recovery state must discard the tainted shortlist.
        let mut basis_resumed = basis::Basis::new(&scaling, settings);
        basis_resumed.resume(&basis1);
        let mut resumed = dual::Dual::new(&scaling, settings);
        resumed.resume(&dual1);
        resumed.begin(&mut basis_resumed, solve::Pivots::new(1_000), None);
        resumed
            .start(
                &mut basis_resumed,
                &mut state1,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        let after_resume = resumed
            .dual_basis(&mut basis_resumed)
            .choose_filtered(&state1, allowance)
            .unwrap()
            .unwrap();
        assert_eq!(after_resume.position, pos0);

        // Restarting `dual1` directly clears recovery exclusions and invalidates the shortlist.
        dual1.begin(&mut basis1, solve::Pivots::new(1_000), None);
        dual1
            .start(
                &mut basis1,
                &mut state1,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        let after_restart = dual1
            .dual_basis(&mut basis1)
            .choose_filtered(&state1, allowance)
            .unwrap()
            .unwrap();
        assert_eq!(after_restart.position, pos0);

        // Scenario 2: Block all 300 rows so `next_leaving` triggers `tabu.clear_once()`, invalidates
        // any shortlist state, re-selects row 0, and solves to optimality.
        let mut state2 = state::State::slack(&model, &scaling);
        let mut basis2 = basis::Basis::new(&scaling, settings);
        let mut dual2 = dual::Dual::new(&scaling, settings);
        dual2.begin(&mut basis2, solve::Pivots::new(2_000), None);
        dual2
            .start(
                &mut basis2,
                &mut state2,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        for slot in 0..ROWS {
            let slot_u32 = u32::try_from(slot).unwrap();
            basis2.recovery_mut().forbid(recovery::Change::new(
                slot::Position::from_slot(slot_u32),
                slot::Var::from_slot(slot_u32),
            ));
        }
        for _ in 0..ROWS {
            let dual::basis::Next::Leave { leaving, attempt } = dual2
                .dual_basis(&mut basis2)
                .next_leaving(&state2, allowance)
                .unwrap()
            else {
                panic!("expected leaving row before all 300 rows are blocked");
            };
            assert_eq!(
                dual2
                    .iteration(&mut basis2)
                    .run(&mut state2, &scaling, &mut counters, leaving, attempt, None)
                    .unwrap(),
                None
            );
        }
        assert!(basis2.recovery().blocked());

        let recovered = dual2
            .dual_basis(&mut basis2)
            .next_leaving(&state2, allowance)
            .unwrap();
        match recovered {
            dual::basis::Next::Leave { leaving, attempt } => {
                assert_eq!(leaving.position, pos0);
                assert_eq!(attempt, recovery::Attempt::First);
            }
            dual::basis::Next::Stop => panic!("tabu.clear_once() should have unblocked row 0"),
        }
        assert!(!basis2.recovery().blocked());

        let exit = dual2
            .iterate(
                &mut basis2,
                &mut state2,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        assert_eq!(exit, iteration::Exit::Optimal);
    }
}
