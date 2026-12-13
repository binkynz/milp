//! Removing the perturbation and cleaning up before optimality.
//!
//! Cleanup by flips and the dual simplex instead of a primal simplex, a CLEANUP_ROUNDS limit, no refactorisation unless a check fails, incremental nonbasic-only restoration on carried acceptances, dual-only post-restore verification when no nonbasic flips, the textbook ratio test from round two.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use std::sync::atomic::AtomicBool;

use milp_core::clock;

use crate::dual::basis::{self, recompute, trust};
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
        basis: &mut basis::Basis,
        step: &mut iteration::StepState,
        (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
        allowance: domain::Allowance,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<Verdict, session::InvariantError> {
        if self.cleanup.is_active() {
            return Ok(
                match cleanup::solve(
                    basis,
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
        if self.rounds < self.limit && basis.trust().accept() == trust::Accept::Carry {
            if basis.test_factor(state, scaling)? == recompute::Residual::Within {
                return self.carry(
                    basis,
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

        let verified = basis.rebuild(state, scaling, counters, &mut step.budget, reason, cancel)?;
        if let Some(exit) = step.recovery.rebuilt(verified, state.partition()) {
            return Ok(Verdict::from_exit(exit));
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
                    basis,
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
        let verified =
            basis.verify_duals(state, scaling, counters, &mut step.budget, reason, cancel)?;
        if let Some(exit) = step.recovery.rebuilt(verified, state.partition()) {
            return Ok(Verdict::from_exit(exit));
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
        basis: &mut basis::Basis,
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
                !crossed && basis.restore_carried(state, scaling)? == basis::Restored::Carried;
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
    fn from_exit(exit: iteration::Exit) -> Verdict {
        match exit {
            iteration::Exit::Cancelled => Verdict::Cancelled,
            iteration::Exit::Trouble(trouble) => Verdict::Trouble(trouble),
            iteration::Exit::Optimal => Verdict::Optimal,
            iteration::Exit::Ray { .. } | iteration::Exit::Cutoff | iteration::Exit::Budget => {
                Verdict::Continue
            }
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

    use crate::dual::basis::{self, recompute};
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
        basis: &mut basis::Basis,
        step: &mut iteration::StepState,
        (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
        progress: &mut Progress,
        allowance: domain::Allowance,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<Outcome, session::InvariantError> {
        if !progress.active {
            if basis.recompute_duals(state, scaling)? != recompute::Residual::Within {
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
            let choice = choose_leaving(basis, state, entering, (primal_tol, pivot_tol, bland))?;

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
                            if basis.recompute_duals(state, scaling)? != recompute::Residual::Within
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
        basis: &mut basis::Basis,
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
        if basis.inverse().status() != basis::inverse::Status::Factored {
            let Some(work) = basis.refactor(state, scaling, counters, None, cancel)? else {
                return Ok(Outcome::Cancelled);
            };
            step.budget.charge(work);
        }
        basis.primal(state, scaling)?;
        if basis.recompute_duals(state, scaling)? != recompute::Residual::Within {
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

        use crate::dual::acceptance::{self, perturbation, recovery};
        use crate::dual::iteration;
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
            let mut basis = super::super::super::basis::Basis::new(&scaling, test_policy);
            let mut counters = counter::Counters::default();
            let mut step = iteration::StepState {
                ratio: ratio::Ratio::default(),
                perturbation: perturbation::Perturbation::new(
                    defaults.perturbation.mode,
                    defaults.perturbation.raise,
                ),
                recovery: recovery::Recovery::new(defaults.refactor.cycle),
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
            let allowance = state::domain::Allowance::Loose(policy::Feasibility::default().primal);

            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let verdict = acc
                .accept(
                    &mut basis,
                    &mut step,
                    (&mut st, &scaling, &mut counters),
                    allowance,
                    None,
                    &mut clk,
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
            let _defaults = policy::SimplexPolicy::default();
            let test_policy = policy::SimplexPolicy {
                pricing: policy::PricingPolicy {
                    devex: policy::Devex::Off,
                    chuzr: policy::Chuzr::Gauged,
                    ..policy::PricingPolicy::default()
                },
                ..policy::SimplexPolicy::default()
            };
            let mut basis = super::super::super::basis::Basis::new(&scaling, test_policy);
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
            let _defaults = policy::SimplexPolicy::default();
            let test_policy = policy::SimplexPolicy {
                pricing: policy::PricingPolicy {
                    devex: policy::Devex::Off,
                    chuzr: policy::Chuzr::Gauged,
                    ..policy::PricingPolicy::default()
                },
                ..policy::SimplexPolicy::default()
            };
            let mut basis = super::super::super::basis::Basis::new(&scaling, test_policy);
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
                let mut basis = super::super::super::basis::Basis::new(&scaling, test_policy);
                let mut counters = counter::Counters::default();
                assert!(
                    basis
                        .refactor(&mut st, &scaling, &mut counters, None, None)
                        .unwrap()
                        .is_some()
                );
                basis.primal(&mut st, &scaling).unwrap();
                (scaling, st, basis, counters, (x0, x1, x2))
            };

            let defaults = policy::SimplexPolicy::default();
            let allowance = state::domain::Allowance::Loose(policy::Feasibility::default().primal);

            let (scaling_full, mut st_full, mut basis_full, mut counters_full, vars_full) =
                build_problem();
            let mut step_full = iteration::StepState {
                ratio: ratio::Ratio::default(),
                perturbation: perturbation::Perturbation::new(
                    defaults.perturbation.mode,
                    defaults.perturbation.raise,
                ),
                recovery: recovery::Recovery::new(defaults.refactor.cycle),
                budget: iteration::Budget::new(solve::Pivots::new(1_000), iteration::Work::NONE),
                progress: iteration::Progress::new(),
            };
            let mut progress_full = super::Progress::default();
            let mut clk_full =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            assert_eq!(
                super::solve(
                    &mut basis_full,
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

            let (scaling_chunk, mut st_chunk, mut basis_chunk, mut counters_chunk, vars_chunk) =
                build_problem();
            let mut step_chunk = iteration::StepState {
                ratio: ratio::Ratio::default(),
                perturbation: perturbation::Perturbation::new(
                    defaults.perturbation.mode,
                    defaults.perturbation.raise,
                ),
                recovery: recovery::Recovery::new(defaults.refactor.cycle),
                budget: iteration::Budget::new(solve::Pivots::new(1), iteration::Work::NONE),
                progress: iteration::Progress::new(),
            };
            let mut progress_chunk = super::Progress::default();
            let mut clk_chunk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let mut budget_stops = 0_u32;
            loop {
                match super::solve(
                    &mut basis_chunk,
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

/// Anti-cycling by a basis-fingerprint window plus tabu pairs, because a deterministic engine would otherwise repeat a cycle exactly.
pub(crate) mod recovery {
    use crate::dual::basis;
    use crate::dual::iteration;
    use crate::dual::iteration::pivot;
    use crate::state::{
        self, {domain, partition},
    };
    use crate::{policy, session};
    use crate::{slot, solve};

    // What one solve has learnt to avoid: pivots that went wrong or led back to a recent basis, the
    // rows they block, and leaving rows whose rays failed certification.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Recovery {
        tabu: Tabu,
        certificates: Certificates,
        cycle: Cycle,
        rule: policy::Window,
    }

    impl Recovery {
        pub(crate) fn new(rule: policy::Window) -> Recovery {
            Recovery {
                tabu: Tabu::default(),
                certificates: Certificates::default(),
                cycle: Cycle::new(),
                rule,
            }
        }

        pub(crate) fn begin(&mut self, partition: &partition::Partition) {
            self.tabu.begin();
            self.certificates.begin();
            self.cycle.rehash(partition);
        }

        // A rebuild that changed the basis starts the cycle guard afresh from the basis it left, and
        // one that backtracked out of a singular basis also forbids the change that led into it. A
        // refactorisation of the same basis keeps the window under the kept rule: every pivot was
        // recorded before its rebuild, so the window already ends at this basis, and forgetting it
        // would hide any cycle longer than the refactorisation interval.
        pub(crate) fn rebuilt(
            &mut self,
            verified: basis::Verified,
            partition: &partition::Partition,
        ) -> Option<iteration::Exit> {
            let moved = match verified {
                basis::Verified::Trouble(trouble) => {
                    return Some(iteration::Exit::Trouble(trouble));
                }
                basis::Verified::Cancelled => return Some(iteration::Exit::Cancelled),
                basis::Verified::Trusted(moved) => moved,
                basis::Verified::Carried => basis::Moved::Refactored,
            };

            match (moved, self.rule) {
                (basis::Moved::Kept, _) | (basis::Moved::Refactored, policy::Window::Kept) => {}
                (basis::Moved::Refactored, policy::Window::Reset) | (basis::Moved::Repaired, _) => {
                    self.cycle.rehash(partition)
                }
                (basis::Moved::Backtracked(change), _) => {
                    self.tabu.forbid(change);
                    self.cycle.rehash(partition);
                }
            }
            None
        }

        pub(crate) fn forbid(&mut self, change: pivot::Change) {
            self.tabu.forbid(change);
        }

        pub(crate) fn tabu(&self, change: pivot::Change) -> bool {
            self.tabu.contains(change)
        }

        pub(crate) fn block(&mut self, position: slot::Position) {
            self.tabu.block(position);
        }

        // A pivot that returned to a recent basis is forbidden for the rest of the solve, so the
        // deterministic iterations cannot go round the same circle again.
        pub(crate) fn pivoted(
            &mut self,
            position: slot::Position,
            entering: slot::Var,
            partition: &partition::Partition,
        ) -> Visit {
            self.tabu.pivoted();

            let visit = self.cycle.exchanged(partition);
            if visit == Visit::Repeated {
                self.tabu.forbid(pivot::Change::new(position, entering));
            }
            visit
        }

        pub(crate) fn blocked(&self) -> bool {
            self.tabu.blocked()
        }

        pub(crate) fn forbidden(&self) -> bool {
            self.certificates.forbidden()
        }

        // An infeasible row nothing resolved: every entering choice it had was tabu, or its rays
        // kept failing certification.
        pub(crate) fn trouble(&self) -> solve::Trouble {
            if self.blocked() || !self.forbidden() {
                solve::Trouble::PivotInstability
            } else {
                solve::Trouble::Certificate
            }
        }

        // A retried row that is feasible after its rebuild falls back to ordinary pricing. When every
        // infeasible row is blocked, the tabu pairs are dropped, once per solve, and pricing runs
        // again.
        pub(crate) fn next(
            &mut self,
            basis: &mut basis::Basis,
            state: &state::State,
            allowance: domain::Allowance,
        ) -> Result<Next, session::InvariantError> {
            let retried = match self.certificates.take_retry() {
                Some(position) => basis.pricing().at(state, position, allowance)?,
                None => None,
            };
            if let Some(leaving) = retried {
                return Ok(Next::Leave {
                    leaving,
                    attempt: Attempt::Retry,
                });
            }

            let chosen = self.choose(basis, state, allowance)?;
            if chosen.is_some() || !self.tabu.blocked() || !self.tabu.clear_once() {
                return Ok(Next::first(chosen));
            }
            basis.clear_shortlist();

            Ok(Next::first(self.choose(basis, state, allowance)?))
        }

        pub(crate) fn uncertified(&mut self, position: slot::Position) -> Uncertified {
            self.certificates.uncertified(position)
        }

        pub(crate) fn choose(
            &self,
            basis: &mut basis::Basis,
            state: &state::State,
            allowance: domain::Allowance,
        ) -> Result<Option<pivot::Leaving>, session::InvariantError> {
            // A deactivated row's logical stays listed but never leaves: its box is implied by the
            // column boxes, so it can only look infeasible by drift.
            basis.leaving(state, allowance, |position| {
                self.certificates.excludes(position)
                    || self.tabu.excludes(position)
                    || state.rows().excludes(state.partition(), position)
            })
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) enum Next {
        Leave {
            leaving: pivot::Leaving,
            attempt: Attempt,
        },
        // No row may leave: none is infeasible, or every infeasible one is excluded.
        Stop,
    }

    impl Next {
        fn first(chosen: Option<pivot::Leaving>) -> Next {
            chosen.map_or(Next::Stop, |leaving| Next::Leave {
                leaving,
                attempt: Attempt::First,
            })
        }
    }

    // Whether a leaving row is priced for the first time, or again after its ray failed
    // certification.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Attempt {
        First,
        Retry,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Uncertified {
        // Rebuild and price the row again, entering at the strongest passed group if the slope
        // stays positive.
        Retry,
        // The row failed twice: it may no longer leave in this solve.
        Forbid,
    }

    // Whether a basis change led somewhere recently visited.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Visit {
        New,
        Repeated,
    }

    // Pivots that went wrong, and rows whose only eligible entering variables are such pivots.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    struct Tabu {
        // Sorted, so the ratio test looks a change up in logarithmic time.
        changes: Vec<pivot::Change>,
        blocked: Vec<slot::Position>,
        clearing: Clearing,
    }

    impl Tabu {
        fn begin(&mut self) {
            self.changes.clear();
            self.blocked.clear();
            self.clearing = Clearing::Available;
        }

        fn forbid(&mut self, change: pivot::Change) {
            if let Err(at) = self.changes.binary_search(&change) {
                self.changes.insert(at, change);
            }
        }

        fn contains(&self, change: pivot::Change) -> bool {
            self.changes.binary_search(&change).is_ok()
        }

        // The row's only eligible entering variables are tabu, so it waits for the next basis change.
        fn block(&mut self, position: slot::Position) {
            self.blocked.push(position);
        }

        fn pivoted(&mut self) {
            self.blocked.clear();
        }

        fn blocked(&self) -> bool {
            !self.blocked.is_empty()
        }

        fn excludes(&self, position: slot::Position) -> bool {
            self.blocked.contains(&position)
        }

        // Drops every change and block, at most once per solve; true when it did.
        fn clear_once(&mut self) -> bool {
            if self.clearing == Clearing::Spent {
                return false;
            }

            self.clearing = Clearing::Spent;
            self.changes.clear();
            self.blocked.clear();
            true
        }
    }

    // The tabu list may be dropped once per solve.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    enum Clearing {
        #[default]
        Available,
        Spent,
    }

    // Leaving rows whose rays failed certification: the one to price again, the ones that failed
    // once, and the ones that may no longer leave. Each row gets two attempts of its own, so rows
    // that fail one after another do not use up a budget shared by the whole solve.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    struct Certificates {
        retry: Option<slot::Position>,
        failed: Vec<slot::Position>,
        forbidden: Vec<slot::Position>,
    }

    impl Certificates {
        fn begin(&mut self) {
            self.retry = None;
            self.failed.clear();
            self.forbidden.clear();
        }

        fn take_retry(&mut self) -> Option<slot::Position> {
            self.retry.take()
        }

        fn forbidden(&self) -> bool {
            !self.forbidden.is_empty()
        }

        fn excludes(&self, position: slot::Position) -> bool {
            self.forbidden.contains(&position)
        }

        fn uncertified(&mut self, position: slot::Position) -> Uncertified {
            if self.failed.contains(&position) {
                self.forbidden.push(position);
                return Uncertified::Forbid;
            }

            self.failed.push(position);
            self.retry = Some(position);
            Uncertified::Retry
        }
    }

    // The cycle guard: the fingerprints of the last few bases. Returning to one of them means the
    // iterations are going round in a circle.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Cycle {
        recent: Vec<partition::Fingerprint>,
        next: usize,
    }

    impl Cycle {
        fn new() -> Cycle {
            Cycle {
                recent: Vec::with_capacity(policy::CYCLE_WINDOW),
                next: 0,
            }
        }

        // Forgets every visit but the basis as it stands.
        fn rehash(&mut self, partition: &partition::Partition) {
            self.recent.clear();
            self.next = 0;
            self.visit(partition.fingerprint());
        }

        fn exchanged(&mut self, partition: &partition::Partition) -> Visit {
            self.visit(partition.fingerprint())
        }

        fn visit(&mut self, fingerprint: partition::Fingerprint) -> Visit {
            let visit = if self.recent.contains(&fingerprint) {
                Visit::Repeated
            } else {
                Visit::New
            };
            if self.recent.len() < policy::CYCLE_WINDOW {
                self.recent.push(fingerprint);
            } else if let Some(slot) = self.recent.get_mut(self.next) {
                *slot = fingerprint;
            }
            self.next = (self.next + 1) % policy::CYCLE_WINDOW;
            visit
        }
    }
}

/// Pivot on from a rejected optimum's basis at a lower objective exponent in rounds under one pivot allowance, keeping the rejected optimum's exact bound so a stopped retry can still report the stronger weak-duality bound.
pub(crate) mod retry {
    use std::cmp::Ordering;

    use milp_exact::value;

    use crate::cert as certificate;
    use crate::policy;
    use crate::{counter, scale, state};

    // Whether this solve pivots at a lowered objective exponent. Every solve starts idle, counting
    // its pivots across its continuations; the first optimum whose reduced costs fail in model units
    // starts the retry, whose rounds together may spend RETRY_FLOOR pivots and one in RETRY_SHARE of
    // those the solve made before it. Counts, not the engine's pivot count, so that an engine
    // assembled from another's parts carries the same state.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Retry {
        Idle {
            pivots: u64,
        },
        Active {
            exponent: i32,
            // The pivots the rounds made, and those they may make.
            used: u64,
            allowance: u64,
        },
    }

    impl Default for Retry {
        fn default() -> Retry {
            Retry::Idle { pivots: 0 }
        }
    }

    impl Retry {
        // The exponent in force while the retry is active.
        pub(crate) fn exponent(self) -> Option<i32> {
            match self {
                Retry::Idle { .. } => None,
                Retry::Active { exponent, .. } => Some(exponent),
            }
        }

        // A round at `exponent`; the first one sets the allowance.
        pub(crate) fn round(self, exponent: i32) -> Retry {
            match self {
                Retry::Idle { pivots } => Retry::Active {
                    exponent,
                    used: 0,
                    allowance: policy::RETRY_FLOOR.saturating_add(pivots / policy::RETRY_SHARE),
                },
                Retry::Active {
                    used, allowance, ..
                } => Retry::Active {
                    exponent,
                    used,
                    allowance,
                },
            }
        }

        // `made` more pivots.
        pub(crate) fn pivoted(self, made: u64) -> Retry {
            match self {
                Retry::Idle { pivots } => Retry::Idle {
                    pivots: pivots.saturating_add(made),
                },
                Retry::Active {
                    exponent,
                    used,
                    allowance,
                } => Retry::Active {
                    exponent,
                    used: used.saturating_add(made),
                    allowance,
                },
            }
        }

        // The pivots the rounds made, `made` more included.
        pub(crate) fn used(self, made: u64) -> u64 {
            match self {
                Retry::Idle { .. } => 0,
                Retry::Active { used, .. } => used.saturating_add(made),
            }
        }

        // Whether the rounds spent their allowance, `made` more pivots included.
        pub(crate) fn capped(self, made: u64) -> bool {
            match self {
                Retry::Idle { .. } => false,
                Retry::Active { allowance, .. } => self.used(made) >= allowance,
            }
        }

        // An active retry with no pivots left, for a test that must reach the cap.
        #[cfg(test)]
        pub(crate) fn spent(self) -> Retry {
            match self {
                Retry::Idle { .. } => self,
                Retry::Active { exponent, used, .. } => Retry::Active {
                    exponent,
                    used,
                    allowance: used,
                },
            }
        }

        // A continued solve goes back to the lowered exponent its last chunk left at.
        pub(crate) fn resume(self, state: &mut state::State, counters: &mut counter::Counters) {
            if let Some(exponent) = self.exponent() {
                Retry::rescale(state, counters, exponent, Prices::Scaled);
            }
        }

        // Leaving the solve: the active objective back at the exponent its activation chose, and y
        // and d with it, exactly, so that every reader after the solve, the optimum's bound, its
        // duals and reduced costs, a deferred capture, sees the model's exponent.
        pub(crate) fn leave(self, state: &mut state::State, counters: &mut counter::Counters) {
            let activated = state.costs().activated();
            if self
                .exponent()
                .is_some_and(|exponent| exponent != activated)
            {
                Retry::rescale(state, counters, activated, Prices::Scaled);
            }
        }

        // A cutoff in the model's units, in the scaled units of the active objective as it stands.
        pub(crate) fn scaled_cutoff(state: &state::State, cutoff: Option<i64>) -> Option<f64> {
            cutoff.map(|cutoff| cutoff as f64 * scale::Scaling::power(-state.costs().exponent()))
        }

        // The active objective at 2^-exponent from whichever exponent it is at, and y and d scaled
        // with it unless they are about to be recomputed; every pass is counted.
        pub(crate) fn rescale(
            state: &mut state::State,
            counters: &mut counter::Counters,
            exponent: i32,
            prices: Prices,
        ) {
            let factor = scale::Scaling::power(state.costs().exponent().saturating_sub(exponent));
            counters.passed(state.rescale_costs(exponent));
            if prices == Prices::Scaled {
                counters.passed(state.scale_prices(factor));
            }
        }
    }

    // The exact bound the first rejected optimum of a solve proved, with the boxes and rows it was
    // proved against. It answers only while those are the engine's.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Held {
        value: value::Value,
        binding: certificate::Binding,
    }

    impl Held {
        pub(crate) fn new(value: value::Value, binding: certificate::Binding) -> Held {
            Held { value, binding }
        }

        // The held bound, when it was proved against `binding`.
        pub(crate) fn value(self, binding: certificate::Binding) -> Option<value::Value> {
            (self.binding == binding).then_some(self.value)
        }

        // The larger of `current` and `held`, and whether the held one gave it: a current bound
        // that ties it, or that cannot be compared exactly with it, is kept.
        pub(crate) fn better(
            current: Option<value::Value>,
            held: Option<value::Value>,
        ) -> (Option<value::Value>, bool) {
            match (current, held) {
                (_, None) => (current, false),
                (None, Some(held)) => (Some(held), true),
                (Some(current), Some(held)) => match held.compare(&current) {
                    Some(Ordering::Greater) => (Some(held), true),
                    _ => (Some(current), false),
                },
            }
        }
    }

    // What a rescale of the active objective does with y and d: scales them with the costs, or
    // leaves them to the recomputation that follows.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Prices {
        Scaled,
        Recomputed,
    }

    #[cfg(test)]
    mod tests {
        use milp_exact::{value, wide};

        use crate::dual::acceptance::retry;
        use crate::policy;

        #[test]
        fn an_idle_retry_lowers_nothing_and_is_never_capped() {
            let retry = retry::Retry::default().pivoted(10);

            assert_eq!(retry.exponent(), None);
            assert_eq!(retry.used(1_000_000), 0);
            assert!(!retry.capped(u64::MAX));
        }

        // The allowance is the floor and one in RETRY_SHARE of the pivots before the first round,
        // counted across continuations, and later rounds share it.
        #[test]
        fn the_rounds_share_one_allowance_set_by_the_pivots_before_the_first() {
            let before = 64 * policy::RETRY_SHARE;
            let retry = retry::Retry::default()
                .pivoted(before - 1)
                .pivoted(1)
                .round(20);
            let allowance = policy::RETRY_FLOOR + 64;

            assert_eq!(retry.exponent(), Some(20));
            assert!(!retry.capped(allowance - 1));
            assert!(retry.capped(allowance));

            let again = retry.pivoted(5).round(17);
            assert_eq!(again.exponent(), Some(17));
            assert_eq!(again.used(0), 5);
            assert!(!again.capped(allowance - 6));
            assert!(again.capped(allowance - 5));
        }

        fn value(numerator: i128, exponent: u16) -> value::Value {
            value::Value::new(wide::Wide::from_i128(numerator), exponent)
        }

        // The held bound gives the answer only where it is strictly the larger, or the only one; a tie
        // keeps the current bound, whose multipliers stand behind it.
        #[test]
        fn the_held_bound_wins_only_where_it_is_strictly_larger() {
            let (lower, higher) = (value(-669, 0), value(-1337, 1));

            assert_eq!(retry::Held::better(Some(lower), None), (Some(lower), false));
            assert_eq!(retry::Held::better(None, None), (None, false));
            assert_eq!(retry::Held::better(None, Some(lower)), (Some(lower), true));
            assert_eq!(
                retry::Held::better(Some(lower), Some(higher)),
                (Some(higher), true)
            );
            assert_eq!(
                retry::Held::better(Some(higher), Some(lower)),
                (Some(higher), false)
            );
            assert_eq!(
                retry::Held::better(Some(value(-1338, 1)), Some(lower)),
                (Some(value(-1338, 1)), false)
            );
        }
    }
}

/// Check an accepted optimum's reduced costs in model units where the objective's exponent can hide them, because the scaled test accepts a d̃_j that 2^s shrank inside the dual tolerance however far wrong it is.
pub(crate) mod unscaled {
    use crate::counter::diagnostics as counter_diag;
    use crate::dual::acceptance;
    use crate::index::Key as _;
    use crate::state::{self, partition};
    use crate::{scale, session, slot};

    // The model-unit dual check at each accepted optimum whose vertex passed. With the active
    // objective scaled by 2^-s and every variable's box by 2^-p, its model-unit reduced cost is
    // d̃ · 2^(s − p); where s is at most the least p of the model, no factor exceeds 1 and the scaled
    // test already was the stricter one, so nothing is read. Its pass over the nonbasics is counted
    // here, not in the work counters, and an optimum it lets stand keeps the path it always had.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Unscaled {
        measured: counter_diag::Hidden,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum RetryPass {
        Initial,
        Retrying,
    }

    impl Unscaled {
        // `retry_pass` holds the check to every optimum of a solve that lowered its exponent, at or
        // below the least one too, so that what passes there by construction is checked. A failure
        // read on the carried d is checked again on a recomputed one before anything acts on it.
        pub(crate) fn check(
            &mut self,
            state: &state::State,
            scaling: &scale::Scaling,
            tolerance: f64,
            branch: acceptance::Branch,
            retry_pass: RetryPass,
        ) -> Result<Ruling, session::InvariantError> {
            let add = |total: &mut u64| *total = total.saturating_add(1);
            let (exponent, least) = (state.costs().exponent(), scaling.least());
            let measured = &mut self.measured;
            measured.exponents.objective.record(exponent);
            measured.exponents.least.record(least);
            if exponent <= least && retry_pass == RetryPass::Initial {
                add(&mut measured.counts.skipped);
                return Ok(Ruling::Optimal);
            }

            add(&mut measured.counts.checked);
            measured.counts.read = measured
                .counts
                .read
                .saturating_add(u64::from(state.partition().vars()));
            let carried = branch == acceptance::Branch::Carried;
            if carried {
                add(&mut measured.counts.carried);
            }
            let largest_cost = state.costs().largest();
            let margin = Unscaled::margin(tolerance, largest_cost);
            measured.exponents.margin.record(margin);

            let wide = scale::Scaling::power(counter_diag::Hidden::WIDE_FLIP_EXPONENT);
            let floor = Unscaled::ulp(largest_cost);
            let found = Finding::of(state, scaling, exponent, tolerance, (wide, floor))?;
            measured.counts.read = measured.counts.read.saturating_add(found.read);
            if !found.failed() {
                return Ok(Ruling::Optimal);
            }
            add(&mut measured.counts.failed);
            if found.scaled.largest > tolerance {
                add(&mut measured.classification.beyond);
            } else {
                add(&mut measured.classification.slack);
            }
            if carried {
                add(&mut measured.classification.carried_failed);
            }
            if found.scaled.largest < Unscaled::ulp(largest_cost) {
                add(&mut measured.classification.noise);
            }
            if !found.acts() {
                add(&mut measured.counts.quiet);
            }
            measured.classification.failing = measured
                .classification
                .failing
                .saturating_add(found.counts.failing);
            measured.classification.wide = measured
                .classification
                .wide
                .saturating_add(found.counts.wide);
            if found.largest.value.to_bits() > measured.max_violation.largest {
                measured.max_violation.largest = found.largest.value.to_bits();
                measured.max_violation.largest_hiding = found.largest.hiding.to_bits();
            }
            measured
                .exponents
                .hiding
                .record(Finding::exponent_of(found.largest.hiding));
            let recorded = found.lowered_all(exponent, least, tolerance);
            measured.exponents.lowered.record(recorded);
            measured
                .exponents
                .lowered_margin
                .record(margin.saturating_sub(exponent.saturating_sub(recorded)));
            if !found.acts() {
                return Ok(Ruling::Optimal);
            }

            let lowered = found.lowered(exponent, least, tolerance);
            let safe_drop = margin.saturating_sub(4).max(1);
            let clamped = lowered.max(exponent.saturating_sub(safe_drop));
            Ok(if carried {
                Ruling::Recheck
            } else if clamped < exponent && margin > 2 {
                Ruling::Retry(clamped)
            } else {
                Ruling::Exhausted
            })
        }

        pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
            diagnostics.hidden.absorb(&self.measured);
            self.measured = counter_diag::Hidden::default();
        }

        // The tolerance's binary exponent less that of ulp(cost), ulp(c) = 2^(⌊log2 c⌋ − 52).
        fn margin(tolerance: f64, cost: f64) -> i32 {
            Finding::exponent_of(tolerance)
                .saturating_sub(Finding::exponent_of(cost))
                .saturating_add(52)
        }

        fn ulp(cost: f64) -> f64 {
            scale::Scaling::power(Finding::exponent_of(cost).saturating_sub(52))
        }
    }

    // What the model-unit dual check rules at an optimum whose vertex passed: it stands; the carried
    // d it read is recomputed and the optimum checked again; the solve pivots on at a lower objective
    // exponent; or no exponent below the one in force is left to try.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Ruling {
        Optimal,
        Recheck,
        Retry(i32),
        Exhausted,
    }

    // What one check of an optimum found over its non-fixed nonbasics: the variables whose
    // model-unit reduced cost d_j = d̃_j · h_j is wrong-signed beyond the tolerance, h_j = 2^s times
    // the variable's box scale, a power of two, so the product is exact. Of those, the ones that act
    // are those whose |d̃_j| rounding cannot explain: at least one unit in the last place of the
    // largest scaled cost, and at least ROUNDING_ALLOWANCE times the rounding bound of the sum that
    // computed it, u·(|c̃_j| + Σ_i |ã_ij·y_i|), the allowance standing in for the error y carries
    // from its own solve. A failing |d̃_j| below either was never seen recovered by a lower
    // exponent, and a basis that is optimal in exact arithmetic shows them by the dozen.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct FailureCounts {
        failing: u64,
        // Failing variables whose box reaches 2^WIDE_FLIP_EXPONENT in model units.
        wide: u64,
        // Failing variables at or above the floor.
        acting: u64,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct LargestFailure {
        value: f64,
        hiding: f64,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct ScaledExtremes {
        least: f64,
        largest: f64,
        least_acting: f64,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct Finding {
        counts: FailureCounts,
        largest: LargestFailure,
        scaled: ScaledExtremes,
        // The column entries read for the rounding bounds.
        read: u64,
    }

    impl Finding {
        // Measured on the netlib files and on lowered and generated LPs, the failing reduced costs of
        // bases optimal in exact arithmetic reach 2^10 of their rounding bound, and every hidden one
        // a lower exponent recovered at least 2^39.
        const ROUNDING_ALLOWANCE: f64 = 1_048_576.0;

        fn of(
            state: &state::State,
            scaling: &scale::Scaling,
            exponent: i32,
            tolerance: f64,
            (wide, floor): (f64, f64),
        ) -> Result<Finding, session::InvariantError> {
            let (partition, domain, price) = (state.partition(), state.domain(), state.price());
            let power = scale::Scaling::power(exponent);
            let mut finding = Finding {
                scaled: ScaledExtremes {
                    least: f64::INFINITY,
                    largest: 0.0,
                    least_acting: f64::INFINITY,
                },
                ..Finding::default()
            };

            for slot in 0..partition.vars() {
                let var = slot::Var::from_slot(slot);
                let status = partition.status(var)?;
                if matches!(status, partition::Status::Basic(_)) || domain.fixed(var)? {
                    continue;
                }
                let scaled = price.reduced(var)?;
                let factor = scaling.box_factor(var);
                let hiding = power * factor;
                let d = scaled * hiding;
                let failing = match status {
                    partition::Status::Lower => d < -tolerance,
                    partition::Status::Upper => d > tolerance,
                    partition::Status::Basic(_) => false,
                };
                if !failing {
                    continue;
                }

                finding.counts.failing = finding.counts.failing.saturating_add(1);
                let (lower, upper) = domain.get(var)?;
                if (upper - lower) / factor >= wide {
                    finding.counts.wide = finding.counts.wide.saturating_add(1);
                }
                if d.abs() > finding.largest.value {
                    finding.largest = LargestFailure {
                        value: d.abs(),
                        hiding,
                    };
                }
                finding.scaled.least = finding.scaled.least.min(scaled.abs());
                finding.scaled.largest = finding.scaled.largest.max(scaled.abs());
                let rounding = Finding::rounding(state, scaling, var)?;
                finding.read = finding.read.saturating_add(rounding.1);
                if scaled.abs() >= floor && scaled.abs() >= Finding::ROUNDING_ALLOWANCE * rounding.0
                {
                    finding.counts.acting = finding.counts.acting.saturating_add(1);
                    finding.scaled.least_acting = finding.scaled.least_acting.min(scaled.abs());
                }
            }
            Ok(finding)
        }

        // The rounding bound of d̃_j = c̃_j − Σ_i ã_ij·y_i as computed, and the entries read for it.
        fn rounding(
            state: &state::State,
            scaling: &scale::Scaling,
            var: slot::Var,
        ) -> Result<(f64, u64), session::InvariantError> {
            let price = state.price();
            let mut magnitude = state.costs().working(var)?.abs();
            let mut read = 0_u64;
            for (row, value) in scaling.entries(var)? {
                let y = price.dual(row).ok_or(session::InvariantError {
                    at: "finding::rounding",
                })?;
                magnitude += (value * y).abs();
                read = read.saturating_add(1);
            }
            Ok((f64::EPSILON * magnitude, read))
        }

        fn failed(&self) -> bool {
            self.counts.failing > 0
        }

        fn acts(&self) -> bool {
            self.counts.acting > 0
        }

        // The largest exponent below `exponent`, never below `least`, at which every acting |d̃_j|
        // reads at least twice the tolerance: rescaled by 2^(exponent − lowered), the least one is
        // |d̃_j| · 2^(exponent − lowered) ≥ 2 · tolerance. The exponent a retry lowers to.
        fn lowered(&self, exponent: i32, least: i32, tolerance: f64) -> i32 {
            Finding::lowering(self.scaled.least_acting, exponent, least, tolerance)
        }

        // The same over every failing |d̃_j|, acting or not: what the counters record per failed
        // optimum.
        fn lowered_all(&self, exponent: i32, least: i32, tolerance: f64) -> i32 {
            Finding::lowering(self.scaled.least, exponent, least, tolerance)
        }

        fn lowering(least_value: f64, exponent: i32, least: i32, tolerance: f64) -> i32 {
            let ratio = least_value / (2.0 * tolerance);
            let needed = exponent.saturating_add(Finding::exponent_of(ratio));

            needed.min(exponent.saturating_sub(1)).max(least)
        }

        // ⌊log2 |value|⌋ from the bits, so that no rounding decides it; a subnormal or zero reads as
        // below every normal value.
        fn exponent_of(value: f64) -> i32 {
            let biased = (value.abs().to_bits() >> 52) & 0x7ff;
            match biased {
                0 => -1075,
                0x7ff => 1024,
                _ => i32::try_from(biased).unwrap_or(1023) - 1023,
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use crate::counter::diagnostics as counter_diag;
        use crate::dual::acceptance;
        use crate::dual::acceptance::unscaled;
        use crate::index::Key as _;
        use crate::model::{builder, fixture};
        use crate::{scale, slot, state};

        const TOLERANCE: f64 = 1e-7;

        // x1 + x2 + x3 + x4 in [0, 3] over unit boxes, x4 fixed at 0, with costs `cost`, −1, 1 and 1, on
        // the slack basis.
        fn priced(cost: i64) -> (state::State, scale::Scaling) {
            let mut builder = builder::Builder::new();
            let columns: Vec<_> = [
                fixture::bounds(0, 1),
                fixture::bounds(0, 1),
                fixture::bounds(0, 1),
                fixture::bounds(0, 0),
            ]
            .into_iter()
            .map(|bounds| builder.column(bounds).unwrap())
            .collect();
            builder
                .row(
                    fixture::terms(columns.iter().map(|&column| (column, 1))),
                    fixture::between(0, 3),
                )
                .unwrap();
            let (builder, _) = builder
                .objective(fixture::terms(
                    columns.iter().copied().zip([cost, -1, 1, 1]),
                ))
                .unwrap();
            let model = builder.build();
            let scaling = scale::Scaling::new(&model);
            let state = state::State::slack(&model, &scaling);

            (state, scaling)
        }

        // The slack basis's reduced costs are the scaled costs themselves.
        fn slack_prices(state: &mut state::State) {
            for slot in 0..4 {
                let var = slot::Var::from_slot(slot);
                let cost = state.costs().base(var).unwrap();
                state.set_reduced(var, cost).unwrap();
            }
        }

        fn observed(cost: i64, branch: acceptance::Branch) -> counter_diag::Hidden {
            let (mut state, scaling) = priced(cost);
            slack_prices(&mut state);
            let mut unscaled = unscaled::Unscaled::default();
            unscaled
                .check(
                    &state,
                    &scaling,
                    TOLERANCE,
                    branch,
                    unscaled::RetryPass::Initial,
                )
                .unwrap();
            let mut diagnostics = counter_diag::Diagnostics::default();
            unscaled.drain_into(&mut diagnostics);
            diagnostics.hidden
        }

        #[test]
        fn an_objective_exponent_at_the_least_exponent_is_skipped() {
            let hidden = observed(1000, acceptance::Branch::Full);

            assert_eq!((hidden.counts.skipped, hidden.counts.checked), (1, 0));
            assert_eq!(hidden.exponents.objective.counts.first().copied(), Some(1));
            assert_eq!(hidden.exponents.least.total(), 1);
        }

        // A cost of 2^40 sets s = 30, so x2's reduced cost −1 reads −2^-30 scaled, inside the tolerance,
        // and −1 in model units, far beyond it; x4 is fixed and its wrong sign is by design.
        #[test]
        fn a_reduced_cost_the_objective_exponent_hides_fails_in_model_units() {
            let hidden = observed(1 << 40, acceptance::Branch::Carried);

            assert_eq!(
                (
                    hidden.counts.skipped,
                    hidden.counts.checked,
                    hidden.counts.carried
                ),
                (0, 1, 1)
            );
            assert_eq!(
                (
                    hidden.counts.failed,
                    hidden.classification.slack,
                    hidden.classification.beyond
                ),
                (1, 1, 0)
            );
            assert_eq!(
                (
                    hidden.classification.carried_failed,
                    hidden.classification.failing,
                    hidden.classification.wide
                ),
                (1, 1, 0)
            );
            assert_eq!(f64::from_bits(hidden.max_violation.largest), 1.0);
            assert_eq!(
                f64::from_bits(hidden.max_violation.largest_hiding),
                (1_u64 << 30) as f64
            );
            assert_eq!(hidden.exponents.objective.counts.get(30).copied(), Some(1));
            assert_eq!(hidden.exponents.hiding.counts.get(30).copied(), Some(1));
            // 2^-30 · 2^(30 − s') reads at least 2e-7 from s' = 22 down.
            assert_eq!(hidden.exponents.lowered.counts.get(22).copied(), Some(1));
            assert_eq!((hidden.classification.noise, hidden.counts.quiet), (0, 0));
        }

        #[test]
        fn a_reduced_cost_on_the_right_side_passes_whatever_its_size() {
            let (mut state, scaling) = priced(1 << 40);
            slack_prices(&mut state);
            state.set_reduced(slot::Var::from_slot(1), 1e-12).unwrap();
            let mut unscaled = unscaled::Unscaled::default();
            assert_eq!(
                unscaled
                    .check(
                        &state,
                        &scaling,
                        TOLERANCE,
                        acceptance::Branch::Full,
                        unscaled::RetryPass::Initial,
                    )
                    .unwrap(),
                unscaled::Ruling::Optimal
            );
            let mut diagnostics = counter_diag::Diagnostics::default();
            unscaled.drain_into(&mut diagnostics);

            assert_eq!(
                (
                    diagnostics.hidden.counts.checked,
                    diagnostics.hidden.counts.failed
                ),
                (1, 0)
            );
            assert_eq!(diagnostics.hidden.exponents.margin.total(), 1);
        }

        #[test]
        fn the_lowered_exponent_stays_below_s_and_at_or_above_the_least_one() {
            let found = |least_scaled: f64| unscaled::Finding {
                counts: unscaled::FailureCounts {
                    failing: 1,
                    acting: 1,
                    ..unscaled::FailureCounts::default()
                },
                scaled: unscaled::ScaledExtremes {
                    least: least_scaled,
                    largest: least_scaled,
                    least_acting: least_scaled,
                },
                ..unscaled::Finding::default()
            };

            assert_eq!(
                found(scale::Scaling::power(-30)).lowered(30, 0, TOLERANCE),
                22
            );
            // Already at twice the tolerance: one below s.
            assert_eq!(found(1e-6).lowered(30, 0, TOLERANCE), 29);
            assert_eq!(
                found(scale::Scaling::power(-60)).lowered(30, 0, TOLERANCE),
                0
            );
            assert_eq!(
                found(scale::Scaling::power(-60)).lowered(30, -3, TOLERANCE),
                -3
            );
        }

        #[test]
        fn the_exponent_of_a_value_is_read_from_its_bits() {
            assert_eq!(unscaled::Finding::exponent_of(1.0), 0);
            assert_eq!(unscaled::Finding::exponent_of(-3.5), 1);
            assert_eq!(unscaled::Finding::exponent_of(0.75), -1);
            assert_eq!(unscaled::Finding::exponent_of(0.0), -1075);
            assert_eq!(unscaled::Finding::exponent_of(f64::INFINITY), 1024);
        }

        // A scaling with an exponent below zero would make the least one negative: the skip test no
        // longer passes an objective exponent of 0, and a reduced cost wrong-signed beyond the tolerance
        // at a box scale of 1 still fails, with a lowered exponent below zero and at or above the least.
        #[test]
        fn a_least_exponent_below_zero_still_checks_and_flags_a_hidden_reduced_cost() {
            let (mut state, scaling) = priced(1000);
            let scaling = scaling.with_least(-3);
            slack_prices(&mut state);
            state.set_reduced(slot::Var::from_slot(1), -2e-7).unwrap();
            let mut unscaled = unscaled::Unscaled::default();
            let ruling = unscaled
                .check(
                    &state,
                    &scaling,
                    TOLERANCE,
                    acceptance::Branch::Full,
                    unscaled::RetryPass::Initial,
                )
                .unwrap();
            let mut diagnostics = counter_diag::Diagnostics::default();
            unscaled.drain_into(&mut diagnostics);

            assert_eq!(state.costs().exponent(), 0);
            assert_eq!(
                (
                    diagnostics.hidden.counts.skipped,
                    diagnostics.hidden.counts.checked
                ),
                (0, 1)
            );
            assert_eq!(diagnostics.hidden.counts.failed, 1);
            assert_eq!(ruling, unscaled::Ruling::Retry(-1));
        }

        // At the largest hiding factor, 2^62 (a cost of 2^40 on a column scaled by 2^32, read beside a
        // column scaled by 1), the model-unit reduced cost is the scaled one's exact power-of-two
        // multiple, finite even from the smallest normal value.
        #[test]
        fn the_largest_hiding_factor_multiplies_exactly() {
            let (mut state, scaling) = priced(1 << 40);
            slack_prices(&mut state);
            let wide = (f64::INFINITY, 0.0);
            state
                .set_reduced(slot::Var::from_slot(1), -f64::MIN_POSITIVE)
                .unwrap();
            let found = unscaled::Finding::of(&state, &scaling, 62, TOLERANCE, wide).unwrap();
            assert!(!found.failed());

            state
                .set_reduced(slot::Var::from_slot(1), -scale::Scaling::power(-40))
                .unwrap();
            let found = unscaled::Finding::of(&state, &scaling, 62, TOLERANCE, wide).unwrap();
            assert_eq!(found.counts.failing, 1);
            assert_eq!(found.largest.value, scale::Scaling::power(22));
            assert_eq!(found.largest.hiding, scale::Scaling::power(62));
            assert!(found.acts());
        }

        // A failing reduced cost no larger than the rounding of the sum that computed it does not act:
        // with y = 0 its bound is u·|c̃_j|, and a d̃_j of −2^-40 beside a scaled cost of 2^10 is within
        // 2^20 of it.
        #[test]
        fn a_failing_reduced_cost_within_its_rounding_does_not_act() {
            let (mut state, scaling) = priced(1 << 40);
            slack_prices(&mut state);
            let var = slot::Var::from_slot(0);
            let cost = state.costs().base(var).unwrap();
            assert_eq!(cost, scale::Scaling::power(10));
            for slot in 1..4 {
                state.set_reduced(slot::Var::from_slot(slot), 0.0).unwrap();
            }
            // x1 at its lower side with a working cost of 2^10 but a d̃ of −2^-33: wrong-signed beyond the
            // tolerance in model units, and within 2^20 · u · 2^10 = 2^-22 of its rounding.
            state.set_reduced(var, -scale::Scaling::power(-33)).unwrap();
            let wide = (f64::INFINITY, 0.0);
            let found = unscaled::Finding::of(&state, &scaling, 30, TOLERANCE, wide).unwrap();
            assert_eq!(found.counts.failing, 1);
            assert!(!found.acts());
        }

        // The counters keep their reading whether or not the failure acts: a failing d̃_j of −2^-33
        // beside a scaled cost of 2^10 lies above one ulp of it (2^-42), so it is no noise and records
        // its lowered exponent, and within its rounding allowance (2^-22), so the optimum stands, quiet.
        #[test]
        fn a_failure_within_its_rounding_is_counted_quiet_and_keeps_its_lowered_exponent() {
            let (mut state, scaling) = priced(1 << 40);
            slack_prices(&mut state);
            for slot in 1..4 {
                state.set_reduced(slot::Var::from_slot(slot), 0.0).unwrap();
            }
            state
                .set_reduced(slot::Var::from_slot(0), -scale::Scaling::power(-33))
                .unwrap();
            let mut unscaled = unscaled::Unscaled::default();
            let ruling = unscaled
                .check(
                    &state,
                    &scaling,
                    TOLERANCE,
                    acceptance::Branch::Full,
                    unscaled::RetryPass::Initial,
                )
                .unwrap();
            let mut diagnostics = counter_diag::Diagnostics::default();
            unscaled.drain_into(&mut diagnostics);
            let hidden = diagnostics.hidden;

            assert_eq!(ruling, unscaled::Ruling::Optimal);
            assert_eq!(
                (
                    hidden.counts.failed,
                    hidden.classification.noise,
                    hidden.counts.quiet
                ),
                (1, 0, 1)
            );
            assert_eq!(hidden.exponents.lowered.total(), 1);
            assert_eq!(hidden.exponents.lowered_margin.total(), 1);
        }

        #[test]
        fn retry_clamps_lowered_exponent_within_margin() {
            let (mut state, scaling) = priced(1 << 40);
            slack_prices(&mut state);
            for slot in 2..4 {
                state.set_reduced(slot::Var::from_slot(slot), 0.0).unwrap();
            }
            // d̃_1 = −2^-39 on x1 (working cost −2^-30, while largest working cost on x0 is 2^10,
            // `exponent = 30`, `margin = 18`): exceeds the x0 ulp floor (2^-42) and its own rounding
            // bound (2^-62), asking for `lowered = 13 < 30 - (margin - 4) = 16`, so `check` clamps.
            state
                .set_reduced(slot::Var::from_slot(1), -scale::Scaling::power(-39))
                .unwrap();
            let mut unscaled = unscaled::Unscaled::default();
            let ruling = unscaled
                .check(
                    &state,
                    &scaling,
                    TOLERANCE,
                    acceptance::Branch::Full,
                    unscaled::RetryPass::Initial,
                )
                .unwrap();
            let exponent = state.costs().exponent();
            let margin = unscaled::Unscaled::margin(TOLERANCE, state.costs().largest());
            let expected = exponent.saturating_sub(margin.saturating_sub(4).max(1));

            assert_eq!(ruling, unscaled::Ruling::Retry(expected));
            assert!(expected > 0);
        }
    }
}

#[cfg(test)]
mod tests_remedies {
    use milp_core::clock;

    use crate::dual;
    use crate::dual::acceptance::{perturbation, recovery, retry};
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
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual.begin(solve::Pivots::new(1_000), None);
        dual.start(
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();

        let weights = dual.basis.pricing_mut();
        weights.switch(pricing::Mode::Devex);
        weights
            .restore((&[7.0, 9.0], weight::Provenance::Reference))
            .unwrap();
        weights.recall();
        assert_eq!(dual.basis.pricing().mode(), pricing::Mode::Dse);
        assert_ne!(
            dual.basis.pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(dual.basis.pricing().weights().values(), &[1.0, 1.0]);
        assert_eq!(
            dual.basis.pricing().weights().provenance(),
            weight::Provenance::Exact
        );
        assert_eq!(dual.take_diagnostics().devex.devex_recalls, 1);
        assert_eq!(
            dual.basis.pivoting().renew().unwrap(),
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
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual.begin(solve::Pivots::new(1_000), None);
        dual.start(
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();

        let weights = dual.basis.pricing_mut();
        weights.switch(pricing::Mode::Devex);
        weights.recall();
        weights
            .restore((&[7.0, 9.0], weight::Provenance::Exact))
            .unwrap();
        assert_eq!(
            dual.basis.pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(dual.basis.pricing().weights().values(), &[7.0, 9.0]);

        let weights = dual.basis.pricing_mut();
        weights.recall();
        let _ = weights.load(None);
        assert_eq!(
            dual.basis.pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(dual.basis.pricing().weights().values(), &[1.0, 1.0]);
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
        let mut dual = dual::Dual::new(&scaling, policy::SimplexPolicy::default());
        let mut counters = counter::Counters::default();

        dual.begin(solve::Pivots::new(1_000), None);
        dual.start(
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
        dual.basis
            .refactor(&mut state, &scaling, &mut counters, None, None)
            .unwrap();
        state.lose_moved();
        dual.basis.primal(&mut state, &scaling).unwrap();

        let mut vertex = bound::kernel::vertex::Vertex::new();
        assert_eq!(
            vertex.check(&model, &scaling, &state).unwrap(),
            bound::kernel::vertex::Fit::Outside
        );

        // First failure switches Loose -> Strict without retreating.
        assert_eq!(
            dual.unconfirmed(&model, &mut state, &scaling, &mut counters, None)
                .unwrap(),
            dual::session::Settlement::Continue
        );
        assert_eq!(
            state.partition().status(v0).unwrap(),
            partition::Status::Upper
        );

        // Second failure retreats v0 off its steering upper bound to Lower and recomputes x_B.
        assert_eq!(
            dual.unconfirmed(&model, &mut state, &scaling, &mut counters, None)
                .unwrap(),
            dual::session::Settlement::Continue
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
            dual.unconfirmed(&model, &mut state, &scaling, &mut counters, None)
                .unwrap(),
            dual::session::Settlement::Stop(solve::Cause::Numerical(solve::Trouble::Vertex))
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
        let mut dual2 = dual::Dual::new(&scaling, policy::SimplexPolicy::default());
        dual2.begin(solve::Pivots::new(1_000), None);
        dual2
            .start(
                &mut narrowed,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        assert_eq!(
            dual2
                .unconfirmed(&model, &mut narrowed, &scaling, &mut counters, None)
                .unwrap(),
            dual::session::Settlement::Continue
        );
        assert_eq!(
            dual2
                .unconfirmed(&model, &mut narrowed, &scaling, &mut counters, None)
                .unwrap(),
            dual::session::Settlement::Stop(solve::Cause::Numerical(solve::Trouble::Vertex))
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
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual.begin(solve::Pivots::new(1_000), None);
        dual.start(
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();

        dual.basis.pricing_mut().switch(pricing::Mode::Devex);
        dual.basis
            .pricing_mut()
            .restore((&[5.0, 7.0], weight::Provenance::Reference))
            .unwrap();
        assert_eq!(dual.basis.pricing().mode(), pricing::Mode::Devex);

        assert_eq!(
            dual.unconfirmed(&model, &mut state, &scaling, &mut counters, None)
                .unwrap(),
            dual::session::Settlement::Continue
        );
        assert_eq!(dual.basis.pricing().mode(), pricing::Mode::Dse);
        assert_ne!(
            dual.basis.pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(
            dual.basis.pricing().weights().provenance(),
            weight::Provenance::Exact
        );
        assert_eq!(dual.take_diagnostics().devex.devex_recalls, 1);

        // Further refactor boundaries stay barred from switching back to Devex.
        for _ in 0..8 {
            for _ in 0..50 {
                dual.basis.pricing_mut().record_entering(100);
                dual.basis
                    .pricing_mut()
                    .record_update_columns(2_000, 60, 0, 0);
                dual.basis.pricing_mut().record_price(100, 10, 0);
                dual.basis.pricing_mut().pivoted(20, 1.0e6);
            }
            dual.basis.pricing_mut().refactor_boundary();
        }
        assert_eq!(dual.basis.pricing().mode(), pricing::Mode::Dse);

        // If the work account already switched back Devex -> DSE (leaving Reference provenance in DSE
        // mode), entering strict recovery schedules exact reweighing without double-counting
        // dse_switches.
        let mut state2 = state::State::slack(&model, &scaling);
        let mut dual2 = dual::Dual::new(&scaling, settings);
        dual2.begin(solve::Pivots::new(1_000), None);
        dual2
            .start(
                &mut state2,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        dual2.basis.pricing_mut().switch(pricing::Mode::Devex);
        dual2
            .basis
            .pricing_mut()
            .restore((&[5.0, 7.0], weight::Provenance::Reference))
            .unwrap();
        dual2.basis.pricing_mut().switch(pricing::Mode::Dse);
        assert_eq!(dual2.basis.pricing().mode(), pricing::Mode::Dse);
        assert_eq!(
            dual2.basis.pricing().weights().provenance(),
            weight::Provenance::Reference
        );
        let _ = dual2.take_diagnostics();

        assert_eq!(
            dual2
                .unconfirmed(&model, &mut state2, &scaling, &mut counters, None)
                .unwrap(),
            dual::session::Settlement::Continue
        );
        assert_eq!(dual2.basis.pricing().mode(), pricing::Mode::Dse);
        assert_eq!(
            dual2.basis.pricing().weights().pending(),
            weight::Pending::Reweigh
        );
        let recovery_diag = dual2.take_diagnostics();
        assert_eq!(recovery_diag.devex.dse_switches, 0);
        assert_eq!(recovery_diag.devex.devex_recalls, 0);
        assert_ne!(
            dual2.basis.pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(
            dual2.basis.pricing().weights().provenance(),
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
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual.begin(solve::Pivots::new(1_000), None);
        dual.start(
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
        dual.basis
            .pricing_mut()
            .restore((&[0.001, 1.0, 1.0, 1.0], weight::Provenance::Exact))
            .unwrap();
        let allowance = crate::state::domain::Allowance::Loose(
            crate::policy::NumericalPolicy::default().feasibility.primal,
        );
        let initial = dual
            .basis
            .leaving(&state, allowance, |_| false)
            .unwrap()
            .unwrap();
        assert_eq!(initial.position, slot::Position::from_slot(0));

        let _ = dual
            .iteration()
            .run(
                &mut state,
                &scaling,
                &mut counters,
                initial,
                crate::dual::acceptance::recovery::Attempt::First,
                None,
            )
            .unwrap();
        // Row 0 was refreshed to exact weight 1.0 and stayed unpivoted (still logical); row 3 pivoted.
        assert_eq!(
            dual.basis
                .pricing()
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
        let mut dual2 = dual::Dual::new(&scaling, settings);
        dual2.begin(solve::Pivots::new(1_000), None);
        dual2
            .start(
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
            .basis
            .pricing_mut()
            .restore((&[0.0001, 0.001, 0.01, 1.0], weight::Provenance::Exact))
            .unwrap();
        let initial2 = dual2
            .basis
            .leaving(&state2, allowance, |_| false)
            .unwrap()
            .unwrap();
        assert_eq!(initial2.position, slot::Position::from_slot(0));
        let _ = dual2
            .iteration()
            .run(
                &mut state2,
                &scaling,
                &mut counters,
                initial2,
                crate::dual::acceptance::recovery::Attempt::First,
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
        let mut dual3 = dual::Dual::new(&scaling, settings);
        dual3.begin(solve::Pivots::new(1_000), None);
        dual3
            .start(
                &mut state3,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        dual3
            .basis
            .pricing_mut()
            .restore((&[0.001, 1.0, 1.0, 1.0], weight::Provenance::Exact))
            .unwrap();
        let initial3 = dual3
            .basis
            .leaving(&state3, allowance, |_| false)
            .unwrap()
            .unwrap();
        let _ = dual3
            .iteration()
            .run(
                &mut state3,
                &scaling,
                &mut counters,
                initial3,
                crate::dual::acceptance::recovery::Attempt::Retry,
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
        held.session.retry = retry::Retry::default().pivoted(40).round(17);

        let mut resumed = dual::Dual::new(&scaling, settings);
        assert!(!resumed.resumes_as(&held));
        resumed.resume(&held);
        assert!(resumed.resumes_as(&held));
        assert!(resumed.retrying());

        resumed.session.retry = retry::Retry::default().pivoted(40).round(16);
        assert!(!resumed.resumes_as(&held));
    }

    // A retry's round leaves the stall watch's best objective scaled with the costs: the first pivot
    // at the lower exponent that gains on the rescaled best has not stalled, and the next, which
    // gains nothing, has. Leaving scales y and d back by the same power of two.
    #[test]
    fn a_round_rescales_the_best_objective_with_the_costs() {
        let (mut state, scaling) = core::covering();
        let settings = policy::SimplexPolicy::default();
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = crate::counter::Counters::default();
        dual.begin(crate::solve::Pivots::new(1_000), None);
        dual.start(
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
            &mut state,
            &scaling,
            &mut counters,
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
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = crate::counter::Counters::default();
        dual.begin(crate::solve::Pivots::new(1_000), None);
        dual.start(
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();
        dual.basis
            .refactor(&mut state, &scaling, &mut counters, None, None)
            .unwrap();

        let allowance = crate::state::domain::Allowance::Loose(
            crate::policy::NumericalPolicy::default().feasibility.primal,
        );
        while !dual.basis.inverse().stale() {
            let row = dual
                .basis
                .leaving(&state, allowance, |_| false)
                .unwrap()
                .unwrap();
            let _ = dual
                .iteration()
                .run(
                    &mut state,
                    &scaling,
                    &mut counters,
                    row,
                    crate::dual::acceptance::recovery::Attempt::First,
                    None,
                )
                .unwrap();
        }
        assert!(dual.basis.inverse().stale());

        let outcome = dual
            .unconfirmed(&model, &mut state, &scaling, &mut counters, None)
            .unwrap();
        assert_eq!(outcome, dual::session::Settlement::Continue);
        assert!(!dual.basis.inverse().stale());
        assert_eq!(
            dual.session.strictness,
            crate::dual::session::Strictness::Strict
        );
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
        let mut dual1 = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual1.begin(solve::Pivots::new(1_000), None);
        dual1
            .start(
                &mut state1,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        let pos0 = slot::Position::from_slot(0);
        dual1
            .step
            .recovery
            .forbid(crate::dual::iteration::pivot::Change::new(
                pos0,
                slot::Var::from_slot(0),
            ));
        let first = match dual1
            .step
            .recovery
            .next(&mut dual1.basis, &state1, allowance)
            .unwrap()
        {
            recovery::Next::Leave { leaving, .. } => leaving,
            recovery::Next::Stop => panic!("expected row 0 to leave before blocking"),
        };
        assert_eq!(first.position, pos0);
        // Running the iteration blocks row 0 because its sole entering choice is tabu.
        assert_eq!(
            dual1
                .iteration()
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
        assert!(dual1.step.recovery.blocked());
        // Next `choose` builds the CHUZR shortlist while row 0 is excluded, picking a lower-score row.
        let second = match dual1
            .step
            .recovery
            .next(&mut dual1.basis, &state1, allowance)
            .unwrap()
        {
            recovery::Next::Leave { leaving, .. } => leaving,
            recovery::Next::Stop => panic!("expected non-blocked row to leave"),
        };
        assert_ne!(second.position, pos0);

        // Simulating a held basis resumed on a fresh recovery state must discard the tainted shortlist.
        let mut resumed = dual::Dual::new(&scaling, settings);
        resumed.resume(&dual1);
        resumed.begin(solve::Pivots::new(1_000), None);
        resumed
            .start(
                &mut state1,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        let after_resume = resumed
            .step
            .recovery
            .choose(&mut resumed.basis, &state1, allowance)
            .unwrap()
            .unwrap();
        assert_eq!(after_resume.position, pos0);

        // Restarting `dual1` directly clears recovery exclusions and invalidates the shortlist.
        dual1.begin(solve::Pivots::new(1_000), None);
        dual1
            .start(
                &mut state1,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        let after_restart = dual1
            .step
            .recovery
            .choose(&mut dual1.basis, &state1, allowance)
            .unwrap()
            .unwrap();
        assert_eq!(after_restart.position, pos0);

        // Scenario 2: Block all 300 rows so `recovery.next()` triggers `tabu.clear_once()`, invalidates
        // any shortlist state, re-selects row 0, and solves to optimality.
        let mut state2 = state::State::slack(&model, &scaling);
        let mut dual2 = dual::Dual::new(&scaling, settings);
        dual2.begin(solve::Pivots::new(2_000), None);
        dual2
            .start(
                &mut state2,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();
        for slot in 0..ROWS {
            let slot_u32 = u32::try_from(slot).unwrap();
            dual2
                .step
                .recovery
                .forbid(crate::dual::iteration::pivot::Change::new(
                    slot::Position::from_slot(slot_u32),
                    slot::Var::from_slot(slot_u32),
                ));
        }
        for _ in 0..ROWS {
            let recovery::Next::Leave { leaving, attempt } = dual2
                .step
                .recovery
                .next(&mut dual2.basis, &state2, allowance)
                .unwrap()
            else {
                panic!("expected leaving row before all 300 rows are blocked");
            };
            assert_eq!(
                dual2
                    .iteration()
                    .run(&mut state2, &scaling, &mut counters, leaving, attempt, None)
                    .unwrap(),
                None
            );
        }
        assert!(dual2.step.recovery.blocked());

        let recovered = dual2
            .step
            .recovery
            .next(&mut dual2.basis, &state2, allowance)
            .unwrap();
        match recovered {
            recovery::Next::Leave { leaving, attempt } => {
                assert_eq!(leaving.position, pos0);
                assert_eq!(attempt, recovery::Attempt::First);
            }
            recovery::Next::Stop => panic!("tabu.clear_once() should have unblocked row 0"),
        }
        assert!(!dual2.step.recovery.blocked());

        let exit = dual2
            .iterate(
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
