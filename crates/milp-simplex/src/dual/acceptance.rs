//! Removing the perturbation and cleaning up before optimality.
//!
//! Cleanup by flips and the dual simplex instead of a primal simplex, a CLEANUP_ROUNDS limit, no refactorisation unless a check fails, incremental nonbasic-only restoration on carried acceptances, dual-only post-restore verification when no nonbasic flips, the textbook ratio test from round two.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use std::sync::atomic::AtomicBool;

use crate::dual::{basis, cleanup, iteration, perturbation, ratio, recompute, trust};
use crate::factor::policy;
use crate::state::{self, domain};
use crate::{counter, engine, scale, solve};

// How many times a solve has gone back to the dual simplex after dropping the perturbation and
// shifts broke primal feasibility.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Acceptance {
    rounds: u32,
    limit: u32,
    // How the last optimum was accepted; a measurement only.
    branch: Branch,
}

impl Acceptance {
    pub(crate) fn new(limit: u32) -> Acceptance {
        Acceptance {
            rounds: 0,
            limit,
            branch: Branch::Full,
        }
    }

    pub(crate) fn begin(&mut self) {
        self.rounds = 0;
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
    ) -> Result<Verdict, engine::InvariantError> {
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
        let reason = policy::Reason::PossiblyOptimal;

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
                match cleanup::solve(basis, step, (state, scaling, counters), allowance, cancel)? {
                    cleanup::Outcome::Optimal => {
                        self.branch = Branch::Altered;
                        Verdict::Optimal
                    }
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
    ) -> Result<Verdict, engine::InvariantError> {
        counters.carried();
        let crossed = state.crossed(basis.tolerances().feasibility.dual)?;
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
                basis.tolerances().feasibility.dual,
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
            Verdict::Cancelled => Some(iteration::Exit::Cancelled),
            Verdict::Trouble(trouble) => Some(iteration::Exit::Trouble(trouble)),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::dual::{acceptance, ratio};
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
