//! Removing the perturbation and cleaning up before optimality.
//!
//! Cleanup by flips and the dual simplex instead of a primal simplex, a CLEANUP_ROUNDS limit, no refactorisation unless a check fails, incremental nonbasic-only restoration on carried acceptances, dual-only post-restore verification when no nonbasic flips, the textbook ratio test from round two.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use milp_core::clock;

use crate::basis::{self, maintenance, recovery};
use crate::dual::basis as dual_basis;
use crate::dual::cleanup;
use crate::dual::iteration;
use crate::dual::perturbation;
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
    pending: bool,
    // Whether this solve cleaned up in model units.
    model_units: bool,
    // How the last optimum was accepted; a measurement only.
    branch: Branch,
}

impl Acceptance {
    pub(crate) fn new(limit: u32) -> Acceptance {
        Acceptance {
            rounds: 0,
            limit,
            cleanup: cleanup::Progress::default(),
            pending: false,
            model_units: false,
            branch: Branch::Full,
        }
    }

    pub(crate) fn begin(&mut self) {
        self.rounds = 0;
        self.cleanup = cleanup::Progress::default();
        self.pending = false;
        self.model_units = false;
        self.branch = Branch::Full;
    }

    // Has the next acceptance clean up by primal pivots, whether or not a perturbation stands.
    pub(crate) fn clean_next(&mut self) {
        self.pending = true;
    }

    // Has the next acceptance clean up by primal pivots on what fails in model units alone; false
    // when this solve already did.
    pub(crate) fn clean_model_units(&mut self) -> bool {
        if self.model_units {
            return false;
        }
        self.model_units = true;
        self.pending = true;
        self.cleanup = cleanup::Progress::toward(cleanup::Target::ModelUnits);
        true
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
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Verdict, session::InvariantError> {
        if self.cleanup.is_active() || std::mem::take(&mut self.pending) {
            let env = (state, scaling, counters);
            return self.clean(&mut basis, step, env, allowance, cancel, clock);
        }
        if self.rounds < self.limit && basis.trust().accept() == maintenance::Accept::Carry {
            if basis.test_factor(state, scaling)? == maintenance::Residual::Within {
                let carried = self.carry(
                    CarryContext {
                        basis: &mut basis,
                        perturbation: &mut step.perturbation,
                        state,
                        scaling,
                        counters,
                    },
                    allowance,
                )?;
                if let Some(verdict) = carried {
                    return Ok(verdict);
                }
            }
            basis.distrust_from_trouble();
        }
        let reason = factor_policy::Reason::PossiblyOptimal;

        let verified = basis.rebuild(
            basis::verify::VerifyEnv {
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
            if basis.verify_duals_if_feasible(state, scaling)? {
                self.branch = Branch::Altered;
                return Ok(Verdict::Optimal);
            }
            let env = (state, scaling, counters);
            return self.clean(&mut basis, step, env, allowance, cancel, clock);
        }

        state.restore_costs();
        step.perturbation.stop();
        let verified = basis.verify_duals(
            basis::verify::VerifyEnv {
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

    // Cleans up by primal pivots under the true costs.
    fn clean(
        &mut self,
        basis: &mut dual_basis::DualBasis<'_>,
        step: &mut iteration::StepState,
        env: (&mut state::State, &scale::Scaling, &mut counter::Counters),
        allowance: domain::Allowance,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Verdict, session::InvariantError> {
        let progress = &mut self.cleanup;
        let outcome = cleanup::solve(basis, step, env, progress, allowance, cancel, clock)?;
        Ok(match outcome {
            cleanup::Outcome::Optimal => {
                self.branch = Branch::Altered;
                Verdict::Optimal
            }
            cleanup::Outcome::Budget => Verdict::Budget,
            cleanup::Outcome::Cancelled => Verdict::Cancelled,
            cleanup::Outcome::Trouble => Verdict::Trouble(solve::Trouble::Cleanup),
        })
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
    // solve, and a row left infeasible sends the solve back to the dual simplex. `None` when the
    // factor passed its sampled solve but recomputing the duals finds a residual beyond tolerance,
    // so the iterate needs a rebuild.
    fn carry(
        &mut self,
        ctx: CarryContext<'_, '_>,
        allowance: domain::Allowance,
    ) -> Result<Option<Verdict>, session::InvariantError> {
        let CarryContext {
            basis,
            perturbation,
            state,
            scaling,
            counters,
        } = ctx;
        counters.carried();
        let crossed = state.crossed(basis.tolerances().numerical.feasibility.dual)?;
        let altered = state.costs().altered();
        let mut repriced = false;
        if altered || crossed {
            perturbation.stop();
            let carried = !crossed
                && basis.restore_carried(state, scaling)? == basis::verify::Restored::Carried;
            if !carried {
                state.restore_costs();
                if basis.reprice_carried(state, scaling)? == maintenance::Residual::Beyond {
                    return Ok(None);
                }
                repriced = true;
            }
            basis.primal(state, scaling)?;
        }

        if !basis.feasible(state, allowance)? {
            counters.cleaned_up();
            return Ok(Some(self.cleanup()));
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
        Ok(Some(Verdict::Optimal))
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

struct CarryContext<'a, 'b> {
    basis: &'a mut dual_basis::DualBasis<'b>,
    perturbation: &'a mut perturbation::Perturbation,
    state: &'a mut state::State,
    scaling: &'a scale::Scaling,
    counters: &'a mut counter::Counters,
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
