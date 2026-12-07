//! Basis change of the dual simplex method with bound flips.
//!
//! Uses the FTRAN pivot value after the agreement check, as Koberstein advises.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

use crate::dual::{basis, iteration, ratio, workspace};
use crate::engine::{self, tolerance};
use crate::factor::policy;
use crate::state::{self, partition};
use crate::{counter, scale, slot};

// One basis change as the ratio test chose it: the leaving row, the entering variable, the dual
// step length and the pivot element α_rq as the pivot row priced it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pivot {
    leaving: Leaving,
    entering: slot::Var,
    step: f64,
    priced: f64,
}

impl Pivot {
    pub(crate) fn new(leaving: Leaving, entering: slot::Var, step: f64, priced: f64) -> Pivot {
        Pivot {
            leaving,
            entering,
            step,
            priced,
        }
    }

    pub(crate) fn position(&self) -> slot::Position {
        self.leaving.position
    }

    // The dual step's length t ≥ 0; zero for a degenerate pivot.
    pub(crate) fn step(&self) -> f64 {
        self.step
    }

    pub(crate) fn leaving(&self) -> slot::Var {
        self.leaving.var
    }

    pub(crate) fn entering(&self) -> slot::Var {
        self.entering
    }

    pub(crate) fn priced(&self) -> f64 {
        self.priced
    }

    // Applies the change once its column has been solved: the dual and primal steps on the
    // state, then the weights and the factor. Returns the factor's reason to rebuild, if any.
    pub(crate) fn apply(
        &self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        basis: &mut basis::Basis,
        ratio: &ratio::Ratio,
        counters: &mut counter::Counters,
    ) -> Result<Option<policy::Reason>, engine::InvariantError> {
        basis
            .pivoting()
            .update_columns(scaling, state, ratio.flips())?;
        let tolerance = basis.tolerances().feasibility.dual;
        self.step_duals(
            state,
            (basis.workspace(), tolerance),
            ratio.group(),
            counters,
        )?;
        self.step_primals(state, basis.workspace(), ratio.flips(), counters)?;
        state.settle_crossed(tolerance)?;

        basis.pivoting().exchange(
            self.leaving.position,
            self.leaving.var,
            (self.entering, ratio.gain()),
        )
    }

    // y and d after the step θ = s·t, with s = +1 when the leaving variable is above its upper
    // bound. Members of the final ratio-test group other than the entering variable can end up
    // to the Harris tolerance on the wrong side of zero; their working cost is shifted so d_j is
    // exactly zero instead of carrying the infeasibility, and the entering variable's cost is
    // shifted the same way when its breakpoint was clipped at zero.
    fn step_duals(
        &self,
        state: &mut state::State,
        (workspace, tolerance): (&workspace::Workspace, f64),
        group: &[slot::Var],
        counters: &mut counter::Counters,
    ) -> Result<(), engine::InvariantError> {
        let theta = self.leaving.direction() * self.step;

        state.step_duals(
            theta,
            workspace.rho(),
            workspace.row(),
            (self.leaving.var, tolerance),
        )?;

        for &var in group {
            if var != self.entering && state.wrong_signed(var)? {
                state.shift_to_zero(var)?;
                counters.shifted();
            }
        }

        if state.shift_to_zero(self.entering)?.abs() > tolerance::ZERO {
            counters.shifted();
        }
        Ok(())
    }

    // x after the flips and the primal step; the leaving variable ends exactly on the bound it
    // violated, nonbasic on that side.
    fn step_primals(
        &self,
        state: &mut state::State,
        workspace: &workspace::Workspace,
        flips: &[slot::Var],
        counters: &mut counter::Counters,
    ) -> Result<(), engine::InvariantError> {
        let side = if self.leaving.direction() > 0.0 {
            partition::Status::Upper
        } else {
            partition::Status::Lower
        };

        let flipped = state.placement().flip(flips, workspace.flip())?;
        counters.flipped(flipped);

        state.placement().pivot(
            self.leaving.position,
            self.entering,
            workspace.column(),
            side,
        )
    }
}

// The row chosen to leave, with its signed bound violation: positive above the upper bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Leaving {
    pub(crate) position: slot::Position,
    pub(crate) var: slot::Var,
    pub(crate) infeasibility: f64,
}

impl Leaving {
    pub(crate) fn direction(&self) -> f64 {
        if self.infeasibility > 0.0 { 1.0 } else { -1.0 }
    }

    // No entering variable can repair the violation: the row is a candidate ray.
    pub(crate) fn ray(&self) -> iteration::Exit {
        iteration::Exit::Ray {
            position: self.position,
            direction: self.direction(),
        }
    }
}

// A basis change: `entering` takes the basic position `position`. Ordered by position, then by
// variable, so a sorted list of them is searched by binary search.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Change {
    position: slot::Position,
    entering: slot::Var,
}

impl Change {
    pub(crate) fn new(position: slot::Position, entering: slot::Var) -> Change {
        Change { position, entering }
    }
}

// Whether a pricing choice met another candidate of equal key, so that the tie-break decided it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Tie {
    #[default]
    Alone,
    Tied,
}

impl Tie {
    // Tied if either side was.
    pub(crate) fn or(self, other: Tie) -> Tie {
        if self == Tie::Tied || other == Tie::Tied {
            Tie::Tied
        } else {
            Tie::Alone
        }
    }

    pub(crate) fn count(self) -> u64 {
        match self {
            Tie::Alone => 0,
            Tie::Tied => 1,
        }
    }
}
