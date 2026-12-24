//! Deferred exact dual bound tokens for lazy evaluation after unwinding to an anchor mark.
//!
//! Keep an iterate's multipliers and the boxes it was solved in, to evaluate its exact bound after the engine was brought back to an earlier mark, because a caller that probes many children reads the bounds of few.

use std::fmt;

use milp_core::index;
use milp_exact::value;

use crate::bound::{effort, evaluation, proof};
use crate::cert as certificate;
use crate::model::{self, column, objective, row};
use crate::session::{self, trail};
use crate::{scale, slot, state};

/// Captures the inputs of an exact safe dual bound without running the exact pass immediately.
///
/// Created by [`crate::solve::solution::View::defer`] or [`crate::session::Session::defer_bound`] relative
/// to an ancestor anchor mark, and later evaluated via [`crate::session::Session::evaluate_deferred`]
/// once the engine stands at that anchor mark again with the same row set and active objective.
/// Evaluation reproduces eager exact bound evaluation bit for bit without reading basis or factor
/// state.
#[must_use]
#[derive(Clone, PartialEq)]
pub struct Deferred {
    scope: Scope,
    duals: Vec<f64>,
    boxes: Vec<CapturedBox>,
    held: Option<value::Value>,
    // What the eager evaluation gave at capture, which the deferred one must give again.
    #[cfg(debug_assertions)]
    eager: evaluation::Reading,
}

impl Deferred {
    pub(crate) fn capture(
        (model, scaling): (&model::Model, &scale::Scaling),
        state: &state::State,
        trail: &trail::Trail,
        anchor: trail::Mark,
        (binding, held): (certificate::Binding, Option<value::Value>),
    ) -> Result<Deferred, session::InvariantError> {
        let stale = || session::InvariantError {
            at: &"deferred::capture",
        };
        let boxes = trail
            .since(anchor)
            .map_err(|_| stale())?
            .filter_map(|entry| match entry {
                trail::Entry::Box { var, .. } => Some(var),
                trail::Entry::Objective { .. } => None,
            })
            .map(|var| {
                Ok(CapturedBox {
                    var,
                    bounds: state.domain().bounds(var)?,
                })
            })
            .collect::<Result<Vec<_>, session::InvariantError>>()?;
        #[cfg(debug_assertions)]
        let eager =
            proof::Evaluated::new(model.rows(), model.columns()).evaluate(model, scaling, state)?;
        #[cfg(not(debug_assertions))]
        let _ = scaling;

        Ok(Deferred {
            scope: Scope {
                objective: state.costs().objective(),
                exponent: state.costs().exponent(),
                rows: model.rows(),
                anchor,
                binding,
            },
            duals: state
                .rows()
                .zeroed(state.price().y().values().iter().copied())
                .collect(),
            boxes,
            held,
            #[cfg(debug_assertions)]
            eager,
        })
    }

    /// Returns the state [`certificate::Binding`] (boxes and row set at capture) that the bound
    /// will be proved against when evaluated.
    pub fn binding(&self) -> certificate::Binding {
        self.scope.binding
    }

    // The held bound of a retry's rejected optimum, which the engine sets beside the evaluated
    // one; the evaluation itself reads only y.
    pub(crate) fn held(&self) -> Option<value::Value> {
        self.held
    }

    // The bound over the anchor's boxes with the captured ones laid over them, with what its
    // correction did. A capture read against other rows, another objective or boxes not the
    // anchor's is refused, never evaluated.
    pub(crate) fn evaluate(
        &self,
        (model, scaling): (&model::Model, &scale::Scaling),
        state: &state::State,
        trail: &trail::Trail,
        version: row::Version,
    ) -> Result<(evaluation::Reading, effort::Effort), session::InvariantError> {
        let stale = session::InvariantError {
            at: &"deferred::evaluate stale",
        };
        if !trail.owns(self.scope.anchor)
            || !trail.at(self.scope.anchor)
            || version != self.scope.binding.version()
            || model.rows() != self.scope.rows
            || state.costs().objective() != self.scope.objective
            || state.costs().exponent() != self.scope.exponent
        {
            return Err(stale);
        }

        let mut boxes: index::Vec<slot::Var, column::Bounds> = state.domain().boxes().clone();
        for &captured in &self.boxes {
            *boxes.get_mut(captured.var).ok_or(stale)? = captured.bounds;
        }
        let objective = model.objective(self.scope.objective).ok_or(stale)?;
        let mut evaluated = proof::Evaluated::new(model.rows(), model.columns());
        let bound = evaluated.evaluate_at(
            model,
            scaling,
            (self.scope.exponent, self.duals.iter().copied()),
            (&boxes, state.rows()),
            objective,
        )?;

        #[cfg(debug_assertions)]
        if bound != self.eager {
            return Err(session::InvariantError {
                at: &"deferred::evaluate differs from the eager bound",
            });
        }
        Ok((bound, evaluated.effort()))
    }
}

// The binding names an engine's identity, drawn from a process-wide counter, so printing it
// would make every printed outcome depend on how many engines came before.
impl fmt::Debug for Deferred {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Deferred")
            .field("objective", &self.scope.objective)
            .field("rows", &self.scope.rows)
            .field("boxes", &self.boxes.len())
            .finish_non_exhaustive()
    }
}

// Engine state metadata captured with a deferred bound and verified upon evaluation.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Scope {
    objective: objective::Id,
    exponent: i32,
    rows: u32,
    anchor: trail::Mark,
    binding: certificate::Binding,
}

// One variable's finite bounds recorded at capture relative to the anchor mark.
#[derive(Clone, Copy, PartialEq, Eq)]
struct CapturedBox {
    var: slot::Var,
    bounds: column::Bounds,
}
