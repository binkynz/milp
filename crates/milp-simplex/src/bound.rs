//! Bound-mutation vocabulary, exact safe dual bounds, reduced costs, and deferred bounds.
//!
//! Exact, and bound to trail mark and row version.
//!
//! # References
//!
//! - George L. Nemhauser, Laurence A. Wolsey (1988). Integer and Combinatorial Optimization. Wiley, New York.

pub mod correction;
pub mod deferred;
pub(crate) mod effort;
pub(crate) mod evaluation;
pub(crate) mod kernel;
pub mod listing;
mod multiplier;
mod peeling;
pub(crate) mod proof;
pub(crate) mod shift;
pub(crate) mod vertex;

use std::fmt;

use crate::{certificate, column, exact, index, invariant, model, row, scale};

/// Errors returned when tightening, restricting, or relaxing bounds on an engine.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The specified structural column does not exist in the model.
    #[error("{0} is not in the model")]
    UnknownColumn(column::Id),
    /// The specified constraint row does not exist in the model.
    #[error("{0} is not in the model")]
    UnknownRow(row::Id),
    /// A tightening or restriction request would widen the current bound instead of narrowing it.
    #[error("{side:?} bound {requested} would widen the current {current}")]
    Widens {
        /// Which side of the box was targeted.
        side: Side,
        /// The active bound on that side.
        current: i64,
        /// The wider bound that was requested.
        requested: i64,
    },
    /// A relaxation request would narrow the current bound instead of widening it.
    #[error("{side:?} bound {requested} would narrow the current {current}")]
    Narrows {
        /// Which side of the box was targeted.
        side: Side,
        /// The active bound on that side.
        current: i64,
        /// The narrower bound that was requested.
        requested: i64,
    },
    /// A relaxation request went past the model's built bound on that side.
    #[error("{side:?} bound {requested} is beyond the model's {model}")]
    BeyondModel {
        /// Which side of the box was targeted.
        side: Side,
        /// The model's built bound on that side.
        model: i64,
        /// The out-of-model bound that was requested.
        requested: i64,
    },
    /// The targeted row is currently deactivated; reactivate it before changing its range.
    #[error("{0} is deactivated; reactivate it before changing its range")]
    Deactivated(row::Id),
    /// An internal engine invariant failed while updating bounds.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

/// An exact lower bound on the active minimization LP, verified by weak duality against the
/// boxes and row set named by [`Safe::binding`].
///
/// Has no public constructor; exists only after exact arithmetic verification. Equality and
/// `Debug` formatting compare and print only [`Safe::value`].
#[must_use]
#[derive(Clone, Copy)]
pub struct Safe {
    value: exact::Value,
    binding: certificate::Binding,
}

/// A dyadic row multiplier `numerator * 2^-exponent` in model units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Multiplier {
    numerator: i64,
    exponent: i16,
}

impl Safe {
    pub(crate) fn new(value: exact::Value, binding: certificate::Binding) -> Safe {
        Safe { value, binding }
    }

    /// Returns the exact rational lower bound value.
    pub fn value(&self) -> exact::Value {
        self.value
    }

    /// Returns `true` if this exact bound is strictly greater than `cutoff`.
    pub fn exceeds(&self, cutoff: i64) -> bool {
        self.value.exceeds(cutoff)
    }

    /// Returns the state [`certificate::Binding`] against which this bound was proved.
    pub fn binding(&self) -> certificate::Binding {
        self.binding
    }
}

// The binding holds an engine's identity, drawn from a process-wide counter, so printing it
// would make every printed outcome depend on how many engines came before.
impl fmt::Debug for Safe {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Safe")
            .field("value", &self.value)
            .finish()
    }
}

impl PartialEq for Safe {
    fn eq(&self, other: &Safe) -> bool {
        self.value == other.value
    }
}

impl Eq for Safe {}

impl Multiplier {
    pub(crate) fn new(numerator: i64, exponent: i16) -> Multiplier {
        Multiplier {
            numerator,
            exponent,
        }
    }

    /// Returns the signed integer numerator `n` of `n * 2^-exponent`.
    pub fn numerator(&self) -> i64 {
        self.numerator
    }

    /// Returns the binary exponent `e` of `numerator * 2^-e`.
    pub fn exponent(&self) -> i16 {
        self.exponent
    }
}

/// An exact reduced cost produced during safe-bound verification, tagged with the
/// [`certificate::Binding`] it holds for.
///
/// Suitable for sound reduced-cost fixing after confirming [`Reduced::binding`] via
/// [`crate::engine::Engine::confirm`]. Equality and `Debug` depend only on [`Reduced::value`].
#[must_use]
#[derive(Clone, Copy)]
pub struct Reduced {
    value: exact::Value,
    binding: certificate::Binding,
}

impl Reduced {
    pub(crate) fn new(value: exact::Value, binding: certificate::Binding) -> Reduced {
        Reduced { value, binding }
    }

    /// Returns the exact reduced cost value in model units.
    pub fn value(&self) -> exact::Value {
        self.value
    }

    /// Returns the state [`certificate::Binding`] against which this reduced cost was proved.
    pub fn binding(&self) -> certificate::Binding {
        self.binding
    }
}

impl fmt::Debug for Reduced {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Reduced")
            .field("value", &self.value)
            .finish()
    }
}

impl PartialEq for Reduced {
    fn eq(&self, other: &Reduced) -> bool {
        self.value == other.value
    }
}

impl Eq for Reduced {}

/// Names either a structural column's box or a constraint row's range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    /// A structural column's box.
    Column(column::Id),
    /// A constraint row's range (its logical variable's box).
    Row(row::Id),
}

impl Target {
    pub(crate) fn var(
        self,
        model: &model::Model,
        scaling: &scale::Scaling,
    ) -> Result<index::Var, Error> {
        match self {
            Target::Column(column) if column.get() < model.columns() => {
                Ok(index::Var::from(column))
            }
            Target::Column(column) => Err(Error::UnknownColumn(column)),
            Target::Row(row) => scaling
                .logical_of(index::Row::from(row))
                .filter(|_| row.get() < model.rows())
                .ok_or(Error::UnknownRow(row)),
        }
    }
}

/// Identifies the lower or upper side of a column box or row range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    /// Lower bound side.
    Lower,
    /// Upper bound side.
    Upper,
}

/// Result of [`crate::engine::Engine::tighten`] or [`crate::engine::Engine::restrict`].
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tightened {
    /// The bound narrowed and was recorded on the undo trail.
    Applied,
    /// The requested value matched the current bound; nothing changed and no trail entry was
    /// pushed.
    Unchanged,
    /// The requested value crossed the opposite bound, making the box empty; the infeasible
    /// bound was not applied and no trail entry was pushed.
    Empty,
}

/// Result of [`crate::engine::Engine::relax`].
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relaxed {
    /// The bound widened toward the model's built box and was recorded on the undo trail.
    Applied,
    /// The requested value matched the current bound; nothing changed and no trail entry was
    /// pushed.
    Unchanged,
}

// What a requested tightening does to a box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tightening {
    Narrowed(column::Bounds),
    Unchanged,
    Empty,
}
