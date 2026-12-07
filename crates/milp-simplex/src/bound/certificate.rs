//! Exact Farkas infeasibility certificates, state bindings, and confirmation errors.
//!
//! Ray normalised by a power of two before rounding; both signs checked exactly over the boxes; two attempts per row with rebuild and re-price.
//!
//! # References
//!
//! - Arnold Neumaier, Oleg Shcherbina (2004). Safe bounds in linear and mixed-integer linear programming. Mathematical Programming 99(2):283-296.
//! - David L. Applegate, William Cook, Sanjeeb Dash, Daniel G. Espinoza (2007). Exact solutions to linear programming problems. Operations Research Letters 35(6):693-699.

use std::fmt;

use milp_exact::value;

use crate::bound;
use crate::engine::{self, trail};
use crate::model::row;

/// An exact Farkas proof that the active LP has no feasible point.
///
/// Has no public constructor and exists only after exact verification establishes a strictly
/// positive contradiction [`Farkas::margin`] using only active non-steering bounds. Equality and
/// `Debug` formatting compare and display only [`Farkas::multipliers`] and [`Farkas::margin`].
/// Confirm validity against an engine's current state with [`crate::engine::Engine::confirm`] or
/// re-prove it with [`crate::engine::Engine::verify`].
#[must_use]
#[derive(Clone)]
pub struct Farkas {
    multipliers: Vec<(row::Id, bound::Multiplier)>,
    margin: value::Value,
    binding: Binding,
}

impl Farkas {
    pub(crate) fn new(
        multipliers: Vec<(row::Id, bound::Multiplier)>,
        margin: value::Value,
        binding: Binding,
    ) -> Farkas {
        Farkas {
            multipliers,
            margin,
            binding,
        }
    }

    /// Returns the non-zero dyadic row multipliers `(row, multiplier)` forming the dual ray.
    pub fn multipliers(&self) -> &[(row::Id, bound::Multiplier)] {
        &self.multipliers
    }

    /// Returns the strictly positive exact contradiction margin proved by [`Farkas::multipliers`].
    pub fn margin(&self) -> value::Value {
        self.margin
    }

    /// Returns the state [`Binding`] (boxes and row set) against which this certificate
    /// was proved.
    pub fn binding(&self) -> Binding {
        self.binding
    }
}

impl fmt::Debug for Farkas {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Farkas")
            .field("multipliers", &self.multipliers)
            .field("margin", &self.margin)
            .finish()
    }
}

impl PartialEq for Farkas {
    fn eq(&self, other: &Farkas) -> bool {
        (&self.multipliers, self.margin) == (&other.multipliers, other.margin)
    }
}

impl Eq for Farkas {}

/// Identifies the exact box state and row set against which a proof was verified.
///
/// Carried by every [`bound::Safe`], [`bound::Reduced`], [`Farkas`],
/// [`bound::deferred::Deferred`], and multiplier list. Pass to
/// [`crate::engine::Engine::confirm`] to verify that the engine still stands at the same boxes
/// and row set.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Binding {
    mark: trail::Mark,
    version: row::Version,
}

impl Binding {
    pub(crate) fn new(mark: trail::Mark, version: row::Version) -> Binding {
        Binding { mark, version }
    }

    /// Returns the trail [`trail::Mark`] active when the proof was verified.
    pub fn mark(&self) -> trail::Mark {
        self.mark
    }

    /// Returns the row-set [`row::Version`] active when the proof was verified.
    pub fn version(&self) -> row::Version {
        self.version
    }
}

/// Errors returned by [`crate::engine::Engine::confirm`] and [`crate::engine::Engine::verify`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfirmationError {
    /// The engine's current trail position or row-set version no longer matches the proof's
    /// [`Binding`].
    #[error("the proof names boxes or rows this engine no longer stands at; using it is a bug")]
    Stale,
    /// An internal engine invariant failed while re-verifying the proof.
    #[error(transparent)]
    Invariant(#[from] engine::InvariantError),
}
