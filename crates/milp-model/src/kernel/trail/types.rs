//! Domain literal, column box, reason, and entry value types for [`super::Trail`].

use thiserror::Error;

use milp_core::domain;
use milp_core::problem::{column, constraint, objective};

use crate::kernel::model;

/// Errors raised when applying or rolling back [`super::Trail`] domain updates.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum TrailError {
    /// Column index lay outside the trail's column array.
    #[error("column slot {column_slot} is outside trail bounds ({num_cols})")]
    InvalidColumn {
        /// Out-of-bounds column slot.
        column_slot: usize,
        /// Number of columns tracked by the trail.
        num_cols: usize,
    },
    /// Trail contained no matching decision checkpoint for undo.
    #[error("attempted decision undo at root depth")]
    AtRootDepth,
}

/// Dense learned conflict-clause identifier stored in [`crate::kernel::conflict::ConflictStore`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClauseId(u32);

impl ClauseId {
    /// Wraps a dense clause identifier.
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw integer clause identifier.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Converts the identifier to `usize` safely.
    #[must_use]
    pub fn as_usize(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

/// Bound literal representing `column >= value` (`Lower`) or `column <= value` (`Upper`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Literal {
    /// Target column.
    pub column: column::Id,
    /// Bound side.
    pub side: domain::Side,
    /// Bound threshold.
    pub value: i64,
}

impl Literal {
    /// Constructs a bound literal.
    #[must_use]
    pub const fn new(column: column::Id, side: domain::Side, value: i64) -> Self {
        Self {
            column,
            side,
            value,
        }
    }

    /// Constructs `column >= value`.
    #[must_use]
    pub const fn lower(column: column::Id, value: i64) -> Self {
        Self::new(column, domain::Side::Lower, value)
    }

    /// Constructs `column <= value`.
    #[must_use]
    pub const fn upper(column: column::Id, value: i64) -> Self {
        Self::new(column, domain::Side::Upper, value)
    }

    /// Constructs the binary literal forcing `column == active_on`.
    #[must_use]
    pub const fn from_indicator(column: column::Id, active_on: constraint::ActiveOn) -> Self {
        match active_on {
            constraint::ActiveOn::Zero => Self::upper(column, 0),
            constraint::ActiveOn::One => Self::lower(column, 1),
        }
    }

    /// Negates an integer literal (`x >= v` <-> `x <= v - 1`, or vice versa).
    /// Returns `None` if integer negation overflows `i64` or if the column is continuous.
    #[must_use]
    pub fn negated_integer(self, cols: &[model::ColumnSpec]) -> Option<Self> {
        let spec = cols.get(self.column.slot())?;
        if spec.integrality != column::Integrality::Integer {
            return None;
        }

        match self.side {
            domain::Side::Lower => self
                .value
                .checked_sub(1)
                .map(|v| Self::upper(self.column, v)),
            domain::Side::Upper => self
                .value
                .checked_add(1)
                .map(|v| Self::lower(self.column, v)),
        }
    }

    /// Returns `true` iff every value allowed by `cbox` already satisfies this literal.
    #[must_use]
    pub fn holds_in(self, cbox: ColBox) -> bool {
        match self.side {
            domain::Side::Lower => match cbox.lower {
                domain::Endpoint::Finite(lo) => lo >= self.value,
                domain::Endpoint::Free => false,
            },
            domain::Side::Upper => match cbox.upper {
                domain::Endpoint::Finite(hi) => hi <= self.value,
                domain::Endpoint::Free => false,
            },
        }
    }

    /// Returns `true` iff every value allowed by `cbox` violates this literal.
    #[must_use]
    pub fn falsified_by(self, cbox: ColBox) -> bool {
        match self.side {
            domain::Side::Lower => match cbox.upper {
                domain::Endpoint::Finite(hi) => hi < self.value,
                domain::Endpoint::Free => false,
            },
            domain::Side::Upper => match cbox.lower {
                domain::Endpoint::Finite(lo) => lo > self.value,
                domain::Endpoint::Free => false,
            },
        }
    }
}

/// Active lower/upper interval for a column inside [`super::Trail`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColBox {
    /// Active lower endpoint.
    pub lower: domain::Endpoint,
    /// Active upper endpoint.
    pub upper: domain::Endpoint,
    /// Column integrality.
    pub integrality: column::Integrality,
}

impl ColBox {
    /// Creates a [`ColBox`] from a kernel [`model::ColumnSpec`].
    #[must_use]
    pub const fn from_spec(spec: model::ColumnSpec) -> Self {
        Self {
            lower: spec.lower,
            upper: spec.upper,
            integrality: spec.integrality,
        }
    }

    /// Returns `true` when finite `lower > upper`.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        match (self.lower, self.upper) {
            (domain::Endpoint::Finite(lo), domain::Endpoint::Finite(hi)) => lo > hi,
            _ => false,
        }
    }

    /// Returns `Some(val)` iff the column is fixed to `val`.
    #[must_use]
    pub const fn fixed_value(self) -> Option<i64> {
        match (self.lower, self.upper) {
            (domain::Endpoint::Finite(lo), domain::Endpoint::Finite(hi)) if lo == hi => Some(lo),
            _ => None,
        }
    }

    /// Tightens `side` to `value` without mutating self when unchanged.
    #[must_use]
    pub fn tighten(self, side: domain::Side, value: i64) -> TightenBoxOutcome {
        // A value past `BOUND_LIMIT` never becomes a finite endpoint: it can only cross the
        // finite opposite side, and otherwise dropping it is a valid relaxation.
        if !domain::Bounds::admits(i128::from(value)) {
            let crosses = match (side, self.upper, self.lower) {
                (domain::Side::Lower, domain::Endpoint::Finite(hi), _) => value > hi,
                (domain::Side::Upper, _, domain::Endpoint::Finite(lo)) => value < lo,
                _ => false,
            };
            return if crosses {
                TightenBoxOutcome::Conflict
            } else {
                TightenBoxOutcome::Unchanged
            };
        }
        let mut next = self;
        let previous = match side {
            domain::Side::Lower => self.lower,
            domain::Side::Upper => self.upper,
        };
        let changed = match side {
            domain::Side::Lower => match self.lower {
                domain::Endpoint::Finite(cur) if value <= cur => false,
                _ => {
                    next.lower = domain::Endpoint::Finite(value);
                    true
                }
            },
            domain::Side::Upper => match self.upper {
                domain::Endpoint::Finite(cur) if value >= cur => false,
                _ => {
                    next.upper = domain::Endpoint::Finite(value);
                    true
                }
            },
        };

        if next.is_empty() {
            return TightenBoxOutcome::Conflict;
        }
        if !changed {
            return TightenBoxOutcome::Unchanged;
        }

        TightenBoxOutcome::Tightened { next, previous }
    }
}

/// Immediate effect of trying to tighten a single [`ColBox`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TightenBoxOutcome {
    /// Bound was already at least as strong.
    Unchanged,
    /// Bound tightened cleanly to `next`.
    Tightened {
        /// Tightened box.
        next: ColBox,
        /// Replaced endpoint before tightening.
        previous: domain::Endpoint,
    },
    /// Resulting lower endpoint exceeded upper endpoint.
    Conflict,
}

/// Immediate effect of applying a literal to [`super::Trail`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TightenOutcome {
    /// Bound did not strengthen.
    Unchanged,
    /// Bound strengthened and was recorded on the undo stack.
    Tightened,
    /// Domain became empty (`lower > upper`).
    Conflict,
}

/// Cause recorded alongside every [`super::Trail`] bound update.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrailReason {
    /// Root problem bound.
    Root,
    /// Branching decision.
    Decision,
    /// Implied by an active constraint row, indicator, or cardinality set.
    Constraint {
        /// Propagating constraint identifier.
        id: constraint::Id,
    },
    /// Unit or asserting learned conflict clause.
    Clause {
        /// Propagating clause identifier.
        id: ClauseId,
    },
    /// Binary implication edge from trigger column.
    Implication {
        /// Trigger column identifier.
        trigger: column::Id,
    },
    /// Implied by an active binary clique without a direct constraint identifier.
    Clique {
        /// Clique index in [`crate::kernel::structure::CliqueTable`].
        index: usize,
    },
    /// Exact lexicographic objective-cutoff tightening.
    ObjectiveCutoff {
        /// Level identifier.
        level: objective::LevelId,
    },
    /// Node-local symmetry-breaking domain tightening (never globally explainable).
    Symmetry,
}

/// Single reversible domain tightening recorded on [`super::Trail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrailEntry {
    /// Modified column.
    pub column: column::Id,
    /// Modified side.
    pub side: domain::Side,
    /// Endpoint prior to tightening (used by `rollback_to`).
    pub previous: domain::Endpoint,
    /// Endpoint value applied.
    pub applied: i64,
    /// Decision depth when recorded.
    pub depth: u32,
    /// Reason explaining this tightening.
    pub reason: TrailReason,
}
