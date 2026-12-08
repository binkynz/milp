//! Undoable domain bound trail and normalized bound disjunction literals.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::model::{column, problem, row};
use milp_core::space::validity;

/// Opaque identifier of a learned clause inside [`crate::node::conflict::ConflictClauseStore`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClauseId(u32);

impl ClauseId {
    /// Creates a clause identifier from its raw `u32` slot.
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw `u32` identifier.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Exact justification for a bound tightening recorded on [`DomainTrail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrailReason {
    /// Initial problem or level-entry bound.
    Root,
    /// Branching decision at the current tree depth.
    Branch,
    /// Single-row exact activity propagation from problem `row`.
    Propagation {
        /// Propagating problem row.
        row: row::Id,
    },
    /// Unit or 2-watched-literal propagation from learned clause `id`.
    Clause {
        /// Propagating conflict clause.
        id: ClauseId,
    },
    /// Active-level objective cutoff propagation `c^T x <= cutoff`.
    ObjectiveCutoff,
    /// Reduced-cost fixing valid under active level cutoff.
    ReducedCost,
    /// Globally valid fixing imported from shared state.
    GlobalFixing,
    /// Strong-branching single-side closure fixing.
    StrongProbe,
    /// Dynamic orbital symmetry deduction conditioned on the active branching stabilizer.
    Symmetry,
    /// Static canonical lexicographic or orbitopal symmetry-breaking order deduction.
    Order,
}

/// Origin classification of a column bound side inside [`DomainTrail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BoundOrigin {
    /// Exact finite bound derived from the problem or deterministic propagation/branching.
    #[default]
    Exact,
    /// Power-of-two steering bound standing in for an unbounded (`Free`) endpoint.
    Steered,
}

/// Exact-vs-steered origin state for the `(lower, upper)` endpoints of a column.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BoxOrigin {
    /// Origin of the lower bound.
    pub lower: BoundOrigin,
    /// Origin of the upper bound.
    pub upper: BoundOrigin,
}

impl BoxOrigin {
    /// Creates a [`BoxOrigin`] pair `(lower, upper)`.
    #[must_use]
    pub const fn new(lower: BoundOrigin, upper: BoundOrigin) -> Self {
        Self { lower, upper }
    }

    /// Exact finite origin on both lower and upper sides.
    pub const EXACT: Self = Self {
        lower: BoundOrigin::Exact,
        upper: BoundOrigin::Exact,
    };

    /// Steered origin on both lower and upper sides.
    pub const STEERED: Self = Self {
        lower: BoundOrigin::Steered,
        upper: BoundOrigin::Steered,
    };
}

/// One reversible bound tightening entry on [`DomainTrail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrailEntry {
    /// Target column identifier.
    pub column: column::Id,
    /// Side tightened (`Lower` or `Upper`).
    pub side: domain::Side,
    /// Previous column bounds before tightening.
    pub previous: domain::Bounds,
    /// Previous exact-vs-steered origin flags before tightening.
    pub previous_origin: BoxOrigin,
    /// New bound value on `side`.
    pub new_value: i64,
    /// Decision depth (`0` at root).
    pub depth: u32,
    /// Exact justification for this tightening.
    pub reason: TrailReason,
    /// Validity scope inherited by any clause resolving through this entry.
    pub validity: validity::Validity,
}

impl TrailEntry {
    /// Creates a [`TrailEntry`] recording one reversible bound tightening.
    #[must_use]
    pub const fn new(
        column: column::Id,
        side: domain::Side,
        previous: domain::Bounds,
        new_value: i64,
        depth: u32,
        reason: TrailReason,
        validity: validity::Validity,
    ) -> Self {
        Self {
            column,
            side,
            previous,
            previous_origin: BoxOrigin::new(BoundOrigin::Steered, BoundOrigin::Steered),
            new_value,
            depth,
            reason,
            validity,
        }
    }

    /// Sets the [`BoxOrigin`] recorded prior to this tightening.
    #[must_use]
    pub const fn with_previous_origin(mut self, previous_origin: BoxOrigin) -> Self {
        self.previous_origin = previous_origin;

        self
    }
}

/// Reversible checkpoint on [`DomainTrail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrailMark {
    len: usize,
}

/// Outcome of attempting to tighten a column bound on [`DomainTrail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TightenOutcome {
    /// Bound was strictly tightened.
    Tightened,
    /// Bound was already at least as tight.
    Unchanged,
    /// Tightening crossed the opposite bound, producing an empty domain.
    Empty,
}

/// Reversible worker-local domain trail with exact [`TrailReason`] justifications.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainTrail {
    boxes: Vec<domain::Bounds>,
    origins: Vec<BoxOrigin>,
    entries: Vec<TrailEntry>,
}

impl DomainTrail {
    /// Initializes a domain trail from `problem`'s column domains (steered if free).
    #[must_use]
    pub fn from_problem(problem: &problem::MipProblem) -> Self {
        let mut boxes = Vec::with_capacity(problem.columns().len());
        let mut origins = Vec::with_capacity(problem.columns().len());
        for (_, col) in problem.columns().iter() {
            let (lo, lo_orig) = match col.lower() {
                column::Side::Finite(v) => (domain::Endpoint::Finite(v), BoundOrigin::Exact),
                column::Side::Free => (domain::Endpoint::Free, BoundOrigin::Steered),
            };
            let (hi, hi_orig) = match col.upper() {
                column::Side::Finite(v) => (domain::Endpoint::Finite(v), BoundOrigin::Exact),
                column::Side::Free => (domain::Endpoint::Free, BoundOrigin::Steered),
            };
            boxes.push(domain::Bounds::steered(lo, hi).unwrap_or(domain::Bounds::ZERO));
            origins.push(BoxOrigin::new(lo_orig, hi_orig));
        }

        Self {
            boxes,
            origins,
            entries: Vec::new(),
        }
    }

    /// Initializes a domain trail directly from explicit column `boxes` (all marked exact).
    #[must_use]
    pub fn from_bounds(boxes: Vec<domain::Bounds>) -> Self {
        let origins = vec![BoxOrigin::EXACT; boxes.len()];
        Self {
            boxes,
            origins,
            entries: Vec::new(),
        }
    }

    /// Returns the number of tracked columns.
    #[must_use]
    pub fn num_columns(&self) -> usize {
        self.boxes.len()
    }

    /// Returns current active bounds for `col`.
    #[must_use]
    pub fn bounds(&self, col: column::Id) -> Option<domain::Bounds> {
        self.boxes.get(col.slot()).copied()
    }

    /// Returns exact-vs-steered origin flags for `col`.
    #[must_use]
    pub fn origin(&self, col: column::Id) -> Option<BoxOrigin> {
        self.origins.get(col.slot()).copied()
    }

    /// Returns `true` when `col`'s lower bound is exact (not a free-variable steering bound).
    #[must_use]
    pub fn is_lower_exact(&self, col: column::Id) -> bool {
        self.origins
            .get(col.slot())
            .is_some_and(|o| o.lower == BoundOrigin::Exact)
    }

    /// Returns `true` when `col`'s upper bound is exact (not a free-variable steering bound).
    #[must_use]
    pub fn is_upper_exact(&self, col: column::Id) -> bool {
        self.origins
            .get(col.slot())
            .is_some_and(|o| o.upper == BoundOrigin::Exact)
    }

    /// Returns all active column boxes as a slice.
    #[must_use]
    pub fn all_bounds(&self) -> &[domain::Bounds] {
        &self.boxes
    }

    /// Returns all recorded trail entries in chronological order.
    #[must_use]
    pub fn entries(&self) -> &[TrailEntry] {
        &self.entries
    }

    /// Captures a reversible checkpoint on the trail.
    #[must_use]
    pub fn mark(&self) -> TrailMark {
        TrailMark {
            len: self.entries.len(),
        }
    }

    /// Undoes all tightenings back to `mark`.
    pub fn undo(&mut self, mark: TrailMark) {
        while self.entries.len() > mark.len {
            if let Some(entry) = self.entries.pop() {
                if let Some(slot) = self.boxes.get_mut(entry.column.slot()) {
                    *slot = entry.previous;
                }
                if let Some(slot) = self.origins.get_mut(entry.column.slot()) {
                    *slot = entry.previous_origin;
                }
            }
        }
    }

    /// Tightens `col`'s `side` to `value`, recording `reason`, `depth`, and `validity`.
    pub fn tighten(
        &mut self,
        col: column::Id,
        side: domain::Side,
        value: i64,
        depth: u32,
        reason: TrailReason,
        validity_scope: validity::Validity,
    ) -> TightenOutcome {
        let Some(cur) = self.boxes.get(col.slot()).copied() else {
            return TightenOutcome::Unchanged;
        };
        let cur_origin = self
            .origins
            .get(col.slot())
            .copied()
            .unwrap_or(BoxOrigin::EXACT);
        let (new_lo, new_hi, next_origin) = match side {
            domain::Side::Lower => {
                if cur_origin.lower == BoundOrigin::Exact && value <= cur.lower() {
                    return TightenOutcome::Unchanged;
                }
                (
                    value.max(cur.lower()),
                    cur.upper(),
                    BoxOrigin::new(BoundOrigin::Exact, cur_origin.upper),
                )
            }
            domain::Side::Upper => {
                if cur_origin.upper == BoundOrigin::Exact && value >= cur.upper() {
                    return TightenOutcome::Unchanged;
                }
                (
                    cur.lower(),
                    value.min(cur.upper()),
                    BoxOrigin::new(cur_origin.lower, BoundOrigin::Exact),
                )
            }
        };
        if new_lo > new_hi {
            return TightenOutcome::Empty;
        }
        let Ok(next) = domain::Bounds::new(new_lo, new_hi) else {
            return TightenOutcome::Empty;
        };
        if let Some(slot) = self.boxes.get_mut(col.slot()) {
            *slot = next;
        }
        if let Some(slot) = self.origins.get_mut(col.slot()) {
            *slot = next_origin;
        }
        self.entries.push(
            TrailEntry::new(
                col,
                side,
                cur,
                match side {
                    domain::Side::Lower => new_lo,
                    domain::Side::Upper => new_hi,
                },
                depth,
                reason,
                validity_scope,
            )
            .with_previous_origin(cur_origin),
        );

        TightenOutcome::Tightened
    }
}

/// Atomic integer bound literal `x[column] >= value` or `x[column] <= value`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Literal {
    /// Target integer column.
    pub column: column::Id,
    /// Bound side (`Lower` for `>=`, `Upper` for `<=`).
    pub side: domain::Side,
    /// Exact integer threshold.
    pub value: i64,
}

impl Literal {
    /// Creates an integer bound literal.
    #[must_use]
    pub const fn new(column: column::Id, side: domain::Side, value: i64) -> Self {
        Self {
            column,
            side,
            value,
        }
    }

    /// Returns the logical negation of an integer bound literal (`x >= v` <-> `x <= v - 1`),
    /// returning `None` on `i64` overflow/underflow.
    ///
    /// Callers must ensure `self.column` is integer-valued; for continuous columns, use
    /// [`Self::negated_if_integer`].
    #[must_use]
    pub const fn negated(self) -> Option<Self> {
        match self.side {
            domain::Side::Lower => match self.value.checked_sub(1) {
                Some(v) => Some(Self::new(self.column, domain::Side::Upper, v)),
                None => None,
            },
            domain::Side::Upper => match self.value.checked_add(1) {
                Some(v) => Some(Self::new(self.column, domain::Side::Lower, v)),
                None => None,
            },
        }
    }

    /// Returns the logical negation of `self` only when `self.column` is integer-valued in
    /// `problem`, returning `None` for continuous columns or `i64` overflow/underflow.
    #[must_use]
    pub fn negated_if_integer(self, problem: &problem::MipProblem) -> Option<Self> {
        let is_int = problem
            .columns()
            .get(self.column)
            .is_some_and(|c| c.integrality() == column::Integrality::Integer);
        if !is_int {
            return None;
        }

        self.negated()
    }

    /// Evaluates this literal against `bounds` respecting exact vs steered side origins in `origin`.
    #[must_use]
    pub const fn evaluate(self, bounds: domain::Bounds, origin: BoxOrigin) -> LiteralState {
        match self.side {
            domain::Side::Lower => {
                if matches!(origin.lower, BoundOrigin::Exact) && bounds.lower() >= self.value {
                    LiteralState::Satisfied
                } else if matches!(origin.upper, BoundOrigin::Exact) && bounds.upper() < self.value
                {
                    LiteralState::Falsified
                } else {
                    LiteralState::Open
                }
            }
            domain::Side::Upper => {
                if matches!(origin.upper, BoundOrigin::Exact) && bounds.upper() <= self.value {
                    LiteralState::Satisfied
                } else if matches!(origin.lower, BoundOrigin::Exact) && bounds.lower() > self.value
                {
                    LiteralState::Falsified
                } else {
                    LiteralState::Open
                }
            }
        }
    }
}

/// Evaluation state of a [`Literal`] under current column bounds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LiteralState {
    /// Literal is already satisfied by current bounds.
    Satisfied,
    /// Literal is falsified by current bounds.
    Falsified,
    /// Literal remains undecided.
    Open,
}

/// Normalizes a disjunction of bound literals, merging duplicate `(column, side)` entries to the
/// weaker bound and returning `None` if tautological (`x <= hi || x >= lo` with `lo <= hi + 1`).
#[must_use]
pub fn normalize_disjunction(lits: Vec<Literal>) -> Option<Vec<Literal>> {
    let mut lowers: BTreeMap<column::Id, i64> = BTreeMap::new();
    let mut uppers: BTreeMap<column::Id, i64> = BTreeMap::new();

    for lit in lits {
        match lit.side {
            domain::Side::Lower => {
                lowers
                    .entry(lit.column)
                    .and_modify(|v| *v = (*v).min(lit.value))
                    .or_insert(lit.value);
            }
            domain::Side::Upper => {
                uppers
                    .entry(lit.column)
                    .and_modify(|v| *v = (*v).max(lit.value))
                    .or_insert(lit.value);
            }
        }
    }

    for (col, &lo) in &lowers {
        if let Some(&hi) = uppers.get(col)
            && i128::from(lo) <= i128::from(hi) + 1
        {
            return None;
        }
    }

    let mut out = Vec::with_capacity(lowers.len().saturating_add(uppers.len()));
    for (col, val) in lowers {
        out.push(Literal::new(col, domain::Side::Lower, val));
    }
    for (col, val) in uppers {
        out.push(Literal::new(col, domain::Side::Upper, val));
    }
    out.sort();

    Some(out)
}
