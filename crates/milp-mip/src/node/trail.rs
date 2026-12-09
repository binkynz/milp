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
    /// Generalized upper bound single-choice propagation pairing `row` and `clique_row`.
    GubPropagation {
        /// Linear GUB constraint row.
        row: row::Id,
        /// Optional backing clique row.
        clique_row: Option<row::Id>,
        /// Index into level [`milp_lp::structure::tables::GubLinks`].
        link_index: u32,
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

const NO_TRAIL_ENTRY: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SideTrailMeta {
    head: u32,
    depth: u32,
    reason: TrailReason,
    sym_taint: bool,
}

impl Default for SideTrailMeta {
    fn default() -> Self {
        Self {
            head: NO_TRAIL_ENTRY,
            depth: 0,
            reason: TrailReason::Root,
            sym_taint: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ColumnTrailMeta {
    lower: SideTrailMeta,
    upper: SideTrailMeta,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SymMinRecord {
    entry_idx: usize,
    min_depth: u32,
}

/// Reversible worker-local domain trail with exact [`TrailReason`] justifications and `O(1)`
/// column-indexed bound-origin metadata.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainTrail {
    boxes: Vec<domain::Bounds>,
    origins: Vec<BoxOrigin>,
    entries: Vec<TrailEntry>,
    prev_side_meta: Vec<SideTrailMeta>,
    col_meta: Vec<ColumnTrailMeta>,
    sym_min_depths: Vec<SymMinRecord>,
}

impl DomainTrail {
    /// Initializes a domain trail from `problem`'s column domains (steered if free).
    #[must_use]
    pub fn from_problem(problem: &problem::MipProblem) -> Self {
        let num_cols = problem.columns().len();
        let mut boxes = Vec::with_capacity(num_cols);
        let mut origins = Vec::with_capacity(num_cols);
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
            prev_side_meta: Vec::new(),
            col_meta: vec![ColumnTrailMeta::default(); num_cols],
            sym_min_depths: Vec::new(),
        }
    }

    /// Initializes a domain trail directly from explicit column `boxes` (all marked exact).
    #[must_use]
    pub fn from_bounds(boxes: Vec<domain::Bounds>) -> Self {
        let num_cols = boxes.len();
        let origins = vec![BoxOrigin::EXACT; num_cols];
        Self {
            boxes,
            origins,
            entries: Vec::new(),
            prev_side_meta: Vec::new(),
            col_meta: vec![ColumnTrailMeta::default(); num_cols],
            sym_min_depths: Vec::new(),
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

    /// Returns all exact-vs-steered origin pairs as a slice indexed by column slot.
    #[must_use]
    pub fn all_origins(&self) -> &[BoxOrigin] {
        &self.origins
    }

    /// Returns the decision depth of the latest lower-bound tightening on `col` (`0` if root).
    #[must_use]
    pub fn lower_depth(&self, col: column::Id) -> u32 {
        self.col_meta.get(col.slot()).map_or(0, |m| m.lower.depth)
    }

    /// Returns the [`TrailReason`] of the latest lower-bound tightening on `col` (`Root` if none).
    #[must_use]
    pub fn lower_reason(&self, col: column::Id) -> TrailReason {
        self.col_meta
            .get(col.slot())
            .map_or(TrailReason::Root, |m| m.lower.reason)
    }

    /// Returns the decision depth of the latest upper-bound tightening on `col` (`0` if root).
    #[must_use]
    pub fn upper_depth(&self, col: column::Id) -> u32 {
        self.col_meta.get(col.slot()).map_or(0, |m| m.upper.depth)
    }

    /// Returns the [`TrailReason`] of the latest upper-bound tightening on `col` (`Root` if none).
    #[must_use]
    pub fn upper_reason(&self, col: column::Id) -> TrailReason {
        self.col_meta
            .get(col.slot())
            .map_or(TrailReason::Root, |m| m.upper.reason)
    }

    /// Returns the earliest decision depth on the trail at which a symmetry or order deduction
    /// occurred, or `None` if no symmetry deduction is active.
    #[must_use]
    pub fn earliest_symmetry_depth(&self) -> Option<u32> {
        self.sym_min_depths.last().map(|rec| rec.min_depth)
    }

    /// Returns `true` when `col`'s active bound on `side` was deduced by symmetry or depends on
    /// propagations at or below the earliest symmetry decision depth.
    #[must_use]
    pub fn is_side_tainted(&self, col: column::Id, side: domain::Side) -> bool {
        let Some(meta) = self.col_meta.get(col.slot()) else {
            return false;
        };
        let side_meta = match side {
            domain::Side::Lower => meta.lower,
            domain::Side::Upper => meta.upper,
        };
        if side_meta.head == NO_TRAIL_ENTRY {
            return false;
        }
        if side_meta.sym_taint {
            return true;
        }
        self.earliest_symmetry_depth().is_some_and(|sym_d| {
            side_meta.depth >= sym_d
                && !matches!(
                    side_meta.reason,
                    TrailReason::Root | TrailReason::Branch | TrailReason::GlobalFixing
                )
        })
    }

    /// Returns `true` when either bound side of `col` is tainted by symmetry.
    #[must_use]
    pub fn is_sym_tainted(&self, col: column::Id) -> bool {
        self.is_side_tainted(col, domain::Side::Lower)
            || self.is_side_tainted(col, domain::Side::Upper)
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
            let Some(entry) = self.entries.pop() else {
                break;
            };
            let prev_meta = self.prev_side_meta.pop().unwrap_or_default();
            if let Some(slot) = self.boxes.get_mut(entry.column.slot()) {
                *slot = entry.previous;
            }
            if let Some(slot) = self.origins.get_mut(entry.column.slot()) {
                *slot = entry.previous_origin;
            }
            if let Some(meta) = self.col_meta.get_mut(entry.column.slot()) {
                let side_meta = match entry.side {
                    domain::Side::Lower => &mut meta.lower,
                    domain::Side::Upper => &mut meta.upper,
                };
                *side_meta = prev_meta;
                if prev_meta.head == NO_TRAIL_ENTRY {
                    debug_assert_eq!(side_meta.depth, 0);
                    debug_assert_eq!(side_meta.reason, TrailReason::Root);
                    debug_assert!(!side_meta.sym_taint);
                } else if let Some(prev_entry) = self.entries.get(prev_meta.head as usize) {
                    debug_assert_eq!(side_meta.depth, prev_entry.depth);
                    debug_assert_eq!(side_meta.reason, prev_entry.reason);
                }
            }
        }
        while self
            .sym_min_depths
            .last()
            .is_some_and(|rec| rec.entry_idx >= self.entries.len())
        {
            self.sym_min_depths.pop();
        }
        debug_assert_eq!(self.entries.len(), self.prev_side_meta.len());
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
        let entry_idx = self.entries.len();
        let Ok(head_u32) = u32::try_from(entry_idx) else {
            return TightenOutcome::Unchanged;
        };
        if head_u32 == NO_TRAIL_ENTRY {
            return TightenOutcome::Unchanged;
        }
        if let Some(slot) = self.boxes.get_mut(col.slot()) {
            *slot = next;
        }
        if let Some(slot) = self.origins.get_mut(col.slot()) {
            *slot = next_origin;
        }
        if matches!(reason, TrailReason::Symmetry | TrailReason::Order) {
            let next_min = self
                .sym_min_depths
                .last()
                .map_or(depth, |rec| rec.min_depth.min(depth));
            self.sym_min_depths.push(SymMinRecord {
                entry_idx,
                min_depth: next_min,
            });
        }
        let sym_taint = is_sym_reason_or_depth(reason, depth, self.earliest_symmetry_depth());
        if let Some(meta) = self.col_meta.get_mut(col.slot()) {
            let side_meta = match side {
                domain::Side::Lower => &mut meta.lower,
                domain::Side::Upper => &mut meta.upper,
            };
            self.prev_side_meta.push(*side_meta);
            *side_meta = SideTrailMeta {
                head: head_u32,
                depth,
                reason,
                sym_taint,
            };
        } else {
            self.prev_side_meta.push(SideTrailMeta::default());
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
        debug_assert_eq!(self.entries.len(), self.prev_side_meta.len());

        TightenOutcome::Tightened
    }

    /// Returns the unique trail entry that first established `(col, side) >=/<= val` in `O(1)`
    /// expected time via the column-indexed per-side chain.
    pub(crate) fn establishing_entry(
        &self,
        col: column::Id,
        side: domain::Side,
        val: i64,
    ) -> Option<&TrailEntry> {
        let meta = self.col_meta.get(col.slot())?;
        let side_meta = match side {
            domain::Side::Lower => meta.lower,
            domain::Side::Upper => meta.upper,
        };
        let mut cur_head = side_meta.head;
        while cur_head != NO_TRAIL_ENTRY {
            let idx = cur_head as usize;
            let entry = self.entries.get(idx)?;
            if entry_establishes(entry, val) {
                return Some(entry);
            }
            let met_after = match entry.side {
                domain::Side::Lower => entry.new_value >= val,
                domain::Side::Upper => entry.new_value <= val,
            };
            if !met_after {
                return None;
            }
            cur_head = self
                .prev_side_meta
                .get(idx)
                .map_or(NO_TRAIL_ENTRY, |m| m.head);
        }

        None
    }

    /// Returns the decision depth at which `(col, side)` first achieved `val` (`0` if root).
    #[must_use]
    pub(crate) fn premise_depth(&self, col: column::Id, side: domain::Side, val: i64) -> u32 {
        self.establishing_entry(col, side, val)
            .map_or(0, |entry| entry.depth)
    }
}

pub(crate) const fn entry_establishes(entry: &TrailEntry, val: i64) -> bool {
    let met_before = match entry.side {
        domain::Side::Lower => {
            matches!(entry.previous_origin.lower, BoundOrigin::Exact)
                && entry.previous.lower() >= val
        }
        domain::Side::Upper => {
            matches!(entry.previous_origin.upper, BoundOrigin::Exact)
                && entry.previous.upper() <= val
        }
    };
    let met_after = match entry.side {
        domain::Side::Lower => entry.new_value >= val,
        domain::Side::Upper => entry.new_value <= val,
    };

    !met_before && met_after
}

pub(crate) const fn is_sym_reason_or_depth(
    reason: TrailReason,
    depth: u32,
    earliest_sym_depth: Option<u32>,
) -> bool {
    if matches!(reason, TrailReason::Symmetry | TrailReason::Order) {
        return true;
    }
    match earliest_sym_depth {
        Some(sym_d) => {
            depth >= sym_d
                && !matches!(
                    reason,
                    TrailReason::Root | TrailReason::Branch | TrailReason::GlobalFixing
                )
        }
        None => false,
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

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_core::domain;
    use milp_core::model::{column, row};
    use milp_core::space::{node as space_node, validity};

    use crate::node::trail;

    fn ref_earliest_sym_depth(entries: &[trail::TrailEntry]) -> Option<u32> {
        entries
            .iter()
            .filter(|e| {
                matches!(
                    e.reason,
                    trail::TrailReason::Symmetry | trail::TrailReason::Order
                )
            })
            .map(|e| e.depth)
            .min()
    }

    fn ref_latest_side(
        entries: &[trail::TrailEntry],
        col: column::Id,
        side: domain::Side,
        earliest_sym: Option<u32>,
    ) -> (u32, trail::TrailReason, bool) {
        match entries.iter().rfind(|e| e.column == col && e.side == side) {
            Some(e) => (
                e.depth,
                e.reason,
                trail::is_sym_reason_or_depth(e.reason, e.depth, earliest_sym),
            ),
            None => (0, trail::TrailReason::Root, false),
        }
    }

    fn ref_premise_depth(
        entries: &[trail::TrailEntry],
        col: column::Id,
        side: domain::Side,
        val: i64,
    ) -> u32 {
        entries
            .iter()
            .find(|e| e.column == col && e.side == side && trail::entry_establishes(e, val))
            .map_or(0, |e| e.depth)
    }

    fn assert_trail_meta_matches_reference(tr: &trail::DomainTrail) {
        let entries = tr.entries();
        let ref_sym = ref_earliest_sym_depth(entries);
        assert_eq!(tr.earliest_symmetry_depth(), ref_sym);

        for slot in 0..tr.num_columns() {
            let col = column::Id::new(u32::try_from(slot).unwrap());
            let (ld, lr, lt) = ref_latest_side(entries, col, domain::Side::Lower, ref_sym);
            let (ud, ur, ut) = ref_latest_side(entries, col, domain::Side::Upper, ref_sym);
            assert_eq!(tr.lower_depth(col), ld);
            assert_eq!(tr.lower_reason(col), lr);
            assert_eq!(tr.upper_depth(col), ud);
            assert_eq!(tr.upper_reason(col), ur);
            assert_eq!(tr.is_side_tainted(col, domain::Side::Lower), lt);
            assert_eq!(tr.is_side_tainted(col, domain::Side::Upper), ut);
            assert_eq!(tr.is_sym_tainted(col), lt || ut);

            if let Some(b) = tr.bounds(col) {
                for probe in [
                    b.lower().saturating_sub(1),
                    b.lower(),
                    (b.lower() + b.upper()) / 2,
                    b.upper(),
                    b.upper().saturating_add(1),
                ] {
                    assert_eq!(
                        tr.premise_depth(col, domain::Side::Lower, probe),
                        ref_premise_depth(entries, col, domain::Side::Lower, probe)
                    );
                    assert_eq!(
                        tr.premise_depth(col, domain::Side::Upper, probe),
                        ref_premise_depth(entries, col, domain::Side::Upper, probe)
                    );
                }
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum StepOp {
        Tighten {
            col: u32,
            upper: bool,
            val: i64,
            depth: u32,
            reason_kind: u8,
        },
        Mark,
        PopMark,
    }

    fn step_strategy() -> impl Strategy<Value = StepOp> {
        prop_oneof![
            4 => (0_u32..5, any::<bool>(), -10_i64..=10, 0_u32..=6, 0_u8..7).prop_map(
                |(col, upper, val, depth, reason_kind)| StepOp::Tighten {
                    col,
                    upper,
                    val,
                    depth,
                    reason_kind,
                },
            ),
            1 => Just(StepOp::Mark),
            1 => Just(StepOp::PopMark),
        ]
    }

    fn reason_from_tag(tag: u8) -> trail::TrailReason {
        match tag % 7 {
            0 => trail::TrailReason::Branch,
            1 => trail::TrailReason::Propagation {
                row: row::Id::new(1),
            },
            2 => trail::TrailReason::Clause {
                id: trail::ClauseId::new(2),
            },
            3 => trail::TrailReason::Symmetry,
            4 => trail::TrailReason::Order,
            5 => trail::TrailReason::GlobalFixing,
            _ => trail::TrailReason::StrongProbe,
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct ColRefMeta {
        lo_depth: u32,
        lo_reason: trail::TrailReason,
        hi_depth: u32,
        hi_reason: trail::TrailReason,
        sym: bool,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct RefStepSnapshot {
        bounds: Vec<domain::Bounds>,
        meta: Vec<ColRefMeta>,
    }

    proptest! {
        #[test]
        fn trail_metadata_matches_reference_across_pushes_and_backtracks(
            ops in prop::collection::vec(step_strategy(), 1..80)
        ) {
            let boxes = vec![domain::Bounds::new(-10, 10).unwrap(); 5];
            let mut tr = trail::DomainTrail::from_bounds(boxes);
            let mut marks: Vec<trail::TrailMark> = vec![tr.mark()];
            let mut snapshots: Vec<RefStepSnapshot> = Vec::new();

            let capture = |t: &trail::DomainTrail| {
                let meta = (0..t.num_columns())
                    .map(|s| {
                        let col = column::Id::new(u32::try_from(s).unwrap());
                        ColRefMeta {
                            lo_depth: t.lower_depth(col),
                            lo_reason: t.lower_reason(col),
                            hi_depth: t.upper_depth(col),
                            hi_reason: t.upper_reason(col),
                            sym: t.is_sym_tainted(col),
                        }
                    })
                    .collect();
                RefStepSnapshot {
                    bounds: t.all_bounds().to_vec(),
                    meta,
                }
            };
            snapshots.push(capture(&tr));

            for op in ops {
                match op {
                    StepOp::Tighten { col, upper, val, depth, reason_kind } => {
                        let side = if upper { domain::Side::Upper } else { domain::Side::Lower };
                        let _ = tr.tighten(
                            column::Id::new(col),
                            side,
                            val,
                            depth,
                            reason_from_tag(reason_kind),
                            validity::Validity::below(space_node::NodeId::new(0, 0)),
                        );
                    }
                    StepOp::Mark => {
                        marks.push(tr.mark());
                        snapshots.push(capture(&tr));
                    }
                    StepOp::PopMark => {
                        if marks.len() > 1 {
                            let mark = marks.pop().unwrap();
                            let expected = snapshots.pop().unwrap();
                            tr.undo(mark);
                            prop_assert_eq!(capture(&tr), expected);
                        }
                    }
                }
                assert_trail_meta_matches_reference(&tr);
            }

            // Backtrack all the way to root mark.
            let root_mark = marks.first().copied().unwrap();
            let root_snap = snapshots.first().cloned().unwrap();
            tr.undo(root_mark);
            prop_assert_eq!(capture(&tr), root_snap);
            assert_trail_meta_matches_reference(&tr);
            prop_assert_eq!(
                trail::TightenOutcome::Unchanged,
                tr.tighten(
                    column::Id::new(0),
                    domain::Side::Lower,
                    -10,
                    0,
                    trail::TrailReason::Root,
                    validity::Validity::below(space_node::NodeId::new(0, 0)),
                )
            );
        }
    }
}
