//! Reversible integer/continuous column domain trail, literals, and `O(1)`
//! premise metadata for propagation and conflict resolution.

use std::collections::BTreeMap;

use thiserror::Error;

use milp_core::domain;
use milp_core::problem::{column, constraint, objective};

use crate::kernel::model;

/// Errors raised when applying or rolling back [`Trail`] domain updates.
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
#[non_exhaustive]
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

/// Active lower/upper interval for a column inside [`Trail`].
#[non_exhaustive]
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
#[non_exhaustive]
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

/// Immediate effect of applying a literal to [`Trail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TightenOutcome {
    /// Bound did not strengthen.
    Unchanged,
    /// Bound strengthened and was recorded on the undo stack.
    Tightened,
    /// Domain became empty (`lower > upper`).
    Conflict,
}

/// Cause recorded alongside every [`Trail`] bound update.
#[non_exhaustive]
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
    /// Exact lexicographic objective-cutoff tightening.
    ObjectiveCutoff {
        /// Level identifier.
        level: objective::LevelId,
    },
}

/// Single reversible domain tightening recorded on [`Trail`].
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

/// Checkpoint restoring [`Trail`] back to an earlier decision state.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrailMark {
    len: usize,
    depth: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SideMeta {
    depth: u32,
    reason: TrailReason,
    previous_depth: u32,
    previous_reason: TrailReason,
}

impl Default for SideMeta {
    fn default() -> Self {
        Self {
            depth: 0,
            reason: TrailReason::Root,
            previous_depth: 0,
            previous_reason: TrailReason::Root,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ColMeta {
    lower: SideMeta,
    upper: SideMeta,
}

/// Reversible column bound trail with `O(1)` decision-depth and reason queries.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trail {
    boxes: Vec<ColBox>,
    entries: Vec<TrailEntry>,
    meta_history: Vec<(usize, domain::Side, u32, TrailReason)>,
    meta: Vec<ColMeta>,
    decision_marks: Vec<TrailMark>,
    depth: u32,
}

impl Trail {
    /// Builds a root-level trail initialized from [`model::Model`].
    #[must_use]
    pub fn from_model(km: &model::Model) -> Self {
        let boxes = km
            .columns()
            .iter()
            .copied()
            .map(ColBox::from_spec)
            .collect::<Vec<_>>();
        let n = boxes.len();

        Self {
            boxes,
            entries: Vec::new(),
            meta_history: Vec::new(),
            meta: vec![ColMeta::default(); n],
            decision_marks: Vec::new(),
            depth: 0,
        }
    }

    /// Current decision level depth (`0` at root).
    #[must_use]
    pub const fn depth(&self) -> u32 {
        self.depth
    }

    /// Number of columns tracked.
    #[must_use]
    pub fn num_cols(&self) -> usize {
        self.boxes.len()
    }

    /// Number of bound tightenings currently on the stack.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when zero tightenings are recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Active column intervals slice.
    #[must_use]
    pub fn boxes(&self) -> &[ColBox] {
        &self.boxes
    }

    /// Active interval for `column`.
    #[must_use]
    pub fn box_of(&self, column: column::Id) -> Option<ColBox> {
        self.boxes.get(column.slot()).copied()
    }

    /// Ordered trail history from root up to current depth.
    #[must_use]
    pub fn entries(&self) -> &[TrailEntry] {
        &self.entries
    }

    /// Creates a rollback checkpoint at the current depth and trail offset.
    #[must_use]
    pub fn mark(&self) -> TrailMark {
        TrailMark {
            len: self.entries.len(),
            depth: self.depth,
        }
    }

    /// Opens a new decision level and applies `literal` with [`TrailReason::Decision`].
    pub fn push_decision(&mut self, literal: Literal) -> Result<TightenOutcome, TrailError> {
        self.decision_marks.push(self.mark());
        self.depth = self.depth.saturating_add(1);

        self.propagate(literal, TrailReason::Decision)
    }

    /// Applies an implied bound literal with `reason` at the current depth.
    pub fn propagate(
        &mut self,
        literal: Literal,
        reason: TrailReason,
    ) -> Result<TightenOutcome, TrailError> {
        let slot = literal.column.slot();
        let num_cols = self.boxes.len();
        let Some(&cbox) = self.boxes.get(slot) else {
            return Err(TrailError::InvalidColumn {
                column_slot: slot,
                num_cols,
            });
        };

        match cbox.tighten(literal.side, literal.value) {
            TightenBoxOutcome::Unchanged => Ok(TightenOutcome::Unchanged),
            TightenBoxOutcome::Conflict => Ok(TightenOutcome::Conflict),
            TightenBoxOutcome::Tightened { next, previous } => {
                if let Some(cell) = self.boxes.get_mut(slot) {
                    *cell = next;
                }
                let (prev_depth, prev_reason) = if let Some(cm) = self.meta.get_mut(slot) {
                    let sm = match literal.side {
                        domain::Side::Lower => &mut cm.lower,
                        domain::Side::Upper => &mut cm.upper,
                    };
                    let old_d = sm.depth;
                    let old_r = sm.reason;
                    sm.previous_depth = old_d;
                    sm.previous_reason = old_r;
                    sm.depth = self.depth;
                    sm.reason = reason;
                    (old_d, old_r)
                } else {
                    (0, TrailReason::Root)
                };
                self.meta_history
                    .push((slot, literal.side, prev_depth, prev_reason));
                self.entries.push(TrailEntry {
                    column: literal.column,
                    side: literal.side,
                    previous,
                    applied: literal.value,
                    depth: self.depth,
                    reason,
                });

                Ok(TightenOutcome::Tightened)
            }
        }
    }

    /// Rolls back all bound changes after `mark`, restoring exact endpoints and depth.
    pub fn rollback_to(&mut self, mark: TrailMark) {
        while self.entries.len() > mark.len {
            let Some(entry) = self.entries.pop() else {
                break;
            };
            let slot = entry.column.slot();
            if let Some(cbox) = self.boxes.get_mut(slot) {
                match entry.side {
                    domain::Side::Lower => cbox.lower = entry.previous,
                    domain::Side::Upper => cbox.upper = entry.previous,
                }
            }
            if let Some((_, _, old_depth, old_reason)) = self.meta_history.pop()
                && let Some(cm) = self.meta.get_mut(slot)
            {
                let sm = match entry.side {
                    domain::Side::Lower => &mut cm.lower,
                    domain::Side::Upper => &mut cm.upper,
                };
                sm.depth = old_depth;
                sm.reason = old_reason;
            }
        }
        while self
            .decision_marks
            .last()
            .is_some_and(|dm| dm.len >= mark.len && dm.depth >= mark.depth)
        {
            let _ = self.decision_marks.pop();
        }
        self.depth = mark.depth;
    }

    /// Undoes the latest decision level back to the previous decision checkpoint.
    pub fn undo_decision(&mut self) -> Result<(), TrailError> {
        let mark = self.decision_marks.pop().ok_or(TrailError::AtRootDepth)?;
        self.rollback_to(mark);

        Ok(())
    }

    /// Decision depth at which `(column, side)` first reached at least `threshold`.
    #[must_use]
    pub fn premise_depth(&self, column: column::Id, side: domain::Side, threshold: i64) -> u32 {
        let Some(cm) = self.meta.get(column.slot()) else {
            return 0;
        };
        let side_depth = match side {
            domain::Side::Lower => cm.lower.depth,
            domain::Side::Upper => cm.upper.depth,
        };
        if side_depth == 0 {
            return 0;
        }
        let satisfied_by_value = |v: i64| match side {
            domain::Side::Lower => v >= threshold,
            domain::Side::Upper => v <= threshold,
        };
        let satisfied_by_ep = |ep: domain::Endpoint| ep.finite().is_some_and(satisfied_by_value);

        let mut matching = self
            .entries
            .iter()
            .filter(|e| e.column == column && e.side == side);
        let Some(first) = matching.next() else {
            return side_depth;
        };
        if satisfied_by_ep(first.previous) {
            return 0;
        }
        if satisfied_by_value(first.applied) {
            return first.depth;
        }
        for entry in matching {
            if satisfied_by_value(entry.applied) {
                return entry.depth;
            }
        }

        side_depth
    }

    /// Decision depth at which the active trail box first strictly falsified `lit`
    /// (`upper < value` for `Lower`, `lower > value` for `Upper`).
    #[must_use]
    pub fn falsified_depth(&self, lit: Literal) -> u32 {
        let opp_side = lit.side.other();
        let Some(cm) = self.meta.get(lit.column.slot()) else {
            return 0;
        };
        let side_depth = match opp_side {
            domain::Side::Lower => cm.lower.depth,
            domain::Side::Upper => cm.upper.depth,
        };
        if side_depth == 0 {
            return 0;
        }
        let falsified_by_value = |v: i64| match lit.side {
            domain::Side::Lower => v < lit.value,
            domain::Side::Upper => v > lit.value,
        };
        let falsified_by_ep = |ep: domain::Endpoint| ep.finite().is_some_and(falsified_by_value);

        let mut matching = self
            .entries
            .iter()
            .filter(|e| e.column == lit.column && e.side == opp_side);
        let Some(first) = matching.next() else {
            return side_depth;
        };
        if falsified_by_ep(first.previous) {
            return 0;
        }
        if falsified_by_value(first.applied) {
            return first.depth;
        }
        for entry in matching {
            if falsified_by_value(entry.applied) {
                return entry.depth;
            }
        }

        side_depth
    }

    /// Current explaining [`TrailReason`] for `(column, side)`.
    #[must_use]
    pub fn current_reason(&self, column: column::Id, side: domain::Side) -> TrailReason {
        let Some(cm) = self.meta.get(column.slot()) else {
            return TrailReason::Root;
        };
        match side {
            domain::Side::Lower => cm.lower.reason,
            domain::Side::Upper => cm.upper.reason,
        }
    }
}

/// Deduplicates a disjunction of integer bound literals keeping the weakest
/// threshold per `(column, side)` so the resulting clause stays maximally strong.
#[must_use]
pub fn normalize_disjunction(lits: &[Literal]) -> Vec<Literal> {
    let mut best: BTreeMap<(column::Id, domain::Side), i64> = BTreeMap::new();
    for &lit in lits {
        best.entry((lit.column, lit.side))
            .and_modify(|cur| match lit.side {
                // `x >= a OR x >= b` weakens to `x >= min(a, b)`.
                domain::Side::Lower => *cur = (*cur).min(lit.value),
                // `x <= a OR x <= b` weakens to `x <= max(a, b)`.
                domain::Side::Upper => *cur = (*cur).max(lit.value),
            })
            .or_insert(lit.value);
    }

    best.into_iter()
        .map(|((column, side), value)| Literal::new(column, side, value))
        .collect()
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, objective};

    use crate::kernel::{model, trail};

    #[test]
    fn trail_push_propagate_and_rollback_restores_exact_state() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 10).unwrap();
        let x1 = mb.add_integer(0, 10).unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let mut tr = trail::Trail::from_model(&km);
        let root = tr.mark();
        assert_eq!(tr.depth(), 0);

        assert_eq!(
            tr.push_decision(trail::Literal::lower(x0, 4)).unwrap(),
            trail::TightenOutcome::Tightened
        );
        assert_eq!(tr.depth(), 1);
        assert_eq!(tr.premise_depth(x0, domain::Side::Lower, 4), 1);
        assert_eq!(
            tr.propagate(
                trail::Literal::upper(x1, 3),
                trail::TrailReason::Implication { trigger: x0 },
            )
            .unwrap(),
            trail::TightenOutcome::Tightened
        );
        assert_eq!(tr.premise_depth(x1, domain::Side::Upper, 3), 1);

        // Deeper tightenings report the earliest depth reaching each threshold.
        assert_eq!(
            tr.push_decision(trail::Literal::lower(x0, 7)).unwrap(),
            trail::TightenOutcome::Tightened
        );
        assert_eq!(tr.premise_depth(x0, domain::Side::Lower, 0), 0);
        assert_eq!(tr.premise_depth(x0, domain::Side::Lower, 4), 1);
        assert_eq!(tr.premise_depth(x0, domain::Side::Lower, 6), 2);
        assert_eq!(tr.premise_depth(x0, domain::Side::Lower, 7), 2);

        // Contradictory bound returns Conflict without mutating x1.
        assert_eq!(
            tr.propagate(trail::Literal::lower(x1, 4), trail::TrailReason::Decision)
                .unwrap(),
            trail::TightenOutcome::Conflict
        );

        tr.rollback_to(root);
        assert_eq!(tr.depth(), 0);
        assert!(tr.is_empty());
        assert_eq!(tr.box_of(x0).unwrap().lower, domain::Endpoint::Finite(0));
        assert_eq!(tr.box_of(x1).unwrap().upper, domain::Endpoint::Finite(10));
    }

    #[test]
    fn normalize_disjunction_keeps_weakest_per_side() {
        let c0 = milp_core::problem::column::Id::new(0);
        let out = trail::normalize_disjunction(&[
            trail::Literal::lower(c0, 5),
            trail::Literal::lower(c0, 2),
            trail::Literal::upper(c0, 8),
            trail::Literal::upper(c0, 4),
        ]);
        assert_eq!(
            out,
            vec![trail::Literal::lower(c0, 2), trail::Literal::upper(c0, 8)]
        );
    }
}
