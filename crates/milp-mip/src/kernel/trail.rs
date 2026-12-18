//! Reversible integer/continuous column domain trail, literals, and `O(1)`
//! premise metadata for propagation and conflict resolution.
//!
//! Every recorded tightening carries a back-link to the previous tightening of
//! the same `(column, side)`, and each side keeps the index of its newest
//! tightening. Because a side only ever tightens strictly along the trail, the
//! chain is monotone, so depth queries such as [`Trail::falsified_depth`] and
//! [`Trail::premise_depth`] walk back from the head over the satisfying suffix
//! only, instead of scanning the whole trail.
//!
//! Every entry also carries a never-reused [`Serial`], so a cache synchronized against an
//! earlier trail history can find the prefix it still shares after rollbacks and regrowth.

use std::sync::atomic::{AtomicU64, Ordering};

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

/// Source of distinct [`Serial`] lineages; values are only compared for equality.
static NEXT_LINEAGE: AtomicU64 = AtomicU64::new(0);

fn fresh_lineage() -> u64 {
    NEXT_LINEAGE.fetch_add(1, Ordering::Relaxed)
}

/// Never-reused identity of one [`TrailEntry`] push.
///
/// `seq` increases along every trail's entries (a clone continues its source's counter), and
/// `lineage` names the trail instance that pushed the entry, so serials are unique across clones.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Serial {
    lineage: u64,
    seq: u64,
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
    head: Option<usize>,
}

impl Default for SideMeta {
    fn default() -> Self {
        Self {
            depth: 0,
            reason: TrailReason::Root,
            previous_depth: 0,
            previous_reason: TrailReason::Root,
            head: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ColMeta {
    lower: SideMeta,
    upper: SideMeta,
}

impl ColMeta {
    const fn side(&self, side: domain::Side) -> &SideMeta {
        match side {
            domain::Side::Lower => &self.lower,
            domain::Side::Upper => &self.upper,
        }
    }

    const fn side_mut(&mut self, side: domain::Side) -> &mut SideMeta {
        match side {
            domain::Side::Lower => &mut self.lower,
            domain::Side::Upper => &mut self.upper,
        }
    }
}

/// Earliest tightening on a `(column, side)` chain satisfying a monotone predicate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChainHit {
    /// The side was never tightened on the active trail.
    Empty,
    /// The endpoint before the first tightening already satisfied the predicate.
    BeforeFirst,
    /// The earliest satisfying tightening was recorded at this trail entry index.
    At(usize),
    /// No tightening on the chain satisfies the predicate.
    Never,
}

/// Reversible column bound trail with `O(1)` decision-depth and reason queries.
///
/// Equality compares domain state and history, not entry [`Serial`]s.
#[non_exhaustive]
#[derive(Debug)]
pub struct Trail {
    boxes: Vec<ColBox>,
    entries: Vec<TrailEntry>,
    serials: Vec<Serial>,
    links: Vec<Option<usize>>,
    meta_history: Vec<(usize, domain::Side, u32, TrailReason)>,
    meta: Vec<ColMeta>,
    decision_marks: Vec<TrailMark>,
    depth: u32,
    lineage: u64,
    next_seq: u64,
}

impl Clone for Trail {
    /// Copies the trail under a fresh lineage, so entries pushed by the copy and by the source
    /// never share a [`Serial`].
    fn clone(&self) -> Self {
        Self {
            boxes: self.boxes.clone(),
            entries: self.entries.clone(),
            serials: self.serials.clone(),
            links: self.links.clone(),
            meta_history: self.meta_history.clone(),
            meta: self.meta.clone(),
            decision_marks: self.decision_marks.clone(),
            depth: self.depth,
            lineage: fresh_lineage(),
            next_seq: self.next_seq,
        }
    }
}

impl PartialEq for Trail {
    fn eq(&self, other: &Self) -> bool {
        self.boxes == other.boxes
            && self.entries == other.entries
            && self.links == other.links
            && self.meta_history == other.meta_history
            && self.meta == other.meta
            && self.decision_marks == other.decision_marks
            && self.depth == other.depth
    }
}

impl Eq for Trail {}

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
            serials: Vec::new(),
            links: Vec::new(),
            meta_history: Vec::new(),
            meta: vec![ColMeta::default(); n],
            decision_marks: Vec::new(),
            depth: 0,
            lineage: fresh_lineage(),
            next_seq: 0,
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

    /// Serial of the entry at `idx`.
    #[must_use]
    pub fn serial_at(&self, idx: usize) -> Option<Serial> {
        self.serials.get(idx).copied()
    }

    /// Length of the prefix this trail still shares with any history whose last entry was
    /// `last`, or `None` when `last` was pushed by another trail instance.
    ///
    /// Entries that survive from before `last` was pushed carry smaller `seq` values and every
    /// later push a larger one, so the shared prefix is a binary search (`O(log len)`).
    #[must_use]
    pub fn shared_prefix_len(&self, last: Serial) -> Option<usize> {
        (last.lineage == self.lineage).then(|| self.serials.partition_point(|s| s.seq <= last.seq))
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
                let entry_idx = self.entries.len();
                let (prev_depth, prev_reason, prev_head) = if let Some(cm) = self.meta.get_mut(slot)
                {
                    let sm = cm.side_mut(literal.side);
                    let old_d = sm.depth;
                    let old_r = sm.reason;
                    let old_head = sm.head;
                    sm.previous_depth = old_d;
                    sm.previous_reason = old_r;
                    sm.depth = self.depth;
                    sm.reason = reason;
                    sm.head = Some(entry_idx);
                    (old_d, old_r, old_head)
                } else {
                    (0, TrailReason::Root, None)
                };
                self.meta_history
                    .push((slot, literal.side, prev_depth, prev_reason));
                self.links.push(prev_head);
                self.serials.push(Serial {
                    lineage: self.lineage,
                    seq: self.next_seq,
                });
                self.next_seq = self.next_seq.saturating_add(1);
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
            let restored = self.meta_history.pop();
            let link = self.links.pop().flatten();
            let _ = self.serials.pop();
            if let Some(cm) = self.meta.get_mut(slot) {
                let sm = cm.side_mut(entry.side);
                if let Some((_, _, old_depth, old_reason)) = restored {
                    sm.depth = old_depth;
                    sm.reason = old_reason;
                }
                sm.head = link;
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
        let sm = cm.side(side);
        if sm.depth == 0 {
            return 0;
        }
        let satisfied_by_value = |v: i64| match side {
            domain::Side::Lower => v >= threshold,
            domain::Side::Upper => v <= threshold,
        };

        match self.earliest_on_chain(sm.head, satisfied_by_value) {
            ChainHit::BeforeFirst => 0,
            ChainHit::At(idx) => self.entries.get(idx).map_or(sm.depth, |e| e.depth),
            ChainHit::Empty | ChainHit::Never => sm.depth,
        }
    }

    /// Decision depth at which the active trail box first strictly falsified `lit`
    /// (`upper < value` for `Lower`, `lower > value` for `Upper`).
    #[must_use]
    pub fn falsified_depth(&self, lit: Literal) -> u32 {
        let Some(cm) = self.meta.get(lit.column.slot()) else {
            return 0;
        };
        let sm = cm.side(lit.side.other());
        if sm.depth == 0 {
            return 0;
        }
        let falsified_by_value = |v: i64| match lit.side {
            domain::Side::Lower => v < lit.value,
            domain::Side::Upper => v > lit.value,
        };

        match self.earliest_on_chain(sm.head, falsified_by_value) {
            ChainHit::BeforeFirst => 0,
            ChainHit::At(idx) => self.entries.get(idx).map_or(sm.depth, |e| e.depth),
            ChainHit::Empty | ChainHit::Never => sm.depth,
        }
    }

    /// Finds the earliest tightening on the chain ending at `head` whose applied
    /// value satisfies `holds`, which must be monotone along the chain (once a
    /// tightening satisfies it, every later tightening of that side does too).
    ///
    /// Each side tightens strictly, so the satisfying tightenings form a suffix
    /// of the chain: the walk visits only that suffix plus one boundary entry.
    fn earliest_on_chain<F>(&self, head: Option<usize>, holds: F) -> ChainHit
    where
        F: Fn(i64) -> bool,
    {
        let Some(mut idx) = head else {
            return ChainHit::Empty;
        };
        let Some(mut entry) = self.entries.get(idx) else {
            return ChainHit::Empty;
        };
        if !holds(entry.applied) {
            return ChainHit::Never;
        }
        loop {
            let Some(prev_idx) = self.links.get(idx).copied().flatten() else {
                if entry.previous.finite().is_some_and(&holds) {
                    return ChainHit::BeforeFirst;
                }
                return ChainHit::At(idx);
            };
            match self.entries.get(prev_idx) {
                Some(prev) if holds(prev.applied) => {
                    idx = prev_idx;
                    entry = prev;
                }
                _ => return ChainHit::At(idx),
            }
        }
    }

    /// Current explaining [`TrailReason`] for `(column, side)`.
    #[must_use]
    pub fn current_reason(&self, column: column::Id, side: domain::Side) -> TrailReason {
        let Some(cm) = self.meta.get(column.slot()) else {
            return TrailReason::Root;
        };
        cm.side(side).reason
    }

    /// Explaining [`TrailReason`] for the earliest tightening on `(column, side)` that reached at
    /// least `threshold` (`>= threshold` for `Lower`, `<= threshold` for `Upper`).
    ///
    /// Returns [`TrailReason::Root`] if `threshold` already held at the root box, or falls back to
    /// [`Self::current_reason`] when no chain entry satisfies `threshold`.
    #[must_use]
    pub fn premise_reason(
        &self,
        column: column::Id,
        side: domain::Side,
        threshold: i64,
    ) -> TrailReason {
        let Some(cm) = self.meta.get(column.slot()) else {
            return TrailReason::Root;
        };
        let sm = cm.side(side);
        let satisfied_by_value = |v: i64| match side {
            domain::Side::Lower => v >= threshold,
            domain::Side::Upper => v <= threshold,
        };
        match self.earliest_on_chain(sm.head, satisfied_by_value) {
            ChainHit::BeforeFirst => TrailReason::Root,
            ChainHit::At(idx) => self.entries.get(idx).map_or(sm.reason, |e| e.reason),
            ChainHit::Empty | ChainHit::Never => sm.reason,
        }
    }
}

/// Deduplicates a disjunction of integer bound literals into `out`, keeping the
/// weakest threshold per `(column, side)` sorted canonically by `(column, side)`
/// so the resulting clause stays maximally strong.
pub fn normalize_disjunction_into(lits: &[Literal], out: &mut Vec<Literal>) {
    out.clear();
    if lits.is_empty() {
        return;
    }
    out.extend_from_slice(lits);
    out.sort_unstable_by_key(|l| (l.column, l.side));
    let mut write = 0_usize;
    for read in 1..out.len() {
        let Some(&next) = out.get(read) else {
            continue;
        };
        if let Some(cur) = out.get_mut(write)
            && cur.column == next.column
            && cur.side == next.side
        {
            match cur.side {
                // `x >= a OR x >= b` weakens to `x >= min(a, b)`.
                domain::Side::Lower => cur.value = cur.value.min(next.value),
                // `x <= a OR x <= b` weakens to `x <= max(a, b)`.
                domain::Side::Upper => cur.value = cur.value.max(next.value),
            }
        } else {
            write = write.saturating_add(1);
            if write != read
                && let Some(dst) = out.get_mut(write)
            {
                *dst = next;
            }
        }
    }
    out.truncate(write.saturating_add(1));
}

/// Deduplicates a disjunction of integer bound literals keeping the weakest
/// threshold per `(column, side)` so the resulting clause stays maximally strong.
#[must_use]
pub fn normalize_disjunction(lits: &[Literal]) -> Vec<Literal> {
    let mut out = Vec::with_capacity(lits.len());
    normalize_disjunction_into(lits, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, column, objective};

    use crate::kernel::{model, trail};

    #[test]
    fn tighten_never_stores_an_endpoint_past_the_bound_limit() {
        let limit = domain::BOUND_LIMIT;
        let half_open = trail::ColBox {
            lower: domain::Endpoint::Finite(0),
            upper: domain::Endpoint::Free,
            integrality: column::Integrality::Integer,
        };
        // The limit itself is representable; anything past it is dropped from a free side.
        assert!(matches!(
            half_open.tighten(domain::Side::Upper, limit),
            trail::TightenBoxOutcome::Tightened { next, .. }
                if next.upper == domain::Endpoint::Finite(limit)
        ));
        for past in [limit + 1, limit.saturating_mul(2), i64::MAX] {
            assert_eq!(
                half_open.tighten(domain::Side::Upper, past),
                trail::TightenBoxOutcome::Unchanged
            );
            assert_eq!(
                half_open.tighten(domain::Side::Lower, -past),
                trail::TightenBoxOutcome::Unchanged
            );
            // Past the finite opposite side it is still a conflict.
            assert_eq!(
                half_open.tighten(domain::Side::Upper, -past),
                trail::TightenBoxOutcome::Conflict
            );
            let capped = trail::ColBox {
                upper: domain::Endpoint::Finite(limit),
                ..half_open
            };
            assert_eq!(
                capped.tighten(domain::Side::Lower, past),
                trail::TightenBoxOutcome::Conflict
            );
        }
    }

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

    fn reference_side_depth(tr: &trail::Trail, column: column::Id, side: domain::Side) -> u32 {
        tr.meta
            .get(column.slot())
            .map_or(0, |cm| cm.side(side).depth)
    }

    fn reference_earliest<F>(
        tr: &trail::Trail,
        column: column::Id,
        side: domain::Side,
        holds: F,
    ) -> u32
    where
        F: Fn(i64) -> bool,
    {
        let side_depth = reference_side_depth(tr, column, side);
        if side_depth == 0 {
            return 0;
        }
        let mut matching = tr
            .entries()
            .iter()
            .filter(|e| e.column == column && e.side == side);
        let Some(first) = matching.next() else {
            return side_depth;
        };
        if first.previous.finite().is_some_and(&holds) {
            return 0;
        }
        if holds(first.applied) {
            return first.depth;
        }
        for entry in matching {
            if holds(entry.applied) {
                return entry.depth;
            }
        }

        side_depth
    }

    fn reference_falsified_depth(tr: &trail::Trail, lit: trail::Literal) -> u32 {
        reference_earliest(tr, lit.column, lit.side.other(), |v| match lit.side {
            domain::Side::Lower => v < lit.value,
            domain::Side::Upper => v > lit.value,
        })
    }

    fn reference_premise_depth(
        tr: &trail::Trail,
        column: column::Id,
        side: domain::Side,
        threshold: i64,
    ) -> u32 {
        reference_earliest(tr, column, side, |v| match side {
            domain::Side::Lower => v >= threshold,
            domain::Side::Upper => v <= threshold,
        })
    }

    struct Lcg(u64);

    impl Lcg {
        fn draw(&mut self, bound: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % bound.max(1)
        }
    }

    fn assert_chain_queries_match_reference(tr: &trail::Trail, cols: &[column::Id]) {
        for &col in cols {
            for side in [domain::Side::Lower, domain::Side::Upper] {
                for value in -2_i64..=12 {
                    let lit = trail::Literal::new(col, side, value);
                    assert_eq!(tr.falsified_depth(lit), reference_falsified_depth(tr, lit));
                    assert_eq!(
                        tr.premise_depth(col, side, value),
                        reference_premise_depth(tr, col, side, value)
                    );
                }
            }
        }
    }

    #[test]
    fn chain_depth_queries_match_full_trail_scan_across_ladder() {
        for num_cols in 1_usize..=3 {
            for seed in 1_u64..=4 {
                let mut mb = builder::Builder::new();
                let mut cols = Vec::new();
                for _ in 0..num_cols {
                    cols.push(mb.add_integer(0, 10).unwrap());
                }
                mb.add_level(
                    objective::Sense::Minimize,
                    vec![(*cols.first().unwrap(), 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
                let prob = mb.build().unwrap();
                let km = model::Model::from_problem(&prob).unwrap();
                let mut tr = trail::Trail::from_model(&km);
                let mut rng = Lcg(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut marks = vec![tr.mark()];
                let steps = 40_usize.saturating_mul(num_cols);
                for _ in 0..steps {
                    let col_idx =
                        usize::try_from(rng.draw(u64::try_from(num_cols).unwrap())).unwrap();
                    let col = *cols.get(col_idx).unwrap();
                    let side = if rng.draw(2) == 0 {
                        domain::Side::Lower
                    } else {
                        domain::Side::Upper
                    };
                    let value = i64::try_from(rng.draw(11)).unwrap();
                    let lit = trail::Literal::new(col, side, value);
                    match rng.draw(6) {
                        0 => {
                            marks.push(tr.mark());
                            let _ = tr.push_decision(lit).unwrap();
                        }
                        1 => {
                            let keep =
                                usize::try_from(rng.draw(u64::try_from(marks.len()).unwrap()))
                                    .unwrap();
                            marks.truncate(keep.saturating_add(1));
                            let mark = *marks.last().unwrap();
                            tr.rollback_to(mark);
                        }
                        _ => {
                            let _ = tr
                                .propagate(lit, trail::TrailReason::Implication { trigger: col })
                                .unwrap();
                        }
                    }
                    assert_chain_queries_match_reference(&tr, &cols);
                }
            }
        }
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

    #[test]
    fn normalize_disjunction_into_matches_btree_oracle_and_reuses_buffer() {
        use std::collections::BTreeMap;

        fn reference_normalize(lits: &[trail::Literal]) -> Vec<trail::Literal> {
            let mut best: BTreeMap<(column::Id, domain::Side), i64> = BTreeMap::new();
            for &lit in lits {
                best.entry((lit.column, lit.side))
                    .and_modify(|cur| match lit.side {
                        domain::Side::Lower => *cur = (*cur).min(lit.value),
                        domain::Side::Upper => *cur = (*cur).max(lit.value),
                    })
                    .or_insert(lit.value);
            }
            best.into_iter()
                .map(|((col, side), value)| trail::Literal::new(col, side, value))
                .collect()
        }

        let mut buf = vec![trail::Literal::lower(column::Id::new(99), 123)];
        trail::normalize_disjunction_into(&[], &mut buf);
        assert!(buf.is_empty());

        let c0 = column::Id::new(0);
        let c1 = column::Id::new(1);
        let extremes = [
            trail::Literal::lower(c1, i64::MAX),
            trail::Literal::lower(c1, i64::MIN),
            trail::Literal::upper(c0, i64::MIN),
            trail::Literal::upper(c0, i64::MAX),
        ];
        trail::normalize_disjunction_into(&extremes, &mut buf);
        assert_eq!(buf, reference_normalize(&extremes));

        let mut rng = Lcg(0x5eed_cafe_1234_u64);
        for num_cols in [1_usize, 4, 12] {
            for len in [0_usize, 1, 2, 5, 16, 48] {
                let mut lits = Vec::with_capacity(len);
                for _ in 0..len {
                    let col = column::Id::new(
                        u32::try_from(rng.draw(u64::try_from(num_cols).unwrap())).unwrap(),
                    );
                    let side = if rng.draw(2) == 0 {
                        domain::Side::Lower
                    } else {
                        domain::Side::Upper
                    };
                    let val = i64::try_from(rng.draw(25)).unwrap() - 12;
                    lits.push(trail::Literal::new(col, side, val));
                }
                trail::normalize_disjunction_into(&lits, &mut buf);
                assert_eq!(buf, reference_normalize(&lits));
            }
        }
    }
}
