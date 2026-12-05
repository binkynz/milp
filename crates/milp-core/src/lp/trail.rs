//! Node LP column bound trail, deduction reasons, free-side steering tracking, and
//! engine-trail synchronization across tightenings, propagation, and renewals.

mod ops {
    //! Implement `Trail` bound-push, rollback, rebase, and row-source operations in a dedicated submodule, because `trail` should stay focused on the trail types and deduction vocabulary.

    use std::collections::BTreeMap;

    use milp_simplex::{bound, column as engine_column};

    use crate::lp::{change, column, trail};
    use crate::model::column as core_column;
    use crate::model::row as core_row;

    impl trail::Trail {
        /// Creates an empty trail starting at `base` column intervals and free-side `steered` markers.
        pub fn new(base: Vec<(i64, i64)>, steered: Vec<trail::Steered>) -> trail::Trail {
            trail::Trail {
                boxes: base.clone(),
                base,
                steered,
                entries: Vec::new(),
                ranges: Vec::new(),
                held: BTreeMap::new(),
                pushed: 0,
                popped: 0,
                replayed: 0,
            }
        }

        /// Creates a restarted trail over a rebuilt engine at `base`, preserving held row sources,
        /// steering markers, and the debug replay counter.
        pub fn restarted(&self, base: Vec<(i64, i64)>) -> trail::Trail {
            trail::Trail {
                held: self.held.clone(),
                replayed: self.replayed,
                ..trail::Trail::new(base, self.steered.clone())
            }
        }

        /// Returns the current trail [`trail::Position`] for later truncation.
        pub fn position(&self) -> trail::Position {
            trail::Position::new(self.entries.len(), self.ranges.len())
        }

        /// Returns all active bound tightening entries in chronological order.
        pub fn entries(&self) -> &[trail::Entry] {
            &self.entries
        }

        /// Returns the base `(lower, upper)` column intervals by slot.
        pub fn base(&self) -> &[(i64, i64)] {
            &self.base
        }

        /// Returns the current `(lower, upper)` column intervals by slot.
        pub fn boxes(&self) -> &[(i64, i64)] {
            &self.boxes
        }

        /// Returns the current `(lower, upper)` interval of `column`.
        pub fn current(&self, column: column::Id) -> Option<(i64, i64)> {
            self.boxes.get(column.slot()).copied()
        }

        /// Returns the proof-level `(lower, upper)` sides of `column` currently in force.
        pub fn sides(&self, column: column::Id) -> Option<(core_column::Side, core_column::Side)> {
            Some(self.steered(column).sides(self.current(column)?))
        }

        /// Returns the proof-level `(lower, upper)` sides of `column` in the base.
        pub fn base_sides(
            &self,
            column: column::Id,
        ) -> Option<(core_column::Side, core_column::Side)> {
            Some(
                self.steered(column)
                    .sides(self.base.get(column.slot()).copied()?),
            )
        }

        /// Returns the free-side steering markers for `column`.
        pub fn steered(&self, column: column::Id) -> trail::Steered {
            self.steered
                .get(column.slot())
                .copied()
                .unwrap_or(trail::Steered::NONE)
        }

        /// Returns whether any column side of the problem is free.
        pub fn free(&self) -> bool {
            !self.steered.is_empty()
        }

        /// Returns steering flags for every column in the base (empty when no side is free).
        pub fn base_steering(&self) -> Vec<engine_column::Steering> {
            self.steered
                .iter()
                .zip(&self.base)
                .map(|(steered, held)| steered.steering(*held))
                .collect()
        }

        /// Returns steering flags for every column currently in force (empty when no side is free).
        pub fn steering(&self) -> Vec<engine_column::Steering> {
            self.steered
                .iter()
                .zip(&self.boxes)
                .map(|(steered, held)| steered.steering(*held))
                .collect()
        }

        /// Reconstructs the `(lower, upper)` column boxes that were in force at entry index `position`.
        pub fn at(&self, position: usize) -> Vec<(i64, i64)> {
            let mut boxes = self.boxes.clone();
            for entry in self.entries.iter().skip(position).rev() {
                trail::Trail::set(&mut boxes, entry.change(), entry.previous());
            }

            boxes
        }

        /// Appends a bound tightening `entry` and updates the current column box.
        pub fn push(&mut self, entry: trail::Entry) {
            trail::Trail::set(&mut self.boxes, entry.change(), entry.change().value());
            self.entries.push(entry);
            self.pushed = self.pushed.saturating_add(1);
        }

        /// Records a temporary row range override on the trail.
        pub fn range(&mut self, range: trail::Range) {
            self.ranges.push(range);
        }

        /// Undoes bound and range entries back to `position`.
        pub fn truncate(&mut self, position: trail::Position) {
            let popped = self
                .entries
                .len()
                .saturating_sub(position.entries())
                .saturating_add(self.ranges.len().saturating_sub(position.ranges()));
            while self.entries.len() > position.entries() {
                if let Some(entry) = self.entries.pop() {
                    trail::Trail::set(&mut self.boxes, entry.change(), entry.previous());
                }
            }
            self.ranges.truncate(position.ranges());
            self.popped = self
                .popped
                .saturating_add(u64::try_from(popped).unwrap_or(u64::MAX));
        }

        /// Replaces the base boxes with `base` when no entries are active on the trail.
        pub fn rebase(&mut self, base: Vec<(i64, i64)>) {
            debug_assert!(
                self.entries.is_empty() && self.ranges.is_empty(),
                "a level's limits are held with nothing past the base"
            );
            self.steered = self
                .steered
                .iter()
                .zip(&base)
                .map(|(steered, held)| steered.rebased(*held))
                .collect();
            self.boxes = base.clone();
            self.base = base;
            self.entries.clear();
            self.ranges.clear();
        }

        /// Commits permanent level-base bound tightenings currently on the trail into the base,
        /// clearing the bound entry stack while preserving held row sources and steering markers.
        ///
        /// Requires no temporary row range overrides to be active on the trail.
        pub fn commit_base(&mut self, base: Vec<(i64, i64)>) {
            debug_assert!(
                self.ranges.is_empty(),
                "held-level base bounds are committed with no temporary row range overrides"
            );
            self.steered = self
                .steered
                .iter()
                .zip(&base)
                .map(|(steered, held)| steered.rebased(*held))
                .collect();
            self.boxes = base.clone();
            self.base = base;
            self.entries.clear();
        }

        /// Records a permanent held-level row range source in the base.
        pub fn hold(&mut self, row: core_row::Id, source: trail::RangeSource) {
            self.held.insert(row, source);
        }

        /// Returns the active [`trail::RangeSource`] for problem row `row`.
        pub fn source(&self, row: core_row::Id) -> trail::RangeSource {
            self.ranges
                .iter()
                .rev()
                .find(|range| range.row() == row)
                .map(trail::Range::source)
                .or_else(|| self.held.get(&row).copied())
                .unwrap_or(trail::RangeSource::Model)
        }

        /// Returns every problem row whose active range source is not [`trail::RangeSource::Model`].
        pub fn sources(&self) -> Vec<(core_row::Id, trail::RangeSource)> {
            let mut rows: BTreeMap<core_row::Id, trail::RangeSource> = self.held.clone();
            for range in &self.ranges {
                rows.insert(range.row(), range.source());
            }

            rows.into_iter().collect()
        }

        /// Returns how many trail tightenings debug assertions re-derived from their starting state.
        pub fn replays(&self) -> u64 {
            self.replayed
        }

        /// Returns and resets the number of bound entries pushed since the last call.
        pub fn take_pushed(&mut self) -> u64 {
            std::mem::take(&mut self.pushed)
        }

        /// Returns and resets the number of bound and range entries popped since the last call.
        pub fn take_popped(&mut self) -> u64 {
            std::mem::take(&mut self.popped)
        }

        pub(crate) fn replayed(&mut self, count: u64) {
            self.replayed = self.replayed.saturating_add(count);
        }

        fn set(boxes: &mut [(i64, i64)], change: change::Change, value: i64) {
            if let Some(slot) = boxes.get_mut(change.column().slot()) {
                match change.side() {
                    bound::Side::Lower => slot.0 = value,
                    bound::Side::Upper => slot.1 = value,
                }
            }
        }
    }
}

use std::collections::BTreeMap;

use milp_simplex::{
    basis, bound, column as engine_column, engine, outcome, row as engine_row, solve,
};

use crate::cut;
use crate::invariant;
use crate::lp::{self, boxes, change, column, domain, formulation, propagation};
use crate::model::column as core_column;
use crate::model::row as core_row;
use crate::model::{level, problem};
use crate::space::change as core_change;
use crate::space::{shared, validity};

/// Active column boxes on the node LP as a base plus a reversible trail of bound tightenings.
///
/// Tracks the base column intervals (shared across all subsequent levels), current column
/// intervals, free-side steering markers ([`Steered`]), tightened [`Entry`] records with their
/// [`Reason`] and decision depth, row [`Range`] overrides, and deterministic push/pop/replay
/// counters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Trail {
    base: Vec<(i64, i64)>,
    boxes: Vec<(i64, i64)>,
    steered: Vec<Steered>,
    entries: Vec<Entry>,
    ranges: Vec<Range>,
    held: BTreeMap<core_row::Id, RangeSource>,
    pushed: u64,
    popped: u64,
    replayed: u64,
}

/// Steering values held by the engine for a column's free sides.
///
/// A side reads as free while its current box endpoint still equals its recorded steering value;
/// once any tightening moves it away, that side becomes a genuine bound.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Steered {
    lower: Option<i64>,
    upper: Option<i64>,
}

impl Steered {
    /// Steering marker for a column with no free sides.
    pub const NONE: Steered = Steered {
        lower: None,
        upper: None,
    };

    /// Computes per-column steering markers for `problem` over initial engine boxes `base`.
    ///
    /// Returns an empty vector when every column of `problem` is finitely boxed.
    pub fn of(problem: &problem::MipProblem, base: &[(i64, i64)]) -> Vec<Steered> {
        if problem.boxed() {
            return Vec::new();
        }

        problem
            .columns()
            .iter()
            .zip(base)
            .map(|((_, listed), (lower, upper))| Steered {
                lower: listed.lower().is_free().then_some(*lower),
                upper: listed.upper().is_free().then_some(*upper),
            })
            .collect()
    }

    /// Updates steering markers after rebasing onto `(lower, upper)`.
    pub fn rebased(self, (lower, upper): (i64, i64)) -> Steered {
        Steered {
            lower: self.lower.filter(|steered| *steered == lower),
            upper: self.upper.filter(|steered| *steered == upper),
        }
    }

    /// Returns proof-level `(lower, upper)` sides for a box `held`.
    pub fn sides(self, held: (i64, i64)) -> (core_column::Side, core_column::Side) {
        domain::Interval::new(held.0, held.1).sides(self.steering(held))
    }

    /// Returns whether either side of this column is free.
    pub fn free(self) -> bool {
        self.lower.is_some() || self.upper.is_some()
    }

    /// Returns engine steering flags for a column currently boxed at `(lower, upper)`.
    pub fn steering(self, (lower, upper): (i64, i64)) -> engine_column::Steering {
        engine_column::Steering {
            lower: self.lower == Some(lower),
            upper: self.upper == Some(upper),
        }
    }
}

/// One bound tightening entry recorded on the [`Trail`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    change: change::Change,
    previous: i64,
    reason: Reason,
    depth: u32,
    start: usize,
}

impl Entry {
    /// Creates a trail entry for `change` replacing `previous` for `reason` at `depth` and
    /// premise trail position `start`.
    pub fn new(
        change: change::Change,
        previous: i64,
        reason: Reason,
        depth: u32,
        start: usize,
    ) -> Entry {
        Entry {
            change,
            previous,
            reason,
            depth,
            start,
        }
    }

    /// Returns the column bound change applied by this entry.
    pub fn change(&self) -> change::Change {
        self.change
    }

    /// Returns the bound value replaced on the modified side.
    pub fn previous(&self) -> i64 {
        self.previous
    }

    /// Returns why this bound holds.
    pub fn reason(&self) -> Reason {
        self.reason
    }

    /// Returns the search decision depth at which this entry was pushed.
    pub fn depth(&self) -> u32 {
        self.depth
    }

    /// Returns the trail position whose bounds this entry's premise read.
    pub fn start(&self) -> usize {
        self.start
    }
}

/// Saved position on a [`Trail`] for reversible truncation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Position {
    entries: usize,
    ranges: usize,
}

impl Position {
    /// Creates a trail position at `entries` bound entries and `ranges` row range entries.
    pub fn new(entries: usize, ranges: usize) -> Position {
        Position { entries, ranges }
    }

    /// Returns the number of bound entries at this position.
    pub fn entries(&self) -> usize {
        self.entries
    }

    /// Returns the number of row range entries at this position.
    pub fn ranges(&self) -> usize {
        self.ranges
    }
}

/// Temporary row range override recorded on the [`Trail`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    row: core_row::Id,
    source: RangeSource,
}

impl Range {
    /// Creates a row range record for problem row `row` from `source`.
    pub fn new(row: core_row::Id, source: RangeSource) -> Range {
        Range { row, source }
    }

    /// Returns the modified problem row.
    pub fn row(&self) -> core_row::Id {
        self.row
    }

    /// Returns the source of the row's current range.
    pub fn source(&self) -> RangeSource {
        self.source
    }
}

/// Origin of a problem row's active upper range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeSource {
    /// Original range from the problem model.
    Model,
    /// Permanent held limit from a finished lexicographic level.
    Held(level::Id),
    /// Temporary incumbent cap on the running level.
    Cap(level::Id),
}

/// Proven globally valid deduction reason eligible to publish fixings to shared state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalReason {
    reason: Reason,
    validity: validity::Validity,
}

impl GlobalReason {
    /// Wraps `reason` and `validity` if and only if `validity` holds for all levels globally.
    ///
    /// Returns `None` for any level-scoped or subtree-scoped validity.
    pub fn new(reason: Reason, validity: validity::Validity) -> Option<GlobalReason> {
        let global = validity.reach() == validity::Reach::AllLevels
            && validity.region() == validity::Region::Global;

        global.then_some(GlobalReason { reason, validity })
    }

    /// Returns the underlying trail reason.
    pub fn reason(&self) -> Reason {
        self.reason
    }

    /// Returns the certified global validity.
    pub fn validity(&self) -> validity::Validity {
        self.validity
    }

    /// Publishes `change` to `shared` with this global validity.
    pub fn tighten_global(&self, shared: &mut impl shared::Shared, change: core_change::Change) {
        shared.fix(change, self.validity);
    }
}

/// Justification for a bound tightening recorded on the [`Trail`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// Search branching decision.
    Branch,
    /// Propagated from a problem model row.
    Model(core_row::Id),
    /// Propagated from a cut pool or local store row.
    Pool(cut::RowRef),
    /// Propagated from an appended engine row.
    Appended(milp_simplex::row::Id),
    /// Derived from the running level's incumbent cap.
    Cap(level::Id),
    /// Applied from a shared fixing record.
    Fixing(FixingRef),
    /// Derived from reduced-cost fixing at the given level.
    ReducedCost(level::Id),
    /// Derived from the objective cutoff at the given level.
    Objective(level::Id),
    /// Propagated from a clique in the running level's structure store.
    Clique(CliqueRef),
    /// Propagated from an implication in the running level's structure store.
    Implication(ImplicationRef),
    /// Propagated from a learned bound clause in the running level's clause store.
    Clause(ClauseRef),
}

/// Reference to a learned bound clause in the running level's clause store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClauseRef(u32);

impl ClauseRef {
    /// Creates a clause reference from its store identifier.
    pub const fn new(id: u32) -> ClauseRef {
        ClauseRef(id)
    }

    /// Returns the underlying clause identifier.
    pub const fn id(self) -> u32 {
        self.0
    }
}

/// Reference to a clique in the running level's structure store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CliqueRef(usize);

impl CliqueRef {
    /// Creates a clique reference from its store slot.
    pub fn new(place: usize) -> CliqueRef {
        CliqueRef(place)
    }

    /// Returns the clique's zero-based slot in the store.
    pub fn place(self) -> usize {
        self.0
    }
}

/// Reference to a shared fixing in the running level's fixing list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FixingRef(usize);

impl FixingRef {
    /// Creates a fixing reference from its list slot.
    pub fn new(place: usize) -> FixingRef {
        FixingRef(place)
    }

    /// Returns the fixing's zero-based slot in the list.
    pub fn place(self) -> usize {
        self.0
    }
}

/// Reference to an implication in the running level's structure store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImplicationRef(usize);

impl ImplicationRef {
    /// Creates an implication reference from its store slot.
    pub fn new(place: usize) -> ImplicationRef {
        ImplicationRef(place)
    }

    /// Returns the implication's zero-based slot in the store.
    pub fn place(self) -> usize {
        self.0
    }
}

impl lp::NodeLp {
    /// Applies `changes` to the engine and trail under `reason` at `depth`, skipping redundant
    /// bounds and returning [`lp::Arrival::Empty`] if any column box empties.
    ///
    /// Fails with [`invariant::Error`] if a change crosses a free steering side or the engine
    /// faults.
    pub fn tighten(
        &mut self,
        changes: &[change::Change],
        reason: Reason,
        depth: u32,
    ) -> Result<lp::Arrival, invariant::Error> {
        Trailing::new(self).tighten(changes, reason, depth)
    }

    /// Applies net propagation `changes` to the engine and pushes every derived step in `log` onto
    /// the trail at `depth`.
    ///
    /// In debug builds, replays every derived tightening from its starting bounds. Fails with
    /// [`invariant::Error`] on engine fault.
    pub fn propagate(
        &mut self,
        changes: &[change::Change],
        log: &[propagation::Derived],
        depth: u32,
    ) -> Result<lp::Arrival, invariant::Error> {
        Trailing::new(self).propagate(changes, log, depth)
    }

    /// Renews the engine at `mark` after an engine invariant fault, truncating the trail and
    /// re-solving `snapshot` back to optimality.
    ///
    /// Fails with [`invariant::Error`] if renewal fails, boxes diverge from the trail, or the
    /// renewed solve does not reach optimality.
    pub fn renew(
        &mut self,
        mark: lp::Mark,
        snapshot: &basis::Snapshot,
    ) -> Result<(), invariant::Error> {
        Renewal::new(self).renew(mark, snapshot)
    }

    /// Restores the engine to a sound iterate at `mark` with `snapshot` after an engine invariant
    /// fault, unwinding the trail and clearing the cached loaded basis without re-solving.
    ///
    /// Fails with [`invariant::Error`] if engine renewal fails or boxes diverge from the trail.
    pub fn reset_on_fault(
        &mut self,
        mark: lp::Mark,
        snapshot: &basis::Snapshot,
    ) -> Result<(), invariant::Error> {
        Renewal::new(self).reset_only(mark, snapshot)
    }
}

pub(crate) struct Trailing<'a> {
    lp: &'a mut lp::NodeLp,
}

impl<'a> Trailing<'a> {
    pub(crate) fn new(lp: &'a mut lp::NodeLp) -> Trailing<'a> {
        Trailing { lp }
    }

    pub(crate) fn tighten(
        &mut self,
        changes: &[change::Change],
        reason: Reason,
        depth: u32,
    ) -> Result<lp::Arrival, invariant::Error> {
        for change in changes {
            match self.narrow(*change)? {
                None => {}
                Some(None) => return Ok(lp::Arrival::Empty),
                Some(Some(previous)) => {
                    let start = self.lp.trail.entries().len();
                    self.lp
                        .trail
                        .push(Entry::new(*change, previous, reason, depth, start));
                }
            }
        }

        Ok(lp::Arrival::Ready)
    }

    pub(crate) fn propagate(
        &mut self,
        changes: &[change::Change],
        log: &[propagation::Derived],
        depth: u32,
    ) -> Result<lp::Arrival, invariant::Error> {
        let first = self.lp.trail.entries().len();
        for change in changes {
            if self.narrow(*change)? == Some(None) {
                return Ok(lp::Arrival::Empty);
            }
        }
        let mut positions: Vec<usize> = Vec::with_capacity(log.len());
        for derived in log {
            positions.push(self.lp.trail.entries().len());
            let col = derived.column();
            let Some((lower, upper)) = self.lp.trail.current(col) else {
                continue;
            };
            let previous = match derived.side() {
                bound::Side::Lower => (derived.value() > lower).then_some(lower),
                bound::Side::Upper => (derived.value() < upper).then_some(upper),
            };
            let Some(previous) = previous else {
                continue;
            };
            let start = positions
                .get(derived.start())
                .copied()
                .unwrap_or(self.lp.trail.entries().len());
            let reason = self.reason(derived.source());
            self.lp.trail.push(Entry::new(
                change::Change::new(col, derived.side(), derived.value()),
                previous,
                reason,
                depth,
                start,
            ));
        }
        if cfg!(debug_assertions) {
            let before = self.lp.trail.at(first);
            let replayed = Replay::new(self.lp).check(before, log);
            debug_assert!(
                replayed.is_some(),
                "every tightening re-derives from the bounds its reading began at"
            );
            self.lp.trail.replayed(replayed.unwrap_or(0));
        }

        Ok(lp::Arrival::Ready)
    }

    fn narrow(&mut self, change: change::Change) -> Result<Option<Option<i64>>, invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::tighten");
        let col = change.column().column();
        let current = self
            .lp
            .engine
            .bounds(bound::Target::Column(col))
            .ok_or_else(at)?;
        let (looser, previous) = match change.side() {
            bound::Side::Lower => (change.value() <= current.lower(), current.lower()),
            bound::Side::Upper => (change.value() >= current.upper(), current.upper()),
        };
        if looser {
            return Ok(None);
        }
        // A side that only steers bounds no point, so a change past it empties nothing; the
        // engine's box cannot hold such a change, and the caller must not read it as empty.
        if self.lp.trail.free() {
            let steering = self
                .lp
                .trail
                .steered(change.column())
                .steering((current.lower(), current.upper()));
            let crossed = match change.side() {
                bound::Side::Lower => steering.upper && change.value() > current.upper(),
                bound::Side::Upper => steering.lower && change.value() < current.lower(),
            };
            if crossed {
                return Err(invariant::Error::new(&"search::lp::tighten::steering"));
            }
        }

        match self
            .lp
            .engine
            .tighten(col, change.side(), change.value())
            .map_err(|error| invariant::Error::engine(&"search::lp::tighten", &error))?
        {
            bound::Tightened::Empty => Ok(Some(None)),
            bound::Tightened::Applied => Ok(Some(Some(previous))),
            bound::Tightened::Unchanged => Ok(None),
        }
    }

    fn reason(&self, line: propagation::Line) -> Reason {
        match line {
            propagation::Line::Held(row) => Reason::Model(row),
            propagation::Line::Row(id) => match self.lp.problem_row(id) {
                Some(row) => Reason::Model(row),
                None => match self.lp.rows.of(id) {
                    Some((record, _)) => Reason::Pool(record),
                    None => Reason::Appended(id),
                },
            },
        }
    }
}

pub(super) struct Replay<'a> {
    lp: &'a lp::NodeLp,
}

impl<'a> Replay<'a> {
    pub(super) fn new(lp: &'a lp::NodeLp) -> Replay<'a> {
        Replay { lp }
    }

    pub(super) fn check(
        &self,
        before: Vec<(i64, i64)>,
        log: &[propagation::Derived],
    ) -> Option<u64> {
        let mut boxes = before;
        let mut applied = 0;
        for derived in log {
            while applied < derived.start() {
                let earlier = log.get(applied)?;
                let slot = boxes.get_mut(earlier.column().slot())?;
                match earlier.side() {
                    bound::Side::Lower => slot.0 = earlier.value(),
                    bound::Side::Upper => slot.1 = earlier.value(),
                }
                applied += 1;
            }
            if self.derive(&boxes, derived)? != derived.value() {
                return None;
            }
        }

        Some(log.len() as u64)
    }

    fn derive(&self, boxes: &[(i64, i64)], derived: &propagation::Derived) -> Option<i64> {
        let formulation = self.lp.formulation();
        let (terms, (lower, upper)): (&[(column::Id, i64)], (i128, i128)) = match derived.source() {
            propagation::Line::Held(row) => {
                let held = formulation.held().iter().find(|held| held.row() == row)?;
                let interval = held.interval();
                (
                    held.terms(),
                    (i128::from(interval.lower()), i128::from(interval.upper())),
                )
            }
            propagation::Line::Row(id) => {
                let row = self.lp.row_of(id)?;
                let range = self
                    .lp
                    .engine()
                    .bounds(bound::Target::Row(id))
                    .map_or((i128::MIN / 4, i128::MAX / 4), |bounds| {
                        (i128::from(bounds.lower()), i128::from(bounds.upper()))
                    });
                (row.terms(), range)
            }
        };
        let (least, most) = terms
            .iter()
            .fold((0_i128, 0_i128), |(least, most), (id, a)| {
                let (l, u) = boxes.get(id.slot()).copied().unwrap_or((0, 0));
                let (l, u, a) = (i128::from(l), i128::from(u), i128::from(*a));
                match a > 0 {
                    true => (least + a * l, most + a * u),
                    false => (least + a * u, most + a * l),
                }
            });
        let (_, a) = terms.iter().find(|(id, _)| *id == derived.column())?;
        let (l, u) = boxes.get(derived.column().slot()).copied()?;
        let (l, u, a) = (i128::from(l), i128::from(u), i128::from(*a));
        let (rest_least, rest_most) = match a > 0 {
            true => (least - a * l, most - a * u),
            false => (least - a * u, most - a * l),
        };
        let kind = formulation
            .map()
            .integrality(derived.column())
            .unwrap_or(core_column::Integrality::Continuous);
        let value = match (derived.side(), a > 0) {
            (bound::Side::Lower, true) => propagation::Rounding::up(lower - rest_most, a, kind),
            (bound::Side::Lower, false) => propagation::Rounding::up(upper - rest_least, a, kind),
            (bound::Side::Upper, true) => propagation::Rounding::down(upper - rest_least, a, kind),
            (bound::Side::Upper, false) => propagation::Rounding::down(lower - rest_most, a, kind),
        };

        i64::try_from(value).ok()
    }
}

pub(crate) struct Mirror {
    wanted: Vec<(bound::Target, (i64, i64))>,
}

impl Mirror {
    pub(crate) fn new(
        from: &engine::Engine,
        formulation: &formulation::Formulation,
    ) -> Option<Mirror> {
        let wanted = Mirror::targets(formulation)
            .map(|target| {
                let bounds = from.bounds(target)?;

                Some((target, (bounds.lower(), bounds.upper())))
            })
            .collect::<Option<Vec<_>>>()?;

        Some(Mirror { wanted })
    }

    pub(crate) fn of(
        boxes: &boxes::Boxes,
        formulation: &formulation::Formulation,
    ) -> Option<Mirror> {
        let wanted = Mirror::targets(formulation)
            .map(|target| {
                let interval = match target {
                    bound::Target::Column(col) => boxes.column(column::Id::new(col))?,
                    bound::Target::Row(row) => boxes.row(row)?,
                };

                Some((target, (interval.lower(), interval.upper())))
            })
            .collect::<Option<Vec<_>>>()?;

        Some(Mirror { wanted })
    }

    pub(crate) fn renumbered(
        self,
        renumbering: &engine_row::Renumbering,
        dropped: &[engine_row::Id],
    ) -> Option<Mirror> {
        let wanted = self
            .wanted
            .into_iter()
            .filter_map(|(target, wanted)| match target {
                bound::Target::Column(_) => Some(Some((target, wanted))),
                bound::Target::Row(id) => match renumbering.get(id) {
                    Some(new) => Some(Some((bound::Target::Row(new), wanted))),
                    None if dropped.binary_search(&id).is_ok() => None,
                    None => Some(None),
                },
            })
            .collect::<Option<Vec<_>>>()?;

        Some(Mirror { wanted })
    }

    pub(crate) fn onto(&self, engine: &mut engine::Engine) -> Result<(), invariant::Error> {
        self.wanted
            .iter()
            .try_for_each(|(target, wanted)| Mirror::install(engine, *target, *wanted))
    }

    fn targets(formulation: &formulation::Formulation) -> impl Iterator<Item = bound::Target> + '_ {
        let columns = formulation
            .map()
            .columns()
            .map(|(id, _)| bound::Target::Column(id.column()));
        let rows = formulation
            .rows()
            .iter()
            .map(|listed| bound::Target::Row(listed.id()));

        columns.chain(rows)
    }

    fn install(
        engine: &mut engine::Engine,
        target: bound::Target,
        (lower, upper): (i64, i64),
    ) -> Result<(), invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::mirror");
        let held = engine.bounds(target).ok_or_else(at)?;

        for (side, value, wider) in [
            (bound::Side::Lower, lower, held.lower() > lower),
            (bound::Side::Upper, upper, held.upper() < upper),
        ] {
            if wider {
                match engine
                    .relax(target, side, value)
                    .map_err(|error| invariant::Error::engine(&"search::lp::mirror", &error))?
                {
                    bound::Relaxed::Applied | bound::Relaxed::Unchanged => {}
                }
            }
        }
        for (side, value) in [(bound::Side::Lower, lower), (bound::Side::Upper, upper)] {
            let narrowed = match target {
                bound::Target::Column(col) => engine.tighten(col, side, value),
                bound::Target::Row(listed) => engine.restrict(listed, side, value),
            };
            if narrowed.map_err(|error| invariant::Error::engine(&"search::lp::mirror", &error))?
                == bound::Tightened::Empty
            {
                return Err(at());
            }
        }

        match engine
            .bounds(target)
            .is_some_and(|bounds| bounds.lower() == lower && bounds.upper() == upper)
        {
            true => Ok(()),
            false => Err(at()),
        }
    }
}

struct Renewal<'a> {
    lp: &'a mut lp::NodeLp,
}

impl<'a> Renewal<'a> {
    fn new(lp: &'a mut lp::NodeLp) -> Renewal<'a> {
        Renewal { lp }
    }

    fn reset_only(
        self,
        mark: lp::Mark,
        snapshot: &basis::Snapshot,
    ) -> Result<(), invariant::Error> {
        let at = &"search::lp::reset_on_fault";
        let ranges_changed = self.lp.trail.position().ranges() != mark.trail().ranges();
        self.lp
            .engine
            .renew(mark.engine(), snapshot)
            .map_err(|error| invariant::Error::engine(at, &error))?;
        self.lp.trail.truncate(mark.trail());
        self.lp.loaded = None;
        if ranges_changed {
            self.lp.formulation.bump_row_version();
        }
        if !self.lp.consistent() {
            return Err(invariant::Error::new(&"search::lp::reset_on_fault boxes"));
        }

        Ok(())
    }

    fn renew(self, mark: lp::Mark, snapshot: &basis::Snapshot) -> Result<(), invariant::Error> {
        let at = &"search::lp::renew";
        let ranges_changed = self.lp.trail.position().ranges() != mark.trail().ranges();
        self.lp
            .engine
            .renew(mark.engine(), snapshot)
            .map_err(|error| invariant::Error::engine(at, &error))?;
        self.lp.trail.truncate(mark.trail());
        if ranges_changed {
            self.lp.formulation.bump_row_version();
        }
        if !self.lp.consistent() {
            return Err(invariant::Error::new(&"search::lp::renew boxes"));
        }

        let solved = self
            .lp
            .engine
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(u32::MAX),
                },
                cutoff: None,
                bound: solve::Bound::Asked,
            })
            .map_err(|error| invariant::Error::engine(at, &error))?;

        match solved {
            outcome::Outcome::Optimal(_) => Ok(()),
            outcome::Outcome::Infeasible(_)
            | outcome::Outcome::Cutoff(_)
            | outcome::Outcome::Unsolved(_) => {
                Err(invariant::Error::new(&"search::lp::renew optimum"))
            }
        }
    }
}
