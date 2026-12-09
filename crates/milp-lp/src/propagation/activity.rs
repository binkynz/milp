//! Exact `i128` row min/max activity maintenance and deterministic domain propagation.
//!
//! # References
//!
//! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming
//!   problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use std::collections::BTreeSet;
use std::sync::Arc;

use milp_core::model::{column as model_col, problem, row as model_row};
use milp_core::space::validity;
use milp_core::{clock, domain};

use crate::propagation::{lists, row_activity};
use crate::structure::{self, graph, tables};

const MAX_CLIQUE_LEN: usize = 256;
const MAX_CLIQUE_WATCH_ENTRIES: usize = 32_768;
const MAX_IMPL_WATCH_ENTRIES: usize = 65_536;

/// Outcome of running activity-based bound propagation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PropagationVerdict {
    /// All active rows remain satisfiable over current column intervals.
    Holds,
    /// At least one variable interval became empty or a row activity range became infeasible.
    Empty,
}

/// Reversible checkpoint on [`ActivityPropagator`]'s trail.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActivityMark {
    trail_len: usize,
}

#[derive(Clone, Copy)]
enum RowSide {
    AtMost,
    AtLeast,
}

/// Origin rule that produced a [`PropagatedBound`] step.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PropagationOrigin {
    /// Single-row exact linear activity propagation on `PropagatedBound::row`.
    Row,
    /// Two-way single-choice generalized upper bound deduction using `link_index`.
    GubLink {
        /// Index of the propagating [`tables::GubLink`] in the attached slice.
        link_index: usize,
        /// Optional supporting clique row paired with `PropagatedBound::row`.
        clique_row: Option<model_row::Id>,
    },
    /// Binary literal clique (`AtMostOne` or `ExactlyOne`) deduction using `clique_index`.
    Clique {
        /// Index of the propagating [`graph::CliqueRecord`] in the global clique table.
        clique_index: usize,
        /// Optional supporting problem row paired with `PropagatedBound::row`.
        support_row: Option<model_row::Id>,
    },
    /// Binary-to-bound implication (or contrapositive) deduction using `record_index`.
    Implication {
        /// Index of the propagating [`graph::ImplicationRecord`] in the global implication graph.
        record_index: usize,
        /// Optional supporting problem row paired with `PropagatedBound::row`.
        support_row: Option<model_row::Id>,
    },
}

/// Bound tightening event produced by [`ActivityPropagator::propagate`] with its causing row.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PropagatedBound {
    /// Tightened column identifier.
    pub column: model_col::Id,
    /// Tightened bound side.
    pub side: domain::Side,
    /// Tightened exact integer bound value.
    pub value: i64,
    /// Problem row that implied this tightening.
    pub row: model_row::Id,
    /// Deduction origin (`Row` vs `GubLink`).
    pub origin: PropagationOrigin,
}

impl PropagatedBound {
    /// Creates a row-origin [`PropagatedBound`] record.
    #[must_use]
    pub const fn new(
        column: model_col::Id,
        side: domain::Side,
        value: i64,
        row: model_row::Id,
    ) -> Self {
        Self::with_origin(column, side, value, row, PropagationOrigin::Row)
    }

    /// Creates a [`PropagatedBound`] record carrying an explicit [`PropagationOrigin`].
    #[must_use]
    pub const fn with_origin(
        column: model_col::Id,
        side: domain::Side,
        value: i64,
        row: model_row::Id,
        origin: PropagationOrigin,
    ) -> Self {
        Self {
            column,
            side,
            value,
            row,
            origin,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TrailEntry {
    slot: usize,
    previous: row_activity::ColBox,
    event: Option<PropagatedBound>,
}

#[derive(Clone, Debug)]
struct IndexedGubLink {
    orig_index: usize,
    link: tables::GubLink,
}

#[derive(Clone, Debug)]
struct IndexedClique {
    orig_index: usize,
    record: graph::CliqueRecord,
}

#[derive(Clone, Copy, Debug)]
struct IndexedImplication {
    orig_index: usize,
    record: graph::ImplicationRecord,
}

#[derive(Clone, Debug)]
struct ActivityState {
    watch: Arc<lists::WatchLists<(usize, i64)>>,
    gub_links: Arc<[IndexedGubLink]>,
    gub_watch: Arc<lists::WatchLists<usize>>,
    cliques: Arc<[IndexedClique]>,
    clique_watch: Arc<lists::WatchLists<usize>>,
    implications: Arc<[IndexedImplication]>,
    impl_watch: Arc<lists::WatchLists<usize>>,
    boxes: Vec<row_activity::ColBox>,
    activities: Vec<row_activity::RowActivity>,
    max_spreads: Vec<Option<i128>>,
    queue: BTreeSet<usize>,
    gub_queue: BTreeSet<usize>,
    clique_queue: BTreeSet<usize>,
    impl_queue: BTreeSet<usize>,
    trail: Vec<TrailEntry>,
}

/// Deterministic `i128` activity propagator with variable-indexed watch lists over
/// [`problem::MipProblem`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ActivityPropagator<'p> {
    problem: &'p problem::MipProblem,
    state: ActivityState,
}

/// Owned reusable `i128` activity propagator holding an `Arc` handle to [`problem::MipProblem`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct OwnedActivityPropagator {
    problem: Arc<problem::MipProblem>,
    state: ActivityState,
}

impl OwnedActivityPropagator {
    /// Initializes an [`OwnedActivityPropagator`] over `problem` with an empty propagation queue.
    #[must_use]
    pub fn from_problem(problem: Arc<problem::MipProblem>) -> Self {
        Self::from_problem_with_gub_links(problem, &[])
    }

    /// Initializes an [`OwnedActivityPropagator`] over `problem` and globally-scoped `gub_links`
    /// with empty propagation queues.
    #[must_use]
    pub fn from_problem_with_gub_links(
        problem: Arc<problem::MipProblem>,
        gub_links: &[tables::GubLink],
    ) -> Self {
        let mut state = ActivityState::assemble_with_gubs(
            &problem,
            ActivityState::boxes_from_problem(&problem),
            gub_links,
        );
        state.queue.clear();
        state.gub_queue.clear();
        state.clique_queue.clear();
        state.impl_queue.clear();

        Self { problem, state }
    }

    /// Initializes an [`OwnedActivityPropagator`] over `problem` and globally-scoped
    /// `structure` tables with empty propagation queues.
    #[must_use]
    pub fn from_problem_with_structure(
        problem: Arc<problem::MipProblem>,
        structure_store: &structure::Structure,
    ) -> Self {
        let mut state = ActivityState::assemble_with_gubs(
            &problem,
            ActivityState::boxes_from_problem(&problem),
            structure_store.gub_links.records(),
        );
        let ncols = problem.columns().len();
        state.attach_cliques(&problem, ncols, structure_store.cliques.records());
        state.attach_implications(&problem, ncols, structure_store.implications.records());
        state.queue.clear();
        state.gub_queue.clear();
        state.clique_queue.clear();
        state.impl_queue.clear();

        Self { problem, state }
    }

    /// Schedules all rows, GUB links, cliques, and implications in `problem` for an initial root
    /// fixpoint propagation sweep.
    pub fn enqueue_all(&mut self) {
        self.state.queue.extend(0..self.problem.rows().len());
        self.state.gub_queue.extend(0..self.state.gub_links.len());
        self.state.clique_queue.extend(0..self.state.cliques.len());
        self.state
            .impl_queue
            .extend(0..self.state.implications.len());
    }

    /// Returns the currently active `(lower, upper)` endpoints for `column`.
    #[must_use]
    pub fn bounds(&self, column: model_col::Id) -> Option<(domain::Endpoint, domain::Endpoint)> {
        self.state.bounds(column)
    }

    /// Returns all row-justified bound tightenings recorded since the last `mark` / `undo`.
    #[must_use]
    pub fn propagated_bounds(&self) -> Vec<PropagatedBound> {
        self.state.propagated_bounds()
    }

    /// Captures a reversible [`ActivityMark`] on the bound trail.
    #[must_use]
    pub fn mark(&self) -> ActivityMark {
        self.state.mark()
    }

    /// Rewinds all bound tightenings made since `mark` and restores exact row activities.
    pub fn undo(&mut self, mark: ActivityMark) {
        self.state.undo(&self.problem, mark);
    }

    /// Tightens one side of `column` to `value` and schedules incident rows and GUB links.
    pub fn tighten(
        &mut self,
        column: model_col::Id,
        side: domain::Side,
        value: i64,
    ) -> PropagationVerdict {
        self.state
            .tighten_with_reason(&self.problem, column, side, value, None)
    }

    /// Runs deterministic fixpoint activity propagation up to `max_entries` scanned nonzeros.
    pub fn propagate(
        &mut self,
        max_entries: u64,
        clock: &mut clock::WorkClock,
    ) -> PropagationVerdict {
        self.state.propagate(&self.problem, max_entries, clock)
    }
}

impl<'p> ActivityPropagator<'p> {
    /// Initializes an [`ActivityPropagator`] over `problem`'s column bounds and rows.
    #[must_use]
    pub fn new(problem: &'p problem::MipProblem) -> Self {
        let boxes = ActivityState::boxes_from_problem(problem);

        Self {
            problem,
            state: ActivityState::assemble_with_gubs(problem, boxes, &[]),
        }
    }

    /// Initializes an [`ActivityPropagator`] over `problem` using explicit initial `bounds`.
    #[must_use]
    pub fn with_bounds(problem: &'p problem::MipProblem, bounds: &[domain::Bounds]) -> Self {
        let boxes: Vec<row_activity::ColBox> = problem
            .columns()
            .iter()
            .enumerate()
            .map(|(slot, (_, col))| {
                bounds.get(slot).copied().map_or_else(
                    || row_activity::ColBox::from_column(col),
                    |b| row_activity::ColBox::from_bounds(b, col.integrality()),
                )
            })
            .collect();

        Self {
            problem,
            state: ActivityState::assemble_with_gubs(problem, boxes, &[]),
        }
    }

    /// Attaches global `gub_links` to this propagator and schedules them in the fixpoint queue.
    #[must_use]
    pub fn with_gub_links(mut self, gub_links: &[tables::GubLink]) -> Self {
        self.state
            .attach_gub_links(self.problem.columns().len(), gub_links);
        self
    }

    /// Attaches globally-scoped binary literal `cliques` to this propagator and schedules them in
    /// the fixpoint queue.
    #[must_use]
    pub fn with_cliques(mut self, cliques: &[graph::CliqueRecord]) -> Self {
        self.state
            .attach_cliques(self.problem, self.problem.columns().len(), cliques);
        self
    }

    /// Attaches globally-scoped binary-to-bound `implications` to this propagator and schedules
    /// only fixed/tightened entries in the fixpoint queue.
    #[must_use]
    pub fn with_implications(mut self, implications: &[graph::ImplicationRecord]) -> Self {
        self.state
            .attach_implications(self.problem, self.problem.columns().len(), implications);
        self
    }

    /// Attaches globally-scoped GUB links, binary cliques, and bound implications from
    /// `structure_store` to this propagator.
    #[must_use]
    pub fn with_structure(self, structure_store: &structure::Structure) -> Self {
        self.with_gub_links(structure_store.gub_links.records())
            .with_cliques(structure_store.cliques.records())
            .with_implications(structure_store.implications.records())
    }

    /// Returns the variable-indexed watch lists mapping column slots to `(row_slot, coeff)`.
    #[must_use]
    pub fn watch_lists(&self) -> &lists::WatchLists<(usize, i64)> {
        &self.state.watch
    }

    /// Returns the current [`row_activity::RowActivity`] for row `row_slot`, if in range.
    #[must_use]
    pub fn row_activity(&self, row_slot: usize) -> Option<row_activity::RowActivity> {
        self.state.activities.get(row_slot).copied()
    }

    /// Returns the currently active `(lower, upper)` endpoints for `column`.
    #[must_use]
    pub fn bounds(&self, column: model_col::Id) -> Option<(domain::Endpoint, domain::Endpoint)> {
        self.state.bounds(column)
    }

    /// Returns all row-justified bound tightenings recorded since initialization or the last `undo`,
    /// in chronological propagation order.
    #[must_use]
    pub fn propagated_bounds(&self) -> Vec<PropagatedBound> {
        self.state.propagated_bounds()
    }

    /// Captures a reversible [`ActivityMark`] on the bound trail.
    #[must_use]
    pub fn mark(&self) -> ActivityMark {
        self.state.mark()
    }

    /// Rewinds all bound tightenings made since `mark` and restores exact row activities.
    pub fn undo(&mut self, mark: ActivityMark) {
        self.state.undo(self.problem, mark);
    }

    /// Tightens one side of `column` to `value` and schedules incident rows for propagation.
    pub fn tighten(
        &mut self,
        column: model_col::Id,
        side: domain::Side,
        value: i64,
    ) -> PropagationVerdict {
        self.state
            .tighten_with_reason(self.problem, column, side, value, None)
    }

    /// Runs deterministic fixpoint activity propagation up to `max_entries` scanned nonzeros,
    /// recording work into `clock`.
    pub fn propagate(
        &mut self,
        max_entries: u64,
        clock: &mut clock::WorkClock,
    ) -> PropagationVerdict {
        self.state.propagate(self.problem, max_entries, clock)
    }
}

impl ActivityState {
    fn boxes_from_problem(problem: &problem::MipProblem) -> Vec<row_activity::ColBox> {
        problem
            .columns()
            .iter()
            .map(|(_, col)| row_activity::ColBox::from_column(col))
            .collect()
    }

    fn assemble_with_gubs(
        problem: &problem::MipProblem,
        boxes: Vec<row_activity::ColBox>,
        raw_gubs: &[tables::GubLink],
    ) -> Self {
        let watch = Arc::new(lists::WatchLists::build(problem.columns().len(), || {
            problem.rows().iter().flat_map(|(r_id, row)| {
                row.terms()
                    .iter()
                    .map(move |&(col, coeff)| (col.slot(), (r_id.slot(), coeff)))
            })
        }));
        let activities: Vec<row_activity::RowActivity> = problem
            .rows()
            .iter()
            .map(|(_, row)| row_activity::RowActivity::compute(row.terms(), &boxes))
            .collect();
        let max_spreads: Vec<Option<i128>> = problem
            .rows()
            .iter()
            .map(|(_, row)| {
                let mut best: Option<i128> = Some(0);
                for &(col, coeff) in row.terms() {
                    if coeff == 0 {
                        continue;
                    }
                    let &cbox = boxes.get(col.slot())?;
                    let (lo, hi) = row_activity::RowActivity::term_ends(coeff, cbox);
                    let (Some(lo), Some(hi)) = (lo, hi) else {
                        return None;
                    };
                    let spread = hi.checked_sub(lo)?;
                    if let Some(cur) = best {
                        best = Some(cur.max(spread));
                    }
                }
                best
            })
            .collect();
        let queue: BTreeSet<usize> = (0..problem.rows().len()).collect();

        let mut state = Self {
            watch,
            gub_links: Arc::from([]),
            gub_watch: Arc::new(lists::WatchLists::default()),
            cliques: Arc::from([]),
            clique_watch: Arc::new(lists::WatchLists::default()),
            implications: Arc::from([]),
            impl_watch: Arc::new(lists::WatchLists::default()),
            boxes,
            activities,
            max_spreads,
            queue,
            gub_queue: BTreeSet::new(),
            clique_queue: BTreeSet::new(),
            impl_queue: BTreeSet::new(),
            trail: Vec::new(),
        };
        if !raw_gubs.is_empty() {
            state.attach_gub_links(problem.columns().len(), raw_gubs);
        }

        state
    }

    fn attach_gub_links(&mut self, ncols: usize, raw_gubs: &[tables::GubLink]) {
        if raw_gubs.is_empty() || ncols == 0 {
            return;
        }
        let indexed: Vec<IndexedGubLink> = raw_gubs
            .iter()
            .enumerate()
            .filter(|(_, link)| link.validity.region() == validity::Region::Global)
            .map(|(orig_index, link)| IndexedGubLink {
                orig_index,
                link: link.clone(),
            })
            .collect();
        if indexed.is_empty() {
            return;
        }
        let gub_links: Arc<[IndexedGubLink]> = indexed.into();
        let gub_watch = Arc::new(lists::WatchLists::build(ncols, || {
            gub_links.iter().enumerate().flat_map(|(pos, entry)| {
                let link = &entry.link;
                std::iter::once((link.target.slot(), pos)).chain(
                    link.terms
                        .iter()
                        .map(move |t| (t.literal.column.slot(), pos)),
                )
            })
        }));
        self.gub_queue = (0..gub_links.len()).collect();
        self.gub_links = gub_links;
        self.gub_watch = gub_watch;
    }

    fn attach_cliques(
        &mut self,
        problem: &problem::MipProblem,
        ncols: usize,
        raw_cliques: &[graph::CliqueRecord],
    ) {
        if raw_cliques.is_empty() || ncols == 0 {
            return;
        }
        let mut watched_entries = 0_usize;
        let mut indexed = Vec::new();
        for (orig_index, rec) in raw_cliques.iter().enumerate() {
            if rec.validity.region() != validity::Region::Global
                || rec.members.len() < 2
                || rec.members.len() > MAX_CLIQUE_LEN
                || !rec.members.iter().all(|m| m.column.slot() < ncols)
            {
                continue;
            }
            if watched_entries.saturating_add(rec.members.len()) > MAX_CLIQUE_WATCH_ENTRIES {
                break;
            }
            watched_entries = watched_entries.saturating_add(rec.members.len());
            indexed.push(IndexedClique {
                orig_index,
                record: rec.clone(),
            });
        }
        if indexed.is_empty() {
            return;
        }
        let cliques: Arc<[IndexedClique]> = indexed.into();
        let clique_watch = Arc::new(lists::WatchLists::build(ncols, || {
            cliques.iter().enumerate().flat_map(|(pos, entry)| {
                entry
                    .record
                    .members
                    .iter()
                    .map(move |m| (m.column.slot(), pos))
            })
        }));
        self.clique_queue.clear();
        seed_structure_queue(problem, &self.boxes, &clique_watch, &mut self.clique_queue);
        self.cliques = cliques;
        self.clique_watch = clique_watch;
    }

    fn attach_implications(
        &mut self,
        problem: &problem::MipProblem,
        ncols: usize,
        raw_implications: &[graph::ImplicationRecord],
    ) {
        if raw_implications.is_empty() || ncols == 0 {
            return;
        }
        let mut watched_entries = 0_usize;
        let mut indexed = Vec::new();
        for (orig_index, rec) in raw_implications.iter().enumerate() {
            if rec.validity.region() != validity::Region::Global
                || rec.antecedent.slot() >= ncols
                || (rec.when_zero.is_none() && rec.when_one.is_none())
            {
                continue;
            }
            let z_ok = rec.when_zero.is_none_or(|b| b.column.slot() < ncols);
            let o_ok = rec.when_one.is_none_or(|b| b.column.slot() < ncols);
            if !z_ok || !o_ok {
                continue;
            }
            let entries = 1_usize
                + usize::from(rec.when_zero.is_some())
                + usize::from(rec.when_one.is_some());
            if watched_entries.saturating_add(entries) > MAX_IMPL_WATCH_ENTRIES {
                break;
            }
            watched_entries = watched_entries.saturating_add(entries);
            indexed.push(IndexedImplication {
                orig_index,
                record: *rec,
            });
        }
        if indexed.is_empty() {
            return;
        }
        let implications: Arc<[IndexedImplication]> = indexed.into();
        let impl_watch = Arc::new(lists::WatchLists::build(ncols, || {
            implications.iter().enumerate().flat_map(|(pos, entry)| {
                let r = &entry.record;
                std::iter::once((r.antecedent.slot(), pos))
                    .chain(r.when_zero.into_iter().map(move |b| (b.column.slot(), pos)))
                    .chain(r.when_one.into_iter().map(move |b| (b.column.slot(), pos)))
            })
        }));
        self.impl_queue.clear();
        seed_structure_queue(problem, &self.boxes, &impl_watch, &mut self.impl_queue);
        self.implications = implications;
        self.impl_watch = impl_watch;
    }

    fn bounds(&self, column: model_col::Id) -> Option<(domain::Endpoint, domain::Endpoint)> {
        self.boxes.get(column.slot()).map(|b| (b.lower, b.upper))
    }

    fn propagated_bounds(&self) -> Vec<PropagatedBound> {
        self.trail.iter().filter_map(|e| e.event).collect()
    }

    fn mark(&self) -> ActivityMark {
        ActivityMark {
            trail_len: self.trail.len(),
        }
    }

    fn undo(&mut self, problem: &problem::MipProblem, mark: ActivityMark) {
        while self.trail.len() > mark.trail_len {
            let Some(entry) = self.trail.pop() else {
                break;
            };
            self.set_box(problem, entry.slot, entry.previous);
        }
        self.queue.clear();
        self.gub_queue.clear();
        self.clique_queue.clear();
        self.impl_queue.clear();
    }

    fn tighten_with_reason(
        &mut self,
        problem: &problem::MipProblem,
        column: model_col::Id,
        side: domain::Side,
        value: i64,
        reason: Option<model_row::Id>,
    ) -> PropagationVerdict {
        let origin_reason = reason.map(|row| (row, PropagationOrigin::Row));
        self.tighten_with_origin(problem, column, side, value, origin_reason)
    }

    fn tighten_with_origin(
        &mut self,
        problem: &problem::MipProblem,
        column: model_col::Id,
        side: domain::Side,
        value: i64,
        reason: Option<(model_row::Id, PropagationOrigin)>,
    ) -> PropagationVerdict {
        let Some(current) = self.boxes.get(column.slot()).copied() else {
            return PropagationVerdict::Holds;
        };
        if !domain::Bounds::admits(i128::from(value)) {
            return PropagationVerdict::Empty;
        }
        let next = match side {
            domain::Side::Lower => {
                if current.lower.finite().is_some_and(|lo| value <= lo) {
                    return PropagationVerdict::Holds;
                }
                if current.upper.finite().is_some_and(|hi| value > hi) {
                    return PropagationVerdict::Empty;
                }
                row_activity::ColBox {
                    lower: domain::Endpoint::Finite(value),
                    ..current
                }
            }
            domain::Side::Upper => {
                if current.upper.finite().is_some_and(|hi| value >= hi) {
                    return PropagationVerdict::Holds;
                }
                if current.lower.finite().is_some_and(|lo| value < lo) {
                    return PropagationVerdict::Empty;
                }
                row_activity::ColBox {
                    upper: domain::Endpoint::Finite(value),
                    ..current
                }
            }
        };

        let event = reason
            .map(|(row, origin)| PropagatedBound::with_origin(column, side, value, row, origin));
        self.trail.push(TrailEntry {
            slot: column.slot(),
            previous: current,
            event,
        });
        self.set_box(problem, column.slot(), next);
        for &(row_slot, _) in self.watch.get(column.slot()) {
            self.queue.insert(row_slot);
        }
        for &gub_pos in self.gub_watch.get(column.slot()) {
            self.gub_queue.insert(gub_pos);
        }
        for &clique_pos in self.clique_watch.get(column.slot()) {
            self.clique_queue.insert(clique_pos);
        }
        for &impl_pos in self.impl_watch.get(column.slot()) {
            self.impl_queue.insert(impl_pos);
        }

        PropagationVerdict::Holds
    }

    fn propagate(
        &mut self,
        problem: &problem::MipProblem,
        max_entries: u64,
        clock: &mut clock::WorkClock,
    ) -> PropagationVerdict {
        let mut scanned = 0_u64;
        loop {
            if let Some(row_slot) = self.queue.pop_first() {
                if scanned >= max_entries {
                    break;
                }
                if self.propagate_row(problem, row_slot, &mut scanned, clock)
                    == PropagationVerdict::Empty
                {
                    return PropagationVerdict::Empty;
                }
                continue;
            }
            if let Some(gub_pos) = self.gub_queue.pop_first() {
                if scanned >= max_entries {
                    break;
                }
                if self.propagate_gub_link(problem, gub_pos, &mut scanned, clock)
                    == PropagationVerdict::Empty
                {
                    return PropagationVerdict::Empty;
                }
                continue;
            }
            if let Some(clique_pos) = self.clique_queue.pop_first() {
                if scanned >= max_entries {
                    break;
                }
                if self.propagate_clique(problem, clique_pos, &mut scanned, clock)
                    == PropagationVerdict::Empty
                {
                    return PropagationVerdict::Empty;
                }
                continue;
            }
            if let Some(impl_pos) = self.impl_queue.pop_first() {
                if scanned >= max_entries {
                    break;
                }
                if self.propagate_implication(problem, impl_pos, &mut scanned, clock)
                    == PropagationVerdict::Empty
                {
                    return PropagationVerdict::Empty;
                }
                continue;
            }
            break;
        }

        PropagationVerdict::Holds
    }

    fn propagate_row(
        &mut self,
        problem: &problem::MipProblem,
        row_slot: usize,
        scanned: &mut u64,
        clock: &mut clock::WorkClock,
    ) -> PropagationVerdict {
        let Some(row_id) = u32::try_from(row_slot).ok().map(model_row::Id::new) else {
            return PropagationVerdict::Holds;
        };
        let Some(row) = problem.rows().get(row_id) else {
            return PropagationVerdict::Holds;
        };
        let Some(act) = self.activities.get(row_slot).copied() else {
            return PropagationVerdict::Holds;
        };
        if act.overflow_terms > 0 {
            return PropagationVerdict::Holds;
        }
        let (row_lo, row_hi) = row.bounds();
        if act.free_min == 0 && row_hi.is_some_and(|u| act.min_finite > i128::from(u)) {
            return PropagationVerdict::Empty;
        }
        if act.free_max == 0 && row_lo.is_some_and(|l| act.max_finite < i128::from(l)) {
            return PropagationVerdict::Empty;
        }

        let max_sp = self.max_spreads.get(row_slot).copied().flatten();
        let check_hi = row_hi.filter(|&u| {
            act.free_min <= 1
                && (act.free_max > 0 || act.max_finite > i128::from(u))
                && (act.free_min > 0
                    || max_sp.is_none_or(|ms| i128::from(u).saturating_sub(act.min_finite) < ms))
        });
        let check_lo = row_lo.filter(|&l| {
            act.free_max <= 1
                && (act.free_min > 0 || act.min_finite < i128::from(l))
                && (act.free_max > 0
                    || max_sp.is_none_or(|ms| act.max_finite.saturating_sub(i128::from(l)) < ms))
        });
        if check_hi.is_none() && check_lo.is_none() {
            return PropagationVerdict::Holds;
        }

        let term_count = u64::try_from(row.terms().len()).unwrap_or(u64::MAX);
        *scanned = scanned.saturating_add(term_count);
        clock.record(clock::CounterFamily::Propagation, term_count);

        for &(col, coeff) in row.terms() {
            if coeff == 0 {
                continue;
            }
            let Some(cbox) = self.boxes.get(col.slot()).copied() else {
                continue;
            };
            let (term_lo, term_hi) = row_activity::RowActivity::term_ends(coeff, cbox);
            if let Some(hi) = check_hi {
                let rest_min = match (act.free_min, term_lo) {
                    (0, Some(v)) => act.min_finite.checked_sub(v),
                    (1, None) => Some(act.min_finite),
                    _ => None,
                };
                if let Some(rm) = rest_min
                    && let Some(slack) = i128::from(hi).checked_sub(rm)
                    && self.apply_implied(
                        problem,
                        col,
                        i128::from(coeff),
                        (slack, RowSide::AtMost),
                        cbox.integrality,
                        (row_id, PropagationOrigin::Row),
                    ) == PropagationVerdict::Empty
                {
                    return PropagationVerdict::Empty;
                }
            }
            if let Some(lo) = check_lo {
                let rest_max = match (act.free_max, term_hi) {
                    (0, Some(v)) => act.max_finite.checked_sub(v),
                    (1, None) => Some(act.max_finite),
                    _ => None,
                };
                if let Some(rm) = rest_max
                    && let Some(slack) = i128::from(lo).checked_sub(rm)
                    && self.apply_implied(
                        problem,
                        col,
                        i128::from(coeff),
                        (slack, RowSide::AtLeast),
                        cbox.integrality,
                        (row_id, PropagationOrigin::Row),
                    ) == PropagationVerdict::Empty
                {
                    return PropagationVerdict::Empty;
                }
            }
        }

        PropagationVerdict::Holds
    }

    fn propagate_gub_link(
        &mut self,
        problem: &problem::MipProblem,
        gub_pos: usize,
        scanned: &mut u64,
        clock: &mut clock::WorkClock,
    ) -> PropagationVerdict {
        let links = Arc::clone(&self.gub_links);
        let Some(entry) = links.get(gub_pos) else {
            return PropagationVerdict::Holds;
        };
        let link = &entry.link;
        if link.target_coeff == 0 {
            return PropagationVerdict::Holds;
        }

        let term_count = u64::try_from(link.terms.len().saturating_add(1)).unwrap_or(u64::MAX);
        let mut charge_work = |scanned: &mut u64| {
            *scanned = scanned.saturating_add(term_count);
            clock.record(clock::CounterFamily::Propagation, term_count);
        };

        let mut fixed_one_count = 0_usize;
        let mut forced_weight = 0_i128;
        let mut active_count = 0_usize;
        let mut min_active_w = i128::MAX;
        let mut max_active_w = i128::MIN;
        let mut last_active: Option<graph::BinaryLiteral> = None;

        for term in &link.terms {
            let Some(cbox) = self.boxes.get(term.literal.column.slot()).copied() else {
                return PropagationVerdict::Holds;
            };
            if let (Some(lo), Some(hi)) = (cbox.lower.finite(), cbox.upper.finite())
                && lo > hi
            {
                charge_work(scanned);
                return PropagationVerdict::Empty;
            }
            let (is_one, can_be_one) = match term.literal.polarity {
                graph::LiteralPolarity::Positive => (
                    cbox.lower.finite().is_some_and(|lo| lo >= 1),
                    !cbox.upper.finite().is_some_and(|hi| hi <= 0),
                ),
                graph::LiteralPolarity::Negative => (
                    cbox.upper.finite().is_some_and(|hi| hi <= 0),
                    !cbox.lower.finite().is_some_and(|lo| lo >= 1),
                ),
            };
            if is_one && !can_be_one {
                charge_work(scanned);
                return PropagationVerdict::Empty;
            }
            if is_one {
                fixed_one_count = fixed_one_count.saturating_add(1);
                if fixed_one_count >= 2 {
                    charge_work(scanned);
                    return PropagationVerdict::Empty;
                }
                forced_weight = term.weight;
            } else if can_be_one {
                active_count = active_count.saturating_add(1);
                min_active_w = min_active_w.min(term.weight);
                max_active_w = max_active_w.max(term.weight);
                last_active = Some(term.literal);
            }
        }

        let (s_min, s_max) = if fixed_one_count == 1 {
            (forced_weight, forced_weight)
        } else if active_count == 0 {
            match link.clique_sense {
                graph::CliqueSense::ExactlyOne => {
                    charge_work(scanned);
                    return PropagationVerdict::Empty;
                }
                graph::CliqueSense::AtMostOne => (0, 0),
            }
        } else {
            match link.clique_sense {
                graph::CliqueSense::ExactlyOne => (min_active_w, max_active_w),
                graph::CliqueSense::AtMostOne => (min_active_w.min(0), max_active_w.max(0)),
            }
        };

        let Some(x_box) = self.boxes.get(link.target.slot()).copied() else {
            return PropagationVerdict::Holds;
        };
        let (min_ax, max_ax) = scaled_endpoints(x_box, link.target_coeff);
        let empty_hi = link
            .upper
            .zip(min_ax)
            .and_then(|(u, m)| u.checked_add(s_max).map(|r| m > r))
            .unwrap_or(false);
        let empty_lo = link
            .lower
            .zip(max_ax)
            .and_then(|(l, m)| l.checked_add(s_min).map(|r| m < r))
            .unwrap_or(false);

        let tighten_hi = link
            .upper
            .and_then(|u| u.checked_add(s_max))
            .and_then(|rhs| {
                compute_implied_bound(link.target_coeff, (rhs, RowSide::AtMost), x_box.integrality)
            })
            .filter(|&(side, val)| would_tighten_or_conflict(x_box, side, val));
        let tighten_lo = link
            .lower
            .and_then(|l| l.checked_add(s_min))
            .and_then(|rhs| {
                compute_implied_bound(
                    link.target_coeff,
                    (rhs, RowSide::AtLeast),
                    x_box.integrality,
                )
            })
            .filter(|&(side, val)| would_tighten_or_conflict(x_box, side, val));
        let can_filter = fixed_one_count == 0
            && active_count > 0
            && (link
                .upper
                .zip(min_ax)
                .and_then(|(hi, m)| hi.checked_add(min_active_w).map(|r| m > r))
                .unwrap_or(false)
                || link
                    .lower
                    .zip(max_ax)
                    .and_then(|(lo, m)| lo.checked_add(max_active_w).map(|r| m < r))
                    .unwrap_or(false)
                || (link.clique_sense == graph::CliqueSense::ExactlyOne
                    && link.clique_row.is_none()
                    && active_count == 1));
        if !empty_hi && !empty_lo && tighten_hi.is_none() && tighten_lo.is_none() && !can_filter {
            return PropagationVerdict::Holds;
        }

        charge_work(scanned);
        if empty_hi || empty_lo {
            return PropagationVerdict::Empty;
        }

        let origin = PropagationOrigin::GubLink {
            link_index: entry.orig_index,
            clique_row: link.clique_row,
        };
        if let Some((side, bound)) = tighten_hi
            && self.tighten_with_origin(problem, link.target, side, bound, Some((link.row, origin)))
                == PropagationVerdict::Empty
        {
            return PropagationVerdict::Empty;
        }
        if let Some((side, bound)) = tighten_lo
            && self.tighten_with_origin(problem, link.target, side, bound, Some((link.row, origin)))
                == PropagationVerdict::Empty
        {
            return PropagationVerdict::Empty;
        }

        if fixed_one_count > 0 || active_count == 0 {
            return PropagationVerdict::Holds;
        }

        let Some(x_box_after) = self.boxes.get(link.target.slot()).copied() else {
            return PropagationVerdict::Holds;
        };
        let (min_ax, max_ax) = scaled_endpoints(x_box_after, link.target_coeff);
        if min_ax.is_none() && max_ax.is_none() {
            return PropagationVerdict::Holds;
        }

        let mut remaining_active = 0_usize;
        let mut sole_survivor: Option<graph::BinaryLiteral> = None;
        for term in &link.terms {
            let Some(cbox) = self.boxes.get(term.literal.column.slot()).copied() else {
                continue;
            };
            let (is_one, can_be_one) = match term.literal.polarity {
                graph::LiteralPolarity::Positive => (
                    cbox.lower.finite().is_some_and(|lo| lo >= 1),
                    !cbox.upper.finite().is_some_and(|hi| hi <= 0),
                ),
                graph::LiteralPolarity::Negative => (
                    cbox.upper.finite().is_some_and(|hi| hi <= 0),
                    !cbox.lower.finite().is_some_and(|lo| lo >= 1),
                ),
            };
            if is_one || !can_be_one {
                continue;
            }
            let violates_hi = link
                .upper
                .zip(min_ax)
                .and_then(|(hi, m)| hi.checked_add(term.weight).map(|rhs| m > rhs))
                .unwrap_or(false);
            let violates_lo = link
                .lower
                .zip(max_ax)
                .and_then(|(lo, m)| lo.checked_add(term.weight).map(|rhs| m < rhs))
                .unwrap_or(false);
            if violates_hi || violates_lo {
                let (side, val) = match term.literal.polarity {
                    graph::LiteralPolarity::Positive => (domain::Side::Upper, 0_i64),
                    graph::LiteralPolarity::Negative => (domain::Side::Lower, 1_i64),
                };
                if self.tighten_with_origin(
                    problem,
                    term.literal.column,
                    side,
                    val,
                    Some((link.row, origin)),
                ) == PropagationVerdict::Empty
                {
                    return PropagationVerdict::Empty;
                }
            } else {
                remaining_active = remaining_active.saturating_add(1);
                sole_survivor = Some(term.literal);
            }
        }

        if link.clique_sense == graph::CliqueSense::ExactlyOne {
            if remaining_active == 0 {
                return PropagationVerdict::Empty;
            }
            let survivor = if active_count == 1 {
                last_active
            } else if remaining_active == 1 {
                sole_survivor
            } else {
                None
            };
            if link.clique_row.is_none()
                && let Some(lit) = survivor
            {
                let (side, val) = match lit.polarity {
                    graph::LiteralPolarity::Positive => (domain::Side::Lower, 1_i64),
                    graph::LiteralPolarity::Negative => (domain::Side::Upper, 0_i64),
                };
                if self.tighten_with_origin(
                    problem,
                    lit.column,
                    side,
                    val,
                    Some((link.row, origin)),
                ) == PropagationVerdict::Empty
                {
                    return PropagationVerdict::Empty;
                }
            }
        }

        PropagationVerdict::Holds
    }

    fn propagate_clique(
        &mut self,
        problem: &problem::MipProblem,
        clique_pos: usize,
        scanned: &mut u64,
        clock: &mut clock::WorkClock,
    ) -> PropagationVerdict {
        let Some(entry) = self.cliques.get(clique_pos).cloned() else {
            return PropagationVerdict::Holds;
        };
        let rec = &entry.record;
        let member_count = rec.members.len();
        if member_count < 2 {
            return PropagationVerdict::Holds;
        }

        let mut fixed_one_pos: Option<usize> = None;
        let mut free_count = 0_usize;
        let mut sole_free: Option<graph::BinaryLiteral> = None;
        let mut unfixed_nonzeros = 0_usize;

        for (pos, &member) in rec.members.iter().enumerate() {
            let Some(cbox) = self.boxes.get(member.column.slot()).copied() else {
                continue;
            };
            if cbox.integrality != model_col::Integrality::Integer {
                continue;
            }
            let (is_one, is_zero) = match member.polarity {
                graph::LiteralPolarity::Positive => (
                    cbox.lower.finite().is_some_and(|lo| lo >= 1),
                    cbox.upper.finite().is_some_and(|hi| hi <= 0),
                ),
                graph::LiteralPolarity::Negative => (
                    cbox.upper.finite().is_some_and(|hi| hi <= 0),
                    cbox.lower.finite().is_some_and(|lo| lo >= 1),
                ),
            };
            if is_one && is_zero {
                return PropagationVerdict::Empty;
            }
            if is_one {
                if fixed_one_pos.is_some() {
                    let cost = u64::try_from(member_count).unwrap_or(1);
                    *scanned = scanned.saturating_add(cost);
                    clock.record(clock::CounterFamily::Propagation, cost);
                    return PropagationVerdict::Empty;
                }
                fixed_one_pos = Some(pos);
            } else if !is_zero {
                free_count = free_count.saturating_add(1);
                unfixed_nonzeros = unfixed_nonzeros.saturating_add(1);
                sole_free = Some(member);
            }
        }

        let needs_empty_sos1 = fixed_one_pos.is_none()
            && rec.sense == graph::CliqueSense::ExactlyOne
            && free_count == 0;
        let needs_force_sole = fixed_one_pos.is_none()
            && rec.sense == graph::CliqueSense::ExactlyOne
            && free_count == 1;
        let needs_force_others = fixed_one_pos.is_some() && unfixed_nonzeros > 0;
        if !needs_empty_sos1 && !needs_force_sole && !needs_force_others {
            return PropagationVerdict::Holds;
        }

        let cost = u64::try_from(member_count).unwrap_or(1);
        *scanned = scanned.saturating_add(cost);
        clock.record(clock::CounterFamily::Propagation, cost);

        if needs_empty_sos1 {
            return PropagationVerdict::Empty;
        }

        let origin = PropagationOrigin::Clique {
            clique_index: entry.orig_index,
            support_row: rec.support_row,
        };
        let reason_row = rec.support_row.unwrap_or_else(|| model_row::Id::new(0));

        if let Some(one_pos) = fixed_one_pos {
            for (pos, &member) in rec.members.iter().enumerate() {
                if pos == one_pos {
                    continue;
                }
                let Some(cbox) = self.boxes.get(member.column.slot()).copied() else {
                    continue;
                };
                if cbox.integrality != model_col::Integrality::Integer {
                    continue;
                }
                let is_zero = match member.polarity {
                    graph::LiteralPolarity::Positive => {
                        cbox.upper.finite().is_some_and(|hi| hi <= 0)
                    }
                    graph::LiteralPolarity::Negative => {
                        cbox.lower.finite().is_some_and(|lo| lo >= 1)
                    }
                };
                if is_zero {
                    continue;
                }
                let (side, val) = match member.polarity {
                    graph::LiteralPolarity::Positive => (domain::Side::Upper, 0_i64),
                    graph::LiteralPolarity::Negative => (domain::Side::Lower, 1_i64),
                };
                if self.tighten_with_origin(
                    problem,
                    member.column,
                    side,
                    val,
                    Some((reason_row, origin)),
                ) == PropagationVerdict::Empty
                {
                    return PropagationVerdict::Empty;
                }
            }
        } else if needs_force_sole && let Some(sole) = sole_free {
            let (side, val) = match sole.polarity {
                graph::LiteralPolarity::Positive => (domain::Side::Lower, 1_i64),
                graph::LiteralPolarity::Negative => (domain::Side::Upper, 0_i64),
            };
            if self.tighten_with_origin(problem, sole.column, side, val, Some((reason_row, origin)))
                == PropagationVerdict::Empty
            {
                return PropagationVerdict::Empty;
            }
        }

        PropagationVerdict::Holds
    }

    fn propagate_implication(
        &mut self,
        problem: &problem::MipProblem,
        impl_pos: usize,
        scanned: &mut u64,
        clock: &mut clock::WorkClock,
    ) -> PropagationVerdict {
        let Some(entry) = self.implications.get(impl_pos).copied() else {
            return PropagationVerdict::Holds;
        };
        let rec = entry.record;
        let Some(ant_box) = self.boxes.get(rec.antecedent.slot()).copied() else {
            return PropagationVerdict::Holds;
        };
        if ant_box.integrality != model_col::Integrality::Integer {
            return PropagationVerdict::Holds;
        }
        let is_zero = ant_box.upper.finite().is_some_and(|hi| hi <= 0);
        let is_one = ant_box.lower.finite().is_some_and(|lo| lo >= 1);
        if is_zero && is_one {
            return PropagationVerdict::Empty;
        }

        let origin = PropagationOrigin::Implication {
            record_index: entry.orig_index,
            support_row: rec.support_row,
        };
        let reason_row = rec.support_row.unwrap_or_else(|| model_row::Id::new(0));

        if is_zero {
            if let Some(imp) = rec.when_zero
                && let Some(cbox) = self.boxes.get(imp.column.slot()).copied()
                && would_tighten_or_conflict(cbox, imp.side, imp.value)
            {
                *scanned = scanned.saturating_add(1);
                clock.record(clock::CounterFamily::Propagation, 1);
                if self.tighten_with_origin(
                    problem,
                    imp.column,
                    imp.side,
                    imp.value,
                    Some((reason_row, origin)),
                ) == PropagationVerdict::Empty
                {
                    return PropagationVerdict::Empty;
                }
            }
            return PropagationVerdict::Holds;
        }

        if is_one {
            if let Some(imp) = rec.when_one
                && let Some(cbox) = self.boxes.get(imp.column.slot()).copied()
                && would_tighten_or_conflict(cbox, imp.side, imp.value)
            {
                *scanned = scanned.saturating_add(1);
                clock.record(clock::CounterFamily::Propagation, 1);
                if self.tighten_with_origin(
                    problem,
                    imp.column,
                    imp.side,
                    imp.value,
                    Some((reason_row, origin)),
                ) == PropagationVerdict::Empty
                {
                    return PropagationVerdict::Empty;
                }
            }
            return PropagationVerdict::Holds;
        }

        // Antecedent is free in [0, 1]; check binary contrapositives when a consequent bound is
        // already incompatible with its current column box.
        let ant_binary = ant_box.lower.finite().is_some_and(|lo| lo >= 0)
            && ant_box.upper.finite().is_some_and(|hi| hi <= 1);
        if !ant_binary {
            return PropagationVerdict::Holds;
        }
        if let Some(imp) = rec.when_one
            && let Some(cbox) = self.boxes.get(imp.column.slot()).copied()
            && implication_violated(cbox, problem.columns().get(imp.column), imp)
        {
            *scanned = scanned.saturating_add(1);
            clock.record(clock::CounterFamily::Propagation, 1);
            if self.tighten_with_origin(
                problem,
                rec.antecedent,
                domain::Side::Upper,
                0,
                Some((reason_row, origin)),
            ) == PropagationVerdict::Empty
            {
                return PropagationVerdict::Empty;
            }
            return PropagationVerdict::Holds;
        }
        if let Some(imp) = rec.when_zero
            && let Some(cbox) = self.boxes.get(imp.column.slot()).copied()
            && implication_violated(cbox, problem.columns().get(imp.column), imp)
        {
            *scanned = scanned.saturating_add(1);
            clock.record(clock::CounterFamily::Propagation, 1);
            if self.tighten_with_origin(
                problem,
                rec.antecedent,
                domain::Side::Lower,
                1,
                Some((reason_row, origin)),
            ) == PropagationVerdict::Empty
            {
                return PropagationVerdict::Empty;
            }
        }

        PropagationVerdict::Holds
    }

    fn apply_implied(
        &mut self,
        problem: &problem::MipProblem,
        col: model_col::Id,
        a: i128,
        slack: (i128, RowSide),
        integrality: model_col::Integrality,
        reason: (model_row::Id, PropagationOrigin),
    ) -> PropagationVerdict {
        let Some((side, bound)) = compute_implied_bound(a, slack, integrality) else {
            return PropagationVerdict::Holds;
        };

        self.tighten_with_origin(problem, col, side, bound, Some(reason))
    }

    fn set_box(&mut self, problem: &problem::MipProblem, slot: usize, next: row_activity::ColBox) {
        let Some(prev) = self.boxes.get(slot).copied() else {
            return;
        };
        if let Some(dst) = self.boxes.get_mut(slot) {
            *dst = next;
        }
        self.update_activities(problem, slot, prev, next);
    }

    fn update_activities(
        &mut self,
        problem: &problem::MipProblem,
        slot: usize,
        prev: row_activity::ColBox,
        next: row_activity::ColBox,
    ) {
        for &(row_slot, coeff) in self.watch.get(slot) {
            if let Some(act) = self.activities.get_mut(row_slot)
                && !act.update_term(coeff, prev, next)
                && let Some(row_id) = u32::try_from(row_slot).ok().map(model_row::Id::new)
                && let Some(row) = problem.rows().get(row_id)
            {
                *act = row_activity::RowActivity::compute(row.terms(), &self.boxes);
            }
        }
    }
}

fn scaled_endpoints(cbox: row_activity::ColBox, a_x: i128) -> (Option<i128>, Option<i128>) {
    let lo_end = cbox
        .lower
        .finite()
        .and_then(|v| a_x.checked_mul(i128::from(v)));
    let hi_end = cbox
        .upper
        .finite()
        .and_then(|v| a_x.checked_mul(i128::from(v)));
    if a_x >= 0 {
        (lo_end, hi_end)
    } else {
        (hi_end, lo_end)
    }
}

fn compute_implied_bound(
    a: i128,
    slack: (i128, RowSide),
    integrality: model_col::Integrality,
) -> Option<(domain::Side, i64)> {
    let (rhs, row_side) = slack;
    let tighten_upper = match row_side {
        RowSide::AtMost => a > 0,
        RowSide::AtLeast => a < 0,
    };
    let abs_a = a.unsigned_abs();
    let num = match (row_side, a > 0) {
        (RowSide::AtMost, true) | (RowSide::AtLeast, true) => rhs,
        (RowSide::AtMost, false) | (RowSide::AtLeast, false) => rhs.checked_neg()?,
    };
    let d = i128::try_from(abs_a).ok()?;
    let round_up = tighten_upper ^ (integrality == model_col::Integrality::Integer);
    let q = num.div_euclid(d);
    let r = num.rem_euclid(d);
    let implied_i128 = if round_up && r > 0 {
        q.checked_add(1)?
    } else {
        q
    };
    let bound = i64::try_from(implied_i128).ok()?;
    if !domain::Bounds::admits(i128::from(bound)) {
        return None;
    }
    let side = if tighten_upper {
        domain::Side::Upper
    } else {
        domain::Side::Lower
    };

    Some((side, bound))
}

fn would_tighten_or_conflict(cbox: row_activity::ColBox, side: domain::Side, value: i64) -> bool {
    match side {
        domain::Side::Lower => cbox.lower.finite().is_none_or(|lo| value > lo),
        domain::Side::Upper => cbox.upper.finite().is_none_or(|hi| value < hi),
    }
}

fn seed_structure_queue(
    problem: &problem::MipProblem,
    boxes: &[row_activity::ColBox],
    watch: &lists::WatchLists<usize>,
    queue: &mut BTreeSet<usize>,
) {
    if watch.is_empty() {
        return;
    }
    for (slot, (&cbox, (_, col_def))) in boxes.iter().zip(problem.columns().iter()).enumerate() {
        let model_box = row_activity::ColBox::from_column(col_def);
        let fixed_bin = cbox.integrality == model_col::Integrality::Integer
            && (cbox.lower.finite().is_some_and(|lo| lo >= 1)
                || cbox.upper.finite().is_some_and(|hi| hi <= 0));
        if fixed_bin || cbox != model_box {
            for &pos in watch.get(slot) {
                queue.insert(pos);
            }
        }
    }
}

fn implication_violated(
    cbox: row_activity::ColBox,
    col_def: Option<&model_col::Column>,
    imp: graph::BoundImplication,
) -> bool {
    let is_int = cbox.integrality == model_col::Integrality::Integer;
    match imp.side {
        domain::Side::Upper => {
            let has_exact_lo =
                is_int || col_def.is_some_and(|cd| !matches!(cd.lower(), model_col::Side::Free));
            has_exact_lo && cbox.lower.finite().is_some_and(|lo| lo > imp.value)
        }
        domain::Side::Lower => {
            let has_exact_hi =
                is_int || col_def.is_some_and(|cd| !matches!(cd.upper(), model_col::Side::Free));
            has_exact_hi && cbox.upper.finite().is_some_and(|hi| hi < imp.value)
        }
    }
}
