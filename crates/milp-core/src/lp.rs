//! Warm-started node LP engine wrapper, basis management, and work accounting.
//!
//! # References
//!
//! - A. H. Land, A. G. Doig (1960). An automatic method of solving discrete programming problems. Econometrica 28(3):497-520.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

pub mod accounting;
pub mod analysis;
pub mod binary;
pub mod boxes;
pub mod census;
pub mod change;
pub mod chunk;
pub mod column;
pub mod domain;
pub mod emptying;
#[cfg(feature = "testing")]
#[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
pub mod fault;
pub mod formulation;
pub mod hold;
pub mod literal;
pub mod map;
pub mod objective;
pub mod pivots;
pub mod propagation;
#[cfg(feature = "testing")]
#[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
pub mod record;
pub(crate) mod reduced_cost;
pub mod row;
pub mod stating;
pub mod structure;
pub mod trail;
pub mod vertex;

pub(crate) mod limiting;
pub(crate) mod pooling;

use std::sync::Arc;

use milp_simplex::engine::settings;
use milp_simplex::{basis, bound, counter, engine, hot, row as engine_row, trail as engine_trail};

use crate::control::work;
use crate::cut;
use crate::space::{node, validity};

/// Warm-started LP solver for a branch-and-bound search node.
///
/// Wraps [`engine::Engine`] beside its [`formulation::Formulation`], reversible [`trail::Trail`],
/// cached basis snapshot, cut-row tracking table, retired engine history, and deterministic
/// work accounting across rebuilds.
#[derive(Debug)]
pub struct NodeLp {
    formulation: formulation::Formulation,
    engine: engine::Engine,
    loaded: Option<Arc<basis::Snapshot>>,
    paid: work::Units,
    aside: accounting::Counted,
    retired: Vec<Retired>,
    rows: pooling::Rows,
    left: Vec<cut::RowRef>,
    trail: trail::Trail,
}

impl NodeLp {
    /// Creates a node LP over `formulation` with default dual simplex rules.
    pub fn new(formulation: formulation::Formulation) -> NodeLp {
        NodeLp::ruled(formulation, settings::DualRules::default())
    }

    /// Creates a node LP over `formulation` using the given simplex `rules`.
    ///
    /// Rules affect only pivot scheduling; every returned dual bound and optimum remains exact.
    pub fn ruled(formulation: formulation::Formulation, rules: settings::DualRules) -> NodeLp {
        let engine = engine::Engine::new(
            formulation.engine(),
            settings::Settings {
                dual: rules,
                ..settings::Settings::default()
            },
        );
        let base = NodeLp::columns(&engine, &formulation);
        let steered = trail::Steered::of(formulation.problem(), &base);
        let trail = trail::Trail::new(base, steered);

        NodeLp {
            formulation,
            engine,
            loaded: None,
            paid: work::Units::new(0),
            aside: accounting::Counted::default(),
            retired: Vec::new(),
            rows: pooling::Rows::default(),
            left: Vec::new(),
            trail,
        }
    }

    /// Configures perturbation raise timing on the active engine and all future rebuilt engines.
    pub fn set_raise(&mut self, raise: settings::Raise) {
        self.engine.set_raise(raise);
    }

    /// Returns a read-only view of the active bound [`trail::Trail`].
    pub fn trail(&self) -> &trail::Trail {
        &self.trail
    }

    /// Returns whether the trail's column boxes match the simplex engine's boxes column by column.
    pub fn consistent(&self) -> bool {
        NodeLp::columns(&self.engine, &self.formulation) == self.trail.boxes()
    }

    /// Captures a reversible [`Mark`] covering both the engine and the trail.
    pub fn mark(&self) -> Mark {
        Mark::new(self.engine.mark(), self.trail.position())
    }

    /// Rewinds both the engine and the trail back to `mark`.
    ///
    /// Fails with [`engine_trail::Error`] without mutating either if `mark` is stale.
    pub fn undo(&mut self, mark: Mark) -> Result<(), engine_trail::Error> {
        let ranges_changed = self.trail.position().ranges() != mark.trail().ranges();
        self.engine.undo(mark.engine())?;
        self.trail.truncate(mark.trail());
        if ranges_changed {
            self.formulation.bump_row_version();
        }

        Ok(())
    }

    /// Returns and resets the number of bound entries pushed onto the trail since the last call.
    pub fn take_trailed(&mut self) -> u64 {
        self.trail.take_pushed()
    }

    /// Returns and resets the number of bound and range entries popped from the trail since the
    /// last call.
    pub fn take_untrailed(&mut self) -> u64 {
        self.trail.take_popped()
    }

    /// Returns the lowered [`formulation::Formulation`].
    pub fn formulation(&self) -> &formulation::Formulation {
        &self.formulation
    }

    /// Returns a shared reference to the underlying [`engine::Engine`].
    pub fn engine(&self) -> &engine::Engine {
        &self.engine
    }

    /// Returns a mutable reference to the underlying [`engine::Engine`].
    pub fn engine_mut(&mut self) -> &mut engine::Engine {
        &mut self.engine
    }

    /// Returns the cut pool or local store reference associated with engine row `id`, if any.
    pub fn record_of(&self, id: engine_row::Id) -> Option<cut::RowRef> {
        self.rows.of(id).map(|(at, _)| at)
    }

    /// Borrows the formulation immutably and the engine mutably at the same time.
    pub fn parts(&mut self) -> (&formulation::Formulation, &mut engine::Engine) {
        (&self.formulation, &mut self.engine)
    }

    /// Loads `basis` into the engine unless the exact same snapshot is already loaded.
    ///
    /// Fails with [`basis::Error`] if the snapshot does not match the current engine model.
    pub fn load(&mut self, basis: Option<&Arc<basis::Snapshot>>) -> Result<(), basis::Error> {
        let Some(basis) = basis else {
            return Ok(());
        };
        if self
            .loaded
            .as_ref()
            .is_some_and(|loaded| Arc::ptr_eq(loaded, basis))
        {
            return Ok(());
        }

        self.engine.load(basis)?;
        self.loaded = Some(Arc::clone(basis));

        Ok(())
    }

    /// Snapshots the current engine basis (with or without pricing `weights`) and caches it as
    /// loaded.
    pub fn keep(&mut self, weights: basis::Weights) -> Arc<basis::Snapshot> {
        let basis = Arc::new(self.engine.basis(weights));
        self.loaded = Some(Arc::clone(&basis));

        basis
    }

    /// Clears the cached loaded-basis pointer so the next [`NodeLp::load`] reloads unconditionally.
    pub fn forget(&mut self) {
        self.loaded = None;
    }

    /// Resumes a hot-start `hold` captured at a parent optimum, updating the cached snapshot to
    /// `basis`.
    ///
    /// Fails with [`hot::Error`] if `hold` is stale.
    pub fn resume(
        &mut self,
        hold: &hot::Hold,
        basis: Option<&Arc<basis::Snapshot>>,
    ) -> Result<(), hot::Error> {
        self.engine.resume(hold)?;
        self.loaded = basis.map(Arc::clone);

        Ok(())
    }

    /// Resumes a hot-start `hold` without changing the cached loaded-basis pointer.
    ///
    /// Fails with [`hot::Error`] if `hold` is stale.
    pub fn recover(&mut self, hold: &hot::Hold) -> Result<(), hot::Error> {
        self.engine.resume(hold)
    }

    /// Returns the joined validity of the problem and all engine rows in scope at the current node.
    pub fn validity(&self) -> Option<validity::Validity> {
        self.formulation.validity()
    }

    /// Returns the current node lineage (empty at a level's root).
    pub fn lineage(&self) -> &node::Lineage {
        self.formulation.lineage()
    }

    /// Updates the formulation's active node lineage without mutating the engine.
    pub fn at(&mut self, lineage: node::Lineage) {
        self.formulation.at(lineage);
    }

    /// Returns a read-only [`analysis::Analysis`] view for proof and conflict analyzers.
    pub fn analysis(&self) -> analysis::Analysis<'_> {
        analysis::Analysis::new(self)
    }

    // The column boxes an engine holds, by column slot; a column it does not hold reads empty,
    // which no trail ever matches.
    pub(crate) fn columns(
        engine: &engine::Engine,
        formulation: &formulation::Formulation,
    ) -> Vec<(i64, i64)> {
        formulation
            .map()
            .columns()
            .map(|(id, _)| {
                engine
                    .bounds(bound::Target::Column(id.column()))
                    .map_or((1, 0), |bounds| (bounds.lower(), bounds.upper()))
            })
            .collect()
    }

    // The problem row an engine row holds, when it holds one.
    pub(crate) fn problem_row(&self, id: engine_row::Id) -> Option<crate::model::row::Id> {
        match self.row_of(id)?.origin() {
            row::Origin::Problem(problem) => Some(problem),
            row::Origin::Cut => None,
        }
    }

    // The formulation's row of an engine id: rows are in the engine's order, so a search finds it
    // unless the order was broken, when a scan does.
    pub(crate) fn row_of(&self, id: engine_row::Id) -> Option<&row::Row> {
        let rows = self.formulation.rows();

        match rows.binary_search_by_key(&id, row::Row::id) {
            Ok(place) => rows.get(place),
            Err(_) => rows.iter().find(|listed| listed.id() == id),
        }
    }
}

/// Whether applying a node's bound tightenings left every column non-empty.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arrival {
    /// Every column interval remains non-empty.
    Ready,
    /// At least one column interval became empty (infeasible node box).
    Empty,
}

/// Result of attempting to append a cut row to the node LP engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Appended {
    /// Cut accepted and stored at the returned [`EngineRow`].
    Applied(EngineRow),
    /// Cut rejected by the engine (outside numerical/activity limits).
    Refused,
}

/// Cut row specification `sum(a_j * x_j) <= upper` passed to [`NodeLp::append_all`].
#[derive(Clone, Copy, Debug)]
pub struct Cut<'c> {
    /// `(column, coefficient)` terms in canonical column order.
    pub terms: &'c [(column::Id, i64)],
    /// Upper right-hand side bound.
    pub upper: i64,
    /// Validity scope over which the cut holds.
    pub validity: validity::Validity,
    /// Optional cut pool or local store reference owning this row.
    pub pooled: Option<cut::RowRef>,
}

/// Generation-tagged engine row identifier preventing stale references across engine rebuilds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EngineRow {
    generation: u32,
    id: engine_row::Id,
}

impl EngineRow {
    /// Returns the engine generation in which this row identifier was issued.
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// Returns the raw simplex engine row identifier within its generation.
    pub fn id(&self) -> engine_row::Id {
        self.id
    }

    pub(crate) fn new(generation: u32, id: engine_row::Id) -> EngineRow {
        EngineRow { generation, id }
    }
}

/// Combined reversible mark covering both the simplex engine and the node LP [`trail::Trail`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    engine: engine_trail::Mark,
    trail: trail::Position,
}

impl Mark {
    /// Creates a combined mark from an engine mark and trail position.
    pub fn new(engine: engine_trail::Mark, trail: trail::Position) -> Mark {
        Mark { engine, trail }
    }

    /// Returns the underlying simplex engine trail mark.
    pub fn engine(&self) -> engine_trail::Mark {
        self.engine
    }

    /// Returns the saved [`trail::Position`].
    pub fn trail(&self) -> trail::Position {
        self.trail
    }
}

/// Snapshot of the active engine's counters tagged with its replacement generation index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    engine: u32,
    counters: counter::Counters,
}

impl Reading {
    /// Returns the zero reading at the start of a node LP's first engine.
    pub fn start() -> Reading {
        Reading::new(0, counter::Counters::default())
    }

    /// Returns the engine generation index at which this reading was taken.
    pub fn engine(&self) -> u32 {
        self.engine
    }

    /// Returns the raw simplex engine counters at this reading.
    pub fn counters(&self) -> counter::Counters {
        self.counters
    }

    pub(crate) fn new(engine: u32, counters: counter::Counters) -> Reading {
        Reading { engine, counters }
    }
}

/// Final counters, diagnostics, and row count of an engine retired during a rebuild or switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Retired {
    counters: counter::Counters,
    diagnostics: counter::Diagnostics,
    rows: u64,
}

impl Retired {
    /// Returns the engine's final counters when it was replaced.
    pub fn counters(&self) -> counter::Counters {
        self.counters
    }

    /// Returns the engine's diagnostic measurements (never read on the solve decision path).
    pub fn diagnostics(&self) -> counter::Diagnostics {
        self.diagnostics
    }

    /// Returns the row count at which this retired engine's refactorisations are priced.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub(crate) fn new(
        counters: counter::Counters,
        diagnostics: counter::Diagnostics,
        rows: u64,
    ) -> Retired {
        Retired {
            counters,
            diagnostics,
            rows,
        }
    }
}

#[cfg(test)]
mod tests;
