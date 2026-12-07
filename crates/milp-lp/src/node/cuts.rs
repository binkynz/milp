//! Versioned appended cut tracking and pure value-typed VUB / row holdout tables for
//! [`crate::node::NodeLp`].

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::model::{column as model_col, level as model_level, row as model_row};
use milp_core::{domain, row_origin, space::validity};
use milp_simplex::model::row as simplex_row;

/// Generation-tagged engine row handle preventing stale references across engine rebuilds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EngineRow {
    generation: u32,
    id: simplex_row::Id,
}

impl EngineRow {
    pub(crate) const fn new(generation: u32, id: simplex_row::Id) -> Self {
        Self { generation, id }
    }

    /// Returns the engine rebuild generation in which this row handle was issued.
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    pub(crate) const fn simplex_id(self) -> simplex_row::Id {
        self.id
    }
}

/// Provenance of a row inside [`crate::node::NodeLp`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NodeRowOrigin {
    /// Row originating directly from the immutable [`milp_core::model::problem::MipProblem`].
    Problem(model_row::Id),
    /// Appended cutting-plane or learned conflict row keyed by [`row_origin::RowRef`].
    Cut(row_origin::RowRef),
    /// Row not mapped to an active problem row or cut record.
    Unmapped,
}

/// Snapshot metadata of an active appended cutting plane in [`crate::node::NodeLp`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveCut {
    /// Cut pool or local cut identifier.
    pub row_ref: row_origin::RowRef,
    /// Canonical `(column, coefficient)` terms of `sum(terms) <= upper`.
    pub terms: Vec<(model_col::Id, i64)>,
    /// Integer right-hand side `upper`.
    pub upper: i64,
    /// Level and subtree validity scope attached to the cut.
    pub validity: validity::Validity,
}

impl ActiveCut {
    /// Creates an [`ActiveCut`] record.
    #[must_use]
    pub fn new(
        row_ref: row_origin::RowRef,
        terms: Vec<(model_col::Id, i64)>,
        upper: i64,
        validity: validity::Validity,
    ) -> Self {
        Self {
            row_ref,
            terms,
            upper,
            validity,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CutActivity {
    Active,
    Deactivated,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CutRecord {
    pub(crate) row_ref: row_origin::RowRef,
    pub(crate) engine_row: EngineRow,
    pub(crate) terms: Arc<[(model_col::Id, i64)]>,
    pub(crate) upper: i64,
    pub(crate) validity: validity::Validity,
    pub(crate) activity: CutActivity,
}

/// Versioned table mapping [`row_origin::RowRef`] cut identifiers to active or deactivated engine
/// rows and their [`validity::Validity`] scopes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CutTable {
    generation: u32,
    by_ref: BTreeMap<row_origin::RowRef, CutRecord>,
    by_engine: BTreeMap<simplex_row::Id, row_origin::RowRef>,
}

impl CutTable {
    pub(crate) fn generation(&self) -> u32 {
        self.generation
    }

    pub(crate) fn contains(&self, row_ref: row_origin::RowRef) -> bool {
        self.by_ref.contains_key(&row_ref)
    }

    pub(crate) fn insert(
        &mut self,
        row_ref: row_origin::RowRef,
        id: simplex_row::Id,
        terms: Arc<[(model_col::Id, i64)]>,
        upper: i64,
        validity: validity::Validity,
    ) -> EngineRow {
        let engine_row = EngineRow::new(self.generation, id);
        let record = CutRecord {
            row_ref,
            engine_row,
            terms,
            upper,
            validity,
            activity: CutActivity::Active,
        };
        self.by_ref.insert(row_ref, record);
        self.by_engine.insert(id, row_ref);

        engine_row
    }

    pub(crate) fn active_cuts(&self) -> Vec<ActiveCut> {
        self.by_ref
            .values()
            .filter(|rec| rec.activity == CutActivity::Active)
            .map(|rec| ActiveCut {
                row_ref: rec.row_ref,
                terms: rec.terms.to_vec(),
                upper: rec.upper,
                validity: rec.validity,
            })
            .collect()
    }

    pub(crate) fn active_cut(&self, row_ref: row_origin::RowRef) -> Option<ActiveCut> {
        let rec = self.by_ref.get(&row_ref)?;
        if rec.activity == CutActivity::Deactivated {
            return None;
        }

        Some(ActiveCut {
            row_ref: rec.row_ref,
            terms: rec.terms.to_vec(),
            upper: rec.upper,
            validity: rec.validity,
        })
    }

    pub(crate) fn get(&self, row_ref: row_origin::RowRef) -> Option<&CutRecord> {
        self.by_ref.get(&row_ref)
    }

    pub(crate) fn by_engine_id(&self, id: simplex_row::Id) -> Option<&CutRecord> {
        let row_ref = self.by_engine.get(&id)?;
        self.by_ref.get(row_ref)
    }

    pub(crate) fn set_activity(&mut self, row_ref: row_origin::RowRef, activity: CutActivity) {
        if let Some(rec) = self.by_ref.get_mut(&row_ref) {
            rec.activity = activity;
        }
    }

    pub(crate) fn remove(&mut self, row_ref: row_origin::RowRef) {
        if let Some(rec) = self.by_ref.remove(&row_ref) {
            self.by_engine.remove(&rec.engine_row.simplex_id());
        }
    }

    pub(crate) fn rescope(&mut self, row_ref: row_origin::RowRef, validity: validity::Validity) {
        if let Some(rec) = self.by_ref.get_mut(&row_ref) {
            rec.validity = validity;
        }
    }

    pub(crate) fn active_in_scope(
        &self,
        level: model_level::Id,
        lineage: Option<&milp_core::space::node::Lineage>,
    ) -> usize {
        self.by_ref
            .values()
            .filter(|rec| {
                rec.activity == CutActivity::Active
                    && rec.validity.reach().holds_at(level)
                    && lineage.map_or_else(
                        || rec.validity.region() == validity::Region::Global,
                        |lin| rec.validity.holds_along(lin),
                    )
            })
            .count()
    }

    pub(crate) fn validities_iter(&self) -> impl Iterator<Item = validity::Validity> + '_ {
        self.by_ref
            .values()
            .filter(|rec| rec.activity == CutActivity::Active)
            .map(|rec| rec.validity)
    }

    #[expect(
        dead_code,
        reason = "supports generation advancement on future node LP engine compaction"
    )]
    pub(crate) fn advance_generation(&mut self) {
        self.generation = self.generation.saturating_add(1);
    }
}

/// Residency state of a problem row held out of the active node LP engine.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HoldPlace {
    /// Omitted from the LP engine matrix altogether.
    Absent,
    /// Present in the LP engine with its logical bounds widened to its activity range.
    Deactivated,
}

/// Metadata for a problem row held out of the node LP engine.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldProblemRow {
    /// Problem row identifier.
    pub row: model_row::Id,
    /// Clipped logical interval when held out.
    pub interval: domain::Bounds,
    /// Whether the row is absent from the matrix or deactivated in place.
    pub place: HoldPlace,
}

impl HeldProblemRow {
    /// Creates a [`HeldProblemRow`] record.
    #[must_use]
    pub const fn new(row: model_row::Id, interval: domain::Bounds, place: HoldPlace) -> Self {
        Self {
            row,
            interval,
            place,
        }
    }
}

/// Pure value-typed VUB / level-holdout table (zero interior mutability).
///
/// Stores implied column upper-bound caps and held variable-upper-bound rows keyed by
/// `(level, variable)` so level transitions never mutate shared global state or leak stale caps.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VubHoldTable {
    caps: BTreeMap<(model_level::Id, model_col::Id), i64>,
    held_vub_rows: BTreeMap<model_row::Id, HeldProblemRow>,
}

impl VubHoldTable {
    /// Creates an empty VUB holdout table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records an implied upper-bound cap on `column` valid at `level`.
    pub fn insert_cap(&mut self, level: model_level::Id, column: model_col::Id, upper: i64) {
        self.caps
            .entry((level, column))
            .and_modify(|cur| *cur = (*cur).min(upper))
            .or_insert(upper);
    }

    /// Returns the recorded upper-bound cap on `column` at `level`, if any.
    #[must_use]
    pub fn cap(&self, level: model_level::Id, column: model_col::Id) -> Option<i64> {
        self.caps.get(&(level, column)).copied()
    }

    /// Removes all cached caps for levels strictly before `level`.
    pub fn prune_before(&mut self, level: model_level::Id) {
        self.caps.retain(|&(lvl, _), _| lvl >= level);
    }

    /// Records a problem row held out under VUB/holdout management.
    pub fn insert_held_row(&mut self, record: HeldProblemRow) {
        self.held_vub_rows.insert(record.row, record);
    }

    /// Removes a problem row from the held table (for example, after reloading into the engine).
    pub fn remove_held_row(&mut self, row: model_row::Id) -> Option<HeldProblemRow> {
        self.held_vub_rows.remove(&row)
    }

    /// Returns the held record for `row`, if currently held.
    #[must_use]
    pub fn held_row(&self, row: model_row::Id) -> Option<&HeldProblemRow> {
        self.held_vub_rows.get(&row)
    }

    /// Iterates over all currently held problem rows in canonical row order.
    pub fn held_rows(&self) -> impl Iterator<Item = &HeldProblemRow> + '_ {
        self.held_vub_rows.values()
    }
}
