//! Lowered LP formulation, held-row tracking, level objectives, and node lineage.
//!
//! # References
//!
//! - George B. Dantzig, Richard M. Van Slyke (1967). Generalized upper bounding techniques. Journal of Computer and System Sciences 1(3):213-226.
//! - Linus Schrage (1975). Implicit representation of variable upper bounds in linear programming. Mathematical Programming Study 4:118-132.

mod incident {
    //! Column-to-row adjacency index over active and held rows, because incremental propagation scans only rows incident to tightened columns.

    use crate::lp::{column, hold, row};

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    struct ColumnIncident {
        rows: Vec<usize>,
        held: Vec<usize>,
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub(super) struct Incident {
        columns: Vec<ColumnIncident>,
    }

    impl Incident {
        pub(super) fn build(
            column_count: usize,
            rows: &[row::Row],
            held: &[hold::Held],
        ) -> Incident {
            let mut incident = Incident {
                columns: vec![ColumnIncident::default(); column_count],
            };
            incident.populate(rows, held);

            incident
        }

        pub(super) fn rebuild(&mut self, rows: &[row::Row], held: &[hold::Held]) {
            for column in &mut self.columns {
                column.rows.clear();
                column.held.clear();
            }
            self.populate(rows, held);
        }

        pub(super) fn append_row(&mut self, row_index: usize, terms: &[(column::Id, i64)]) {
            for (column, _) in terms {
                if let Some(entry) = self.columns.get_mut(column.slot())
                    && entry.rows.last().copied() != Some(row_index)
                {
                    entry.rows.push(row_index);
                }
            }
        }

        pub(super) fn rows(&self, column: column::Id) -> &[usize] {
            self.columns
                .get(column.slot())
                .map_or(&[], |entry| &entry.rows)
        }

        pub(super) fn held(&self, column: column::Id) -> &[usize] {
            self.columns
                .get(column.slot())
                .map_or(&[], |entry| &entry.held)
        }

        #[cfg(debug_assertions)]
        pub(super) fn appended_consistent(
            &self,
            row_index: usize,
            terms: &[(column::Id, i64)],
        ) -> bool {
            terms.iter().all(|(column, _)| {
                self.columns.get(column.slot()).is_some_and(|entry| {
                    entry.rows.last().copied() == Some(row_index)
                        && entry
                            .rows
                            .len()
                            .checked_sub(2)
                            .and_then(|prev| entry.rows.get(prev))
                            .is_none_or(|&prev| prev < row_index)
                })
            })
        }

        #[cfg(any(test, debug_assertions))]
        pub(super) fn consistent(
            &self,
            column_count: usize,
            rows: &[row::Row],
            held: &[hold::Held],
        ) -> bool {
            if self.columns.len() != column_count {
                return false;
            }
            let strictly_ascending =
                |indices: &[usize]| indices.windows(2).all(|pair| pair.first() < pair.get(1));
            if !self
                .columns
                .iter()
                .all(|entry| strictly_ascending(&entry.rows) && strictly_ascending(&entry.held))
            {
                return false;
            }

            *self == Incident::build(column_count, rows, held)
        }

        fn populate(&mut self, rows: &[row::Row], held: &[hold::Held]) {
            for (row_index, listed) in rows.iter().enumerate() {
                self.append_row(row_index, listed.terms());
            }
            for (held_index, listed) in held.iter().enumerate() {
                for (column, _) in listed.terms() {
                    if let Some(entry) = self.columns.get_mut(column.slot())
                        && entry.held.last().copied() != Some(held_index)
                    {
                        entry.held.push(held_index);
                    }
                }
            }
        }
    }
}
mod mutate {
    //! Row-set mutation, lineage transitions, and version bumping for `Formulation`, because row-epoch invariants and adjacency updates must stay atomic across every row change.

    use std::sync::Arc;

    use milp_simplex::row as engine_row;

    use super::incident;
    use crate::lp::{hold, row};
    use crate::space::{node, validity};

    impl super::Formulation {
        pub(crate) fn at(&mut self, lineage: node::Lineage) {
            if self.scoped_rows > 0 && self.lineage != lineage {
                let changed = self.rows.iter().any(|listed| {
                    listed.validity().holds_along(&self.lineage)
                        != listed.validity().holds_along(&lineage)
                });
                if changed {
                    self.bump_row_version();
                }
            }
            self.lineage = lineage;
        }

        pub(crate) fn bump_row_version(&mut self) {
            self.row_version = self.row_version.wrapping_add(1);
        }

        #[cfg(any(test, debug_assertions))]
        pub(crate) fn incident_consistent(&self) -> bool {
            self.incident
                .consistent(self.map.count(), &self.rows, &self.held)
        }

        // A cut row holding where `validity` says from now on.
        pub(crate) fn rescope(&mut self, id: milp_simplex::row::Id, validity: validity::Validity) {
            if let Some(listed) = self.rows.iter_mut().find(|listed| listed.id() == id) {
                let was_scoped = is_scoped(listed);
                *listed = listed.rescoped(validity);
                let now_scoped = is_scoped(listed);
                match (was_scoped, now_scoped) {
                    (false, true) => self.scoped_rows = self.scoped_rows.saturating_add(1),
                    (true, false) => self.scoped_rows = self.scoped_rows.saturating_sub(1),
                    (false, false) | (true, true) => {}
                }
                self.bump_row_version();
                debug_assert_eq!(self.scoped_rows, count_scoped(&self.rows));
            }
        }

        // A cut the engine took, so propagation reads it like any other row.
        pub(crate) fn append(&mut self, row: row::Row) {
            let index = self.rows.len();
            let scoped = is_scoped(&row);
            self.incident.append_row(index, row.terms());
            self.rows.push(row);
            if scoped {
                self.scoped_rows = self.scoped_rows.saturating_add(1);
            }
            self.bump_row_version();
            #[cfg(debug_assertions)]
            debug_assert!(
                self.rows.get(index).is_some_and(|appended| self
                    .incident
                    .appended_consistent(index, appended.terms())),
                "column-to-row adjacency index must include newly appended row"
            );
            debug_assert!(self.scoped_rows <= self.rows.len());
        }

        // The formulation over an engine rebuilt without the rows `out` names, which join the rows
        // held out, and without the cut rows `dropped` (sorted), which leave it: every
        // other row and each objective's held row at its new id. None if a row a level holds would
        // go, or a kept row has no new id.
        pub(crate) fn switched(
            &self,
            renumbering: &engine_row::Renumbering,
            out: Vec<hold::Held>,
            dropped: &[milp_simplex::row::Id],
        ) -> Option<super::Formulation> {
            let rows: Vec<row::Row> = self
                .rows
                .iter()
                .filter(|listed| match listed.origin() {
                    row::Origin::Problem(id) => {
                        out.binary_search_by_key(&id, |held| held.row()).is_err()
                    }
                    row::Origin::Cut => dropped.binary_search(&listed.id()).is_err(),
                })
                .map(|listed| Some(listed.moved(renumbering.get(listed.id())?)))
                .collect::<Option<Vec<_>>>()?;
            let objectives = self
                .objectives
                .iter()
                .map(|objective| objective.renumbered(renumbering))
                .collect::<Option<Vec<_>>>()?;
            // A rebuild drops every deactivated row, so a row held in place leaves the engine with it.
            let mut held: Vec<hold::Held> = self
                .held
                .iter()
                .cloned()
                .map(|listed| listed.placed(hold::Place::Out))
                .chain(out)
                .collect();
            held.sort_by_key(|listed| listed.row());
            let incident = incident::Incident::build(self.map.count(), &rows, &held);
            let scoped_rows = count_scoped(&rows);
            let formulation = super::Formulation {
                problem: Arc::clone(&self.problem),
                engine: Arc::clone(&self.engine),
                ids: self
                    .ids
                    .renumbered(|_, id| id.and_then(|id| renumbering.get(id))),
                map: self.map.clone(),
                rows,
                held,
                born: self.born.clone(),
                objectives,
                lineage: self.lineage.clone(),
                incident,
                scoped_rows,
                row_version: self.row_version.wrapping_add(1),
            };
            #[cfg(debug_assertions)]
            debug_assert!(
                formulation.incident_consistent(),
                "column-to-row adjacency index must remain consistent after switch"
            );

            Some(formulation)
        }

        // The problem rows `out`, each in the engine at the id its place names, held in place: out
        // of the rows and the ids, listed held with the rest.
        pub(crate) fn held_in_place(&mut self, out: Vec<hold::Held>) {
            let leaving = |row: crate::model::row::Id| {
                out.binary_search_by_key(&row, hold::Held::row).is_ok()
            };
            let ids = self
                .ids
                .renumbered(|row, old| old.filter(|_| !leaving(row)));

            self.rows.retain(|listed| match listed.origin() {
                row::Origin::Problem(id) => !leaving(id),
                row::Origin::Cut => true,
            });
            self.ids = ids;
            self.held.extend(out);
            self.held.sort_by_key(hold::Held::row);
            self.incident.rebuild(&self.rows, &self.held);
            self.scoped_rows = count_scoped(&self.rows);
            self.bump_row_version();
            #[cfg(debug_assertions)]
            debug_assert!(
                self.incident_consistent(),
                "column-to-row adjacency index must remain consistent after held_in_place"
            );
        }

        // Held rows loaded back into the engine, in row order, each at the id the engine gave it:
        // a row that left it after every row already there, a row held in place at the id it kept,
        // so the rows stay in the engine's order.
        pub(crate) fn loaded(&mut self, loaded: &[(crate::model::row::Id, milp_simplex::row::Id)]) {
            let id = |row: crate::model::row::Id| {
                loaded
                    .binary_search_by_key(&row, |(listed, _)| *listed)
                    .ok()
                    .and_then(|at| loaded.get(at))
                    .map(|(_, id)| *id)
            };
            let back: Vec<row::Row> = self
                .held
                .iter()
                .filter_map(|held| {
                    Some(row::Row::new(
                        id(held.row())?,
                        held.terms().to_vec(),
                        row::Origin::Problem(held.row()),
                        held.range(),
                        self.problem.validity(),
                    ))
                })
                .collect();
            let ids = self.ids.renumbered(|row, old| old.or_else(|| id(row)));
            let inside = self
                .held
                .iter()
                .any(|held| held.place() != hold::Place::Out && id(held.row()).is_some());

            self.held.retain(|held| id(held.row()).is_none());
            self.rows.extend(back);
            if inside {
                self.rows.sort_by_key(row::Row::id);
            }
            self.ids = ids;
            self.incident.rebuild(&self.rows, &self.held);
            self.scoped_rows = count_scoped(&self.rows);
            self.bump_row_version();
            #[cfg(debug_assertions)]
            debug_assert!(
                self.incident_consistent(),
                "column-to-row adjacency index must remain consistent after loaded"
            );
        }
    }

    pub(super) fn count_scoped(rows: &[row::Row]) -> usize {
        rows.iter().filter(|listed| is_scoped(listed)).count()
    }

    fn is_scoped(listed: &row::Row) -> bool {
        listed.validity().region() != validity::Region::Global
    }
}

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use milp_simplex::{column as engine_column, row as engine_row};

use crate::control::{self, job, tally, work};
use crate::lp::{column, domain, hold, map, objective, row};
use crate::model::column as core_column;
use crate::model::{ids, level, problem, tie};
use crate::space::{node, validity};

/// The problem as lowered for the node LP engine.
///
/// Pairs the immutable [`problem::MipProblem`] and lowered [`milp_simplex::model::Model`] with engine
/// identifier mappings, active engine rows, problem rows held out of the engine, level
/// objectives, and the current search [`node::Lineage`].
#[derive(Clone, Debug)]
pub struct Formulation {
    problem: Arc<problem::MipProblem>,
    engine: Arc<milp_simplex::model::Model>,
    ids: ids::EngineIds,
    map: map::Map,
    rows: Vec<row::Row>,
    held: Vec<hold::Held>,
    born: Vec<crate::model::row::Id>,
    objectives: Vec<objective::Objective>,
    lineage: node::Lineage,
    incident: incident::Incident,
    scoped_rows: usize,
    row_version: u64,
}

impl Formulation {
    /// Lowers a fully boxed `problem` into a node LP formulation with all rows loaded.
    ///
    /// Fails with [`problem::Error::Free`] if any column has a free side, [`problem::Error::Tie`]
    /// if the tie order names an invalid or non-integer column, or an engine lowering error.
    pub fn new(problem: Arc<problem::MipProblem>) -> Result<Formulation, problem::Error> {
        Formulation::holding(problem, &[])
    }

    /// Lowers a fully boxed `problem` with the problem rows in `out` held out of the engine.
    ///
    /// Level rows and rows that the engine would refuse stay loaded so errors are preserved.
    /// Fails under the same conditions as [`Formulation::new`].
    pub fn holding(
        problem: Arc<problem::MipProblem>,
        out: &[crate::model::row::Id],
    ) -> Result<Formulation, problem::Error> {
        // Not every reader of the node LP tells a free side from a bound yet.
        if !problem.boxed() {
            return Err(problem::Error::Free);
        }

        Formulation::holding_sided(problem, out, None)
    }

    /// Lowers a `problem` that may leave column sides free, with all rows loaded.
    ///
    /// Fails with [`problem::Error::Tie`] or an engine lowering error.
    pub fn sided(problem: Arc<problem::MipProblem>) -> Result<Formulation, problem::Error> {
        Formulation::holding_sided(problem, &[], None)
    }

    /// Lowers a `problem` that may leave column sides free, holding `out` rows out of the engine
    /// and optionally checking `paced` every grain of nonzeros read.
    ///
    /// Fails with [`problem::Error::Stopped`] if `paced` stops the build, [`problem::Error::Tie`]
    /// if the tie order is invalid, or an engine lowering error.
    pub fn holding_sided(
        problem: Arc<problem::MipProblem>,
        out: &[crate::model::row::Id],
        paced: Option<&mut Paced<'_>>,
    ) -> Result<Formulation, problem::Error> {
        let integer = |entry: &tie::Entry| {
            problem
                .columns()
                .get(entry.column())
                .is_some_and(|listed| listed.integrality() == core_column::Integrality::Integer)
        };
        if !problem.tie().entries().iter().all(integer) {
            return Err(problem::Error::Tie);
        }
        let levels: BTreeSet<crate::model::row::Id> = problem
            .objectives()
            .levels()
            .filter_map(|(_, level)| level.row())
            .collect();
        let born: BTreeMap<crate::model::row::Id, domain::Interval> = out
            .iter()
            .filter(|row| !levels.contains(row))
            .filter_map(|row| Some((*row, hold::Held::reach(&problem, *row)?)))
            .collect();
        let left: Vec<crate::model::row::Id> = born.keys().copied().collect();
        let (engine, ids) = problem.engine_without(&left)?;
        let map = map::Map::new(&problem, &ids).ok_or(problem::Error::Engine)?;
        let terms = |listed: &crate::model::row::Row| {
            listed
                .terms()
                .iter()
                .map(|(column, value)| Some((map.column(*column)?, *value)))
                .collect::<Option<Vec<_>>>()
        };
        let built = |id, listed: &crate::model::row::Row| {
            Some(row::Row::new(
                ids.row(id)?,
                terms(listed)?,
                row::Origin::Problem(id),
                listed.range(),
                problem.validity(),
            ))
        };
        let kept = problem
            .rows()
            .iter()
            .filter(|(id, _)| !born.contains_key(id));
        let rows = match paced {
            None => kept
                .map(|(id, listed)| built(id, listed))
                .collect::<Option<Vec<_>>>()
                .ok_or(problem::Error::Engine)?,
            Some(paced) => kept
                .map(|(id, listed)| {
                    paced.read(listed.terms().len())?;
                    built(id, listed).ok_or(problem::Error::Engine)
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        let held = born
            .iter()
            .map(|(id, interval)| {
                let listed = problem.rows().get(*id)?;

                Some(hold::Held::new(
                    *id,
                    terms(listed)?,
                    listed.range(),
                    *interval,
                    hold::Cause::Birth,
                ))
            })
            .collect::<Option<Vec<_>>>()
            .ok_or(problem::Error::Engine)?;
        let objectives = problem
            .objectives()
            .levels()
            .map(|(id, listed)| {
                objective::Objective::new(
                    id,
                    listed,
                    &ids,
                    objective::Check::new(&problem).certified(listed),
                )
            })
            .collect::<Option<Vec<_>>>()
            .ok_or(problem::Error::Engine)?;

        let incident = incident::Incident::build(map.count(), &rows, &held);
        let scoped_rows = mutate::count_scoped(&rows);
        let formulation = Formulation {
            problem,
            engine: Arc::new(engine),
            ids,
            map,
            rows,
            held,
            born: left,
            objectives,
            lineage: node::Lineage::default(),
            incident,
            scoped_rows,
            row_version: 0,
        };
        #[cfg(debug_assertions)]
        debug_assert!(
            formulation.incident_consistent(),
            "column-to-row adjacency index must match rows and held rows at build time"
        );

        Ok(formulation)
    }

    /// Returns the underlying immutable problem.
    pub fn problem(&self) -> &problem::MipProblem {
        &self.problem
    }

    /// Returns a shared handle to the underlying problem.
    pub fn shared(&self) -> Arc<problem::MipProblem> {
        Arc::clone(&self.problem)
    }

    /// Returns a shared handle to the lowered simplex engine model.
    pub fn engine(&self) -> Arc<milp_simplex::model::Model> {
        Arc::clone(&self.engine)
    }

    /// Returns the mapping from problem identifiers to engine identifiers.
    pub fn ids(&self) -> &ids::EngineIds {
        &self.ids
    }

    /// Returns the node LP column and integrality map.
    pub fn map(&self) -> &map::Map {
        &self.map
    }

    /// Returns every row present in the engine in engine order.
    pub fn rows(&self) -> &[row::Row] {
        &self.rows
    }

    /// Returns the number of rows currently present in the engine.
    pub fn row_count(&self) -> usize {
        self.rows.len()
    }

    /// Returns the number of problem rows currently held out of the engine.
    pub fn held_count(&self) -> usize {
        self.held.len()
    }

    /// Returns a snapshot of the formulation's row set and engine row-bounds version.
    ///
    /// Equal epochs guarantee that no active or held row was added, removed, rescoped,
    /// deactivated, reactivated, range-restricted, or toggled into or out of scope by an
    /// active-lineage change between the two readings.
    pub fn row_epoch(&self) -> RowEpoch {
        RowEpoch {
            rows: self.rows.len(),
            held: self.held.len(),
            version: self.row_version,
        }
    }

    /// Returns sorted indices into [`Formulation::rows`] of every engine row mentioning `column`.
    pub fn incident_rows(&self, column: column::Id) -> &[usize] {
        self.incident.rows(column)
    }

    /// Returns sorted indices into [`Formulation::held`] of every held row mentioning `column`.
    pub fn incident_held(&self, column: column::Id) -> &[usize] {
        self.incident.held(column)
    }

    /// Returns whether `listed` is in scope at `level` along the active node lineage.
    pub fn is_active(&self, listed: &row::Row, level: level::Id) -> bool {
        listed.holds_at(level) && listed.validity().holds_along(&self.lineage)
    }

    /// Iterates over engine rows currently in scope at `level` along the active node lineage.
    pub fn active(&self, level: level::Id) -> impl Iterator<Item = &row::Row> + '_ {
        self.rows
            .iter()
            .filter(move |listed| self.is_active(listed, level))
    }

    /// Returns the joined validity of the problem and all engine rows in scope along the active
    /// node lineage, or `None` if incompatible.
    pub fn validity(&self) -> Option<validity::Validity> {
        validity::Validity::joined_along(
            self.problem.validity(),
            self.rows
                .iter()
                .map(row::Row::validity)
                .filter(|validity| validity.holds_along(&self.lineage)),
            &self.lineage,
        )
    }

    /// Returns the current search node lineage (empty at a level's root).
    pub fn lineage(&self) -> &node::Lineage {
        &self.lineage
    }

    /// Returns the total nonzero count across all rows currently loaded in the engine.
    pub fn nonzeros(&self) -> u64 {
        self.rows
            .iter()
            .map(|listed| listed.terms().len() as u64)
            .sum()
    }

    /// Returns how many cut rows are currently in scope at `level`.
    pub fn cuts(&self, level: level::Id) -> usize {
        self.active(level)
            .filter(|listed| listed.origin() == row::Origin::Cut)
            .count()
    }

    /// Returns whether a row with `terms` has finite activity within engine bounds so it can be
    /// deactivated in place.
    pub fn freeable(&self, terms: &[(column::Id, i64)]) -> bool {
        let range = terms
            .iter()
            .try_fold((0_i128, 0_i128), |(lower, upper), (id, value)| {
                let bounds = self.problem.columns().get(id.problem())?.finite()?;
                let value = i128::from(*value);
                let low = value.checked_mul(i128::from(bounds.lower()))?;
                let high = value.checked_mul(i128::from(bounds.upper()))?;

                Some((
                    lower.checked_add(low.min(high))?,
                    upper.checked_add(low.max(high))?,
                ))
            });

        range.is_some_and(|(lower, upper)| {
            let limit = i128::from(engine_column::Bounds::LIMIT);
            lower.unsigned_abs() <= limit.unsigned_abs()
                && upper.unsigned_abs() <= limit.unsigned_abs()
        })
    }

    /// Returns which sides of a row's clipped interval `held` are steering-only because they came
    /// from free column sides rather than `range`.
    pub fn open(
        &self,
        terms: &[(column::Id, i64)],
        range: engine_row::Range,
        held: domain::Interval,
    ) -> engine_column::Steering {
        if self.problem.boxed() {
            return engine_column::Steering::NONE;
        }
        let (own_lower, own_upper) = match range {
            engine_row::Range::Equal(value) => (Some(value), Some(value)),
            engine_row::Range::AtLeast(value) => (Some(value), None),
            engine_row::Range::AtMost(value) => (None, Some(value)),
            engine_row::Range::Between(between) => (Some(between.lower()), Some(between.upper())),
        };
        // A term reaches the least activity from its column's lower side when its coefficient
        // is positive and from its upper when negative, and the most activity the other way.
        let reaches = |least: bool| {
            terms.iter().any(|(id, value)| {
                self.problem
                    .columns()
                    .get(id.problem())
                    .is_some_and(|listed| match (*value > 0) == least {
                        true => listed.lower().is_free(),
                        false => listed.upper().is_free(),
                    })
            })
        };

        engine_column::Steering {
            lower: own_lower != Some(held.lower()) && reaches(true),
            upper: own_upper != Some(held.upper()) && reaches(false),
        }
    }

    /// Returns problem rows currently held out of the engine in canonical row order.
    pub fn held(&self) -> &[hold::Held] {
        &self.held
    }

    /// Returns how many held problem rows remain deactivated in place inside the engine.
    pub fn in_place(&self) -> usize {
        self.held
            .iter()
            .filter(|listed| listed.place() != hold::Place::Out)
            .count()
    }

    /// Iterates over held rows matching `cause` in canonical row order.
    pub fn held_for(&self, cause: hold::Cause) -> impl Iterator<Item = &hold::Held> + '_ {
        self.held
            .iter()
            .filter(move |listed| listed.cause() == cause)
    }

    /// Returns problem rows originally held out at build time, whether loaded since or not.
    pub fn born(&self) -> &[crate::model::row::Id] {
        &self.born
    }

    /// Returns build-time held rows that are currently loaded back in the engine.
    pub fn loaded_born(&self) -> Vec<crate::model::row::Id> {
        self.born
            .iter()
            .copied()
            .filter(|row| !self.held_out(*row))
            .collect()
    }

    /// Returns whether problem row `id` is currently held out of the engine.
    pub fn held_out(&self, id: crate::model::row::Id) -> bool {
        self.held
            .binary_search_by_key(&id, |listed| listed.row())
            .is_ok()
    }

    /// Returns the lowered objective metadata for `level`.
    pub fn objective(&self, level: level::Id) -> Option<&objective::Objective> {
        self.objectives.get(level.slot())
    }

    /// Maps a problem column identifier to its node LP column identifier.
    pub fn column(&self, id: crate::model::column::Id) -> Option<column::Id> {
        self.map.column(id)
    }
}

/// Snapshot of a [`Formulation`]'s row set and engine row-bounds version.
///
/// Two epochs compare equal if and only if no engine or held rows were added, removed,
/// rescoped, deactivated, reactivated, range-restricted, or toggled into or out of scope by an
/// active-lineage change between them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RowEpoch {
    rows: usize,
    held: usize,
    version: u64,
}

impl RowEpoch {
    /// Returns the number of engine rows at this epoch.
    pub fn rows(self) -> usize {
        self.rows
    }

    /// Returns the number of held problem rows at this epoch.
    pub fn held(self) -> usize {
        self.held
    }

    /// Returns the monotonic row-mutation version at this epoch.
    pub fn version(self) -> u64 {
        self.version
    }
}

/// Pacing guard metering formulation lowering nonzeros against a [`job::Job`] setup budget.
#[derive(Debug)]
pub struct Paced<'j> {
    job: &'j job::Job,
    per_64: u64,
    every: u64,
    read: u64,
    pace: job::Pace,
}

impl<'j> Paced<'j> {
    /// Creates a pacing guard checking `job` every `grain` of work at `per_64` sixty-fourths of a
    /// work unit per nonzero.
    pub fn new(job: &'j job::Job, per_64: u32, grain: work::Grain) -> Paced<'j> {
        let per_64 = u64::from(per_64);

        Paced {
            job,
            per_64,
            every: grain
                .units()
                .get()
                .saturating_mul(64)
                .checked_div(per_64)
                .unwrap_or(u64::MAX)
                .max(1),
            read: 0,
            pace: job::Pace::new(Some(job), control::Point::Setup, grain),
        }
    }

    // `nonzeros` more read; at a grain's worth, the job's check, which a stop ends the build at.
    pub(crate) fn read(&mut self, nonzeros: usize) -> Result<(), problem::Error> {
        let nonzeros = u64::try_from(nonzeros).unwrap_or(u64::MAX);
        self.read = self.read.saturating_add(nonzeros);
        if self.read >= self.every {
            let units = self.read.saturating_mul(self.per_64) / 64;
            self.read = 0;
            self.job.accrue(work::Units::new(units));
            if let job::Verdict::Stop(_) = self.job.at(control::Point::Setup) {
                return Err(problem::Error::Stopped);
            }
        }

        match self.pace.step(tally::Tally::scan(nonzeros), nonzeros) {
            job::Verdict::Go => Ok(()),
            job::Verdict::Stop(_) => Err(problem::Error::Stopped),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_simplex::column;

    use crate::lp::formulation;
    use crate::model::column as core_column;
    use crate::model::{builder, level, problem, tie};

    // One column of the given integrality and a level minimising it, with its tie entry slipped past
    // the builder through the problem's own constructor, as a received problem may be.
    fn tied(integrality: core_column::Integrality) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        let id = built
            .column(column::Bounds::new(0, 1).unwrap(), integrality)
            .unwrap();
        let objective = built.objective(vec![(id, 1)]).unwrap();
        built
            .level(level::Level::new(
                objective,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let base = built.build();

        problem::MipProblem::new(
            base.columns().clone(),
            base.rows().clone(),
            base.indicators().clone(),
            base.objectives().clone(),
            tie::Order::new(vec![tie::Entry::new(tie::Coordinate::new(0), id, 1)]),
            base.priorities().clone(),
            base.annotations().clone(),
        )
    }

    // A continuous tie column would leave the tie walk a coordinate it cannot split or rank, so a
    // node holding a better point could be pruned: the formulation refuses the problem instead.
    #[test]
    fn a_tie_entry_on_a_continuous_column_is_refused() {
        let refused =
            formulation::Formulation::new(Arc::new(tied(core_column::Integrality::Continuous)));
        let kept = formulation::Formulation::new(Arc::new(tied(core_column::Integrality::Integer)));

        assert!(matches!(refused, Err(problem::Error::Tie)));
        assert!(kept.is_ok(), "{kept:?}");
    }

    // The formulation's bound, cutoffs and boxes read every side as a value, so a problem with a free
    // side is refused, not read at the steering box the engine would give it.
    #[test]
    fn a_problem_with_a_free_side_is_refused() {
        let mut built = builder::Builder::new();
        let free = crate::model::column::Column::sided(
            crate::model::column::Side::Free,
            crate::model::column::Side::Finite(1),
            core_column::Integrality::Continuous,
        )
        .unwrap();
        let id = built.sided(free).unwrap();
        let objective = built.objective(vec![(id, 1)]).unwrap();
        built
            .level(level::Level::new(
                objective,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

        assert!(matches!(
            formulation::Formulation::new(Arc::new(built.build())),
            Err(problem::Error::Free)
        ));
    }
}
