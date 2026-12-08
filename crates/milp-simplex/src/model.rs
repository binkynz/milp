//! Immutable integer linear programming models and their typestate [`builder`].
//!
//! Hold the immutable integer model by row and column beside its shared cut lineage, so bases taken between appends share one lineage buffer and only load onto extending models.

pub mod builder;
pub mod column;
pub mod objective;
pub mod row;
pub mod term;

pub(crate) mod activity;
#[cfg(test)]
pub(crate) mod fixture;
#[cfg(test)]
pub(crate) mod generator;
#[cfg(test)]
mod tests;

use std::{fmt, sync};

use crate::engine::cut;
use crate::index::{self, Key as _};
use crate::{bound, counter, slot, sparse};

/// Whether a model admits additional lexicographic objectives or is locked to one LP objective.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ObjectiveMode {
    #[default]
    MultiLevel,
    SingleLevel,
}

/// An immutable, validated integer-data linear program shared across engines via `Arc`.
///
/// Constructed through [`builder::Builder`]. Every structural column and row logical has finite
/// integer bounds within [`column::Bounds::LIMIT`], and every coefficient is a validated
/// [`term::Coefficient`].
#[must_use]
#[derive(Clone, PartialEq, Eq)]
pub struct Model {
    columns: ColumnSpec,
    mode: ObjectiveMode,
    rows: index::Vec<slot::Row, row::Clipped>,
    objectives: Vec<Entries>,
    matrix: SparseMatrix,
    lineage: Lineage,
}

#[derive(Clone, PartialEq, Eq)]
struct ColumnSpec {
    bounds: index::Vec<slot::Var, column::Bounds>,
    // Each column's steering sides; a row's logical carries its own in its clipped range.
    steering: index::Vec<slot::Var, column::Steering>,
    // Whether any column or row has a steering side, so a model with none skips every check.
    presence: SteeringPresence,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SteeringPresence {
    Absent,
    Present,
}

#[derive(Clone, PartialEq, Eq)]
struct SparseMatrix {
    by_column: sparse::Lines<slot::Row>,
    by_row: sparse::Lines<slot::Var>,
}

impl Model {
    pub(crate) fn from_parts(
        columns: index::Vec<slot::Var, column::Bounds>,
        steering: index::Vec<slot::Var, column::Steering>,
        mode: ObjectiveMode,
        rows: index::Vec<slot::Row, row::Clipped>,
        objectives: Vec<Entries>,
        by_row: sparse::Lines<slot::Var>,
        by_column: sparse::Lines<slot::Row>,
    ) -> Model {
        let presence = Model::any_steering(&steering, &rows);

        Model {
            columns: ColumnSpec {
                bounds: columns,
                steering,
                presence,
            },
            mode,
            rows,
            objectives,
            matrix: SparseMatrix { by_column, by_row },
            lineage: Lineage::fresh(),
        }
    }

    /// Returns the number of structural columns in the model.
    pub fn columns(&self) -> u32 {
        self.columns.bounds.count()
    }

    /// Returns the number of linear constraint rows in the model (including appended cuts).
    pub fn rows(&self) -> u32 {
        self.rows.count()
    }

    /// Returns the number of objectives registered in the model.
    pub fn objectives(&self) -> u32 {
        u32::try_from(self.objectives.len()).unwrap_or(u32::MAX)
    }

    /// Returns the identifier of structural column `index`, or `None` if out of range.
    pub fn column_id(&self, index: u32) -> Option<column::Id> {
        (index < self.columns()).then(|| column::Id::new(index))
    }

    /// Returns the identifier of constraint row `index`, or `None` if out of range.
    pub fn row_id(&self, index: u32) -> Option<row::Id> {
        (index < self.rows()).then(|| row::Id::new(index))
    }

    /// Returns the built steering-side flags of `target`, or `None` if `target` is out of range.
    ///
    /// For a column, these are the flags supplied when built; during exact reads, a column's side
    /// steers only while its active box still holds its built value. Row ranges retain their
    /// built steering flags.
    pub fn steering(&self, target: bound::Target) -> Option<column::Steering> {
        match target {
            bound::Target::Column(column) => {
                self.columns.steering.get(slot::Var::from(column)).copied()
            }
            bound::Target::Row(row) => self
                .rows
                .get(slot::Row::from(row))
                .map(|range| range.steering()),
        }
    }

    /// Iterates over the non-zero `(column, cost)` terms of `objective` in ascending column order,
    /// or returns `None` if `objective` is unknown.
    pub fn costs(
        &self,
        objective: objective::Id,
    ) -> Option<impl Iterator<Item = (column::Id, i64)> + '_> {
        let columns = self.columns();

        self.objective(objective).map(move |entries| {
            entries.iter().filter_map(move |(var, cost)| {
                let slot = u32::try_from(var.slot()).ok()?;
                (slot < columns).then(|| (column::Id::new(slot), *cost))
            })
        })
    }

    /// Returns the total number of non-zero entries in the constraint matrix.
    pub fn nonzeros(&self) -> u64 {
        u64::try_from(self.matrix.by_row.nonzeros()).unwrap_or(u64::MAX)
    }

    pub(crate) fn boxes(&self) -> &index::Vec<slot::Var, column::Bounds> {
        &self.columns.bounds
    }

    pub(crate) fn ranges(&self) -> &index::Vec<slot::Row, row::Clipped> {
        &self.rows
    }

    pub(crate) fn column_steering(&self) -> &index::Vec<slot::Var, column::Steering> {
        &self.columns.steering
    }

    pub(crate) fn steered(&self) -> bool {
        self.columns.presence == SteeringPresence::Present
    }

    // Each column's steering sides in force over `boxes`, the variables' boxes as they stand,
    // logicals after the structurals: a side steers only while its box holds the built value.
    pub(crate) fn column_steering_in_force(
        &self,
        boxes: &index::Vec<slot::Var, column::Bounds>,
    ) -> index::Vec<slot::Var, column::Steering> {
        // A column with no box in `boxes` keeps its built flags, so a short vector never reads
        // a steering side as a bound.
        self.columns
            .steering
            .iter()
            .zip(self.columns.bounds.values())
            .map(|((var, &steering), &built)| {
                boxes
                    .get(var)
                    .map_or(steering, |&now| steering.in_force(built, now))
            })
            .fold(index::Vec::new(), |mut steering, sides| {
                steering.push(sides);
                steering
            })
    }

    // The steering sides of a variable, a column's or a row's logical's.
    pub(crate) fn steering_of(&self, var: slot::Var) -> column::Steering {
        if self.columns.presence == SteeringPresence::Absent {
            return column::Steering::NONE;
        }
        if let Some(&steering) = self.columns.steering.get(var) {
            return steering;
        }

        u32::try_from(var.slot())
            .ok()
            .and_then(|slot| slot.checked_sub(self.columns()))
            .and_then(|row| self.rows.get(slot::Row::from_slot(row)))
            .map_or(column::Steering::NONE, |range| range.steering())
    }

    pub(crate) fn objective_mode(&self) -> ObjectiveMode {
        self.mode
    }

    pub(crate) fn objective(&self, objective: objective::Id) -> Option<&[(slot::Var, i64)]> {
        self.objectives
            .get(objective.get() as usize)
            .map(Entries::as_slice)
    }

    pub(crate) fn by_column(&self) -> &sparse::Lines<slot::Row> {
        &self.matrix.by_column
    }

    pub(crate) fn lineage(&self) -> &Lineage {
        &self.lineage
    }

    // The box as built, of a column or of a row's logical.
    pub(crate) fn bounds(&self, var: slot::Var) -> Option<column::Bounds> {
        if let Some(bounds) = self.columns.bounds.get(var) {
            return Some(*bounds);
        }

        let row = u32::try_from(var.slot())
            .ok()?
            .checked_sub(self.columns())?;
        self.rows
            .get(slot::Row::from_slot(row))
            .map(|range| range.bounds())
    }

    pub(crate) fn by_row(&self) -> &sparse::Lines<slot::Var> {
        &self.matrix.by_row
    }

    // A pass over every row, column and nonzero, as the exact bound makes.
    pub(crate) fn pass(&self) -> counter::Pass {
        counter::Pass::over(
            u64::from(self.rows())
                .saturating_add(u64::from(self.columns()))
                .saturating_add(self.nonzeros()),
        )
    }

    // How many rows a column appears in.
    pub(crate) fn appearances(&self, var: slot::Var) -> u32 {
        u32::try_from(var.slot())
            .ok()
            .and_then(|column| self.matrix.by_column.length(column))
            .and_then(|length| u32::try_from(length).ok())
            .unwrap_or(u32::MAX)
    }

    // The model without the rows `kept` marks false, in their order, under a new lineage: no
    // basis or mark of the model it came from fits it.
    pub(crate) fn compacted(&self, kept: &[bool]) -> Model {
        let keeps = |row: slot::Row| kept.get(row.slot()).copied().unwrap_or(false);
        let rows = self
            .rows
            .iter()
            .filter(|&(row, _)| keeps(row))
            .map(|(_, &range)| range)
            .fold(index::Vec::new(), |mut rows, range| {
                rows.push(range);
                rows
            });
        let by_row = sparse::Lines::from_lines(
            (0..self.rows())
                .filter(|&row| keeps(slot::Row::from_slot(row)))
                .map(|row| self.matrix.by_row.line(row).into_iter().flatten()),
        );
        let presence = Model::any_steering(&self.columns.steering, &rows);

        Model {
            columns: ColumnSpec {
                bounds: self.columns.bounds.clone(),
                steering: self.columns.steering.clone(),
                presence,
            },
            mode: self.mode,
            rows,
            objectives: self.objectives.clone(),
            matrix: SparseMatrix {
                by_column: by_row.transposed(self.columns()),
                by_row,
            },
            lineage: Lineage::fresh(),
        }
    }

    // A row that passed the builder's checks against this model goes after its last row.
    pub(crate) fn append(&mut self, cut: cut::Checked) -> row::Id {
        let row = row::Id::new(self.rows());
        let (range, entries) = cut.into_parts();

        if range.steering().any() {
            self.columns.presence = SteeringPresence::Present;
        }
        self.rows.push(range);
        self.matrix.by_row.push(entries.as_slice().iter().copied());
        // The new row has the largest index, so its entries go at the end of each column's
        // line: the column view grown in place is the one a transpose would build.
        self.matrix
            .by_column
            .extend_across(slot::Row::from(row), entries.as_slice().iter().copied());
        debug_assert_eq!(
            self.matrix.by_column,
            self.matrix.by_row.transposed(self.columns())
        );
        self.lineage.extend();
        row
    }

    // Replaces `objective` coefficients in place on this model copy without altering lineage.
    pub(crate) fn replace_objective(&mut self, objective: objective::Id, entries: Entries) -> bool {
        let Some(slot) = self.objectives.get_mut(objective.get() as usize) else {
            return false;
        };
        *slot = entries;
        true
    }

    // Rows that passed the batch's checks against this model, in order after its last row: the
    // model k appends would leave, with the matrix transposed once.
    pub(crate) fn extend(&mut self, cuts: Vec<cut::Checked>) -> Vec<row::Id> {
        let mut ids = Vec::with_capacity(cuts.len());
        for cut in cuts {
            ids.push(row::Id::new(self.rows()));
            let (range, entries) = cut.into_parts();
            if range.steering().any() {
                self.columns.presence = SteeringPresence::Present;
            }
            self.rows.push(range);
            self.matrix.by_row.push(entries.as_slice().iter().copied());
            self.lineage.extend();
        }
        self.matrix.by_column = self.matrix.by_row.transposed(self.columns());
        ids
    }

    fn any_steering(
        columns: &index::Vec<slot::Var, column::Steering>,
        rows: &index::Vec<slot::Row, row::Clipped>,
    ) -> SteeringPresence {
        if columns.values().iter().any(|steering| steering.any())
            || rows.values().iter().any(|range| range.steering().any())
        {
            SteeringPresence::Present
        } else {
            SteeringPresence::Absent
        }
    }
}

// A consumer digests a model's printed form, so a model with no steering side prints as it did
// before steering sides existed.
impl fmt::Debug for Model {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut printed = formatter.debug_struct("Model");
        printed.field("columns", &self.columns.bounds);
        if self.columns.presence == SteeringPresence::Present {
            printed.field("steering", &self.columns.steering);
        }
        printed
            .field("rows", &self.rows)
            .field("objectives", &self.objectives)
            .field("by_column", &self.matrix.by_column)
            .field("by_row", &self.matrix.by_row)
            .field("lineage", &self.lineage)
            .finish()
    }
}

// A row's or objective's terms resolved to variables: in variable order, at most one per
// variable, every value a non-zero coefficient.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Entries(Vec<(slot::Var, i64)>);

impl Entries {
    pub(crate) fn new(entries: Vec<(slot::Var, i64)>) -> Entries {
        Entries(entries)
    }

    pub(crate) fn as_slice(&self) -> &[(slot::Var, i64)] {
        &self.0
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
}

// Where a model came from: the build that made it, then each row appended since, in order.
// Every append draws a fresh identity, so two engines that copied one model and appended
// different cuts no longer share a lineage, and a basis taken on one never loads into the other.
// An append while a basis still holds the buffer starts a new one for the model, so a held basis
// never sees later rows. Equality and the printed form read the identities, never the address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Lineage {
    build: slot::Identity,
    pub(super) cuts: sync::Arc<Vec<slot::Identity>>,
}

// How one model's lineage stands to an earlier one's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Relation {
    // The same model, or that model with more rows appended.
    Extends,
    // An ancestor: the other has rows appended that this one lacks.
    Precedes,
    // Another build, or the two took different cuts.
    Unrelated,
}

impl Lineage {
    pub(crate) fn relation(&self, earlier: &Lineage) -> Relation {
        if self.build != earlier.build {
            Relation::Unrelated
        } else if self.cuts.starts_with(&earlier.cuts) {
            Relation::Extends
        } else if earlier.cuts.starts_with(&self.cuts) {
            Relation::Precedes
        } else {
            Relation::Unrelated
        }
    }

    pub(super) fn fresh() -> Lineage {
        Lineage {
            build: slot::Identity::fresh(),
            cuts: sync::Arc::new(Vec::new()),
        }
    }

    pub(super) fn extend(&mut self) {
        sync::Arc::make_mut(&mut self.cuts).push(slot::Identity::fresh());
    }
}
