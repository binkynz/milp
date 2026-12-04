//! Immutable integer linear programming models and their typestate [`builder`].
//!
//! Hold the immutable integer model by row and column beside its shared cut lineage, so bases taken between appends share one lineage buffer and only load onto extending models.

pub mod builder;

use std::{fmt, sync};

use crate::cut;
use crate::index::Key as _;
use crate::{bound, column, counter, identity, index, objective, row, sparse};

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
/// [`crate::coefficient::Coefficient`].
#[must_use]
#[derive(Clone, PartialEq, Eq)]
pub struct Model {
    columns: index::Vec<index::Var, column::Bounds>,
    // Each column's steering sides; a row's logical carries its own in its clipped range.
    steering: index::Vec<index::Var, column::Steering>,
    // Whether any column or row has a steering side, so a model with none skips every check.
    steered: bool,
    mode: ObjectiveMode,
    rows: index::Vec<index::Row, row::Clipped>,
    objectives: Vec<Entries>,
    by_column: sparse::Lines<index::Row>,
    by_row: sparse::Lines<index::Var>,
    lineage: Lineage,
}

impl Model {
    /// Returns the number of structural columns in the model.
    pub fn columns(&self) -> u32 {
        self.columns.count()
    }

    /// Returns the number of linear constraint rows in the model (including appended cuts).
    pub fn rows(&self) -> u32 {
        self.rows.count()
    }

    /// Returns the number of objectives registered in the model.
    pub fn objectives(&self) -> u32 {
        u32::try_from(self.objectives.len()).unwrap_or(u32::MAX)
    }

    /// Returns the built steering-side flags of `target`, or `None` if `target` is out of range.
    ///
    /// For a column, these are the flags supplied when built; during exact reads, a column's side
    /// steers only while its active box still holds its built value. Row ranges retain their
    /// built steering flags.
    pub fn steering(&self, target: bound::Target) -> Option<column::Steering> {
        match target {
            bound::Target::Column(column) => self.steering.get(index::Var::from(column)).copied(),
            bound::Target::Row(row) => self
                .rows
                .get(index::Row::from(row))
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
        u64::try_from(self.by_row.nonzeros()).unwrap_or(u64::MAX)
    }

    pub(crate) fn boxes(&self) -> &index::Vec<index::Var, column::Bounds> {
        &self.columns
    }

    pub(crate) fn ranges(&self) -> &index::Vec<index::Row, row::Clipped> {
        &self.rows
    }

    pub(crate) fn column_steering(&self) -> &index::Vec<index::Var, column::Steering> {
        &self.steering
    }

    pub(crate) fn steered(&self) -> bool {
        self.steered
    }

    // Each column's steering sides in force over `boxes`, the variables' boxes as they stand,
    // logicals after the structurals: a side steers only while its box holds the built value.
    pub(crate) fn column_steering_in_force(
        &self,
        boxes: &index::Vec<index::Var, column::Bounds>,
    ) -> index::Vec<index::Var, column::Steering> {
        // A column with no box in `boxes` keeps its built flags, so a short vector never reads
        // a steering side as a bound.
        self.steering
            .iter()
            .zip(self.columns.values())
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
    pub(crate) fn steering_of(&self, var: index::Var) -> column::Steering {
        if !self.steered {
            return column::Steering::NONE;
        }
        if let Some(&steering) = self.steering.get(var) {
            return steering;
        }

        u32::try_from(var.slot())
            .ok()
            .and_then(|slot| slot.checked_sub(self.columns()))
            .and_then(|row| self.rows.get(index::Row::from_slot(row)))
            .map_or(column::Steering::NONE, |range| range.steering())
    }

    pub(crate) fn is_single_level(&self) -> bool {
        self.mode == ObjectiveMode::SingleLevel
    }

    pub(crate) fn objective(&self, objective: objective::Id) -> Option<&[(index::Var, i64)]> {
        self.objectives
            .get(objective.get() as usize)
            .map(Entries::as_slice)
    }

    pub(crate) fn by_column(&self) -> &sparse::Lines<index::Row> {
        &self.by_column
    }

    pub(crate) fn lineage(&self) -> &Lineage {
        &self.lineage
    }

    // The box as built, of a column or of a row's logical.
    pub(crate) fn bounds(&self, var: index::Var) -> Option<column::Bounds> {
        if let Some(bounds) = self.columns.get(var) {
            return Some(*bounds);
        }

        let row = u32::try_from(var.slot())
            .ok()?
            .checked_sub(self.columns())?;
        self.rows
            .get(index::Row::from_slot(row))
            .map(|range| range.bounds())
    }

    pub(crate) fn by_row(&self) -> &sparse::Lines<index::Var> {
        &self.by_row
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
    pub(crate) fn appearances(&self, var: index::Var) -> u32 {
        u32::try_from(var.slot())
            .ok()
            .and_then(|column| self.by_column.length(column))
            .and_then(|length| u32::try_from(length).ok())
            .unwrap_or(u32::MAX)
    }

    // The model without the rows `kept` marks false, in their order, under a new lineage: no
    // basis or mark of the model it came from fits it.
    pub(crate) fn compacted(&self, kept: &[bool]) -> Model {
        let keeps = |row: index::Row| kept.get(row.slot()).copied().unwrap_or(false);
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
                .filter(|&row| keeps(index::Row::from_slot(row)))
                .map(|row| self.by_row.line(row).into_iter().flatten()),
        );

        Model {
            columns: self.columns.clone(),
            steering: self.steering.clone(),
            steered: Model::any_steering(&self.steering, &rows),
            mode: self.mode,
            rows,
            objectives: self.objectives.clone(),
            by_column: by_row.transposed(self.columns()),
            by_row,
            lineage: Lineage::fresh(),
        }
    }

    // A row that passed the builder's checks against this model goes after its last row.
    pub(crate) fn append(&mut self, cut: cut::Checked) -> row::Id {
        let row = row::Id::new(self.rows());
        let (range, entries) = cut.into_parts();

        self.steered |= range.steering().any();
        self.rows.push(range);
        self.by_row.push(entries.as_slice().iter().copied());
        // The new row has the largest index, so its entries go at the end of each column's
        // line: the column view grown in place is the one a transpose would build.
        self.by_column
            .extend_across(index::Row::from(row), entries.as_slice().iter().copied());
        debug_assert_eq!(self.by_column, self.by_row.transposed(self.columns()));
        self.lineage.extend();
        row
    }

    // Rows that passed the batch's checks against this model, in order after its last row: the
    // model k appends would leave, with the matrix transposed once.
    pub(crate) fn extend(&mut self, cuts: Vec<cut::Checked>) -> Vec<row::Id> {
        let mut ids = Vec::with_capacity(cuts.len());
        for cut in cuts {
            ids.push(row::Id::new(self.rows()));
            let (range, entries) = cut.into_parts();
            self.steered |= range.steering().any();
            self.rows.push(range);
            self.by_row.push(entries.as_slice().iter().copied());
            self.lineage.extend();
        }
        self.by_column = self.by_row.transposed(self.columns());
        ids
    }

    fn any_steering(
        columns: &index::Vec<index::Var, column::Steering>,
        rows: &index::Vec<index::Row, row::Clipped>,
    ) -> bool {
        columns.values().iter().any(|steering| steering.any())
            || rows.values().iter().any(|range| range.steering().any())
    }
}

// A consumer digests a model's printed form, so a model with no steering side prints as it did
// before steering sides existed.
impl fmt::Debug for Model {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut printed = formatter.debug_struct("Model");
        printed.field("columns", &self.columns);
        if self.steered {
            printed.field("steering", &self.steering);
        }
        printed
            .field("rows", &self.rows)
            .field("objectives", &self.objectives)
            .field("by_column", &self.by_column)
            .field("by_row", &self.by_row)
            .field("lineage", &self.lineage)
            .finish()
    }
}

// A row's or objective's terms resolved to variables: in variable order, at most one per
// variable, every value a non-zero coefficient.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Entries(Vec<(index::Var, i64)>);

impl Entries {
    pub(crate) fn new(entries: Vec<(index::Var, i64)>) -> Entries {
        Entries(entries)
    }

    pub(crate) fn as_slice(&self) -> &[(index::Var, i64)] {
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
    build: identity::Identity,
    cuts: sync::Arc<Vec<identity::Identity>>,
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

    fn fresh() -> Lineage {
        Lineage {
            build: identity::Identity::fresh(),
            cuts: sync::Arc::new(Vec::new()),
        }
    }

    fn extend(&mut self) {
        sync::Arc::make_mut(&mut self.cuts).push(identity::Identity::fresh());
    }
}

#[cfg(test)]
mod tests {
    use std::sync;

    use crate::{identity, model};

    #[test]
    fn a_lineage_held_before_an_append_keeps_its_rows_and_the_model_extends_it() {
        let mut current = model::Lineage::fresh();
        current.extend();
        let held = current.clone();
        current.extend();

        assert_eq!(held.cuts.len(), 1);
        assert_eq!(current.cuts.len(), 2);
        assert_eq!(current.relation(&held), model::Relation::Extends);
        assert_eq!(held.relation(&current), model::Relation::Precedes);
        assert_eq!(held.relation(&held.clone()), model::Relation::Extends);
    }

    #[test]
    fn equality_and_the_printed_form_read_the_identities_not_the_buffer() {
        let build = identity::Identity::fresh();
        let cuts = vec![identity::Identity::fresh(), identity::Identity::fresh()];
        let shared = model::Lineage {
            build,
            cuts: sync::Arc::new(cuts.clone()),
        };
        let apart = model::Lineage {
            build,
            cuts: sync::Arc::new(cuts.clone()),
        };

        assert_eq!(shared, apart);
        assert_eq!(
            format!("{shared:?}"),
            format!("Lineage {{ build: {build:?}, cuts: {cuts:?} }}")
        );
    }
}
