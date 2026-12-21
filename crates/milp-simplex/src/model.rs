//! Immutable integer linear programming models, column/row/objective vocabulary, and [`builder`].
//!
//! Hold the immutable integer model by row and column beside its shared cut lineage, so bases
//! taken between appends share one lineage buffer and only load onto extending models.

pub(crate) mod activity;
pub mod builder;
pub mod column;
#[cfg(test)]
pub(crate) mod fixture;
#[cfg(test)]
pub(crate) mod generator;
pub mod objective;
pub mod row;
pub mod term;
#[cfg(test)]
mod tests {
    use std::sync;

    use milp_core::index::Key as _;

    use crate::model::{
        self, column, objective, row, {builder, fixture},
    };
    use crate::slot;

    const BOUND: i64 = column::Bounds::LIMIT;

    // A column id from another builder, past the one column the tests' builders hold.
    fn foreign() -> column::Id {
        let mut donor = builder::Builder::new();
        let _ = donor.column(fixture::bounds(0, 1)).unwrap();
        donor.column(fixture::bounds(0, 1)).unwrap()
    }

    #[test]
    fn a_requested_side_beyond_the_magnitude_limit_is_not_representable() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, BOUND)).unwrap();

        assert_eq!(
            builder.row(fixture::terms([(x, 2)]), row::Range::AtLeast(BOUND + 1)),
            Err(builder::Error::RowNotRepresentable {
                range: row::Range::AtLeast(BOUND + 1),
                activity_lower: 0,
                activity_upper: 2 * i128::from(BOUND),
            })
        );
        assert_eq!(
            builder.row(fixture::terms([(x, 2)]), fixture::between(0, BOUND)),
            Ok(row::Id::new(0))
        );
    }

    // An open side whose activity lies beyond the limit is implied by the boxes, so it steers at
    // the limit instead of refusing the row; a requested side stays the row's own.
    #[test]
    fn an_open_side_beyond_the_magnitude_limit_steers_at_the_limit() {
        for scale in [2, 3, 1 << 20] {
            let mut builder = builder::Builder::new();
            let x = builder.column(fixture::bounds(0, BOUND)).unwrap();
            let y = builder.column(fixture::bounds(-BOUND, 0)).unwrap();
            let row = builder
                .row(
                    fixture::terms([(x, scale), (y, scale)]),
                    row::Range::AtLeast(-7),
                )
                .unwrap();
            let (builder, _) = builder.objective(fixture::terms([(x, 1)])).unwrap();
            let model = builder.build();
            let clipped = *model.ranges().get(slot::Row::from(row)).unwrap();

            assert_eq!((clipped.lower(), clipped.upper()), (-7, BOUND));
            assert!(!clipped.steering().lower.is_steering());
            assert!(clipped.steering().upper.is_steering());
            assert!(clipped.written() == row::Written::default());
        }
    }

    #[test]
    fn unknown_column() {
        let mut donor = builder::Builder::new();
        let _ = donor.column(fixture::bounds(0, 1)).unwrap();
        let foreign = donor.column(fixture::bounds(0, 1)).unwrap();
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, 1)).unwrap();

        assert_eq!(
            builder.row(
                fixture::terms([(x, 1), (foreign, 1)]),
                row::Range::AtMost(1)
            ),
            Err(builder::Error::UnknownColumn { column: foreign })
        );
        assert_eq!(
            builder
                .objective(fixture::terms([(foreign, 1)]))
                .unwrap_err()
                .error(),
            builder::Error::UnknownColumn { column: foreign }
        );
    }

    #[test]
    fn unreachable_range_for_a_covering_row_with_no_terms() {
        let mut builder = builder::Builder::new();

        assert_eq!(
            builder.row(fixture::terms([]), row::Range::AtLeast(1)),
            Err(builder::Error::UnreachableRange {
                range: row::Range::AtLeast(1),
                activity_lower: 0,
                activity_upper: 0,
            })
        );
    }

    #[test]
    fn unreachable_range() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, 1)).unwrap();
        let y = builder.column(fixture::bounds(-1, 1)).unwrap();

        assert_eq!(
            builder.row(fixture::terms([(x, 2), (y, -1)]), row::Range::Equal(4)),
            Err(builder::Error::UnreachableRange {
                range: row::Range::Equal(4),
                activity_lower: -1,
                activity_upper: 3,
            })
        );
        assert_eq!(
            builder.row(fixture::terms([(x, 2), (y, -1)]), row::Range::AtMost(-2)),
            Err(builder::Error::UnreachableRange {
                range: row::Range::AtMost(-2),
                activity_lower: -1,
                activity_upper: 3,
            })
        );
        assert_eq!(
            builder.row(fixture::terms([(x, 2), (y, -1)]), row::Range::Equal(3)),
            Ok(row::Id::new(0))
        );
    }

    // Objectives whose activity range passes the limit by a growing factor all build as levels.
    #[test]
    fn objectives_with_activity_beyond_the_magnitude_limit_build_as_levels() {
        for scale in [2, 5, 1 << 30] {
            let mut builder = builder::Builder::new();
            let x = builder.column(fixture::bounds(0, BOUND)).unwrap();
            let y = builder.column(fixture::bounds(0, 1)).unwrap();

            let (mut builder, first) = builder
                .objective(fixture::terms([(y, 1), (x, scale)]))
                .unwrap();
            let second = builder
                .objective(fixture::terms([(x, -scale), (y, -1)]))
                .unwrap();
            let model = builder.build();

            assert_eq!(
                (first, second),
                (objective::Id::new(0), objective::Id::new(1))
            );
            assert_eq!(model.objectives(), 2);
        }
    }

    #[test]
    fn a_rejected_first_objective_hands_back_the_builder_unchanged() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, BOUND)).unwrap();
        builder
            .row(fixture::terms([(x, 1)]), row::Range::AtMost(1))
            .unwrap();
        let before = format!("{builder:?}");

        let rejected = builder
            .objective(fixture::terms([(x, 4), (foreign(), 1)]))
            .unwrap_err();

        assert_eq!(format!("{:?}", rejected.into_builder()), before);
    }

    #[test]
    fn too_many_columns() {
        let mut builder = builder::Builder::limited(builder::Limits {
            columns: 2,
            ..builder::Limits::STANDARD
        });

        assert!(builder.column(fixture::bounds(0, 1)).is_ok());
        assert!(builder.column(fixture::bounds(0, 1)).is_ok());
        assert_eq!(
            builder.column(fixture::bounds(0, 1)),
            Err(builder::Error::TooMany {
                quantity: builder::Quantity::Columns,
            })
        );
    }

    #[test]
    fn too_many_rows() {
        let mut builder = builder::Builder::limited(builder::Limits {
            rows: 1,
            ..builder::Limits::STANDARD
        });
        let x = builder.column(fixture::bounds(0, 1)).unwrap();

        assert!(
            builder
                .row(fixture::terms([(x, 1)]), row::Range::AtMost(1))
                .is_ok()
        );
        assert_eq!(
            builder.row(fixture::terms([(x, 1)]), row::Range::AtMost(1)),
            Err(builder::Error::TooMany {
                quantity: builder::Quantity::Rows,
            })
        );
    }

    #[test]
    fn too_many_objectives() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, 1)).unwrap();
        let (mut builder, _) = builder.objective(fixture::terms([(x, 1)])).unwrap();

        for cost in 2..=256 {
            assert!(builder.objective(fixture::terms([(x, cost)])).is_ok());
        }
        assert_eq!(
            builder.objective(fixture::terms([(x, 1)])),
            Err(builder::Error::TooMany {
                quantity: builder::Quantity::Objectives,
            })
        );
    }

    #[test]
    fn too_many_nonzeros() {
        let mut builder = builder::Builder::limited(builder::Limits {
            nonzeros: 3,
            ..builder::Limits::STANDARD
        });
        let x = builder.column(fixture::bounds(0, 1)).unwrap();
        let y = builder.column(fixture::bounds(0, 1)).unwrap();

        assert!(
            builder
                .row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtMost(1))
                .is_ok()
        );
        assert_eq!(
            builder.row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtMost(1)),
            Err(builder::Error::TooMany {
                quantity: builder::Quantity::Nonzeros,
            })
        );
        assert!(
            builder
                .row(fixture::terms([(y, 1)]), row::Range::AtMost(1))
                .is_ok()
        );
    }

    #[test]
    fn too_many_nonzeros_in_a_column() {
        let mut builder = builder::Builder::limited(builder::Limits {
            column_nonzeros: 1,
            ..builder::Limits::STANDARD
        });
        let x = builder.column(fixture::bounds(0, 1)).unwrap();
        let y = builder.column(fixture::bounds(0, 1)).unwrap();

        assert!(
            builder
                .row(fixture::terms([(x, 1)]), row::Range::AtMost(1))
                .is_ok()
        );
        assert_eq!(
            builder.row(fixture::terms([(y, 1), (x, 1)]), row::Range::AtMost(1)),
            Err(builder::Error::TooMany {
                quantity: builder::Quantity::Nonzeros,
            })
        );
        assert!(
            builder
                .row(fixture::terms([(y, 1)]), row::Range::AtMost(1))
                .is_ok()
        );
    }

    #[test]
    fn a_failed_row_changes_nothing() {
        let mut builder = builder::Builder::limited(builder::Limits {
            column_nonzeros: 1,
            ..builder::Limits::STANDARD
        });
        let x = builder.column(fixture::bounds(0, 1)).unwrap();

        assert!(
            builder
                .row(fixture::terms([(x, 1)]), row::Range::AtLeast(2))
                .is_err()
        );
        assert!(
            builder
                .row(fixture::terms([(x, 1)]), row::Range::AtMost(1))
                .is_ok()
        );
        let (ready, _) = builder.objective(fixture::terms([])).unwrap();
        assert_eq!(ready.build().rows(), 1);
    }

    #[test]
    fn one_sided_rows_clip_to_the_activity_range() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, 3)).unwrap();
        let y = builder.column(fixture::bounds(-2, 5)).unwrap();
        let line = fixture::terms([(x, 2), (y, -3)]);

        let at_least = builder.row(line.clone(), row::Range::AtLeast(-4)).unwrap();
        let at_most = builder.row(line.clone(), row::Range::AtMost(1)).unwrap();
        let wide = builder
            .row(line.clone(), fixture::between(-100, 100))
            .unwrap();
        let equal = builder.row(line, row::Range::Equal(0)).unwrap();
        let (builder, _) = builder.objective(fixture::terms([(x, 1)])).unwrap();
        let model = builder.build();

        let range = |row: row::Id| {
            model
                .rows
                .get(slot::Row::from(row))
                .map(|range| (range.lower(), range.upper()))
        };
        assert_eq!(range(at_least), Some((-4, 12)));
        assert_eq!(range(at_most), Some((-15, 1)));
        assert_eq!(range(wide), Some((-15, 12)));
        assert_eq!(range(equal), Some((0, 0)));
    }

    #[test]
    fn rows_and_columns_agree() {
        let mut builder = builder::Builder::new();
        let columns: Vec<column::Id> = (0..4)
            .map(|_| builder.column(fixture::bounds(0, 4)).unwrap())
            .collect();
        let [a, b, c, d] = columns.as_slice() else {
            panic!("four columns");
        };
        builder
            .row(fixture::terms([(*c, 3), (*a, 1)]), row::Range::AtMost(9))
            .unwrap();
        builder
            .row(
                fixture::terms([(*b, -2), (*d, 5), (*a, 7)]),
                row::Range::AtLeast(1),
            )
            .unwrap();
        builder
            .row(fixture::terms([]), row::Range::Equal(0))
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms([(*d, 1), (*b, 2)]))
            .unwrap();
        let model = builder.build();

        let by_row: Vec<Vec<(u32, i64)>> = (0..model.rows())
            .map(|row| {
                model
                    .by_row()
                    .line(row)
                    .unwrap()
                    .map(|(var, value)| (u32::try_from(var.slot()).unwrap(), value))
                    .collect()
            })
            .collect();
        assert_eq!(
            by_row,
            vec![vec![(0, 1), (2, 3)], vec![(0, 7), (1, -2), (3, 5)], vec![]]
        );

        let by_column: Vec<Vec<(u32, i64)>> = (0..model.columns())
            .map(|column| {
                model
                    .by_column()
                    .line(column)
                    .unwrap()
                    .map(|(row, value)| (u32::try_from(row.slot()).unwrap(), value))
                    .collect()
            })
            .collect();
        assert_eq!(
            by_column,
            vec![
                vec![(0, 1), (1, 7)],
                vec![(1, -2)],
                vec![(0, 3)],
                vec![(1, 5)]
            ]
        );
        assert_eq!(model.by_row().nonzeros(), 5);
        assert_eq!(model.by_column().count(), 4);
        assert_eq!(
            model.objective(objective::Id::new(0)),
            Some([(slot::Var::from(*b), 2), (slot::Var::from(*d), 1)].as_slice())
        );
        assert_eq!(
            (model.columns(), model.rows(), model.objectives()),
            (4, 3, 1)
        );
    }

    #[test]
    fn objectives_from_a_list_build_in_order() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, 1)).unwrap();
        let y = builder.column(fixture::bounds(0, 1)).unwrap();

        let (builder, ids) = builder
            .objectives([fixture::terms([(x, 1)]), fixture::terms([(y, -2)])])
            .unwrap();
        let model = builder.build();

        assert_eq!(ids, vec![objective::Id::new(0), objective::Id::new(1)]);
        assert_eq!(
            model.objective(objective::Id::new(1)),
            Some([(slot::Var::from(y), -2)].as_slice())
        );
    }

    #[test]
    fn a_rejected_objective_list_hands_back_the_builder_unchanged() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, BOUND)).unwrap();
        let before = format!("{builder:?}");

        let empty = builder.objectives([]).unwrap_err();
        assert_eq!(empty.error(), builder::Error::NoObjective);
        let builder = empty.into_builder();
        assert_eq!(format!("{builder:?}"), before);

        let refused = builder
            .objectives([fixture::terms([(x, 1)]), fixture::terms([(foreign(), 4)])])
            .unwrap_err();
        assert_eq!(
            refused.error(),
            builder::Error::UnknownColumn { column: foreign() }
        );
        assert_eq!(format!("{:?}", refused.into_builder()), before);
    }

    #[test]
    fn a_rejection_formats_without_its_builder() {
        let mut builder = builder::Builder::new();
        let _ = builder.column(fixture::bounds(0, BOUND)).unwrap();

        let rejected = builder
            .objective(fixture::terms([(foreign(), 4)]))
            .unwrap_err();

        assert_eq!(
            format!("{rejected:?}"),
            format!(
                "Rejected {{ error: {:?}, .. }}",
                builder::Error::UnknownColumn { column: foreign() }
            )
        );
    }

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
        let build = slot::Identity::fresh();
        let cuts = vec![slot::Identity::fresh(), slot::Identity::fresh()];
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

use std::{fmt, sync};

use milp_core::index::{self, Key as _};

use crate::session::rowset;
use crate::{bound, counter, slot, sparse};

/// An immutable, validated integer-data linear program shared across sessions via `Arc`.
///
/// Constructed through [`builder::Builder`]. Every structural column and row logical has finite
/// integer bounds within [`column::Bounds::LIMIT`], and every coefficient is a validated
/// [`term::Coefficient`].
#[must_use]
#[derive(Clone, PartialEq, Eq)]
pub struct Model {
    columns: ColumnSpec,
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
    pub(crate) fn append(&mut self, cut: rowset::Checked) -> row::Id {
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
    pub(crate) fn extend(&mut self, cuts: Vec<rowset::Checked>) -> Vec<row::Id> {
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
