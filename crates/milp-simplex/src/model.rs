//! Immutable integer linear programming models, column/row/objective vocabulary, and [`builder`].
//!
//! Hold the immutable integer model by row and column beside its shared cut lineage, so bases
//! taken between appends share one lineage buffer and only load onto extending models.

pub mod builder;

#[cfg(test)]
pub(crate) mod generator;
#[cfg(test)]
mod tests {
    use std::sync;

    use crate::index::Key as _;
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
        assert_eq!(builder.row_count(), 1);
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

use crate::index::{self, Key as _};
use crate::session::rowset::cut;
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

/// Structural column identifiers, finite box bounds, and steering-side flags.
///
/// Mark which sides of a box only steer the pivots, because a free side needs a finite box for
/// mechanics but must never enter an exact proof.
pub mod column {
    use std::cmp::Ordering;
    use std::fmt;

    use milp_core::domain;

    use crate::bound;

    /// Identifier of a structural column in a [`crate::model::Model`].
    ///
    /// Assigned densely from `0` in insertion order; tie-breaking across columns follows this
    /// order.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Id(u32);

    impl Id {
        pub(crate) fn new(value: u32) -> Id {
            Id(value)
        }

        /// Returns the zero-based column index.
        pub fn get(self) -> u32 {
            self.0
        }
    }

    impl fmt::Display for Id {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "column {}", self.0)
        }
    }

    impl From<Id> for u32 {
        fn from(id: Id) -> u32 {
            id.0
        }
    }

    /// A finite, non-empty integer interval `[lower, upper]` for a column or row logical.
    ///
    /// Guarantees `lower <= upper` and `|lower|, |upper| <= Bounds::LIMIT`.
    pub type Bounds = domain::Bounds;

    /// Errors returned when constructing [`Bounds`].
    pub type BoundsError = domain::DomainError;

    pub(crate) fn tighten_bounds(
        bounds: Bounds,
        side: bound::Side,
        value: i64,
    ) -> Result<bound::Tightening, bound::Error> {
        let current = bounds.side(side);
        let (widens, empties) = match side {
            bound::Side::Lower => (value < current, value > bounds.upper()),
            bound::Side::Upper => (value > current, value < bounds.lower()),
        };

        if widens {
            return Err(bound::Error::Widens {
                side,
                current,
                requested: value,
            });
        }
        Ok(if value == current {
            bound::Tightening::Unchanged
        } else if empties {
            bound::Tightening::Empty
        } else {
            bound::Tightening::Narrowed(bounds_with(bounds, side, value))
        })
    }

    pub(crate) fn relax_bounds(
        bounds: Bounds,
        side: bound::Side,
        value: i64,
        model: Bounds,
    ) -> Result<Option<Bounds>, bound::Error> {
        let current = bounds.side(side);
        let limit = model.side(side);
        let (narrows, beyond) = match side {
            bound::Side::Lower => (value > current, value < limit),
            bound::Side::Upper => (value < current, value > limit),
        };

        if narrows {
            return Err(bound::Error::Narrows {
                side,
                current,
                requested: value,
            });
        }
        if beyond {
            return Err(bound::Error::BeyondModel {
                side,
                model: limit,
                requested: value,
            });
        }
        Ok((value != current).then(|| bounds_with(bounds, side, value)))
    }

    fn bounds_with(bounds: Bounds, side: bound::Side, value: i64) -> Bounds {
        let (lower, upper) = match side {
            bound::Side::Lower => (value, bounds.upper()),
            bound::Side::Upper => (bounds.lower(), value),
        };

        Bounds::new(lower, upper).unwrap_or(bounds)
    }

    /// Whether a column or row bound side belongs to the LP model or acts as a steering
    /// stand-in.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum SideRole {
        /// Bound side belongs directly to the modeled LP.
        #[default]
        Owned,
        /// Finite stand-in kept so iterates remain bounded while exact checks treat it as open.
        Steering,
    }

    impl SideRole {
        /// Returns `true` if this side is a steering stand-in.
        pub const fn is_steering(self) -> bool {
            matches!(self, SideRole::Steering)
        }

        /// Maps a steering flag to the corresponding [`SideRole`].
        pub const fn from_steering(steered: bool) -> SideRole {
            if steered {
                SideRole::Steering
            } else {
                SideRole::Owned
            }
        }
    }

    /// Marks which sides of a column's box are finite stand-ins for unbounded sides.
    ///
    /// A steering side keeps iterates finite during pivoting, but no exact safe dual bound,
    /// exact reduced cost, or Farkas certificate may rely on it while the column's box still
    /// holds its built value on that side. Once a caller tightens or changes a steering side
    /// away from its built value, that side becomes an ordinary bound of the active LP until
    /// restored.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Steering {
        /// Whether the column's built lower bound is a steering stand-in.
        pub lower: SideRole,
        /// Whether the column's built upper bound is a steering stand-in.
        pub upper: SideRole,
    }

    impl Steering {
        /// Neither side is a steering stand-in; both bounds belong to the LP.
        pub const NONE: Steering = Steering {
            lower: SideRole::Owned,
            upper: SideRole::Owned,
        };

        /// Both lower and upper sides are steering stand-ins.
        pub const BOTH: Steering = Steering {
            lower: SideRole::Steering,
            upper: SideRole::Steering,
        };

        /// Constructs a [`Steering`] pair from explicit lower and upper roles.
        pub const fn of(lower: SideRole, upper: SideRole) -> Steering {
            Steering { lower, upper }
        }

        /// Returns the role of `side`.
        pub fn side(self, side: bound::Side) -> SideRole {
            match side {
                bound::Side::Lower => self.lower,
                bound::Side::Upper => self.upper,
            }
        }

        /// Returns `true` if either the lower or upper side is marked as steering.
        pub fn any(self) -> bool {
            self.lower.is_steering() || self.upper.is_steering()
        }

        // The sides that still steer once the box `built` was built with is `now`: a side
        // keeps its flag only while it holds its built value. Any other value was set by a
        // caller, and the engine never moves a box past the built one, so it is a side of the
        // reading's LP.
        pub(crate) fn in_force(self, built: Bounds, now: Bounds) -> Steering {
            Steering {
                lower: SideRole::from_steering(
                    self.lower.is_steering() && now.lower() == built.lower(),
                ),
                upper: SideRole::from_steering(
                    self.upper.is_steering() && now.upper() == built.upper(),
                ),
            }
        }

        // Whether a weight of this sign picks a steering side in min(v·lower, v·upper): a positive
        // one picks the lower side and a negative one the upper; zero picks nothing that counts.
        pub(crate) fn picked(self, sign: Ordering) -> bool {
            match sign {
                Ordering::Greater => self.lower.is_steering(),
                Ordering::Less => self.upper.is_steering(),
                Ordering::Equal => false,
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use crate::bound;
        use crate::model::column;

        #[test]
        fn tightening_narrows_reports_an_empty_box_and_refuses_to_widen() {
            let current = column::Bounds::new(2, 5).unwrap();

            assert_eq!(
                column::tighten_bounds(current, bound::Side::Lower, 3),
                Ok(bound::Tightening::Narrowed(
                    column::Bounds::new(3, 5).unwrap()
                ))
            );
            assert_eq!(
                column::tighten_bounds(current, bound::Side::Upper, 5),
                Ok(bound::Tightening::Unchanged)
            );
            assert_eq!(
                column::tighten_bounds(current, bound::Side::Lower, 6),
                Ok(bound::Tightening::Empty)
            );
            assert_eq!(
                column::tighten_bounds(current, bound::Side::Upper, 1),
                Ok(bound::Tightening::Empty)
            );
            assert_eq!(
                column::tighten_bounds(current, bound::Side::Upper, 6),
                Err(bound::Error::Widens {
                    side: bound::Side::Upper,
                    current: 5,
                    requested: 6
                })
            );
        }

        #[test]
        fn relaxing_widens_up_to_the_model_and_refuses_to_narrow() {
            let model = column::Bounds::new(0, 10).unwrap();
            let current = column::Bounds::new(2, 5).unwrap();

            assert_eq!(
                column::relax_bounds(current, bound::Side::Upper, 10, model),
                Ok(Some(column::Bounds::new(2, 10).unwrap()))
            );
            assert_eq!(
                column::relax_bounds(current, bound::Side::Lower, 2, model),
                Ok(None)
            );
            assert_eq!(
                column::relax_bounds(current, bound::Side::Lower, 3, model),
                Err(bound::Error::Narrows {
                    side: bound::Side::Lower,
                    current: 2,
                    requested: 3
                })
            );
            assert_eq!(
                column::relax_bounds(current, bound::Side::Lower, -1, model),
                Err(bound::Error::BeyondModel {
                    side: bound::Side::Lower,
                    model: 0,
                    requested: -1
                })
            );
        }
    }
}

/// Row identifiers, constraint ranges, row-set versions, deactivation errors, and renumbering.
pub mod row {
    use std::fmt;

    use milp_core::domain;

    use crate::model::column;
    use crate::slot;

    /// Identifier of a linear constraint row in a [`crate::model::Model`].
    ///
    /// Assigned densely from `0` in insertion order; appended cuts receive consecutive ids after
    /// the model's initial rows.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Id(u32);

    impl Id {
        pub(crate) fn new(value: u32) -> Id {
            Id(value)
        }

        /// Returns the zero-based row index.
        pub fn get(self) -> u32 {
            self.0
        }
    }

    impl fmt::Display for Id {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "row {}", self.0)
        }
    }

    impl From<Id> for u32 {
        fn from(id: Id) -> u32 {
            id.0
        }
    }

    /// Allowed activity range for a linear row `a^T x`.
    ///
    /// One-sided ranges (`AtLeast`, `AtMost`) have their missing side clipped to the row's
    /// activity range over the column boxes when the row is constructed.
    pub type Range = domain::Range;

    /// A validated two-sided row range `[lower, upper]` guaranteeing `lower <= upper`.
    pub type Between = domain::Between;

    /// Errors returned when constructing a [`Between`] range.
    pub type BetweenError = domain::DomainError;

    pub(crate) fn range_sides(
        range: Range,
        activity_lower: i128,
        activity_upper: i128,
    ) -> (i128, i128) {
        match range {
            Range::Equal(value) => (i128::from(value), i128::from(value)),
            Range::AtLeast(value) => (i128::from(value), activity_upper),
            Range::AtMost(value) => (activity_lower, i128::from(value)),
            Range::Between(between) => (i128::from(between.lower()), i128::from(between.upper())),
        }
    }

    /// Errors returned by [`crate::session::Session::deactivate`] and
    /// [`crate::session::Session::reactivate`].
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
    pub enum DeactivationError {
        /// The specified row does not exist in the engine's model.
        #[error("{0} is not in the model")]
        UnknownRow(Id),
        /// The row's implied activity range exceeds [`crate::model::column::Bounds::LIMIT`];
        /// remove it with [`crate::session::Session::rebuild`] instead of deactivating it.
        #[error("{row}'s activity range is beyond the model's magnitude limit; drop it by rebuild")]
        Unrepresentable {
            /// The row whose activity range cannot be boxed.
            row: Id,
        },
        /// An internal engine invariant failed while updating row activation state.
        #[error(transparent)]
        Invariant(#[from] crate::session::InvariantError),
    }

    /// Maps each row identifier from a source engine to its identifier in a rebuilt engine.
    ///
    /// Returned inside [`crate::session::basis::rebuilt::Rebuilt`] by [`crate::session::Session::rebuild`].
    #[must_use]
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Renumbering {
        kept: Vec<Option<Id>>,
    }

    impl Renumbering {
        pub(crate) fn new(kept: &[bool]) -> Renumbering {
            let mut next = 0_u32;
            let kept = kept
                .iter()
                .map(|&kept| {
                    kept.then(|| {
                        let id = Id::new(next);
                        next = next.saturating_add(1);
                        id
                    })
                })
                .collect();

            Renumbering { kept }
        }

        /// Returns the new [`Id`] for `old`, or `None` if `old` was dropped or did not exist
        /// in the source engine.
        pub fn get(&self, old: Id) -> Option<Id> {
            self.kept.get(old.get() as usize).copied().flatten()
        }
    }

    /// Identifies the active row set of a specific [`crate::session::Session`].
    ///
    /// Advances whenever a row is appended, deactivated, or reactivated, ensuring that proofs
    /// created under an earlier row set are rejected as stale by [`crate::session::Session::confirm`].
    #[must_use]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Version {
        engine: slot::Identity,
        count: u64,
    }

    impl Version {
        pub(crate) fn new(engine: slot::Identity) -> Version {
            Version { engine, count: 0 }
        }

        pub(crate) fn following(self) -> Version {
            Version {
                count: self.count.saturating_add(1),
                ..self
            }
        }
    }

    // Original requested bounds retained for steering sides that `Activity::clip` clipped onto a
    // column-steering activity stand-in, so presolve never mistakes a clipped finite constraint
    // for an open side.
    #[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
    pub(crate) struct Written {
        pub(crate) lower: Option<i64>,
        pub(crate) upper: Option<i64>,
    }

    // A row's range once clipped to its activity range: ordered, and within the model's
    // magnitude limit on both sides, which makes it the box of the row's logical. A side taken
    // from an activity that a steering side contributes to steers only, and is saturated at the
    // limit.
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    pub(crate) struct Clipped {
        bounds: column::Bounds,
        steering: column::Steering,
        written: Written,
    }

    impl Clipped {
        pub(crate) fn new(lower: i128, upper: i128, steering: column::Steering) -> Option<Clipped> {
            Clipped::with_written(lower, upper, steering, Written::default())
        }

        pub(crate) fn with_written(
            lower: i128,
            upper: i128,
            steering: column::Steering,
            written: Written,
        ) -> Option<Clipped> {
            let lower = i64::try_from(lower).ok()?;
            let upper = i64::try_from(upper).ok()?;

            column::Bounds::new(lower, upper)
                .ok()
                .map(|bounds| Clipped {
                    bounds,
                    steering,
                    written,
                })
        }

        pub(crate) fn lower(self) -> i64 {
            self.bounds.lower()
        }

        pub(crate) fn upper(self) -> i64 {
            self.bounds.upper()
        }

        pub(crate) fn bounds(self) -> column::Bounds {
            self.bounds
        }

        pub(crate) fn steering(self) -> column::Steering {
            self.steering
        }

        pub(crate) fn written(self) -> Written {
            self.written
        }
    }

    // A range with no steering side prints as it did before steering sides existed, since a
    // consumer digests a model's printed form.
    impl fmt::Debug for Clipped {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            if self.steering.any() {
                formatter
                    .debug_struct("Clipped")
                    .field("bounds", &self.bounds)
                    .field("steering", &self.steering)
                    .finish()
            } else {
                formatter
                    .debug_tuple("Clipped")
                    .field(&self.bounds)
                    .finish()
            }
        }
    }
}

/// Canonical, duplicate-free linear expressions and validated integer coefficients.
pub mod term {
    use std::collections::BTreeSet;

    use milp_core::domain;

    use crate::model::column;

    /// A matrix or objective coefficient admitted by a [`crate::model::Model`].
    ///
    /// Guarantees a non-zero `i64` whose magnitude does not exceed [`Coefficient::LIMIT`].
    pub type Coefficient = domain::Coefficient;

    /// Errors returned when constructing a [`Coefficient`] from an `i64`.
    pub type CoefficientError = domain::DomainError;

    /// A validated list of `(column, coefficient)` terms for a row or objective.
    ///
    /// Guarantees every coefficient is non-zero and within [`Coefficient::LIMIT`], every column
    /// appears at most once, and terms are stored in ascending [`column::Id`] order.
    #[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Terms {
        entries: Vec<(column::Id, Coefficient)>,
    }

    impl Terms {
        /// Builds a canonical term list from validated `(column, coefficient)` pairs.
        ///
        /// Fails with [`Error::Duplicate`] if any column appears more than once (reporting the
        /// first repeated column in input order).
        pub fn new(
            terms: impl IntoIterator<Item = (column::Id, Coefficient)>,
        ) -> Result<Terms, Error> {
            let mut entries: Vec<(column::Id, Coefficient)> = terms.into_iter().collect();
            if entries.is_sorted_by(|(left, _), (right, _)| left < right) {
                return Ok(Terms { entries });
            }
            // A repeated column is reported as inserting the terms one by one first meets it.
            let given = entries.clone();
            entries.sort_by_key(|(column, _)| *column);
            let repeated = entries.windows(2).find_map(|pair| match pair {
                [(left, _), (right, _)] if left == right => Some(*left),
                _ => None,
            });
            if let Some(repeated) = repeated {
                return Err(Error::Duplicate {
                    column: Terms::duplicate(&given).unwrap_or(repeated),
                });
            }

            Ok(Terms { entries })
        }

        // The first term's column, in the order given, that an earlier term already has.
        fn duplicate(given: &[(column::Id, Coefficient)]) -> Option<column::Id> {
            let mut seen: BTreeSet<column::Id> = BTreeSet::new();

            given
                .iter()
                .find(|(column, _)| !seen.insert(*column))
                .map(|(column, _)| *column)
        }

        /// Builds a canonical term list from raw `(column, i64)` pairs.
        ///
        /// Fails with [`Error::Coefficient`] if any value is zero or exceeds
        /// [`Coefficient::LIMIT`], or [`Error::Duplicate`] if any column appears more than once.
        pub fn from_values(
            terms: impl IntoIterator<Item = (column::Id, i64)>,
        ) -> Result<Terms, Error> {
            terms
                .into_iter()
                .map(|(column, value)| {
                    Coefficient::try_from(value)
                        .map(|coefficient| (column, coefficient))
                        .map_err(|error| Error::Coefficient { column, error })
                })
                .collect::<Result<Vec<_>, Error>>()
                .and_then(Terms::new)
        }

        /// Iterates over the terms in ascending [`column::Id`] order.
        pub fn iter(&self) -> impl Iterator<Item = (column::Id, Coefficient)> + '_ {
            self.entries.iter().copied()
        }

        /// Returns the number of non-zero terms.
        pub fn len(&self) -> usize {
            self.entries.len()
        }

        /// Returns `true` if the expression has no non-zero terms.
        pub fn is_empty(&self) -> bool {
            self.entries.is_empty()
        }
    }

    /// Errors returned when constructing [`Terms`].
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
    pub enum Error {
        /// A column appeared more than once in the input terms.
        #[error("{column} appears twice in one row or objective")]
        Duplicate {
            /// The first duplicated column in input order.
            column: column::Id,
        },
        /// A raw coefficient value was invalid for the given column.
        #[error("{column}: {error}")]
        Coefficient {
            /// The column whose coefficient was rejected.
            column: column::Id,
            /// Why the coefficient was rejected.
            error: CoefficientError,
        },
    }
}

/// Objective identifiers and objective-activation errors.
pub mod objective {
    use std::fmt;

    /// Identifier of a linear minimization objective stored in a [`crate::model::Model`].
    ///
    /// Models may hold multiple objectives for lexicographic solves;
    /// [`crate::session::Session::activate`] switches the active objective in place while preserving
    /// the current basis.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Id(u32);

    impl Id {
        pub(crate) fn new(value: u32) -> Id {
            Id(value)
        }

        /// Returns the zero-based objective index.
        pub fn get(self) -> u32 {
            self.0
        }
    }

    impl fmt::Display for Id {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "objective {}", self.0)
        }
    }

    impl From<Id> for u32 {
        fn from(id: Id) -> u32 {
            id.0
        }
    }

    /// Errors returned when activating or replacing an objective via [`crate::session::Session`].
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
    pub enum Error {
        /// The objective identifier does not belong to the engine's model.
        #[error("{0} is unknown")]
        Unknown(Id),
        /// An objective term referenced a column identifier not present in the model.
        #[error("{0} is not in the model")]
        UnknownColumn(crate::model::column::Id),
        /// An internal engine invariant failed while switching objectives.
        #[error(transparent)]
        Invariant(#[from] crate::session::InvariantError),
    }
}

#[cfg(test)]
pub(crate) mod fixture {
    use crate::model::{self, builder, column, row, term};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Kind {
        Continuous,
        Integer,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Term {
        pub(crate) column: u32,
        pub(crate) value: i64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Range {
        Equal(i64),
        AtLeast(i64),
        AtMost(i64),
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Column {
        pub(crate) lower: i64,
        pub(crate) upper: i64,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Row {
        pub(crate) terms: Vec<Term>,
        pub(crate) range: Range,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Objective {
        pub(crate) terms: Vec<Term>,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Instance {
        pub(crate) name: String,
        pub(crate) columns: Vec<Column>,
        pub(crate) rows: Vec<Row>,
        pub(crate) objectives: Vec<Objective>,
    }

    impl Instance {
        pub(crate) fn new(name: impl Into<String>) -> Instance {
            Instance {
                name: name.into(),
                columns: Vec::new(),
                rows: Vec::new(),
                objectives: Vec::new(),
            }
        }

        pub(crate) fn column(
            &mut self,
            _name: impl Into<String>,
            lower: i64,
            upper: i64,
            _kind: Kind,
        ) -> u32 {
            let id = u32::try_from(self.columns.len()).unwrap_or(u32::MAX);
            self.columns.push(Column { lower, upper });
            id
        }

        pub(crate) fn row(
            &mut self,
            _name: impl Into<String>,
            terms: impl IntoIterator<Item = Term>,
            range: Range,
        ) {
            self.rows.push(Row {
                terms: terms.into_iter().collect(),
                range,
            });
        }

        pub(crate) fn objective(
            &mut self,
            _name: impl Into<String>,
            terms: impl IntoIterator<Item = Term>,
        ) {
            self.objectives.push(Objective {
                terms: terms.into_iter().collect(),
            });
        }
    }

    pub(crate) fn bounds(lower: i64, upper: i64) -> column::Bounds {
        column::Bounds::new(lower, upper).unwrap()
    }

    pub(crate) fn terms(terms: impl IntoIterator<Item = (column::Id, i64)>) -> term::Terms {
        term::Terms::from_values(terms).unwrap()
    }

    pub(crate) fn between(lower: i64, upper: i64) -> row::Range {
        row::Range::between(lower, upper).unwrap()
    }

    // The model an instance describes, built via Builder.
    pub(crate) fn model(instance: &Instance) -> model::Model {
        let mut builder = builder::Builder::new();
        let columns: Vec<column::Id> = instance
            .columns
            .iter()
            .map(|column| builder.column(bounds(column.lower, column.upper)).unwrap())
            .collect();
        let line = |line: &[Term]| {
            terms(
                line.iter()
                    .map(|term| (*columns.get(term.column as usize).unwrap(), term.value)),
            )
        };

        for row in &instance.rows {
            let range = match row.range {
                Range::Equal(value) => row::Range::Equal(value),
                Range::AtLeast(value) => row::Range::AtLeast(value),
                Range::AtMost(value) => row::Range::AtMost(value),
            };
            builder.row(line(&row.terms), range).unwrap();
        }
        let mut objectives = instance.objectives.iter();
        let first = objectives.next().unwrap();
        let (mut builder, _) = builder.objective(line(&first.terms)).unwrap();
        for objective in objectives {
            builder.objective(line(&objective.terms)).unwrap();
        }

        builder.build()
    }
}
