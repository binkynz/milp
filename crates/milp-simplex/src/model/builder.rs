//! Typestate builder for constructing validated [`crate::model::Model`] instances.
//!
//! Typestate model builder validating columns, rows, objectives and size limits before constructing an immutable Model.

use std::fmt;

use crate::model::{self, column, objective, row, term};
use crate::{index, slot, sparse};

/// Typestate builder for a [`model::Model`].
///
/// Columns and rows can be added in either state; [`Builder::build`] becomes available once at
/// least one objective has been registered, transitioning the state parameter from
/// [`Pending`] to [`Objectives`].
#[must_use]
#[derive(Clone, Debug)]
pub struct Builder<S> {
    columns: Columns,
    rows: Rows,
    objectives: S,
    limits: Limits,
}

impl Builder<Pending> {
    /// Creates an empty model builder with standard dimension and nonzero limits.
    pub fn new() -> Builder<Pending> {
        Builder::limited(Limits::STANDARD)
    }

    pub(super) fn limited(limits: Limits) -> Builder<Pending> {
        Builder {
            columns: Columns::new(),
            rows: Rows::new(),
            objectives: Pending,
            limits,
        }
    }

    #[cfg(test)]
    pub(super) fn row_count(&self) -> u32 {
        self.rows.count()
    }

    /// Registers the first minimization objective and transitions the builder to the ready state.
    ///
    /// Fails with [`Rejected`] (returning the builder unchanged) if any column is unknown, the
    /// objective activity range is not representable as a row, or the objective limit is
    /// exceeded.
    pub fn objective(
        self,
        terms: term::Terms,
    ) -> Result<(Builder<Objectives>, objective::Id), Rejected> {
        match self.objective_line(&terms, 0) {
            Ok((objective, line)) => Ok((
                self.ready(line, Vec::new(), model::ObjectiveMode::MultiLevel),
                objective,
            )),
            Err(error) => Err(Rejected::new(self, error)),
        }
    }

    /// Registers a single-level LP minimization objective and transitions the builder to the ready
    /// state without requiring its activity range to fit as a constraint row.
    ///
    /// Subsequent calls to [`Builder<Objectives>::objective`] on the returned builder fail with
    /// [`Error::ObjectiveNotRepresentable`]. Fails with [`Rejected`] (returning the builder
    /// unchanged) if any column is unknown or the objective limit is exceeded.
    pub fn lp_objective(
        self,
        terms: term::Terms,
    ) -> Result<(Builder<Objectives>, objective::Id), Rejected> {
        let objective = match self.limits.objective(0) {
            Ok(objective) => objective,
            Err(error) => return Err(Rejected::new(self, error)),
        };
        let line = match self.columns.resolve(&terms) {
            Ok(line) => line,
            Err(error) => return Err(Rejected::new(self, error)),
        };

        Ok((
            self.ready(
                line.into_entries(),
                Vec::new(),
                model::ObjectiveMode::SingleLevel,
            ),
            objective,
        ))
    }

    /// Registers one or more minimization objectives at once and transitions to the ready state.
    ///
    /// Fails with [`Rejected`] (returning the builder unchanged) if `terms` is empty
    /// ([`Error::NoObjective`]) or any objective fails validation.
    pub fn objectives(
        self,
        terms: impl IntoIterator<Item = term::Terms>,
    ) -> Result<(Builder<Objectives>, Vec<objective::Id>), Rejected> {
        let resolved = terms
            .into_iter()
            .enumerate()
            .map(|(count, terms)| self.objective_line(&terms, count))
            .collect::<Result<Vec<_>, Error>>();
        let (ids, lines): (Vec<objective::Id>, Vec<model::Entries>) = match resolved {
            Ok(resolved) => resolved.into_iter().unzip(),
            Err(error) => return Err(Rejected::new(self, error)),
        };

        let mut lines = lines.into_iter();
        match lines.next() {
            Some(first) => Ok((
                self.ready(first, lines.collect(), model::ObjectiveMode::MultiLevel),
                ids,
            )),
            None => Err(Rejected::new(self, Error::NoObjective)),
        }
    }

    fn ready(
        self,
        first: model::Entries,
        rest: Vec<model::Entries>,
        mode: model::ObjectiveMode,
    ) -> Builder<Objectives> {
        Builder {
            columns: self.columns,
            rows: self.rows,
            objectives: Objectives::new(first, rest, mode),
            limits: self.limits,
        }
    }
}

impl Builder<Objectives> {
    /// Adds an additional minimization objective to the model.
    ///
    /// Fails if the builder was transitioned via [`Builder<Pending>::lp_objective`], if any
    /// column is unknown, if the objective activity range cannot be represented as a row, or if
    /// the objective count limit is exceeded. On error, the builder is left unchanged.
    pub fn objective(&mut self, terms: term::Terms) -> Result<objective::Id, Error> {
        let objective = self.limits.objective(self.objectives.count())?;
        if self.objectives.mode() == model::ObjectiveMode::SingleLevel {
            return Err(Error::ObjectiveNotRepresentable { objective });
        }
        let (objective, line) = self.objective_line(&terms, self.objectives.count())?;

        self.objectives.push(line);
        Ok(objective)
    }

    /// Consumes the builder and constructs the immutable [`model::Model`].
    pub fn build(self) -> model::Model {
        let by_row = self.rows.by_row();
        let by_column = by_row.transposed(self.columns.count());
        let (columns, steering) = self.columns.into_boxes();
        let rows = self.rows.into_ranges();
        let mode = self.objectives.mode();

        model::Model::from_parts(
            columns,
            steering,
            mode,
            rows,
            self.objectives.into_lines(),
            by_row,
            by_column,
        )
    }
}

impl<S> Builder<S> {
    /// Adds a structural column with finite bounds and no steering sides.
    ///
    /// Fails with [`Error::TooMany`] if the column count limit is reached.
    pub fn column(&mut self, bounds: column::Bounds) -> Result<column::Id, Error> {
        self.columns
            .push((bounds, column::Steering::NONE), &self.limits)
    }

    /// Adds a structural column with finite bounds and explicit [`column::Steering`] flags.
    ///
    /// Sides flagged as steering stand in for unbounded sides during pivoting, while exact safe
    /// dual bounds and Farkas certificates refuse to rely on them while they hold their built
    /// values. Fails with [`Error::TooMany`] if the column count limit is reached.
    pub fn steered(
        &mut self,
        bounds: column::Bounds,
        steering: column::Steering,
    ) -> Result<column::Id, Error> {
        self.columns.push((bounds, steering), &self.limits)
    }

    /// Adds a linear constraint row `terms ∈ range`.
    ///
    /// One-sided ranges are clipped to the row's activity range over its columns' built boxes so
    /// every row logical is finitely boxed. Fails without modifying the builder if a column is
    /// unknown, the range cannot intersect the activity range ([`Error::UnreachableRange`]), the
    /// clipped range exceeds [`column::Bounds::LIMIT`] ([`Error::RowNotRepresentable`]), or a
    /// size limit is exceeded ([`Error::TooMany`]).
    pub fn row(&mut self, terms: term::Terms, range: row::Range) -> Result<row::Id, Error> {
        let row = self.limits.row(self.rows.count())?;
        let line = self.columns.resolve(&terms)?;
        let nonzeros = self.rows.admit(&line, &self.limits)?;
        self.columns.admit(&line, &self.limits)?;
        let clipped = line.activity().clip(range)?;

        self.columns.record(&line);
        self.rows.push(clipped, line.into_entries(), nonzeros);
        Ok(row)
    }

    // An objective must also be buildable as a row, so that any level can get a tolerance row.
    fn objective_line(
        &self,
        terms: &term::Terms,
        count: usize,
    ) -> Result<(objective::Id, model::Entries), Error> {
        let objective = self.limits.objective(count)?;
        let line = self.columns.resolve(terms)?;

        if !line.activity().representable() {
            return Err(Error::ObjectiveNotRepresentable { objective });
        }
        Ok((objective, line.into_entries()))
    }
}

impl Default for Builder<Pending> {
    fn default() -> Builder<Pending> {
        Builder::new()
    }
}

/// Errors returned when adding columns, rows, or objectives to a [`Builder`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// A term referenced a column identifier not created by this builder.
    #[error("{column} was not created by this builder")]
    UnknownColumn {
        /// The unknown column identifier.
        column: column::Id,
    },
    /// The row's requested range does not intersect its activity range over column boxes.
    #[error(
        "range {range:?} cannot meet the row's activity range [{activity_lower}, {activity_upper}]"
    )]
    UnreachableRange {
        /// The requested row range.
        range: row::Range,
        /// Minimum attainable row activity over built column bounds.
        activity_lower: i128,
        /// Maximum attainable row activity over built column bounds.
        activity_upper: i128,
    },
    /// The clipped row range exceeds [`column::Bounds::LIMIT`].
    #[error(
        "range {range:?} clipped to the row's activity range [{activity_lower}, {activity_upper}] is beyond the model's magnitude limit"
    )]
    RowNotRepresentable {
        /// The requested row range.
        range: row::Range,
        /// Minimum attainable row activity over built column bounds.
        activity_lower: i128,
        /// Maximum attainable row activity over built column bounds.
        activity_upper: i128,
    },
    /// The objective's activity range exceeds [`column::Bounds::LIMIT`], so it cannot be
    /// represented as a row (for example, as a lexicographic hold row).
    #[error("{objective} could not be built as a row")]
    ObjectiveNotRepresentable {
        /// The rejected objective identifier.
        objective: objective::Id,
    },
    /// [`Builder::objectives`] was called with an empty iterator.
    #[error("a model needs at least one objective")]
    NoObjective,
    /// Adding the item would exceed the builder's structural limit for `quantity`.
    #[error("too many {quantity:?}")]
    TooMany {
        /// The exceeded model dimension.
        quantity: Quantity,
    },
}

/// Model structural quantities bounded by [`Builder`] limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantity {
    /// Number of structural columns.
    Columns,
    /// Number of constraint rows.
    Rows,
    /// Number of objectives.
    Objectives,
    /// Number of constraint-matrix nonzeros (overall or per column).
    Nonzeros,
}

/// Non-empty list of validated objectives stored in a ready [`Builder`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Objectives {
    lines: Vec<model::Entries>,
    mode: model::ObjectiveMode,
}

impl Objectives {
    fn new(
        first: model::Entries,
        rest: Vec<model::Entries>,
        mode: model::ObjectiveMode,
    ) -> Objectives {
        Objectives {
            lines: std::iter::once(first).chain(rest).collect(),
            mode,
        }
    }

    fn mode(&self) -> model::ObjectiveMode {
        self.mode
    }

    fn count(&self) -> usize {
        self.lines.len()
    }

    fn push(&mut self, line: model::Entries) {
        self.lines.push(line);
    }

    fn into_lines(self) -> Vec<model::Entries> {
        self.lines
    }
}

/// Marker state indicating that [`Builder::build`] is not yet available.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pending;

/// Failure of [`Builder::objective`] or [`Builder::objectives`] on a [`Pending`] builder,
/// returning the untouched builder alongside the error.
#[derive(thiserror::Error)]
#[error("{error}")]
pub struct Rejected {
    builder: Box<Builder<Pending>>,
    error: Error,
}

impl Rejected {
    fn new(builder: Builder<Pending>, error: Error) -> Rejected {
        Rejected {
            builder: Box::new(builder),
            error,
        }
    }

    /// Returns the validation error that caused rejection.
    pub fn error(&self) -> Error {
        self.error
    }

    /// Recovers the unchanged [`Builder`] for further modification.
    pub fn into_builder(self) -> Builder<Pending> {
        *self.builder
    }
}

impl fmt::Debug for Rejected {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Rejected")
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}

impl From<Rejected> for Error {
    fn from(rejected: Rejected) -> Error {
        rejected.error
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Limits {
    pub(super) columns: u32,
    pub(super) rows: u32,
    pub(super) objectives: usize,
    pub(super) nonzeros: u64,
    pub(super) column_nonzeros: u32,
}

impl Limits {
    pub(crate) const STANDARD: Limits = Limits {
        columns: 1 << 24,
        rows: 1 << 24,
        objectives: 1 << 8,
        nonzeros: 1 << 30,
        column_nonzeros: 1 << 24,
    };

    // Each takes how many already exist and returns the id the next one gets.
    fn column(&self, count: u32) -> Result<column::Id, Error> {
        Limits::admit(count < self.columns, Quantity::Columns)?;
        Ok(column::Id::new(count))
    }

    pub(crate) fn row(&self, count: u32) -> Result<row::Id, Error> {
        Limits::admit(count < self.rows, Quantity::Rows)?;
        Ok(row::Id::new(count))
    }

    fn objective(&self, count: usize) -> Result<objective::Id, Error> {
        let id = u32::try_from(count)
            .ok()
            .filter(|_| count < self.objectives)
            .ok_or(Error::TooMany {
                quantity: Quantity::Objectives,
            })?;

        Ok(objective::Id::new(id))
    }

    // The model's nonzero count after adding `added` to `total`.
    pub(crate) fn nonzeros(&self, total: u64, added: usize) -> Result<u64, Error> {
        u64::try_from(added)
            .ok()
            .and_then(|added| total.checked_add(added))
            .filter(|&total| total <= self.nonzeros)
            .ok_or(Error::TooMany {
                quantity: Quantity::Nonzeros,
            })
    }

    pub(crate) fn column_nonzeros(&self, count: u32) -> Result<(), Error> {
        Limits::admit(count < self.column_nonzeros, Quantity::Nonzeros)
    }

    fn admit(within: bool, quantity: Quantity) -> Result<(), Error> {
        within.then_some(()).ok_or(Error::TooMany { quantity })
    }
}

// The boxes of the columns created so far, their steering sides, and how many rows each column
// appears in.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Columns {
    boxes: index::Vec<slot::Var, column::Bounds>,
    steering: index::Vec<slot::Var, column::Steering>,
    nonzeros: index::Vec<slot::Var, u32>,
}

impl Columns {
    fn new() -> Columns {
        Columns {
            boxes: index::Vec::new(),
            steering: index::Vec::new(),
            nonzeros: index::Vec::new(),
        }
    }

    fn count(&self) -> u32 {
        self.boxes.count()
    }

    fn push(
        &mut self,
        (bounds, steering): (column::Bounds, column::Steering),
        limits: &Limits,
    ) -> Result<column::Id, Error> {
        let column = limits.column(self.count())?;

        self.boxes.push(bounds);
        self.steering.push(steering);
        self.nonzeros.push(0);
        Ok(column)
    }

    fn resolve(&self, terms: &term::Terms) -> Result<activity::Line, Error> {
        activity::Line::resolve((&self.boxes, &self.steering), terms)
    }

    fn admit(&self, line: &activity::Line, limits: &Limits) -> Result<(), Error> {
        line.entries().as_slice().iter().try_for_each(|&(var, _)| {
            let count = self.nonzeros.get(var).copied().unwrap_or(u32::MAX);

            limits.column_nonzeros(count)
        })
    }

    fn record(&mut self, line: &activity::Line) {
        for &(var, _) in line.entries().as_slice() {
            if let Some(count) = self.nonzeros.get_mut(var) {
                *count += 1;
            }
        }
    }

    fn into_boxes(
        self,
    ) -> (
        index::Vec<slot::Var, column::Bounds>,
        index::Vec<slot::Var, column::Steering>,
    ) {
        (self.boxes, self.steering)
    }
}

// The rows built so far: their clipped ranges, their terms, and the nonzeros they hold.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Rows {
    ranges: index::Vec<slot::Row, row::Clipped>,
    lines: Vec<model::Entries>,
    nonzeros: u64,
}

impl Rows {
    fn new() -> Rows {
        Rows {
            ranges: index::Vec::new(),
            lines: Vec::new(),
            nonzeros: 0,
        }
    }

    fn count(&self) -> u32 {
        self.ranges.count()
    }

    // The nonzero count once `line` is added.
    fn admit(&self, line: &activity::Line, limits: &Limits) -> Result<u64, Error> {
        limits.nonzeros(self.nonzeros, line.entries().len())
    }

    fn push(&mut self, range: row::Clipped, entries: model::Entries, nonzeros: u64) {
        self.ranges.push(range);
        self.lines.push(entries);
        self.nonzeros = nonzeros;
    }

    fn by_row(&self) -> sparse::Lines<slot::Var> {
        sparse::Lines::from_lines(
            self.lines
                .iter()
                .map(|line| line.as_slice().iter().copied()),
        )
    }

    fn into_ranges(self) -> index::Vec<slot::Row, row::Clipped> {
        self.ranges
    }
}

/// Resolve terms against column boxes and clip row ranges to exact activity ranges with
/// steering-side saturation, so every row logical is boxed.
pub(crate) mod activity {
    use crate::model::{self, builder, column, row, term};
    use crate::{index, slot};

    // Terms resolved against a set of column boxes, with their activity range.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Line {
        entries: model::Entries,
        activity: Activity,
    }

    // The range a line's value spans over its columns' boxes, and how many terms on each side
    // take their value from a steering side, which makes that side of the range steer only.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Activity {
        lower: i128,
        upper: i128,
        steering_lower: u32,
        steering_upper: u32,
    }

    impl Line {
        // Ids minted by another builder are caught here, by their slot. One pass gathers the
        // entries and adds up their range in term order, so a row is copied once. `steering`
        // holds each column's steering sides beside its box.
        pub(crate) fn resolve(
            (boxes, steering): (
                &index::Vec<slot::Var, column::Bounds>,
                &index::Vec<slot::Var, column::Steering>,
            ),
            terms: &term::Terms,
        ) -> Result<Line, builder::Error> {
            let mut activity = Activity::empty();
            let entries = terms
                .iter()
                .map(|(column, coefficient)| {
                    let var = slot::Var::from(column);
                    let &bounds = boxes
                        .get(var)
                        .ok_or(builder::Error::UnknownColumn { column })?;
                    let sides = steering.get(var).copied().unwrap_or(column::Steering::NONE);
                    activity = activity.with(coefficient.get(), bounds, sides);

                    Ok((var, coefficient.get()))
                })
                .collect::<Result<Vec<_>, builder::Error>>()?;

            Ok(Line {
                entries: model::Entries::new(entries),
                activity,
            })
        }

        pub(crate) fn entries(&self) -> &model::Entries {
            &self.entries
        }

        pub(crate) fn activity(&self) -> Activity {
            self.activity
        }

        pub(crate) fn into_entries(self) -> model::Entries {
            self.entries
        }
    }

    impl Activity {
        // Saturation cannot happen: a line has at most 2^24 terms of at most 2^99 each.
        pub(crate) fn of(
            terms: impl IntoIterator<Item = (i64, column::Bounds, column::Steering)>,
        ) -> Activity {
            terms
                .into_iter()
                .fold(Activity::empty(), |activity, (value, bounds, steering)| {
                    activity.with(value, bounds, steering)
                })
        }

        // A steering side of the range is saturated at the limit, so only a side that a proof
        // may use must be within it.
        pub(crate) fn representable(self) -> bool {
            let steering = self.steering();

            (steering.lower.is_steering() || column::Bounds::admits(self.lower))
                && (steering.upper.is_steering() || column::Bounds::admits(self.upper))
        }

        // The whole range as a logical's box, each steering side saturated at the limit; None when
        // a side no steering side contributes to is beyond it.
        pub(crate) fn saturated(self) -> Option<row::Clipped> {
            let steering = self.steering();

            row::Clipped::new(
                Activity::saturate(self.lower, steering.lower.is_steering()),
                Activity::saturate(self.upper, steering.upper.is_steering()),
                steering,
            )
        }

        // A requested side within the activity range is the row's own. A side the range leaves
        // open, or one the activity range limits, is the activity's, and steers when a steering
        // side contributes to it. A requested side beyond a steering activity side is reachable by
        // the free column behind it, so that activity side is met at the requested one and
        // steers, instead of the row being refused as unreachable: only real sides prove a row
        // unreachable.
        pub(crate) fn clip(self, range: row::Range) -> Result<row::Clipped, builder::Error> {
            let (requested_lower, requested_upper) =
                row::range_sides(range, self.lower, self.upper);
            let mut lower = requested_lower.max(self.lower);
            let mut upper = requested_upper.min(self.upper);

            if lower > upper && requested_lower > self.upper && self.steering_upper != 0 {
                upper = lower;
            } else if lower > upper && requested_upper < self.lower && self.steering_lower != 0 {
                lower = upper;
            }

            if lower > upper {
                return Err(builder::Error::UnreachableRange {
                    range,
                    activity_lower: self.lower,
                    activity_upper: self.upper,
                });
            }

            let (own_lower, own_upper) = range.bounds();
            let steering = column::Steering::of(
                column::SideRole::from_steering(
                    self.steering_lower != 0
                        && own_lower.is_none_or(|own| i128::from(own) < self.lower),
                ),
                column::SideRole::from_steering(
                    self.steering_upper != 0
                        && own_upper.is_none_or(|own| i128::from(own) > self.upper),
                ),
            );
            let written = row::Written {
                lower: own_lower.filter(|_| steering.lower.is_steering()),
                upper: own_upper.filter(|_| steering.upper.is_steering()),
            };
            row::Clipped::with_written(
                Activity::saturate(lower, steering.lower.is_steering()),
                Activity::saturate(upper, steering.upper.is_steering()),
                steering,
                written,
            )
            .ok_or(builder::Error::RowNotRepresentable {
                range,
                activity_lower: self.lower,
                activity_upper: self.upper,
            })
        }

        // The range of no terms.
        fn empty() -> Activity {
            Activity {
                lower: 0,
                upper: 0,
                steering_lower: 0,
                steering_upper: 0,
            }
        }

        // The range once one more term is added, as `of` adds them. A positive coefficient takes
        // the range's lower side from the box's lower side, a negative one from its upper side.
        fn with(self, value: i64, bounds: column::Bounds, steering: column::Steering) -> Activity {
            let at_lower = i128::from(value) * i128::from(bounds.lower());
            let at_upper = i128::from(value) * i128::from(bounds.upper());
            let (from_lower, from_upper) = if value < 0 {
                (steering.upper.is_steering(), steering.lower.is_steering())
            } else {
                (steering.lower.is_steering(), steering.upper.is_steering())
            };

            Activity {
                lower: self.lower.saturating_add(at_lower.min(at_upper)),
                upper: self.upper.saturating_add(at_lower.max(at_upper)),
                steering_lower: self.steering_lower.saturating_add(u32::from(from_lower)),
                steering_upper: self.steering_upper.saturating_add(u32::from(from_upper)),
            }
        }

        // Which sides of the range a steering side contributes to.
        fn steering(self) -> column::Steering {
            column::Steering::of(
                column::SideRole::from_steering(self.steering_lower != 0),
                column::SideRole::from_steering(self.steering_upper != 0),
            )
        }

        fn saturate(side: i128, steering: bool) -> i128 {
            if steering {
                let limit = i128::from(column::Bounds::LIMIT);
                side.clamp(-limit, limit)
            } else {
                side
            }
        }
    }
}
