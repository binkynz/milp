//! Typestate builder for constructing validated [`crate::model::Model`] instances.
//!
//! Typestate model builder validating columns, rows, objectives and size limits before constructing an immutable Model.

pub(crate) mod activity {
    //! Resolve terms against column boxes and clip row ranges to exact activity ranges with steering-side saturation, so every row logical is boxed.

    use crate::model::builder;
    use crate::row;
    use crate::{column, index, model, slot, term};

    // Terms resolved against a set of column boxes, with their activity range.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Line {
        entries: model::Entries,
        activity: Activity,
    }

    // The range a line's value spans over its columns' boxes, and how many terms on each side take
    // their value from a steering side, which makes that side of the range steer only.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Activity {
        lower: i128,
        upper: i128,
        steering_lower: u32,
        steering_upper: u32,
    }

    impl Line {
        // Ids minted by another builder are caught here, by their slot. One pass gathers the
        // entries and adds up their range in term order, so a row is copied once. `steering` holds
        // each column's steering sides beside its box.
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

        // A steering side of the range is saturated at the limit, so only a side that a proof may
        // use must be within it.
        pub(crate) fn representable(self) -> bool {
            let steering = self.steering();

            (steering.lower || column::Bounds::admits(self.lower))
                && (steering.upper || column::Bounds::admits(self.upper))
        }

        // The whole range as a logical's box, each steering side saturated at the limit; None when a
        // side no steering side contributes to is beyond it.
        pub(crate) fn saturated(self) -> Option<row::Clipped> {
            let steering = self.steering();

            row::Clipped::new(
                Activity::saturate(self.lower, steering.lower),
                Activity::saturate(self.upper, steering.upper),
                steering,
            )
        }

        // A requested side within the activity range is the row's own. A side the range leaves open,
        // or one the activity range limits, is the activity's, and steers when a steering side
        // contributes to it. A requested side beyond a steering activity side is reachable by the
        // free column behind it, so that activity side is met at the requested one and steers,
        // instead of the row being refused as unreachable: only real sides prove a row unreachable.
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
            let steering = column::Steering {
                lower: self.steering_lower != 0
                    && own_lower.is_none_or(|own| i128::from(own) < self.lower),
                upper: self.steering_upper != 0
                    && own_upper.is_none_or(|own| i128::from(own) > self.upper),
            };
            let written = row::Written {
                lower: own_lower.filter(|_| steering.lower),
                upper: own_upper.filter(|_| steering.upper),
            };
            row::Clipped::with_written(
                Activity::saturate(lower, steering.lower),
                Activity::saturate(upper, steering.upper),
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

        // The range once one more term is added, as `of` adds them. A positive coefficient takes the
        // range's lower side from the box's lower side, a negative one from its upper side.
        fn with(self, value: i64, bounds: column::Bounds, steering: column::Steering) -> Activity {
            let at_lower = i128::from(value) * i128::from(bounds.lower());
            let at_upper = i128::from(value) * i128::from(bounds.upper());
            let (from_lower, from_upper) = if value < 0 {
                (steering.upper, steering.lower)
            } else {
                (steering.lower, steering.upper)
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
            column::Steering {
                lower: self.steering_lower != 0,
                upper: self.steering_upper != 0,
            }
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

use std::fmt;

use crate::row;
use crate::{column, index, model, objective, slot, sparse, term};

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

    fn limited(limits: Limits) -> Builder<Pending> {
        Builder {
            columns: Columns::new(),
            rows: Rows::new(),
            objectives: Pending,
            limits,
        }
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

        model::Model {
            steered: model::Model::any_steering(&steering, &rows),
            mode,
            columns,
            steering,
            rows,
            objectives: self.objectives.into_lines(),
            by_column,
            by_row,
            lineage: model::Lineage::fresh(),
        }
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
    columns: u32,
    rows: u32,
    objectives: usize,
    nonzeros: u64,
    column_nonzeros: u32,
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

#[cfg(test)]
pub(crate) mod fixture {
    pub(crate) mod instance {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Kind {
            Continuous,
            Integer,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct Term {
            pub column: u32,
            pub value: i64,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Range {
            Equal(i64),
            AtLeast(i64),
            AtMost(i64),
        }

        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct Column {
            pub lower: i64,
            pub upper: i64,
        }

        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct Row {
            pub terms: Vec<Term>,
            pub range: Range,
        }

        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct Objective {
            pub terms: Vec<Term>,
        }

        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct Instance {
            pub name: String,
            pub columns: Vec<Column>,
            pub rows: Vec<Row>,
            pub objectives: Vec<Objective>,
        }

        impl Instance {
            pub fn new(name: impl Into<String>) -> Instance {
                Instance {
                    name: name.into(),
                    columns: Vec::new(),
                    rows: Vec::new(),
                    objectives: Vec::new(),
                }
            }

            pub fn column(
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

            pub fn row(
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

            pub fn objective(
                &mut self,
                _name: impl Into<String>,
                terms: impl IntoIterator<Item = Term>,
            ) {
                self.objectives.push(Objective {
                    terms: terms.into_iter().collect(),
                });
            }
        }
    }

    pub(crate) mod generator {
        //! Deterministic LP instance generators used by internal engine and factorization unit tests.

        pub(crate) mod catalogue {
            use crate::model::builder::fixture::instance;

            use crate::model::builder::fixture::generator::{
                chain, infeasible, job, partition, scenario, share, stress,
            };

            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub struct Catalogue;

            impl Catalogue {
                pub fn committed() -> Vec<instance::Instance> {
                    let shapes = [(15, 25), (50, 100)];
                    let partitions = shapes.iter().map(|&(items, sources)| partition::Partition {
                        items,
                        sources,
                        candidates_per_item: 4,
                        seed: 1,
                    });
                    let scenarios = shapes.iter().flat_map(|&(items, sources)| {
                        [scenario::Prices::Tied, scenario::Prices::Distinct].map(|prices| {
                            scenario::Scenario {
                                items,
                                sources,
                                prices,
                            }
                        })
                    });
                    let jobs = shapes.iter().map(|&(items, sources)| job::Job {
                        items,
                        sources,
                        stocked_percent: 30,
                    });
                    let chains = [chain::Extreme::NearZero, chain::Extreme::NearOne].map(|share| {
                        chain::Chain {
                            items: 20,
                            seed: 1,
                            share,
                            spend: 1_000_000,
                        }
                    });
                    let shares = shapes.iter().map(|&(items, sources)| share::Share {
                        items,
                        sources,
                        stocked_percent: 20,
                        seed: 1,
                        floor: share::Floor::Reachable,
                    });
                    let stresses = shapes.iter().map(|&(items, sources)| stress::Stress {
                        items,
                        sources,
                        stocked_percent: 10,
                        seed: 1,
                    });
                    let infeasibles = [
                        infeasible::Infeasible::SharedStock,
                        infeasible::Infeasible::ContradictoryStock,
                        infeasible::Infeasible::ShareFloor,
                    ];

                    partitions
                        .map(|generator| generator.instance())
                        .chain(scenarios.map(|generator| generator.instance()))
                        .chain(jobs.map(|generator| generator.instance()))
                        .chain(chains.iter().map(chain::Chain::instance))
                        .chain(shares.map(|generator| generator.instance()))
                        .chain(stresses.map(|generator| generator.instance()))
                        .chain(infeasibles.iter().map(infeasible::Infeasible::instance))
                        .collect()
                }
            }
        }
        pub(crate) mod chain {
            use rand::{Rng as _, SeedableRng as _};
            use rand_chacha::ChaCha8Rng;

            use crate::model::builder::fixture::instance;

            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub struct Chain {
                pub items: u32,
                pub seed: u64,
                pub share: Extreme,
                pub spend: i64,
            }

            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub enum Extreme {
                NearZero,
                NearOne,
            }

            impl Chain {
                const SOURCES: u32 = 3;

                pub fn instance(&self) -> instance::Instance {
                    let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
                    let (numerator, denominator, extreme) = match self.share {
                        Extreme::NearZero => (1, 1_000, "near-zero"),
                        Extreme::NearOne => (999, 1_000, "near-one"),
                    };
                    let mut instance = instance::Instance::new(format!(
                        "chain-{}-s{}-{extreme}-spend{}",
                        self.items, self.seed, self.spend
                    ));
                    let items = i64::from(self.items.max(1));
                    let cheapest = (self.spend / (4 * items)).max(2);
                    let singles: Vec<(u32, i64)> = (0..self.items)
                        .map(|item| {
                            let column = instance.column(
                                format!("single{item}"),
                                0,
                                1,
                                instance::Kind::Integer,
                            );
                            (column, rng.gen_range(cheapest..=2 * cheapest))
                        })
                        .collect();
                    let routes: Vec<(u32, i64)> = singles
                        .windows(2)
                        .zip(0..)
                        .filter_map(|(pair, item)| {
                            let [(_, left), (_, right)] = pair else {
                                return None;
                            };
                            let column = instance.column(
                                format!("route{item}"),
                                0,
                                1,
                                instance::Kind::Integer,
                            );
                            Some((column, left + right - 1))
                        })
                        .collect();

                    for (item, &(single, _)) in singles.iter().enumerate() {
                        let before = item.checked_sub(1).and_then(|before| routes.get(before));
                        let after = routes.get(item);
                        let terms = [
                            Some(single),
                            before.map(|&(route, _)| route),
                            after.map(|&(route, _)| route),
                        ]
                        .into_iter()
                        .flatten()
                        .map(|column| instance::Term { column, value: 1 });
                        instance.row(format!("cover{item}"), terms, instance::Range::AtLeast(1));
                    }

                    let candidates: Vec<(u32, i64, u32)> =
                        singles
                            .iter()
                            .zip(0..)
                            .map(|(&(column, price), item)| (column, price, item % Chain::SOURCES))
                            .chain(routes.iter().zip(1..).map(|(&(column, price), item)| {
                                (column, price, item % Chain::SOURCES)
                            }))
                            .collect();
                    let most: i64 = candidates.iter().map(|&(_, price, _)| price).sum();
                    let total = instance.column("total", 0, most, instance::Kind::Continuous);
                    let mut theirs_terms = Vec::new();

                    for source in 0..Chain::SOURCES {
                        let lines: Vec<&(u32, i64, u32)> = candidates
                            .iter()
                            .filter(|candidate| candidate.2 == source)
                            .collect();
                        let used =
                            instance.column(format!("used{source}"), 0, 1, instance::Kind::Integer);
                        let theirs_most = lines.iter().map(|candidate| candidate.1).sum();
                        let theirs = instance.column(
                            format!("theirs{source}"),
                            0,
                            theirs_most,
                            instance::Kind::Continuous,
                        );

                        for &&(column, _, _) in &lines {
                            instance.row(
                                format!("link{column}"),
                                [
                                    instance::Term { column, value: 1 },
                                    instance::Term {
                                        column: used,
                                        value: -1,
                                    },
                                ],
                                instance::Range::AtMost(0),
                            );
                        }
                        instance.row(
                            format!("spend{source}"),
                            lines
                                .iter()
                                .map(|&&(column, price, _)| instance::Term {
                                    column,
                                    value: -price,
                                })
                                .chain([instance::Term {
                                    column: theirs,
                                    value: 1,
                                }]),
                            instance::Range::Equal(0),
                        );
                        instance.row(
                            format!("share{source}"),
                            [
                                instance::Term {
                                    column: theirs,
                                    value: denominator,
                                },
                                instance::Term {
                                    column: total,
                                    value: -numerator,
                                },
                                instance::Term {
                                    column: used,
                                    value: -numerator * self.spend,
                                },
                            ],
                            instance::Range::AtLeast(-numerator * self.spend),
                        );
                        theirs_terms.push(instance::Term {
                            column: theirs,
                            value: -1,
                        });
                    }

                    instance.row(
                        "total",
                        theirs_terms.into_iter().chain([instance::Term {
                            column: total,
                            value: 1,
                        }]),
                        instance::Range::Equal(0),
                    );
                    instance.row(
                        "budget",
                        [instance::Term {
                            column: total,
                            value: 1,
                        }],
                        instance::Range::AtMost(self.spend),
                    );
                    instance.objective(
                        "price",
                        candidates.iter().map(|&(column, price, _)| instance::Term {
                            column,
                            value: price,
                        }),
                    );
                    instance
                }
            }
        }
        pub(crate) mod infeasible {
            use crate::model::builder::fixture::instance;

            use crate::model::builder::fixture::generator::share;

            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub enum Infeasible {
                SharedStock,
                ContradictoryStock,
                ShareFloor,
            }

            impl Infeasible {
                pub fn instance(&self) -> instance::Instance {
                    match self {
                        Infeasible::SharedStock => Infeasible::shared_stock(),
                        Infeasible::ContradictoryStock => Infeasible::contradictory_stock(),
                        Infeasible::ShareFloor => {
                            let mut instance = share::Share {
                                items: 15,
                                sources: 25,
                                stocked_percent: 20,
                                seed: 1,
                                floor: share::Floor::Unreachable,
                            }
                            .instance();
                            instance.name = "infeasible-share-floor".to_owned();
                            instance
                        }
                    }
                }

                fn shared_stock() -> instance::Instance {
                    let mut instance = instance::Instance::new("infeasible-shared-stock");
                    let first = instance.column("x0_a", 0, 1, instance::Kind::Integer);
                    let second = instance.column("x0_b", 0, 1, instance::Kind::Integer);
                    let other = instance.column("x1_c", 0, 2, instance::Kind::Integer);
                    let term = |column| instance::Term { column, value: 1 };

                    instance.row("cover_a", [term(first)], instance::Range::AtLeast(1));
                    instance.row("cover_b", [term(second)], instance::Range::AtLeast(1));
                    instance.row("cover_c", [term(other)], instance::Range::AtLeast(1));
                    instance.row(
                        "stock0",
                        [term(first), term(second)],
                        instance::Range::AtMost(1),
                    );
                    instance.objective(
                        "price",
                        [
                            instance::Term {
                                column: first,
                                value: 30,
                            },
                            instance::Term {
                                column: second,
                                value: 40,
                            },
                            instance::Term {
                                column: other,
                                value: 25,
                            },
                        ],
                    );
                    instance
                }

                fn contradictory_stock() -> instance::Instance {
                    let mut instance = instance::Instance::new("infeasible-contradictory-stock");
                    let north = instance.column("x0_north", 0, 2, instance::Kind::Integer);
                    let south = instance.column("x0_south", 0, 2, instance::Kind::Integer);
                    let other = instance.column("x1", 0, 3, instance::Kind::Integer);
                    let term = |column| instance::Term { column, value: 1 };

                    instance.row(
                        "cover",
                        [term(north), term(south), term(other)],
                        instance::Range::AtLeast(2),
                    );
                    instance.row("store_north", [term(north)], instance::Range::AtLeast(1));
                    instance.row("store_south", [term(south)], instance::Range::AtLeast(1));
                    instance.row(
                        "stock0",
                        [term(north), term(south)],
                        instance::Range::AtMost(1),
                    );
                    instance.objective(
                        "price",
                        [
                            instance::Term {
                                column: north,
                                value: 12,
                            },
                            instance::Term {
                                column: south,
                                value: 11,
                            },
                            instance::Term {
                                column: other,
                                value: 15,
                            },
                        ],
                    );
                    instance
                }
            }
        }
        pub(crate) mod job {
            use crate::model::builder::fixture::instance;

            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub struct Job {
                pub items: u32,
                pub sources: u32,
                pub stocked_percent: u64,
            }

            impl Job {
                pub fn instance(&self) -> instance::Instance {
                    let mut instance = instance::Instance::new(format!(
                        "job-{}x{}-p{}",
                        self.items, self.sources, self.stocked_percent
                    ));
                    let indicators: Vec<u32> = (0..self.sources)
                        .map(|source| {
                            instance.column(format!("u{source}"), 0, 1, instance::Kind::Integer)
                        })
                        .collect();
                    let mut covers: Vec<Vec<instance::Term>> =
                        (0..self.items).map(|_| Vec::new()).collect();
                    let mut prices = Vec::new();
                    let mut links = Vec::new();

                    for (source, &indicator) in (0..self.sources).zip(&indicators) {
                        for item in (0..self.items).filter(|&item| {
                            Job::spread(source, item, 1) % 100 < self.stocked_percent
                        }) {
                            let column = instance.column(
                                format!("x{source}_{item}"),
                                0,
                                1,
                                instance::Kind::Integer,
                            );

                            if let Some(cover) = covers.get_mut(item as usize) {
                                cover.push(instance::Term { column, value: 1 });
                            }
                            prices.push(instance::Term {
                                column,
                                value: 20 + Job::price(Job::spread(source, item, 2) % 200),
                            });
                            links.push((column, indicator));
                        }
                    }

                    for (source, &indicator) in (0..self.sources)
                        .zip(&indicators)
                        .step_by(5)
                        .filter(|_| self.items >= 3)
                    {
                        let first = Job::spread(source, 0, 5) % u64::from(self.items - 2);
                        let column =
                            instance.column(format!("a{source}"), 0, 1, instance::Kind::Integer);

                        for cover in covers.iter_mut().skip(first as usize).take(3) {
                            cover.push(instance::Term { column, value: 1 });
                        }
                        prices.push(instance::Term {
                            column,
                            value: 200 + Job::price(Job::spread(source, 0, 6) % 300),
                        });
                        links.push((column, indicator));
                    }

                    for (item, terms) in covers
                        .into_iter()
                        .enumerate()
                        .filter(|(_, terms)| !terms.is_empty())
                    {
                        instance.row(format!("cover{item}"), terms, instance::Range::AtLeast(1));
                    }
                    for (column, indicator) in links {
                        instance.row(
                            format!("link{column}"),
                            [
                                instance::Term { column, value: 1 },
                                instance::Term {
                                    column: indicator,
                                    value: -1,
                                },
                            ],
                            instance::Range::AtMost(0),
                        );
                    }
                    instance.objective("price", prices);
                    instance.objective(
                        "suppliers",
                        indicators
                            .iter()
                            .map(|&column| instance::Term { column, value: 1 }),
                    );
                    instance
                }

                // kept bit for bit: every committed job instance and its expected results depend on it
                pub fn spread(a: u32, b: u32, salt: u64) -> u64 {
                    let mut x = u64::from(a).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ u64::from(b).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
                        ^ salt;
                    x ^= x >> 33;
                    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
                    x ^= x >> 33;
                    x
                }

                fn price(value: u64) -> i64 {
                    i64::try_from(value).unwrap_or(i64::MAX)
                }
            }
        }
        pub(crate) mod partition {
            use rand::{Rng as _, SeedableRng as _};
            use rand_chacha::ChaCha8Rng;

            use crate::model::builder::fixture::instance;

            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub struct Partition {
                pub items: u32,
                pub sources: u32,
                pub candidates_per_item: u32,
                pub seed: u64,
            }

            impl Partition {
                pub fn instance(&self) -> instance::Instance {
                    let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
                    let mut instance = instance::Instance::new(format!(
                        "partition-{}x{}-k{}-s{}",
                        self.items, self.sources, self.candidates_per_item, self.seed
                    ));
                    let sources: Vec<u32> = (0..self.sources)
                        .map(|source| {
                            instance.column(format!("u{source}"), 0, 1, instance::Kind::Integer)
                        })
                        .collect();
                    let mut covers: Vec<Vec<instance::Term>> =
                        (0..self.items).map(|_| Vec::new()).collect();
                    let mut prices = Vec::new();

                    for item in 0..self.items {
                        for slot in 0..self.candidates_per_item {
                            let width = if slot == 0 {
                                1
                            } else {
                                rng.gen_range(1..=3).min(self.items - item)
                            };
                            let source = rng.gen_range(0..self.sources.max(1));
                            let candidate = instance.column(
                                format!("x{item}_{slot}"),
                                0,
                                1,
                                instance::Kind::Integer,
                            );

                            prices.push(instance::Term {
                                column: candidate,
                                value: 10 * i64::from(width) + rng.gen_range(0..3),
                            });
                            for covered in
                                covers.iter_mut().skip(item as usize).take(width as usize)
                            {
                                covered.push(instance::Term {
                                    column: candidate,
                                    value: 1,
                                });
                            }
                            if let Some(&indicator) = sources.get(source as usize) {
                                instance.row(
                                    format!("link{item}_{slot}"),
                                    [
                                        instance::Term {
                                            column: candidate,
                                            value: 1,
                                        },
                                        instance::Term {
                                            column: indicator,
                                            value: -1,
                                        },
                                    ],
                                    instance::Range::AtMost(0),
                                );
                            }
                        }
                    }

                    for (item, terms) in covers.into_iter().enumerate() {
                        instance.row(format!("cover{item}"), terms, instance::Range::Equal(1));
                    }
                    instance.objective("price", prices);
                    instance.objective(
                        "suppliers",
                        sources
                            .iter()
                            .map(|&column| instance::Term { column, value: 1 }),
                    );
                    instance
                }
            }
        }
        pub(crate) mod scenario {
            use crate::model::builder::fixture::instance;

            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub struct Scenario {
                pub items: u32,
                pub sources: u32,
                pub prices: Prices,
            }

            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub enum Prices {
                Tied,
                Distinct,
            }

            impl Scenario {
                pub fn instance(&self) -> instance::Instance {
                    let prices = match self.prices {
                        Prices::Tied => "tied",
                        Prices::Distinct => "distinct",
                    };
                    let mut instance = instance::Instance::new(format!(
                        "scenario-{}x{}-{prices}",
                        self.items, self.sources
                    ));
                    let candidates = self.sources.saturating_mul(5);
                    let coverage = (self.items / 4).max(1);
                    let mut covers: Vec<Vec<instance::Term>> =
                        (0..self.items).map(|_| Vec::new()).collect();
                    let mut costs = Vec::new();

                    for candidate in 0..candidates {
                        let column =
                            instance.column(format!("x{candidate}"), 0, 1, instance::Kind::Integer);
                        let start = candidate % self.items.max(1);

                        for step in 0..coverage {
                            let item = (start + step) % self.items.max(1);
                            if let Some(cover) = covers.get_mut(item as usize) {
                                cover.push(instance::Term { column, value: 1 });
                            }
                        }
                        costs.push(instance::Term {
                            column,
                            value: match self.prices {
                                Prices::Tied => 10,
                                Prices::Distinct => 10 + i64::from(candidate % 50),
                            },
                        });
                    }

                    for (item, terms) in covers
                        .into_iter()
                        .enumerate()
                        .filter(|(_, terms)| !terms.is_empty())
                    {
                        instance.row(format!("cover{item}"), terms, instance::Range::AtLeast(1));
                    }
                    instance.objective("price", costs);
                    instance
                }
            }
        }
        pub(crate) mod share {
            //! McCormick envelope for share rows.
            //!
            //! # References
            //!
            //! - Garth P. McCormick (1976). Computability of global solutions to factorable nonconvex programs: Part I - Convex underestimating problems. Mathematical Programming 10(1):147-175.

            use rand::{Rng as _, SeedableRng as _};
            use rand_chacha::ChaCha8Rng;

            use crate::model::builder::fixture::instance;

            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub struct Share {
                pub items: u32,
                pub sources: u32,
                pub stocked_percent: u32,
                pub seed: u64,
                pub floor: Floor,
            }

            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub enum Floor {
                Reachable,
                Unreachable,
            }

            impl Share {
                const CHEAPEST: i64 = 1_000;
                const DEAREST: i64 = 10_000_000;

                pub fn instance(&self) -> instance::Instance {
                    let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
                    let floor = match self.floor {
                        Floor::Reachable => "reachable",
                        Floor::Unreachable => "unreachable",
                    };
                    let mut instance = instance::Instance::new(format!(
                        "share-{}x{}-p{}-s{}-{floor}",
                        self.items, self.sources, self.stocked_percent, self.seed
                    ));
                    let unreachable = self.floor == Floor::Unreachable;
                    let demands: Vec<i64> = (0..self.items).map(|_| rng.gen_range(1..=3)).collect();
                    let mut candidates: Vec<Candidate> = Vec::new();

                    for source in 0..self.sources {
                        for item in 0..self.items {
                            let stocked = rng.gen_range(0..100) < self.stocked_percent;
                            let pinned = unreachable && source == 0;
                            let listed = if pinned {
                                item == 0
                            } else {
                                stocked || source == self.fallback(item)
                            };
                            if !listed {
                                continue;
                            }

                            let (stock, price) = if pinned {
                                (1, Share::CHEAPEST)
                            } else {
                                (
                                    rng.gen_range(1..=53),
                                    rng.gen_range(Share::CHEAPEST..=Share::DEAREST),
                                )
                            };
                            let column = instance.column(
                                format!("x{source}_{item}"),
                                0,
                                stock,
                                instance::Kind::Integer,
                            );
                            candidates.push(Candidate {
                                column,
                                source,
                                item,
                                stock,
                                price,
                            });
                        }
                    }

                    let spend = demands
                        .iter()
                        .zip(0..)
                        .map(|(demand, item)| {
                            let dearest = candidates
                                .iter()
                                .filter(|candidate| candidate.item == item)
                                .map(|candidate| candidate.price)
                                .max();
                            demand * dearest.unwrap_or(0)
                        })
                        .sum::<i64>();

                    for (item, demand) in (0..self.items).zip(&demands) {
                        let terms = candidates
                            .iter()
                            .filter(|candidate| candidate.item == item)
                            .map(|candidate| instance::Term {
                                column: candidate.column,
                                value: 1,
                            });
                        instance.row(
                            format!("cover{item}"),
                            terms,
                            instance::Range::AtLeast(*demand),
                        );
                    }

                    let mut spends = Vec::new();
                    for source in 0..self.sources {
                        let lines: Vec<&Candidate> = candidates
                            .iter()
                            .filter(|candidate| candidate.source == source)
                            .collect();
                        let fixed = if unreachable && source == 0 { 1 } else { 0 };
                        let used = instance.column(
                            format!("used{source}"),
                            fixed,
                            1,
                            instance::Kind::Integer,
                        );
                        let most = lines
                            .iter()
                            .map(|candidate| candidate.price * candidate.stock)
                            .sum();
                        let theirs = instance.column(
                            format!("theirs{source}"),
                            0,
                            most,
                            instance::Kind::Continuous,
                        );

                        for candidate in &lines {
                            instance.row(
                                format!("link{}", candidate.column),
                                [
                                    instance::Term {
                                        column: candidate.column,
                                        value: 1,
                                    },
                                    instance::Term {
                                        column: used,
                                        value: -candidate.stock,
                                    },
                                ],
                                instance::Range::AtMost(0),
                            );
                        }
                        let purchases = lines.iter().map(|candidate| instance::Term {
                            column: candidate.column,
                            value: -candidate.price,
                        });
                        instance.row(
                            format!("spend{source}"),
                            purchases.chain([instance::Term {
                                column: theirs,
                                value: 1,
                            }]),
                            instance::Range::Equal(0),
                        );
                        spends.push((source, used, theirs, most));
                    }

                    let most: i64 = spends.iter().map(|&(_, _, _, most)| most).sum();
                    let total = instance.column("total", 0, most, instance::Kind::Continuous);
                    instance.row(
                        "total",
                        spends
                            .iter()
                            .map(|&(_, _, theirs, _)| instance::Term {
                                column: theirs,
                                value: -1,
                            })
                            .chain([instance::Term {
                                column: total,
                                value: 1,
                            }]),
                        instance::Range::Equal(0),
                    );

                    // S·(1 − used) is linearised by its McCormick upper envelope, w ≤ S and w ≤ S̄·(1 − used),
                    // so the search tightens the share rows by tightening S's upper bound alone.
                    let limit = instance.column("spend", 0, spend, instance::Kind::Continuous);
                    for &(source, used, theirs, _) in
                        spends.iter().filter(|(source, ..)| source % 10 == 0)
                    {
                        let (numerator, denominator) = if unreachable && source == 0 {
                            (9, 10)
                        } else {
                            (1, 4)
                        };
                        let relief = instance.column(
                            format!("relief{source}"),
                            0,
                            spend,
                            instance::Kind::Continuous,
                        );
                        instance.row(
                            format!("relief{source}_spend"),
                            [
                                instance::Term {
                                    column: relief,
                                    value: 1,
                                },
                                instance::Term {
                                    column: limit,
                                    value: -1,
                                },
                            ],
                            instance::Range::AtMost(0),
                        );
                        instance.row(
                            format!("relief{source}_used"),
                            [
                                instance::Term {
                                    column: relief,
                                    value: 1,
                                },
                                instance::Term {
                                    column: used,
                                    value: spend,
                                },
                            ],
                            instance::Range::AtMost(spend),
                        );
                        instance.row(
                            format!("share{source}"),
                            [
                                instance::Term {
                                    column: theirs,
                                    value: denominator,
                                },
                                instance::Term {
                                    column: total,
                                    value: -numerator,
                                },
                                instance::Term {
                                    column: relief,
                                    value: numerator,
                                },
                            ],
                            instance::Range::AtLeast(0),
                        );
                    }

                    instance.objective(
                        "price",
                        candidates.iter().map(|candidate| instance::Term {
                            column: candidate.column,
                            value: candidate.price,
                        }),
                    );
                    instance.objective(
                        "suppliers",
                        spends.iter().map(|&(_, used, _, _)| instance::Term {
                            column: used,
                            value: 1,
                        }),
                    );
                    instance
                }

                fn fallback(&self, item: u32) -> u32 {
                    let source = item % self.sources.max(1);

                    if self.floor == Floor::Unreachable && source == 0 && item != 0 {
                        1 % self.sources.max(1)
                    } else {
                        source
                    }
                }
            }

            #[derive(Clone, Copy, Debug)]
            struct Candidate {
                column: u32,
                source: u32,
                item: u32,
                stock: i64,
                price: i64,
            }
        }
        pub(crate) mod stress {
            use rand::{Rng as _, SeedableRng as _};
            use rand_chacha::ChaCha8Rng;

            use crate::model::builder::fixture::instance;

            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub struct Stress {
                pub items: u32,
                pub sources: u32,
                pub stocked_percent: u32,
                pub seed: u64,
            }

            impl Stress {
                pub fn instance(&self) -> instance::Instance {
                    let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
                    let mut instance = instance::Instance::new(format!(
                        "stress-{}x{}-p{}-s{}",
                        self.items, self.sources, self.stocked_percent, self.seed
                    ));
                    let demands: Vec<i64> = (0..self.items).map(|_| rng.gen_range(1..=3)).collect();
                    let indicators: Vec<u32> = (0..self.sources)
                        .map(|source| {
                            instance.column(format!("u{source}"), 0, 1, instance::Kind::Integer)
                        })
                        .collect();
                    let mut covers: Vec<Vec<instance::Term>> =
                        (0..self.items).map(|_| Vec::new()).collect();
                    let mut prices = Vec::new();
                    let mut hours = Vec::new();

                    for (source, &indicator) in (0..self.sources).zip(&indicators) {
                        for (item, cover) in (0..self.items).zip(covers.iter_mut()) {
                            let stocked = rng.gen_range(0..100) < self.stocked_percent;
                            if !stocked && source != item % self.sources.max(1) {
                                continue;
                            }

                            let stores = if rng.gen_range(0..4) == 0 { 2 } else { 1 };
                            let mut lines = Vec::new();
                            for store in 0..stores {
                                let stock = rng.gen_range(1..=53);
                                let column = instance.column(
                                    format!("x{source}_{item}_{store}"),
                                    0,
                                    stock,
                                    instance::Kind::Integer,
                                );

                                cover.push(instance::Term { column, value: 1 });
                                prices.push(instance::Term {
                                    column,
                                    value: rng.gen_range(1_000..=10_000_000),
                                });
                                hours.push(instance::Term {
                                    column,
                                    value: rng.gen_range(4..=120),
                                });
                                instance.row(
                                    format!("link{column}"),
                                    [
                                        instance::Term { column, value: 1 },
                                        instance::Term {
                                            column: indicator,
                                            value: -stock,
                                        },
                                    ],
                                    instance::Range::AtMost(0),
                                );
                                lines.push((column, stock));
                            }

                            if lines.len() > 1 {
                                let pooled: i64 = lines.iter().map(|&(_, stock)| stock).sum();
                                let shared = rng.gen_range(1..=pooled);
                                instance.row(
                                    format!("stock{source}_{item}"),
                                    lines
                                        .iter()
                                        .map(|&(column, _)| instance::Term { column, value: 1 }),
                                    instance::Range::AtMost(shared),
                                );
                            }
                        }
                    }

                    for ((item, terms), demand) in covers.into_iter().enumerate().zip(&demands) {
                        instance.row(
                            format!("cover{item}"),
                            terms,
                            instance::Range::AtLeast(*demand),
                        );
                    }
                    instance.objective("price", prices);
                    instance.objective(
                        "suppliers",
                        indicators
                            .iter()
                            .map(|&column| instance::Term { column, value: 1 }),
                    );
                    instance.objective("hours", hours);
                    instance
                }
            }
        }
    }

    use crate::model::builder;
    use crate::{column, model, row, term};

    pub(crate) fn bounds(lower: i64, upper: i64) -> column::Bounds {
        column::Bounds::new(lower, upper).unwrap()
    }

    pub(crate) fn terms(terms: impl IntoIterator<Item = (column::Id, i64)>) -> term::Terms {
        term::Terms::from_values(terms).unwrap()
    }

    pub(crate) fn between(lower: i64, upper: i64) -> row::Range {
        row::Range::between(lower, upper).unwrap()
    }

    // The model a milp-format instance describes, built as the integration tests build it.
    pub(crate) fn model(instance: &instance::Instance) -> model::Model {
        let mut builder = builder::Builder::new();
        let columns: Vec<column::Id> = instance
            .columns
            .iter()
            .map(|column| builder.column(bounds(column.lower, column.upper)).unwrap())
            .collect();
        let line = |line: &[instance::Term]| {
            terms(
                line.iter()
                    .map(|term| (*columns.get(term.column as usize).unwrap(), term.value)),
            )
        };

        for row in &instance.rows {
            let range = match row.range {
                instance::Range::Equal(value) => row::Range::Equal(value),
                instance::Range::AtLeast(value) => row::Range::AtLeast(value),
                instance::Range::AtMost(value) => row::Range::AtMost(value),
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
#[cfg(test)]
mod tests {
    use crate::index::Key as _;
    use crate::model::builder::{self, fixture};
    use crate::{column, objective, row, slot};

    const BOUND: i64 = column::Bounds::LIMIT;

    #[test]
    fn a_clipped_row_beyond_the_magnitude_limit_is_not_representable() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, BOUND)).unwrap();

        assert_eq!(
            builder.row(fixture::terms([(x, 2)]), row::Range::AtLeast(0)),
            Err(builder::Error::RowNotRepresentable {
                range: row::Range::AtLeast(0),
                activity_lower: 0,
                activity_upper: 2 * i128::from(BOUND),
            })
        );
        assert_eq!(
            builder.row(fixture::terms([(x, 2)]), fixture::between(0, BOUND)),
            Ok(row::Id::new(0))
        );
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

    #[test]
    fn objective_not_representable() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, BOUND)).unwrap();
        let y = builder.column(fixture::bounds(0, 1)).unwrap();

        let rejected = builder
            .objective(fixture::terms([(y, 1), (x, 2)]))
            .unwrap_err();
        assert_eq!(
            rejected.error(),
            builder::Error::ObjectiveNotRepresentable {
                objective: objective::Id::new(0),
            }
        );
        let (mut builder, first) = rejected
            .into_builder()
            .objective(fixture::terms([(x, 1)]))
            .unwrap();
        assert_eq!(first, objective::Id::new(0));
        assert_eq!(
            builder.objective(fixture::terms([(x, -1), (y, -1)])),
            Err(builder::Error::ObjectiveNotRepresentable {
                objective: objective::Id::new(1),
            })
        );
    }

    #[test]
    fn lp_objective_admits_wide_activity_and_rejects_second_level() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, BOUND)).unwrap();
        let y = builder.column(fixture::bounds(0, 1)).unwrap();

        let (mut builder, first) = builder
            .lp_objective(fixture::terms([(y, 1), (x, 2)]))
            .unwrap();
        assert_eq!(first, objective::Id::new(0));
        assert_eq!(
            builder.objective(fixture::terms([(y, 1)])),
            Err(builder::Error::ObjectiveNotRepresentable {
                objective: objective::Id::new(1),
            })
        );
        let model = builder.build();
        assert_eq!(model.objectives(), 1);
    }

    #[test]
    fn a_rejected_first_objective_hands_back_the_builder_unchanged() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, BOUND)).unwrap();
        builder
            .row(fixture::terms([(x, 1)]), row::Range::AtMost(1))
            .unwrap();
        let before = format!("{builder:?}");

        let rejected = builder.objective(fixture::terms([(x, 4)])).unwrap_err();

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
        assert_eq!(builder.rows.count(), 1);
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
                    .by_row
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
                    .by_column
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
        assert_eq!(model.by_row.nonzeros(), 5);
        assert_eq!(model.by_column.count(), 4);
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
            .objectives([fixture::terms([(x, 1)]), fixture::terms([(x, 4)])])
            .unwrap_err();
        assert_eq!(
            refused.error(),
            builder::Error::ObjectiveNotRepresentable {
                objective: objective::Id::new(1),
            }
        );
        assert_eq!(format!("{:?}", refused.into_builder()), before);
    }

    #[test]
    fn a_rejection_formats_without_its_builder() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, BOUND)).unwrap();

        let rejected = builder.objective(fixture::terms([(x, 4)])).unwrap_err();

        assert_eq!(
            format!("{rejected:?}"),
            format!(
                "Rejected {{ error: {:?}, .. }}",
                builder::Error::ObjectiveNotRepresentable {
                    objective: objective::Id::new(0),
                }
            )
        );
    }
}
