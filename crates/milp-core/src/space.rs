//! Coordinate mappings, primal points, solution ranks, lazy families, and validity scopes.

pub mod hold;
pub mod lazy;
pub mod node;
pub mod validity;

/// Maps an integral point of a reduced problem back into the unreduced problem's column space.
pub trait Uncrush {
    /// Lifts `point` from the reduced problem to the original problem.
    fn uncrush(&self, point: &point::Point) -> point::Point;
}

/// Identity [`Uncrush`] mapping for an unreduced problem.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Identity;

impl Uncrush for Identity {
    fn uncrush(&self, point: &point::Point) -> point::Point {
        point.clone()
    }
}

pub mod acceptor {
    //! Caller acceptance scope declarations.

    /// Whether the caller's feasibility domain accepts every integral point that satisfies all rows
    /// and bounds, or may refuse some.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Acceptance {
        /// Every integral point satisfying the rows and boxes is accepted; column dominance and
        /// parallel merging preserve feasibility.
        Every,
        /// The domain may refuse points even when all rows and boxes hold; dominance/merging passes
        /// must not drop columns.
        Refusing,
    }
}

pub mod point {
    //! Exact integral points and floating-point relaxation points indexed by column.

    use crate::model::column;

    /// An exact integral point: one `i64` value per column in canonical column order.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Point {
        values: Vec<i64>,
    }

    impl Point {
        /// Creates an integral point from values in column order.
        pub fn new(values: Vec<i64>) -> Point {
            Point { values }
        }

        /// Returns the value at `column`, or `None` if out of bounds.
        pub fn value(&self, column: column::Id) -> Option<i64> {
            self.values.get(column.slot()).copied()
        }

        /// Returns all column values as a slice.
        pub fn values(&self) -> &[i64] {
            &self.values
        }
    }

    /// A floating-point relaxation point in column order; used strictly for steering.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Relaxed {
        values: Vec<f64>,
    }

    impl Relaxed {
        /// Creates a relaxation point from floating-point values in column order.
        pub fn new(values: Vec<f64>) -> Relaxed {
            Relaxed { values }
        }

        /// Returns the floating-point value at `column`, or `None` if out of bounds.
        pub fn value(&self, column: column::Id) -> Option<f64> {
            self.values.get(column.slot()).copied()
        }

        /// Returns how many columns this relaxation point carries values for.
        pub fn width(&self) -> usize {
            self.values.len()
        }
    }
}

pub mod solution {
    //! Lexicographic comparison ranks for accepted primal solutions.

    use std::cmp::Ordering;

    use crate::model::value;

    /// Full comparison key for a point: minimized exact level values followed by maximized tie
    /// coordinate amounts (smaller `Rank` is better).
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Rank {
        levels: Vec<value::Value>,
        tie: Vec<i64>,
    }

    impl Rank {
        /// Creates a rank from level values (minimized) and tie-coordinate amounts (maximized).
        pub fn new(levels: Vec<impl Into<value::Value>>, tie: Vec<i64>) -> Rank {
            Rank {
                levels: levels.into_iter().map(Into::into).collect(),
                tie,
            }
        }

        /// Returns the exact level values in priority order.
        pub fn levels(&self) -> &[value::Value] {
            &self.levels
        }

        /// Returns the tie-breaking coordinate amounts.
        pub fn tie(&self) -> &[i64] {
            &self.tie
        }

        /// Returns the value at the latest level recorded in this rank, if any.
        pub fn value(&self) -> Option<value::Value> {
            self.levels.last().copied()
        }
    }

    impl Ord for Rank {
        fn cmp(&self, other: &Rank) -> Ordering {
            self.levels
                .cmp(&other.levels)
                .then_with(|| other.tie.cmp(&self.tie))
        }
    }

    impl PartialOrd for Rank {
        fn partial_cmp(&self, other: &Rank) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
}
