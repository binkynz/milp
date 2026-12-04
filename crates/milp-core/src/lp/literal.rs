//! Binary literals over node LP columns.

use milp_simplex::bound;

use crate::lp::{change, column, vertex};

/// A binary node LP column or its complement (`1 - x`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Literal {
    column: column::Id,
    polarity: Polarity,
}

impl Literal {
    /// Creates a literal for `column` with the given `polarity`.
    pub fn new(column: column::Id, polarity: Polarity) -> Literal {
        Literal { column, polarity }
    }

    /// Returns the underlying binary column.
    pub fn column(&self) -> column::Id {
        self.column
    }

    /// Returns whether the literal is the column itself or its complement.
    pub fn polarity(&self) -> Polarity {
        self.polarity
    }

    /// Returns the bound change that fixes this literal to `1`.
    pub fn truth(&self) -> change::Change {
        match self.polarity {
            Polarity::Positive => change::Change::new(self.column, bound::Side::Lower, 1),
            Polarity::Negative => change::Change::new(self.column, bound::Side::Upper, 0),
        }
    }

    /// Returns the bound change that fixes this literal to `0`.
    pub fn falsity(&self) -> change::Change {
        match self.polarity {
            Polarity::Positive => change::Change::new(self.column, bound::Side::Upper, 0),
            Polarity::Negative => change::Change::new(self.column, bound::Side::Lower, 1),
        }
    }

    /// Evaluates this literal at the LP relaxation `point`.
    pub fn value(&self, point: &vertex::Vertex) -> f64 {
        let value = point.value(self.column);

        match self.polarity {
            Polarity::Positive => value,
            Polarity::Negative => 1.0 - value,
        }
    }

    /// Expands `coefficient * self` into `((column, signed_coefficient), constant_shift)`.
    pub fn restore(&self, coefficient: i128) -> ((column::Id, i128), i128) {
        match self.polarity {
            Polarity::Positive => ((self.column, coefficient), 0),
            Polarity::Negative => ((self.column, -coefficient), coefficient),
        }
    }
}

/// Whether a [`Literal`] denotes its binary column (`x`) or its complement (`1 - x`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Polarity {
    /// The column itself (`x`).
    Positive,
    /// The complement (`1 - x`).
    Negative,
}
