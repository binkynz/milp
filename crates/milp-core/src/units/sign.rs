//! Two-value mathematical sign (`+1` or `-1`).
//!
//! Hosted under `units` (rank 0, float-exempt) and re-exported from [`crate::domain`] so `domain`
//! remains strictly float-free under `NO_FLOAT_IN_EXACT_ZONE`.

use std::fmt;
use std::ops::Neg;

/// Binary mathematical sign (`+1` or `-1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Sign {
    /// Positive sign (`+1`).
    Pos,
    /// Negative sign (`-1`).
    Neg,
}

impl Sign {
    /// Converts `is_pos` into [`Sign::Pos`] (`true`) or [`Sign::Neg`] (`false`).
    #[must_use]
    pub const fn from_bool(is_pos: bool) -> Self {
        if is_pos { Self::Pos } else { Self::Neg }
    }

    /// Returns `1.0` for [`Sign::Pos`] and `-1.0` for [`Sign::Neg`].
    #[must_use]
    pub const fn as_f64(self) -> f64 {
        match self {
            Self::Pos => 1.0,
            Self::Neg => -1.0,
        }
    }

    /// Returns `1` for [`Sign::Pos`] and `-1` for [`Sign::Neg`].
    #[must_use]
    pub const fn as_i64(self) -> i64 {
        match self {
            Self::Pos => 1,
            Self::Neg => -1,
        }
    }

    /// Returns `1` for [`Sign::Pos`] and `-1` for [`Sign::Neg`].
    #[must_use]
    pub const fn as_i128(self) -> i128 {
        match self {
            Self::Pos => 1,
            Self::Neg => -1,
        }
    }

    /// Returns the opposite sign.
    #[must_use]
    pub const fn flip(self) -> Self {
        match self {
            Self::Pos => Self::Neg,
            Self::Neg => Self::Pos,
        }
    }

    /// Returns the product sign (`self * other`).
    #[must_use]
    pub const fn mul(self, other: Self) -> Self {
        match (self, other) {
            (Self::Pos, Self::Pos) | (Self::Neg, Self::Neg) => Self::Pos,
            (Self::Pos, Self::Neg) | (Self::Neg, Self::Pos) => Self::Neg,
        }
    }

    /// Returns `true` when `self` is [`Sign::Pos`].
    #[must_use]
    pub const fn is_pos(self) -> bool {
        matches!(self, Self::Pos)
    }

    /// Returns `true` when `self` is [`Sign::Neg`].
    #[must_use]
    pub const fn is_neg(self) -> bool {
        matches!(self, Self::Neg)
    }
}

impl Neg for Sign {
    type Output = Self;

    fn neg(self) -> Self {
        self.flip()
    }
}

impl fmt::Display for Sign {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Pos => "+",
            Self::Neg => "-",
        })
    }
}
