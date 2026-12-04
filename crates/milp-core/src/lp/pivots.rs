//! Pivot count newtype for LP solves.

use std::fmt;

use milp_simplex::solve;

/// A count or cap of simplex pivots for an LP solve call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Pivots(u32);

impl Pivots {
    /// Creates a pivot count from a raw `u32`.
    pub const fn new(value: u32) -> Pivots {
        Pivots(value)
    }

    /// Returns the underlying pivot count.
    pub fn get(self) -> u32 {
        self.0
    }

    /// Returns twice this pivot count, saturating at `u32::MAX`.
    pub fn doubled(self) -> Pivots {
        Pivots(self.0.saturating_mul(2))
    }
}

impl fmt::Display for Pivots {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} pivots", self.0)
    }
}

impl From<u32> for Pivots {
    fn from(value: u32) -> Pivots {
        Pivots::new(value)
    }
}

impl From<Pivots> for solve::Pivots {
    fn from(value: Pivots) -> solve::Pivots {
        solve::Pivots::new(value.0)
    }
}

impl From<Pivots> for u64 {
    fn from(value: Pivots) -> u64 {
        u64::from(value.0)
    }
}
