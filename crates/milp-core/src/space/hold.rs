//! Limits that keep finished objective levels from getting worse.
//!
//! Once a level is solved, every later level is optimized subject to a [`Hold`] on the finished
//! one. [`HoldRule`] turns the proven optimum into the exact limit, optionally with some slack. The
//! running level can be held at its incumbent in the same way, which gives a cutoff.
//!
//! All values are minimized level values, as in [`Rank`](super::Rank).

use std::fmt;

use milp_exact::Rational;

use super::{Error, LevelId};
use crate::index;
use crate::invariant::{self, Origin};
use crate::units::Ppm;

index::define_index_id! {
    /// Identifier of a placed hold; a later hold has a larger one and none is reused.
    pub struct HoldId;
}

impl fmt::Display for HoldId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "hold#{}", self.get())
    }
}

/// How far a finished level may degrade while later levels are optimized.
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical rule name required at crate::space::hold"
)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum HoldRule {
    /// Not at all.
    Exact,
    /// By a fixed amount, which must not be negative.
    Absolute(Rational),
    /// By a share of the magnitude of the optimum.
    Relative(Ppm),
}

impl HoldRule {
    /// Returns the exact limit for a level whose minimized optimum is `optimum`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NegativeTolerance`] when an absolute tolerance is negative.
    pub fn limit(&self, optimum: &Rational) -> Result<Rational, Error> {
        match self {
            HoldRule::Exact => Ok(optimum.clone()),
            HoldRule::Absolute(slack) if slack.is_negative() => Err(Error::NegativeTolerance),
            HoldRule::Absolute(slack) => Ok(optimum + slack),
            HoldRule::Relative(share) => {
                let share = Rational::new(i128::from(share.get()), i128::from(Ppm::DENOM))
                    .map_err(|_| {
                        invariant::Error::new(Origin::Core, "share without denominator")
                    })?;
                Ok(optimum + optimum.abs() * share)
            }
        }
    }
}

/// Requirement that the minimized value of `level` stays at or below `limit`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Hold {
    /// Level that must not get worse.
    pub level: LevelId,
    /// Greatest admissible value.
    pub limit: Rational,
}
