//! Unscaled exact rational model, as read from a file or assembled by a caller.
//!
//! [`RawProblem`] keeps every coefficient, bound, and side as the exact [`Rational`] it was given
//! as. It is plain data: terms may be unsorted, repeated, or zero, and nothing is checked until
//! [`RawProblem::validate`]. [`scale_problem`](crate::scale::scale_problem) validates a raw problem
//! and turns it into the integer [`Problem`](crate::problem::Problem) that the solver works on.
//!
//! Validation failures are reported as [`scale::Error`](crate::scale::Error), the one error type of
//! the path from raw to scaled problems.
//!
//! [`Rational`]: milp_exact::Rational

mod model;
#[cfg(test)]
mod tests;

pub(crate) use self::model::merge_terms;
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical raw model type names required at crate::raw"
)]
pub use self::model::{RawColumn, RawConstraint, RawLevel, RawObjective, RawProblem, RawRow};
