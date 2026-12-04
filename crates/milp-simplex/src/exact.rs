//! Exact 384-bit rational values for safe dual bounds, reduced costs, and Farkas margins.
//!
//! Re-exports [`milp_exact::value::Value`] and uses `milp-exact`'s zero-dependency 384-bit
//! (`wide`) and 3,584-bit (`vast`) integer arithmetic internally.

pub use milp_exact::value::Value;

pub(crate) use milp_exact::{integer, vast, wide};
