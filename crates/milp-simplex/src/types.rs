//! Foundational rank-0 vocabulary: errors, [`Coeff`], typed slots, flat [`Policy`], and [`RunControl`].

mod coeff;
mod control;
mod error;
mod policy;
mod slot;
#[cfg(test)]
mod tests;

pub use self::coeff::Coeff;
pub(crate) use self::control::canonical_zero;
pub use self::control::{ChildLimits, RunControl, RunLimits, StopKind, Tallies};
pub use self::error::{BoundError, CertError, Error, ModelError, PolicyError, Stage};
pub(crate) use self::policy::MAX_SCALING_EXP;
pub use self::policy::{EngineKind, Policy, PresolveMode, PricingMode, ScalingMode, SolveStrategy};
pub(crate) use self::slot::checked_u32;
pub use self::slot::{
    Col, ColumnKind, CutId, LpCol, LpRow, Position, RayHint, classify_col, logical_col,
    structural_col,
};
