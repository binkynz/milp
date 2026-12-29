//! Foundational rank-0 vocabulary: errors, [`Coeff`], typed slots, flat [`Policy`], and [`RunControl`].

mod barrier;
mod coeff;
mod control;
mod error;
mod policy;
mod slot;
#[cfg(test)]
mod tests;

pub use self::barrier::{BarrierOutcome, BarrierPoint};
pub use self::coeff::Coeff;
pub use self::control::{RunControl, RunLimits, StopKind, Tallies};
pub use self::error::{Error, Stage};
pub(crate) use self::policy::MAX_SCALING_EXP;
pub use self::policy::{EngineKind, Policy, PresolveMode, PricingMode, ScalingMode, SolveStrategy};
pub use self::slot::{
    Col, ColumnKind, CutId, LpCol, LpRow, Position, classify_col, logical_col, structural_col,
};
