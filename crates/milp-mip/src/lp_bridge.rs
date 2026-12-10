//! Incremental dual simplex LP relaxation bridge, exact verification,
//! rational row scaling, basis settlement transfer, and exact continuous
//! completion over [`milp_simplex`].
//!
//! Coordinates steering vs. exact bound reconstruction contracts
//! ([`verify`], [`session`]) under [`milp_core::clock::DetClock`] and
//! [`milp_core::clock::DummyClockGuard`] so verification checks never perturb
//! deterministic search budgets.

pub mod basis;
pub mod completion;
pub mod direct;
pub mod row_scale;
pub mod session;
pub mod verify;
