//! Incremental dual simplex LP relaxation bridge, exact verification,
//! rational row scaling, basis settlement transfer, and exact continuous
//! completion over [`milp_simplex`].
//!
//! Coordinates steering vs. exact bound reconstruction contracts
//! ([`verify`], [`session`]) under [`milp_core::clock::DetClock`]. Every check that decides
//! acceptance or steers the search is charged to the caller's clock; only proof emission and
//! debug-build re-verification run on a muted [`milp_core::clock::DummyClockGuard`] lane.

pub mod basis;
pub mod completion;
mod completion_working;
pub mod direct;
pub mod row_scale;
pub mod session;
mod session_cuts;
mod session_exact;
mod session_warm;
pub mod verify;

#[cfg(test)]
mod completion_tests;
#[cfg(test)]
mod session_exact_tests;
#[cfg(test)]
mod session_tests;
#[cfg(test)]
mod session_warm_tests;
