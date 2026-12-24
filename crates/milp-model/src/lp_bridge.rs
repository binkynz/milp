//! Incremental dual simplex LP relaxation bridge, exact verification,
//! basis settlement transfer, and exact continuous
//! completion over [`milp_simplex`].
//!
//! Coordinates steering vs. exact bound reconstruction contracts
//! ([`verify`], [`session`]) under [`milp_core::clock::DetClock`]. Every check that decides
//! acceptance or steers the search is charged to the caller's clock; only proof emission and
//! debug-build re-verification run on a muted [`milp_core::clock::DummyClockGuard`] lane.

pub mod basis;
pub mod completion;
pub mod completion_working;
pub mod direct;
mod fault;
pub mod session;
pub mod verify;
