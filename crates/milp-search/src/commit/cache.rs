//! Cached active global-fixings slice shared across barrier epochs.

use std::sync::Arc;

use milp_core::problem;

use crate::branch::reduced_costs;

pub(super) struct ActiveGlobalFixingsCache {
    pub(super) level: problem::objective::LevelId,
    pub(super) rev: u64,
    pub(super) generation: u64,
    pub(super) pool_rev: u64,
    pub(super) len: usize,
    pub(super) slice: Arc<Vec<reduced_costs::GlobalFixing>>,
}
