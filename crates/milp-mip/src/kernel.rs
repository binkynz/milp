//! Core constraint-programming and branch-and-bound search kernel subsystems.
//!
//! Organizes canonical exact working models ([`model`]), reversible bound trails
//! and literals ([`trail`]), 1-UIP conflict clause storage and resolution
//! ([`conflict`]), bipartite structural tables ([`structure`]), sparse
//! activity/indicator/cardinality propagation ([`propagation`]),
//! deterministic phase telemetry ([`metrics`]), online tree-size estimation
//! ([`estimate`]), and `DetClock`-driven search regime tracking ([`regime`]).

pub mod conflict;
pub(crate) mod conflict_watch;
pub mod estimate;
pub(crate) mod forecast;
pub(crate) mod lp_cost;
pub mod metrics;
pub mod model;
pub mod propagation;
pub mod regime;
pub mod structure;
pub mod trail;
