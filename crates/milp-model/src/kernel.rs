//! Core constraint-programming and branch-and-bound search kernel subsystems.
//!
//! Organizes canonical exact working models ([`model`]), reversible bound trails
//! and literals ([`trail`]), 1-UIP conflict clause storage and resolution
//! ([`conflict`]), bipartite structural tables ([`structure`]), sparse
//! activity/indicator/cardinality propagation ([`propagation`]),
//! deterministic phase telemetry ([`metrics`]), online tree-size estimation
//! ([`estimate`]), and `DetClock`-driven search regime tracking ([`regime`]).

pub mod cert_policy;
pub mod conflict;
pub(crate) mod conflict_watch;
pub mod cut;
pub mod cut_proof;
pub mod dive;
pub mod enum_table;
pub mod estimate;
pub(crate) mod forecast;
pub mod lp_cost;
pub mod memory;
pub mod metrics;
pub mod model;
pub mod propagation;
pub mod pseudocost;
pub mod regime;
pub mod space;
pub mod structure;
mod structure_vub;
pub mod trail;
pub mod trail_scope;
