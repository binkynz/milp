//! Consolidated behavioral integration test binary for the `milp` facade crate.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    dead_code
)]

#[path = "integration/support.rs"]
mod support;

#[path = "integration/anytime_contract.rs"]
mod anytime_contract;
#[path = "integration/api.rs"]
mod api;
#[path = "integration/certified.rs"]
mod certified;
#[path = "integration/continuity.rs"]
mod continuity;
#[path = "integration/determinism.rs"]
mod determinism;
#[path = "integration/differential.rs"]
mod differential;
#[path = "integration/fuzz_corpus.rs"]
mod fuzz_corpus;
#[path = "integration/incumbent_attribution.rs"]
mod incumbent_attribution;
#[path = "integration/incumbent_events.rs"]
mod incumbent_events;
#[path = "integration/lazy.rs"]
mod lazy;
#[path = "integration/lp.rs"]
mod lp;
#[path = "integration/lp_duals.rs"]
mod lp_duals;
#[cfg(feature = "mps")]
#[path = "integration/mps.rs"]
mod mps;
#[path = "integration/multi_objective.rs"]
mod multi_objective;
#[path = "integration/stability.rs"]
mod stability;
#[path = "integration/tree_progress.rs"]
mod tree_progress;
#[path = "integration/unbounded.rs"]
mod unbounded;
#[path = "integration/work_honesty.rs"]
mod work_honesty;
