//! Shared exact verification, brute-force oracle, deterministic generators, `proptest`
//! strategies, and benchmark manifest utilities for the `milp` workspace.
//!
//! # Modules
//!
//! - [`checker`]: Unified exact LP, MILP, and MPS verification backed by [`milp_exact::dixon`]
//!   and fast `i128` accumulation with arbitrary-precision `BigInt`/`BigRational` fallback.
//! - [`oracle`]: Brute-force small-MILP enumerator completing continuous variables exactly through
//!   `milp-simplex` for differential testing of search, cuts, heuristics, and lexicographic solves.
//! - [`fuzz`]: Structure-aware `arbitrary` fuzz target harnesses (`mps_parse`, `lp_exact`,
//!   `milp_exact`, `cut_validity`, `vipr_verify`) shared between `cargo-fuzz` and CI corpus replay.
//! - [`generator`]: Deterministic `ChaCha8Rng` LP/MILP generators and tiered `proptest`
//!   strategies honoring `PROPTEST_CASES` (default `64` for fast PR CI, `10000` for nightly).
//! - [`manifest`]: Netlib+Kennington (109 instances) and MIPLIB 2017 (185 instances) manifest
//!   loaders, Koch 30-digit and MIPLIB published-bound verdict checkers, free-side published LP
//!   lowering, and a pure-Rust Netlib compressed LP (`emps`) expander.

pub mod checker;
pub mod fuzz;
pub mod generator;
pub mod manifest;
pub mod oracle;
