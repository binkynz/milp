//! Core MIP domain primitives, deterministic work clocks, execution pools, canonical immutable
//! problem representation, coordinate spaces, rational scaling, exact proofs, and independent
//! verification for `milp`.
//!
//! # Default Modules
//!
//! - [`index`]: dense typed-key tables (`index::Key`, `index::Vec`) and slot-id newtypes.
//! - [`invariant`]: internal invariant violation errors and subsystem attribution.
//! - [`pacing`]: pure deterministic outcome-driven heuristic allowance pacing.
//! - [`domain`]: pure exact integer bounds, ranges, and coefficients decoupled from LP backends.
//! - [`row_origin`]: lightweight row origin identifiers and cutting-plane family enums.
//! - [`clock`]: worker-local monotonic deterministic work clocks (`DetClock`, `QuantizedCap`,
//!   nested [`clock::ClockFrame`] stacks, RAII [`clock::DummyClockGuard`], read-only
//!   [`clock::ClockView`]s, and epoch-barrier [`clock::GlobalClock`] aggregation).
//! - [`exec`]: bounded caller-owned thread pools (`exec::ThreadPool`), `EpochExecutor`, and
//!   solve-partitioned deterministic epoch execution.
//! - [`util`]: shared checked division, clamped float conversions, FNV-1a hashing, and timeout
//!   forwarding.
//!
//! # Feature-Gated Modules (`bigint`)
//!
#![cfg_attr(
    feature = "bigint",
    doc = "- [`raw`]: canonical unscaled exact-decimal MILP model intermediate representation.\n\
           - [`scale`]: exact rational scaling, free-side steering, constant splitting, and lossless\n  \
             [`scale::Rescale`] mappings over [`raw::RawModel`].\n\
           - [`problem`]: canonical immutable [`problem::Problem`] IR with native linear,\n  \
             indicator (`ActiveOn::{Zero, One}`), and cardinality constraints, exact scalars,\n  \
             columns, objectives, lexicographic levels, hold rules, and validated builder.\n\
           - [`space`]: coordinate mappings, integral/relaxed points, solution ranks, held-level\n  \
             limits, search node lineages, validity regions, and lazy constraint families.\n\
           - [`proof`]: exact dual bounds, recession ray checks, Farkas certificates, and VIPR proof\n  \
             DAG verification.\n\
           - [`check`]: independent exact rational feasibility and multi-level objective verifier."
)]
#![cfg_attr(
    not(feature = "bigint"),
    doc = "- `raw` *(requires `bigint` feature)*: canonical unscaled exact-decimal MILP IR.\n\
           - `scale` *(requires `bigint` feature)*: exact rational scaling and lossless rescaling.\n\
           - `problem` *(requires `bigint` feature)*: canonical immutable `Problem` IR and builder.\n\
           - `space` *(requires `bigint` feature)*: points, solution ranks, holds, lineages, validity, and lazy families.\n\
           - `proof` *(requires `bigint` feature)*: exact Farkas certificates, VIPR DAGs, and recession rays.\n\
           - `check` *(requires `bigint` feature)*: independent exact rational feasibility and objective verifier."
)]
//!
//! # Example
//!
//! ```
//! use milp_core::{clock, exec};
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let weights = clock::FamilyWeights::uniform();
//!     let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(exec::WorkerCount::new(2)?))?;
//!     let solve = pool.next_solve_id();
//!     let totals = pool.execute_epoch(solve, exec::WorkerCount::new(2)?, None, move |worker| {
//!         let mut local = clock::DetClock::new(worker, weights);
//!         let mut frame = local.push_frame(clock::QuantizedCap::from_ticks(1_000));
//!         frame.record(clock::CounterFamily::Engine, 16);
//!         let _ = frame.finish();
//!         local.spent_sub_ticks()
//!     })?;
//!     assert_eq!(totals, vec![16 * 1_024, 16 * 1_024]);
//!     Ok(())
//! }
//! ```
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod clock;
pub mod domain;
pub mod exec;
pub mod index;
pub mod invariant;
pub mod pacing;
pub mod row_origin;
pub mod util;

#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod check;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod problem;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod proof;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod raw;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod scale;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod space;
