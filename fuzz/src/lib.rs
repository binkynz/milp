//! Shared structure-aware fuzz harnesses and exact differential oracles.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::indexing_slicing)]

#[cfg(not(all(feature = "mps", feature = "vipr", feature = "num-rational-interop")))]
compile_error!(
    "milp-fuzz requires default features `mps`, `vipr`, and `num-rational-interop` so shared harnesses do not compile to no-ops"
);

#[path = "../../crates/milp/tests/integration/support/generator.rs"]
pub mod harness;
pub mod lp_budget;
#[path = "../../crates/milp/tests/integration/support/oracle.rs"]
pub mod oracle;
pub mod pool_ops;

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use num_rational::BigRational;

use milp::exact;
pub use milp_testkit::SplitMix64;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

/// Converts a [`BigRational`] into [`exact::Rational`].
pub fn to_facade_rational(value: &BigRational) -> Result<exact::Rational, exact::NumericError> {
    Ok(exact::Rational::from_big(value.clone()))
}

/// Returns a unique temporary file path in `std::env::temp_dir()`.
#[must_use]
pub fn unique_temp_path(prefix: &str, ext: &str) -> PathBuf {
    let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("{prefix}_{}_{seq}.{ext}", std::process::id()))
}
