//! Compile-time validation helpers invoked by checked option literal macros.
//!
//! Never part of the supported public API; panics here execute strictly inside `const` contexts and
//! turn invalid literals into compile-time errors rather than runtime panics.

#![expect(
    clippy::panic,
    reason = "compile-time const literal macro validators; panics surface as compile errors"
)]

use crate::options;

/// Validates a `WorkUnits` literal at compile time.
pub const fn work_units(units: u64) -> options::WorkUnits {
    match options::WorkUnits::const_new(units) {
        Some(value) => value,
        None => panic!("work_units! requires a value in WorkUnits::MIN..=WorkUnits::MAX"),
    }
}

/// Validates a millisecond `TimeLimit` literal at compile time.
pub const fn time_limit_millis(ms: u64) -> options::TimeLimit {
    match options::TimeLimit::const_from_millis(ms) {
        Some(value) => value,
        None => panic!("time_limit! requires a duration in 1 ms ..= 24 h"),
    }
}

/// Validates a second `TimeLimit` literal at compile time.
pub const fn time_limit_secs(secs: u64) -> options::TimeLimit {
    match options::TimeLimit::const_from_secs(secs) {
        Some(value) => value,
        None => panic!("time_limit! requires a duration in 1 ms ..= 24 h"),
    }
}

/// Validates a minute `TimeLimit` literal at compile time.
pub const fn time_limit_mins(mins: u64) -> options::TimeLimit {
    match mins.checked_mul(60) {
        Some(secs) => time_limit_secs(secs),
        None => panic!("time_limit! requires a duration in 1 ms ..= 24 h"),
    }
}

/// Validates an hour `TimeLimit` literal at compile time.
pub const fn time_limit_hours(hours: u64) -> options::TimeLimit {
    match hours.checked_mul(3_600) {
        Some(secs) => time_limit_secs(secs),
        None => panic!("time_limit! requires a duration in 1 ms ..= 24 h"),
    }
}

/// Validates a `ProofMemoryLimit` literal in MiB at compile time.
pub const fn proof_memory_mib(mib: u64) -> options::ProofMemoryLimit {
    match options::ProofMemoryLimit::const_from_mib(mib) {
        Some(value) => value,
        None => panic!("proof_memory! requires a limit in 1 MiB ..= 64 GiB"),
    }
}

/// Validates a `ProofMemoryLimit` literal in GiB at compile time.
pub const fn proof_memory_gib(gib: u64) -> options::ProofMemoryLimit {
    match options::ProofMemoryLimit::const_from_gib(gib) {
        Some(value) => value,
        None => panic!("proof_memory! requires a limit in 1 MiB ..= 64 GiB"),
    }
}

/// Validates a `TreeMemoryLimit` literal in MiB at compile time.
pub const fn tree_memory_mib(mib: u64) -> options::TreeMemoryLimit {
    match options::TreeMemoryLimit::const_from_mib(mib) {
        Some(value) => value,
        None => panic!("tree_memory! requires a limit in 16 MiB ..= 256 GiB"),
    }
}

/// Validates a `TreeMemoryLimit` literal in GiB at compile time.
pub const fn tree_memory_gib(gib: u64) -> options::TreeMemoryLimit {
    match options::TreeMemoryLimit::const_from_gib(gib) {
        Some(value) => value,
        None => panic!("tree_memory! requires a limit in 16 MiB ..= 256 GiB"),
    }
}

/// Validates a `ToleranceRatio` literal at compile time.
pub const fn tolerance_ratio(numerator: u32, denominator: u32) -> options::ToleranceRatio {
    match options::ToleranceRatio::const_new(numerator, denominator) {
        Some(value) => value,
        None => {
            panic!("tolerance_ratio! requires 0 <= numerator <= denominator and denominator > 0")
        }
    }
}
