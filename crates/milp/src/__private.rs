//! Compile-time validation helpers invoked by checked option literal macros.
//!
//! Not part of the public API; panics here execute only in `const` evaluation and surface as
//! compile-time errors rather than runtime panics.

#![expect(
    clippy::panic,
    reason = "compile-time const literal macro validators; panics are compile errors, never runtime"
)]

use crate::options;

/// Validates a `WorkTicks` literal at compile time.
pub const fn work_ticks(ticks: u64) -> options::WorkTicks {
    match options::WorkTicks::new(ticks) {
        Ok(value) => value,
        Err(_) => panic!("work_ticks! requires a value in WorkTicks::MIN..=WorkTicks::MAX"),
    }
}

/// Validates a millisecond `TimeLimit` literal at compile time.
pub const fn time_limit_millis(ms: u64) -> options::TimeLimit {
    match options::TimeLimit::from_millis(ms) {
        Ok(value) => value,
        Err(_) => panic!("time_limit! requires a duration in 1 ms ..= 24 h"),
    }
}

/// Validates a second `TimeLimit` literal at compile time.
pub const fn time_limit_secs(secs: u64) -> options::TimeLimit {
    match options::TimeLimit::from_secs(secs) {
        Ok(value) => value,
        Err(_) => panic!("time_limit! requires a duration in 1 ms ..= 24 h"),
    }
}

/// Validates a minute `TimeLimit` literal at compile time with checked scaling.
pub const fn time_limit_mins(mins: u64) -> options::TimeLimit {
    match mins.checked_mul(60) {
        Some(secs) => time_limit_secs(secs),
        None => panic!("time_limit! requires a duration in 1 ms ..= 24 h"),
    }
}

/// Validates an hour `TimeLimit` literal at compile time with checked scaling.
pub const fn time_limit_hours(hours: u64) -> options::TimeLimit {
    match hours.checked_mul(3_600) {
        Some(secs) => time_limit_secs(secs),
        None => panic!("time_limit! requires a duration in 1 ms ..= 24 h"),
    }
}

/// Validates a `ProofMemoryLimit` literal in MiB at compile time.
pub const fn proof_memory_mib(mib: u64) -> options::ProofMemoryLimit {
    match options::ProofMemoryLimit::from_mib(mib) {
        Ok(value) => value,
        Err(_) => panic!("memory_limit! requires a proof memory limit in 1 MiB ..= 64 GiB"),
    }
}

/// Validates a `ProofMemoryLimit` literal in GiB at compile time.
pub const fn proof_memory_gib(gib: u64) -> options::ProofMemoryLimit {
    match options::ProofMemoryLimit::from_gib(gib) {
        Ok(value) => value,
        Err(_) => panic!("memory_limit! requires a proof memory limit in 1 MiB ..= 64 GiB"),
    }
}

/// Validates a `TreeMemoryLimit` literal in MiB at compile time.
pub const fn tree_memory_mib(mib: u64) -> options::TreeMemoryLimit {
    match options::TreeMemoryLimit::from_mib(mib) {
        Ok(value) => value,
        Err(_) => {
            panic!("tree_memory_limit! requires a tree memory limit in 16 MiB ..= 256 GiB")
        }
    }
}

/// Validates a `TreeMemoryLimit` literal in GiB at compile time.
pub const fn tree_memory_gib(gib: u64) -> options::TreeMemoryLimit {
    match options::TreeMemoryLimit::from_gib(gib) {
        Ok(value) => value,
        Err(_) => {
            panic!("tree_memory_limit! requires a tree memory limit in 16 MiB ..= 256 GiB")
        }
    }
}

/// Validates a `ToleranceRatio` literal at compile time.
pub const fn tolerance_ratio(numerator: u32, denominator: u32) -> options::ToleranceRatio {
    match options::ToleranceRatio::new(numerator, denominator) {
        Ok(value) => value,
        Err(_) => {
            panic!("tolerance_ratio! requires 0 <= numerator <= denominator and denominator > 0")
        }
    }
}
