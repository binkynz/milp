//! Process-unique opaque identity tokens (`Identity`) tagging engine marks, holds, and snapshots
//! so tokens from one engine instance are never accepted by another.
//!
//! Tokens are compared only for equality and never feed any algorithmic decision, preserving
//! strict prefix determinism across runs.

use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(1);

// A token no other value created in this process shares, so a value that records where it came
// from (a mark, a hold, a snapshot) can be refused anywhere else. It never feeds a decision of
// the solve, so determinism does not depend on which token a run receives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Identity(u64);

impl Identity {
    pub(crate) fn fresh() -> Identity {
        Identity(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}
