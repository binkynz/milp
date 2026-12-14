//! Opaque snapshot of session adaptive crossover selectors.

use crate::dual::pricing;
use crate::factor::route;

/// Opaque snapshot of a [`Session`](crate::session::Session)'s empirical crossover selectors.
///
/// Captures the active arm, phase, hold backoff, and EWMA work statistics across all internal
/// crossover controllers (factor solve traversal routes, DSE/Devex pricing mode, and CHUZR
/// selection regime). Captured via
/// [`Session::crossover_snapshot`](crate::session::Session::crossover_snapshot) and restored via
/// [`Session::restore_crossover`](crate::session::Session::restore_crossover) to preserve learned
/// selector state across lexicographic objective levels or engine rebuilds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrossoverSnapshot {
    route: route::Snapshot,
    pricing: pricing::CrossoverSnapshot,
}

impl CrossoverSnapshot {
    pub(crate) fn new(
        route: route::Snapshot,
        pricing: pricing::CrossoverSnapshot,
    ) -> CrossoverSnapshot {
        CrossoverSnapshot { route, pricing }
    }

    pub(crate) fn route(&self) -> &route::Snapshot {
        &self.route
    }

    pub(crate) fn pricing(&self) -> &pricing::CrossoverSnapshot {
        &self.pricing
    }
}
