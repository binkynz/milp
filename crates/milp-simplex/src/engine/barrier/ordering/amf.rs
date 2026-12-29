//! Deterministic approximate minimum-fill (AMF) ordering built on the shared flat-arena
//! quotient graph in [`super::graph`] and the priority queue and driver in
//! [`crate::engine::barrier::ordering`].

use milp_core::util::usize_to_u64;

use super::{Adjacency, ElemStats, Ordering, run_quotient_ordering};
use crate::engine::types::{Error, RunControl};

/// Computes the initial fill-in score for an uneliminated vertex of degree `deg`: every pair of
/// neighbors would receive a fill edge when eliminated first.
#[must_use]
fn amf_init_score(deg: usize) -> u64 {
    let d = usize_to_u64(deg);
    d.saturating_mul(d.saturating_sub(1)) / 2
}

/// Computes an approximate minimum-deficiency score from disjoint element groups without
/// subtraction underflow: `cross_fill` counts pairs across cliques, while direct variable
/// neighbors contribute intra-variable pairs plus cross pairs against all cliques.
#[must_use]
fn amf_score(stats: &ElemStats, _max_deg: usize) -> u64 {
    let v = usize_to_u64(stats.vlen_ext);
    let var_pairs = v.saturating_mul(v.saturating_sub(1)) / 2;
    stats
        .cross_fill
        .saturating_add(var_pairs)
        .saturating_add(stats.seen_fill.saturating_mul(v))
}

/// Computes a deterministic approximate minimum-fill ordering for symmetric adjacency graph `adj`,
/// breaking ties by lowest original vertex index.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on malformed adjacency indices or [`Error::LimitReached`]
/// when `control` stops.
pub(in crate::engine::barrier) fn compute_amf_ordering(
    adj: &Adjacency,
    control: &mut RunControl<'_>,
) -> Result<Ordering, Error> {
    run_quotient_ordering(adj, amf_init_score, amf_score, control)
}
