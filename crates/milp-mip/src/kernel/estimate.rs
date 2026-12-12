//! Online branch-and-bound tree-size estimation.
//!
//! **Tree weight.** A node at depth `d` weighs `2^-d`; the closed weight sums the weight of every
//! fathomed node and the uncovered remainder of every branched node, so it is the fraction of the
//! search space already settled (Kilby, P., Slaney, J., Thiébaux, S., & Walsh, T. (2006).
//! Estimating search tree size. AAAI; Hendel, G., Anderson, D., Le Bodic, P., & Pfetsch, M. E.
//! (2022). Estimating the size of branch-and-bound trees. INFORMS Journal on Computing 34(2)).
//! Weights are exact fixed point: a node weighs `2^(WEIGHT_BITS - d)` units, so binary splits
//! conserve weight exactly and a complete tree closes to exactly the root weight. Nodes deeper
//! than `WEIGHT_BITS` weigh zero units; their branched ancestor at depth `WEIGHT_BITS` is credited
//! in full when it splits, so the total stays conserved and only resolution below `2^-120` is lost.
//! Progress is `closed / (closed + open)`, which stays in `[0, 1]` even where a node deepens
//! without splitting (lazy re-solves).
//!
//! **Remaining work.** `R = (1 - w) / w'`, with `w'` the progress per work unit measured over the
//! last half of elapsed tree work (a relative window, interpolated between barrier samples).
//!
//! Workers record closed weight per node step; the coordinator merges the per-worker deltas at
//! each barrier in `WorkerId` order and credits frontier nodes it prunes, so every quantity is a
//! pure function of the committed search. A proof that ends the search with nodes still open prunes
//! them all by bound, so their weight closes and final progress is exactly `1`. Estimates are
//! telemetry: no search decision reads them.

use std::collections::VecDeque;

/// Fixed-point exponent of the root weight: a depth-`d` node weighs `2^(WEIGHT_BITS - d)` units,
/// leaving 7 bits of headroom in `u128` for frontiers that hold several depth-0 roots.
const WEIGHT_BITS: u32 = 120;

/// Exact fixed-point weight of a node at `depth` (`0` beyond the representable depth).
#[must_use]
pub(crate) fn node_weight(depth: u32) -> u128 {
    (1_u128 << WEIGHT_BITS).checked_shr(depth).unwrap_or(0)
}

/// Per-worker closed tree weight accumulated over one epoch and merged at the barrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClosedWeight(u128);

impl ClosedWeight {
    /// Records a settled node step at `depth` that left `children` open: the node's weight not
    /// handed to a child is closed. Children heavier than their parent close nothing.
    pub(crate) fn record_step(&mut self, depth: u32, children: impl IntoIterator<Item = u32>) {
        let handed = children
            .into_iter()
            .map(node_weight)
            .fold(0_u128, u128::saturating_add);
        self.0 = self
            .0
            .saturating_add(node_weight(depth).saturating_sub(handed));
    }

    /// Records an open node fathomed without being processed.
    pub(crate) fn record_fathomed(&mut self, weight: u128) {
        self.0 = self.0.saturating_add(weight);
    }
}

/// Tree progress snapshot carried on [`crate::kernel::metrics::Metrics`] (telemetry only).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeProgress {
    closed: u128,
    open: u128,
    remaining_sub_ticks: Option<u64>,
}

impl TreeProgress {
    /// Closed fraction `w` of the tree in `[0, 1]`; `0` before any tree node settles.
    #[must_use]
    pub fn fraction(&self) -> f64 {
        let total = self.closed.saturating_add(self.open);
        if total == 0 {
            return 0.0;
        }

        self.closed as f64 / total as f64
    }

    /// [`Self::fraction`] in parts per million, rounded to nearest.
    #[must_use]
    pub fn ppm(&self) -> u32 {
        (self.fraction() * 1_000_000.0).round() as u32
    }

    /// Estimated remaining tree work in sub-ticks, once progress has a measured rate.
    #[must_use]
    pub const fn remaining_work_sub_ticks(&self) -> Option<u64> {
        self.remaining_sub_ticks
    }

    /// `true` once a tree search has committed at least one barrier.
    #[must_use]
    pub const fn is_started(&self) -> bool {
        self.closed > 0 || self.open > 0
    }
}

#[derive(Clone, Copy, Debug)]
struct WorkSample {
    work: u64,
    fraction: f64,
}

/// Coordinator-side tree estimator for one search generation.
#[derive(Clone, Debug, Default)]
pub(crate) struct TreeEstimator {
    generation: u64,
    origin: Option<u64>,
    closed: u128,
    samples: VecDeque<WorkSample>,
}

impl TreeEstimator {
    /// Opens a barrier at `cumulative_sub_ticks`, restarting the estimate when the search
    /// `generation` changed since the last barrier.
    pub(crate) fn begin_barrier(&mut self, generation: u64, cumulative_sub_ticks: u64) {
        if generation != self.generation {
            *self = Self {
                generation,
                ..Self::default()
            };
        }
        if self.origin.is_none() {
            self.origin = Some(cumulative_sub_ticks);
        }
    }

    /// Merges one worker's closed weight; callers merge in canonical `WorkerId` order.
    pub(crate) fn merge_barrier_delta(&mut self, delta: ClosedWeight) {
        self.closed = self.closed.saturating_add(delta.0);
    }

    /// Closes the barrier with `open` weight still queued and returns the progress snapshot.
    pub(crate) fn end_barrier(&mut self, cumulative_sub_ticks: u64, open: u128) -> TreeProgress {
        let mut progress = TreeProgress {
            closed: self.closed,
            open,
            remaining_sub_ticks: None,
        };
        let work = cumulative_sub_ticks.saturating_sub(self.origin.unwrap_or(cumulative_sub_ticks));
        let fraction = progress.fraction();
        if self.samples.back().is_some_and(|s| s.work >= work) {
            let _ = self.samples.pop_back();
        }
        self.samples.push_back(WorkSample { work, fraction });
        let half = work / 2;
        // The window start only moves forward, so samples before it are dropped (amortized O(1)).
        while self.samples.get(1).is_some_and(|s| s.work <= half) {
            let _ = self.samples.pop_front();
        }
        progress.remaining_sub_ticks = if open == 0 {
            Some(0)
        } else {
            self.window_start(half).and_then(|(w0, f0)| {
                let dw = fraction - f0;
                let span = work.saturating_sub(w0);
                (dw > 0.0 && span > 0).then(|| ((1.0 - fraction) * span as f64 / dw) as u64)
            })
        };

        progress
    }

    /// Settles the tree of `generation` at a proof at `cumulative_sub_ticks`: the proof prunes the
    /// `open` weight still queued, so it closes; a generation that recorded nothing closes its
    /// root.
    pub(crate) fn close_by_proof(
        &mut self,
        generation: u64,
        cumulative_sub_ticks: u64,
        open: u128,
    ) -> TreeProgress {
        self.begin_barrier(generation, cumulative_sub_ticks);
        let settled = if self.closed == 0 && open == 0 {
            node_weight(0)
        } else {
            open
        };
        self.closed = self.closed.saturating_add(settled);

        self.end_barrier(cumulative_sub_ticks, 0)
    }

    /// Progress at the window start `half`, interpolated between the bracketing samples, or at
    /// the oldest sample when the window predates it. `None` without a sample before the latest.
    fn window_start(&self, half: u64) -> Option<(u64, f64)> {
        let first = self.samples.front()?;
        let next = self.samples.get(1)?;
        if first.work >= half {
            return Some((first.work, first.fraction));
        }
        let t = (half - first.work) as f64 / next.work.saturating_sub(first.work).max(1) as f64;

        Some((half, first.fraction + t * (next.fraction - first.fraction)))
    }
}

#[cfg(test)]
mod tests {
    use crate::kernel::estimate;

    /// Synthetic tree driver: a frontier of open depths, closing nodes by `fathom(depth)` and
    /// branching the rest, at one unit of work per node and a barrier every `per_barrier` nodes.
    fn run_tree(
        fathom: impl Fn(u32, u64) -> bool,
        per_barrier: usize,
    ) -> (Vec<estimate::TreeProgress>, u64) {
        let mut est = estimate::TreeEstimator::default();
        let mut open: Vec<(u32, u64)> = vec![(0, 0)];
        let mut open_weight = estimate::node_weight(0);
        let mut work = 0_u64;
        let mut snaps = Vec::new();
        while !open.is_empty() {
            est.begin_barrier(0, work);
            let mut delta = estimate::ClosedWeight::default();
            for _ in 0..per_barrier {
                let Some((depth, path)) = open.pop() else {
                    break;
                };
                open_weight -= estimate::node_weight(depth);
                work += 1;
                if fathom(depth, path) {
                    delta.record_step(depth, []);
                } else {
                    delta.record_step(depth, [depth + 1, depth + 1]);
                    open.push((depth + 1, path * 2 + 1));
                    open.push((depth + 1, path * 2));
                    open_weight += 2 * estimate::node_weight(depth + 1);
                }
            }
            est.merge_barrier_delta(delta);
            snaps.push(est.end_barrier(work, open_weight));
        }

        (snaps, work)
    }

    #[test]
    fn complete_binary_trees_close_to_exactly_one_across_depths() {
        for depth in 1..=12_u32 {
            let (snaps, work) = run_tree(|d, _| d >= depth, 3);
            let last = snaps.last().copied().unwrap_or_default();
            assert_eq!(last.closed, estimate::node_weight(0), "depth {depth}");
            assert_eq!(last.open, 0);
            assert!((last.fraction() - 1.0).abs() < f64::EPSILON);
            assert_eq!(last.ppm(), 1_000_000);
            assert_eq!(last.remaining_work_sub_ticks(), Some(0));
            assert_eq!(work, (1_u64 << (depth + 1)) - 1);
        }
    }

    type Shape = dyn Fn(u32, u64) -> bool;

    #[test]
    fn skewed_early_fathom_and_single_path_trees_conserve_weight() {
        let shapes: [(&str, Box<Shape>); 3] = [
            // Left-leaning: every right child fathoms at once, a path of length 40.
            ("single_path", Box::new(|d, p| d >= 40 || p % 2 == 1)),
            // Unbalanced: right subtrees stop 3 levels earlier than left ones.
            (
                "skewed",
                Box::new(|d, p| d >= 10 - 3 * u32::from(p % 2 == 1)),
            ),
            // Early fathom: every third node closes immediately.
            (
                "early_fathom",
                Box::new(|d, p| d >= 14 || (p + u64::from(d)) % 3 == 0),
            ),
        ];
        for (name, shape) in shapes {
            for per_barrier in [1_usize, 4, 16] {
                let (snaps, _) = run_tree(&shape, per_barrier);
                let mut prev = 0.0;
                for s in &snaps {
                    assert_eq!(s.closed + s.open, estimate::node_weight(0), "{name}");
                    assert!(s.fraction() >= prev, "{name} not monotone");
                    prev = s.fraction();
                }
                assert_eq!(
                    snaps.last().map(|s| s.closed),
                    Some(estimate::node_weight(0))
                );
            }
        }
    }

    #[test]
    fn remaining_work_tracks_a_uniform_tree() {
        // A complete tree of depth 12 closes its weight evenly over work once the leaves are
        // reached, so the half-window rate predicts the rest within a small factor.
        let (snaps, work) = run_tree(|d, _| d >= 12, 64);
        let mid = snaps.get(snaps.len() / 2).copied().unwrap_or_default();
        let done = (work as f64) * mid.fraction();
        let predicted = mid.remaining_work_sub_ticks().unwrap_or(u64::MAX) as f64;
        let actual = work as f64 - done;
        assert!(predicted > 0.5 * actual && predicted < 2.0 * actual);
    }

    #[test]
    fn depths_beyond_the_fixed_point_range_still_conserve_weight() {
        let mut delta = estimate::ClosedWeight::default();
        // A path down to depth 200: each node hands half its weight to a fathomed sibling.
        for d in 0..200_u32 {
            delta.record_step(d, [d + 1]);
        }
        delta.record_step(200, []);
        assert_eq!(delta.0, estimate::node_weight(0));
        assert_eq!(estimate::node_weight(estimate::WEIGHT_BITS), 1);
        assert_eq!(estimate::node_weight(estimate::WEIGHT_BITS + 1), 0);
        assert_eq!(estimate::node_weight(u32::MAX), 0);
    }

    #[test]
    fn merge_order_and_worker_split_do_not_change_the_estimate() {
        let steps: Vec<(u32, Vec<u32>)> = (0..64_u32)
            .map(|i| (i % 7, if i % 3 == 0 { vec![] } else { vec![i % 7 + 1] }))
            .collect();
        let mut reference = None;
        for workers in 1..=4_usize {
            let mut deltas = vec![estimate::ClosedWeight::default(); workers];
            for (i, (d, kids)) in steps.iter().enumerate() {
                if let Some(slot) = deltas.get_mut(i % workers) {
                    slot.record_step(*d, kids.iter().copied());
                }
            }
            for order in [false, true] {
                let mut est = estimate::TreeEstimator::default();
                est.begin_barrier(0, 0);
                let iter: Box<dyn Iterator<Item = &estimate::ClosedWeight>> = if order {
                    Box::new(deltas.iter().rev())
                } else {
                    Box::new(deltas.iter())
                };
                for d in iter {
                    est.merge_barrier_delta(*d);
                }
                let snap = est.end_barrier(100, estimate::node_weight(3));
                assert_eq!(*reference.get_or_insert(snap), snap);
            }
        }
    }

    #[test]
    fn a_proof_closes_every_open_node_across_tree_sizes() {
        for depth in [1_u32, 4, 10] {
            // Stop a complete tree of `depth` half way, then prove: the open weight closes.
            let (snaps, _) = run_tree(|d, _| d >= depth, 1);
            let half = snaps.len() / 2;
            let mut est = estimate::TreeEstimator::default();
            est.begin_barrier(0, 0);
            let partial = snaps.get(half).copied().unwrap_or_default();
            est.merge_barrier_delta(estimate::ClosedWeight(partial.closed));
            let before = est.end_barrier(10, partial.open);
            let proven = est.close_by_proof(0, 11, partial.open);
            assert!(
                before.fraction() < 1.0 || partial.open == 0,
                "depth {depth}"
            );
            assert_eq!(proven.closed, estimate::node_weight(0), "depth {depth}");
            assert_eq!(proven.ppm(), 1_000_000);
            assert_eq!(proven.remaining_work_sub_ticks(), Some(0));
        }
        // A restarted generation closed before any barrier settles its root.
        let mut est = estimate::TreeEstimator::default();
        est.begin_barrier(0, 0);
        est.merge_barrier_delta(estimate::ClosedWeight(estimate::node_weight(2)));
        let _ = est.end_barrier(5, estimate::node_weight(1));
        let proven = est.close_by_proof(1, 9, 0);
        assert_eq!(proven.closed, estimate::node_weight(0));
        assert_eq!(proven.ppm(), 1_000_000);
    }

    #[test]
    fn generation_change_restarts_the_estimate() {
        let mut est = estimate::TreeEstimator::default();
        est.begin_barrier(0, 10);
        est.merge_barrier_delta(estimate::ClosedWeight(estimate::node_weight(1)));
        let before = est.end_barrier(20, estimate::node_weight(1));
        assert!((before.fraction() - 0.5).abs() < f64::EPSILON);
        est.begin_barrier(1, 30);
        let after = est.end_barrier(40, estimate::node_weight(0));
        assert_eq!(after.fraction(), 0.0);
        assert_eq!(after.remaining_work_sub_ticks(), None);
    }
}
