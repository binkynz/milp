//! Online branch-and-bound tree-size estimation.
//!
//! **Tree weight.** A node at depth `d` weighs `2^-d`; the closed weight sums the weight of every
//! fathomed node and the uncovered remainder of every branched node, so it is the fraction of the
//! search space already settled (Kilby, P., Slaney, J., Thiébaux, S., & Walsh, T. (2006).
//! Estimating search tree size. AAAI). Weights are exact fixed point: a node weighs
//! `2^(WEIGHT_BITS - d)` units, so binary splits conserve weight exactly and a complete tree
//! closes to exactly the root weight. Nodes deeper than `WEIGHT_BITS` weigh zero units; their
//! branched ancestor at depth `WEIGHT_BITS` is credited in full when it splits, so the total stays
//! conserved and only resolution below `2^-120` is lost. The weight is `closed / (closed + open)`,
//! which stays in `[0, 1]` even where a node deepens without splitting (lazy re-solves).
//!
//! **Further measures** (Hendel, G., Anderson, D., Le Bodic, P., & Pfetsch, M. E. (2022).
//! Estimating the size of branch-and-bound trees. INFORMS Journal on Computing 34(2)). The sum of
//! subtree gaps `σ = Σ_open (U - z_v) / (U - z_root)` sums each open node's gap to the incumbent
//! `U`, normalised by the root gap; it ends at `0` and is defined only with an incumbent. The
//! frontier keeps the open count and a compensated sum of open lower bounds (Neumaier, A. (1974).
//! Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen. ZAMM 54(1)), so
//! pushes and pops cost `O(1)` and a new incumbent needs no pass over the frontier. The leaf
//! frequency `λ = (|F| - 1/2) / k` relates the final leaves `F` to the `k` binary-equivalent nodes
//! (a node with `c >= 2` children counts `c - 1`; unary re-solves count nothing), so `λ` ends at
//! exactly `1/2` on any tree.
//!
//! **Forecast and combination.** Each measure is forecast over tree work by double exponential
//! smoothing (`kernel::forecast`), giving its own total-work estimate. The combined estimate takes
//! the measure whose forecast was revised least while the elapsed work doubled: for an efficient
//! forecast the revisions still to come make up its error, so recent revisions measure it
//! (Nordhaus, W. D. (1987). Forecasting efficiency: concepts and applications. Review of Economics
//! and Statistics 69(4)). A stalled measure falls back to twice the elapsed work and is revised by
//! one bit per doubling. Ties go to the first in the order gap sum, tree weight, leaf frequency,
//! the paper's ranking of the individual measures. Without any forecast the remaining work is the
//! elapsed work. The reported progress is `w / (w + R)` for elapsed tree work `w` and remaining
//! work `R`; it is exactly `1` only once the frontier is empty.
//!
//! Workers record their node steps per epoch; the coordinator merges the per-worker deltas at
//! each barrier in `WorkerId` order and credits frontier nodes it prunes, so every quantity is a
//! pure function of the committed search. A proof that ends the search with nodes still open prunes
//! them all by bound, so their weight closes and final progress is exactly `1`. Estimates are
//! telemetry: no search decision reads them.

use milp_exact::number;

use crate::kernel::forecast;

/// Fixed-point exponent of the root weight: a depth-`d` node weighs `2^(WEIGHT_BITS - d)` units,
/// leaving 7 bits of headroom in `u128` for frontiers that hold several depth-0 roots.
const WEIGHT_BITS: u32 = 120;

/// Parts per million of a closed tree.
const CLOSED_PPM: u32 = 1_000_000;

/// Tree weight series: ends at `1` (Hendel et al. 2022, Table 2).
const TREE_WEIGHT: forecast::Smoothing = forecast::Smoothing {
    level: 0.65,
    trend: 0.15,
};

/// Sum of subtree gaps series: ends at `0` (Hendel et al. 2022, Table 2).
const GAP_SUM: forecast::Smoothing = forecast::Smoothing {
    level: 0.60,
    trend: 0.15,
};

/// Leaf frequency series: ends at `1/2` (Hendel et al. 2022, Table 2).
const LEAF_FREQUENCY: forecast::Smoothing = forecast::Smoothing {
    level: 0.30,
    trend: 0.33,
};

/// Exact fixed-point weight of a node at `depth` (`0` beyond the representable depth).
#[must_use]
pub(crate) fn node_weight(depth: u32) -> u128 {
    (1_u128 << WEIGHT_BITS).checked_shr(depth).unwrap_or(0)
}

/// Floating-point value of a node's lower bound for the gap sum (`None` when unbounded).
#[must_use]
pub(crate) fn bound_value(lower: Option<&number::Rational>) -> Option<f64> {
    lower.map(number::Rational::to_f64_lossy)
}

/// Per-worker tree-shape delta accumulated over one epoch and merged at the barrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TreeDelta {
    closed: u128,
    leaves: u64,
    splits: u64,
}

impl TreeDelta {
    /// Records a settled node step at `depth` that left `children` open: the node's weight not
    /// handed to a child is closed. Children heavier than their parent close nothing.
    pub(crate) fn record_step(&mut self, depth: u32, children: impl IntoIterator<Item = u32>) {
        let (handed, count) = children.into_iter().fold((0_u128, 0_u64), |(w, n), d| {
            (w.saturating_add(node_weight(d)), n.saturating_add(1))
        });
        self.closed = self
            .closed
            .saturating_add(node_weight(depth).saturating_sub(handed));
        if count == 0 {
            self.leaves = self.leaves.saturating_add(1);
        } else {
            self.splits = self.splits.saturating_add(count - 1);
        }
    }

    /// Records `count` open nodes of total `weight` fathomed without being processed.
    pub(crate) fn record_pruned(&mut self, weight: u128, count: usize) {
        self.closed = self.closed.saturating_add(weight);
        self.leaves = self
            .leaves
            .saturating_add(u64::try_from(count).unwrap_or(u64::MAX));
    }
}

/// Exact `2^(-shift)` scaling factor for `BoundSum` overflow avoidance (`shift <= 1022`).
fn pow2_neg(shift: u16) -> f64 {
    let s = u64::from(shift.min(1022));
    f64::from_bits((1023 - s) << 52)
}

/// Scales `value` up by `2^shift`.
fn scale_up(value: f64, shift: u16) -> f64 {
    let mut rem = shift;
    let mut out = value;
    while rem > 0 {
        let step = u64::from(rem.min(1023));
        out *= f64::from_bits((1023 + step) << 52);
        rem = rem.saturating_sub(1023);
    }
    out
}

/// Open-node count and compensated sum of open lower bounds, maintained in `O(1)` per change.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BoundSum {
    bounded: u64,
    unbounded: u64,
    anchor: Option<f64>,
    shift: u16,
    sum: f64,
    compensation: f64,
}

impl PartialEq for BoundSum {
    fn eq(&self, other: &Self) -> bool {
        if self.bounded != other.bounded || self.unbounded != other.unbounded {
            return false;
        }
        match (self.anchor, other.anchor) {
            (None, None) => self.sum == other.sum && self.compensation == other.compensation,
            (Some(a), Some(b)) if a == b && self.shift == other.shift => {
                self.sum == other.sum && self.compensation == other.compensation
            }
            (Some(a), Some(b)) => {
                let out_shift = if self.shift == 0 && other.shift == 0 && (a - b).is_finite() {
                    0
                } else {
                    self.shift.max(other.shift).max(1)
                };
                let s = pow2_neg(out_shift);
                let mid = 0.5 * a + 0.5 * b;
                let left = self.scaled_gap_sum(mid, out_shift, s);
                let right = other.scaled_gap_sum(mid, out_shift, s);
                left == right
            }
            _ => false,
        }
    }
}

impl BoundSum {
    /// Adds an open node with lower bound `lower`.
    pub(crate) fn insert(&mut self, lower: Option<f64>) {
        match lower.filter(|z| z.is_finite()) {
            Some(z) => {
                let _ = self.anchor.get_or_insert(z);
                self.bounded = self.bounded.saturating_add(1);
                self.add_diff(z, 1.0);
            }
            None => self.unbounded = self.unbounded.saturating_add(1),
        }
    }

    /// Removes an open node previously inserted with the same `lower`.
    pub(crate) fn remove(&mut self, lower: Option<f64>) {
        match lower.filter(|z| z.is_finite()) {
            Some(z) => {
                self.bounded = self.bounded.saturating_sub(1);
                if self.bounded == 0 {
                    self.anchor = None;
                    self.shift = 0;
                    self.sum = 0.0;
                    self.compensation = 0.0;
                } else {
                    self.add_diff(z, -1.0);
                }
            }
            None => self.unbounded = self.unbounded.saturating_sub(1),
        }
    }

    /// Number of open nodes.
    fn len(&self) -> u64 {
        self.bounded.saturating_add(self.unbounded)
    }

    /// Neumaier's compensated addition of `sign * (z - anchor)`, dynamically scaling down by
    /// powers of two whenever a span or running sum would overflow `f64::MAX`.
    fn add_diff(&mut self, z: f64, sign: f64) {
        let Some(anchor) = self.anchor else {
            return;
        };
        loop {
            let s = pow2_neg(self.shift);
            let x = sign * (z * s - anchor * s);
            if x.is_finite() {
                let t = self.sum + x;
                if t.is_finite() {
                    let c = if self.sum.abs() >= x.abs() {
                        (self.sum - t) + x
                    } else {
                        (x - t) + self.sum
                    };
                    let next_comp = self.compensation + c;
                    if next_comp.is_finite() {
                        self.sum = t;
                        self.compensation = next_comp;
                        return;
                    }
                }
            }
            if self.shift >= 1022 {
                return;
            }
            self.shift += 1;
            self.sum *= 0.5;
            self.compensation *= 0.5;
        }
    }

    /// `Σ_bounded (target - z_v) * 2^(-out_shift)` for `out_shift >= self.shift` with `s = 2^(-out_shift)`.
    fn scaled_gap_sum(&self, target: f64, out_shift: u16, s: f64) -> Option<f64> {
        let anchor = self.anchor?;
        let n = self.bounded as f64;
        let s_diff = pow2_neg(out_shift.saturating_sub(self.shift));
        let delta = target * s - anchor * s;
        let product = n * delta;
        let rounding = n.mul_add(delta, -product);
        Some((product - self.sum * s_diff) + (rounding - self.compensation * s_diff))
    }

    /// `Σ_open (incumbent - z_v)`, counting unbounded nodes at the `root` bound.
    fn gap_sum(&self, incumbent: f64, root: f64) -> f64 {
        let bounded = self
            .scaled_gap_sum(incumbent, self.shift, pow2_neg(self.shift))
            .map_or(0.0, |v| scale_up(v, self.shift));

        bounded + self.unbounded as f64 * (incumbent - root)
    }
}

/// Open frontier at a barrier, as the coordinator sees it.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FrontierView {
    /// Exact fixed-point weight of all open nodes.
    pub(crate) weight: u128,
    /// Lower bounds of all open nodes.
    pub(crate) bounds: BoundSum,
    /// Incumbent objective, when one exists.
    pub(crate) incumbent: Option<f64>,
}

impl FrontierView {
    /// Adds one open node at `depth` with lower bound `lower` held outside the frontier queue.
    pub(crate) fn insert(&mut self, depth: u32, lower: Option<f64>) {
        self.weight = self.weight.saturating_add(node_weight(depth));
        self.bounds.insert(lower);
    }
}

/// Tree progress snapshot carried on [`crate::kernel::metrics::Metrics`] (telemetry only).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeProgress {
    closed: u128,
    open: u128,
    open_nodes: u64,
    ppm: u32,
    remaining_sub_ticks: Option<u64>,
}

impl TreeProgress {
    /// Closed tree weight `Σ 2^-depth` in `[0, 1]`; `0` before any tree node settles.
    #[must_use]
    pub fn tree_weight(&self) -> f64 {
        let total = self.closed.saturating_add(self.open);
        if total == 0 {
            return 0.0;
        }

        self.closed as f64 / total as f64
    }

    /// Estimated progress `w / (w + R)` of the tree in parts per million; `1_000_000` exactly
    /// when the tree is closed. Falls back to the tree weight before any tree work is measured.
    #[must_use]
    pub const fn ppm(&self) -> u32 {
        self.ppm
    }

    /// Estimated remaining tree work in sub-ticks, once the tree has measured work.
    #[must_use]
    pub const fn remaining_work_sub_ticks(&self) -> Option<u64> {
        self.remaining_sub_ticks
    }

    /// `true` once a tree search has committed at least one barrier.
    #[must_use]
    pub const fn is_started(&self) -> bool {
        self.closed > 0 || self.open > 0 || self.open_nodes > 0 || self.ppm > 0
    }

    /// `true` once the tree has closed (`ppm == 1_000_000`).
    #[must_use]
    pub(crate) const fn is_closed(&self) -> bool {
        self.ppm == CLOSED_PPM
    }
}

/// Coordinator-side tree estimator for one search generation.
#[derive(Clone, Debug)]
pub(crate) struct TreeEstimator {
    generation: u64,
    origin: Option<u64>,
    root_bound: Option<f64>,
    delta: TreeDelta,
    weight: forecast::Series,
    gap_sum: forecast::Series,
    leaf_frequency: forecast::Series,
}

impl Default for TreeEstimator {
    fn default() -> Self {
        Self {
            generation: 0,
            origin: None,
            root_bound: None,
            delta: TreeDelta::default(),
            weight: forecast::Series::new(TREE_WEIGHT, 1.0),
            gap_sum: forecast::Series::new(GAP_SUM, 0.0),
            leaf_frequency: forecast::Series::new(LEAF_FREQUENCY, 0.5),
        }
    }
}

impl TreeEstimator {
    /// Opens a barrier at `cumulative_sub_ticks`, restarting the estimate when the search
    /// `generation` changed since the last barrier. The first known global `dual_bound` of the
    /// generation is its root bound.
    pub(crate) fn begin_barrier(
        &mut self,
        generation: u64,
        cumulative_sub_ticks: u64,
        dual_bound: Option<f64>,
    ) {
        if generation != self.generation {
            *self = Self {
                generation,
                ..Self::default()
            };
        }
        if self.origin.is_none() {
            self.origin = Some(cumulative_sub_ticks);
        }
        if self.root_bound.is_none() {
            self.root_bound = dual_bound.filter(|z| z.is_finite());
        }
    }

    /// Merges one worker's tree delta; callers merge in canonical `WorkerId` order.
    pub(crate) fn merge_barrier_delta(&mut self, delta: TreeDelta) {
        self.delta.closed = self.delta.closed.saturating_add(delta.closed);
        self.delta.leaves = self.delta.leaves.saturating_add(delta.leaves);
        self.delta.splits = self.delta.splits.saturating_add(delta.splits);
    }

    /// Closes the barrier with `frontier` still open and returns the progress snapshot.
    pub(crate) fn end_barrier(
        &mut self,
        cumulative_sub_ticks: u64,
        frontier: &FrontierView,
    ) -> TreeProgress {
        let mut progress = TreeProgress {
            closed: self.delta.closed,
            open: frontier.weight,
            open_nodes: frontier.bounds.len(),
            ppm: 0,
            remaining_sub_ticks: None,
        };
        let elapsed =
            cumulative_sub_ticks.saturating_sub(self.origin.unwrap_or(cumulative_sub_ticks));
        if elapsed > 0 {
            self.observe(elapsed, progress.tree_weight(), frontier);
        }
        if frontier.bounds.len() == 0 {
            progress.ppm = CLOSED_PPM;
            progress.remaining_sub_ticks = Some(0);
            return progress;
        }
        progress.remaining_sub_ticks = (elapsed > 0).then(|| {
            self.best_forecast().map_or(elapsed, |f| {
                (f.total - elapsed as f64).max(0.0).min(u64::MAX as f64) as u64
            })
        });
        let fraction = progress.remaining_sub_ticks.map_or_else(
            || progress.tree_weight(),
            |r| elapsed as f64 / (elapsed as f64 + r as f64),
        );
        progress.ppm = ((fraction * f64::from(CLOSED_PPM)).round() as u32).min(CLOSED_PPM - 1);

        progress
    }

    /// Settles the tree of `generation` at a proof at `cumulative_sub_ticks`: the proof prunes
    /// every node of `frontier` by bound, so its weight closes and each pruned node is a leaf; a
    /// generation that recorded nothing closes its root.
    pub(crate) fn close_by_proof(
        &mut self,
        generation: u64,
        cumulative_sub_ticks: u64,
        frontier: &FrontierView,
    ) -> TreeProgress {
        self.begin_barrier(generation, cumulative_sub_ticks, None);
        let settled = if self.delta.closed == 0 && frontier.weight == 0 {
            TreeDelta {
                closed: node_weight(0),
                leaves: frontier.bounds.len().max(1),
                splits: 0,
            }
        } else {
            TreeDelta {
                closed: frontier.weight,
                leaves: frontier.bounds.len(),
                splits: 0,
            }
        };
        self.merge_barrier_delta(settled);

        self.end_barrier(cumulative_sub_ticks, &FrontierView::default())
    }

    fn observe(&mut self, elapsed: u64, weight: f64, frontier: &FrontierView) {
        self.weight.observe(elapsed, weight);
        // Before the first leaf `λ = -1/(2k)` only counts nodes; the series starts at a leaf.
        let nodes = self.delta.leaves.saturating_add(self.delta.splits);
        if self.delta.leaves > 0 {
            let leaves = self.delta.leaves as f64;
            self.leaf_frequency
                .observe(elapsed, (leaves - 0.5) / nodes as f64);
        }
        if let (Some(incumbent), Some(root)) = (frontier.incumbent, self.root_bound) {
            let root_gap = incumbent - root;
            if root_gap.is_finite() && root_gap > 0.0 {
                let gaps = frontier.bounds.gap_sum(incumbent, root);
                if gaps.is_finite() {
                    let ratio = gaps / root_gap;
                    if ratio.is_finite() {
                        self.gap_sum.observe(elapsed, ratio.max(0.0));
                    }
                }
            }
        }
    }

    /// The trend forecast with the smallest finite revision, or the first fallback forecast when
    /// no measure has a trend; ties go to the first in the order gap sum, tree weight, leaf
    /// frequency.
    fn best_forecast(&self) -> Option<forecast::Forecast> {
        let mut best_trend: Option<forecast::Forecast> = None;
        let mut fallback: Option<forecast::Forecast> = None;
        for f in [&self.gap_sum, &self.weight, &self.leaf_frequency]
            .into_iter()
            .filter_map(forecast::Series::forecast)
            .filter(|f| f.revision.is_finite())
        {
            match f.kind {
                forecast::ForecastKind::Trend => {
                    if best_trend.is_none_or(|b| f.revision < b.revision) {
                        best_trend = Some(f);
                    }
                }
                forecast::ForecastKind::Fallback => {
                    if fallback.is_none() {
                        fallback = Some(f);
                    }
                }
            }
        }

        best_trend.or(fallback)
    }
}

#[cfg(test)]
mod tests {
    use crate::kernel::estimate;

    /// Node selection order of the synthetic driver.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Order {
        /// Depth first, left child first.
        Plunge,
        /// Smallest lower bound first, oldest first among ties.
        BestFirst,
    }

    /// Synthetic tree in the abstract branching model: a node with lower bound `z` branches into
    /// children at `z + l` and `z + r` for `(l, r) = gains(depth, path)`, closes when `z` reaches
    /// the incumbent, and becomes an integral leaf (an incumbent at `z`) at `leaf_depth`.
    /// Child bound gains `(l, r)` of a node at `(depth, path)`.
    type Gains = fn(u32, u64) -> (f64, f64);

    struct Tree {
        gains: Gains,
        leaf_depth: u32,
        incumbent: Option<f64>,
        order: Order,
    }

    #[derive(Clone, Copy)]
    struct Open {
        depth: u32,
        path: u64,
        lower: f64,
        seq: u64,
    }

    /// Runs `tree` at one unit of work per node and a barrier every `per_barrier` nodes, pruning
    /// the frontier against the incumbent at each barrier like the coordinator.
    fn run(tree: &Tree, per_barrier: usize) -> (Vec<(u64, estimate::TreeProgress)>, u64) {
        let mut est = estimate::TreeEstimator::default();
        let mut open = vec![Open {
            depth: 0,
            path: 0,
            lower: 0.0,
            seq: 0,
        }];
        let mut view = estimate::FrontierView {
            incumbent: tree.incumbent,
            ..estimate::FrontierView::default()
        };
        view.insert(0, Some(0.0));
        let mut seq = 1_u64;
        let mut work = 0_u64;
        let mut snaps = Vec::new();
        while !open.is_empty() {
            est.begin_barrier(0, work, Some(0.0));
            let mut delta = estimate::TreeDelta::default();
            for _ in 0..per_barrier {
                let pick = match tree.order {
                    Order::Plunge => open.len().checked_sub(1),
                    Order::BestFirst => open
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| {
                            a.lower.total_cmp(&b.lower).then(a.seq.cmp(&b.seq))
                        })
                        .map(|(i, _)| i),
                };
                let Some(node) = pick.map(|i| open.remove(i)) else {
                    break;
                };
                view.weight -= estimate::node_weight(node.depth);
                view.bounds.remove(Some(node.lower));
                work += 1;
                let cutoff = view.incumbent.is_some_and(|u| node.lower >= u);
                if cutoff || node.depth >= tree.leaf_depth {
                    if !cutoff {
                        let value = node.lower + 0.5;
                        view.incumbent = Some(view.incumbent.map_or(value, |u| u.min(value)));
                    }
                    delta.record_step(node.depth, []);
                    continue;
                }
                let (l, r) = (tree.gains)(node.depth, node.path);
                let d = node.depth + 1;
                delta.record_step(node.depth, [d, d]);
                for (path, lower) in [
                    (node.path * 2 + 1, node.lower + r),
                    (node.path * 2, node.lower + l),
                ] {
                    open.push(Open {
                        depth: d,
                        path,
                        lower,
                        seq,
                    });
                    seq += 1;
                    view.insert(d, Some(lower));
                }
            }
            est.merge_barrier_delta(delta);
            if let Some(u) = view.incumbent {
                let (pruned, kept): (Vec<Open>, Vec<Open>) =
                    open.iter().partition(|n| n.lower >= u);
                let mut fathomed = estimate::TreeDelta::default();
                let weight: u128 = pruned.iter().map(|n| estimate::node_weight(n.depth)).sum();
                for n in &pruned {
                    view.bounds.remove(Some(n.lower));
                }
                view.weight -= weight;
                fathomed.record_pruned(weight, pruned.len());
                est.merge_barrier_delta(fathomed);
                open = kept;
            }
            snaps.push((work, est.end_barrier(work, &view)));
        }

        (snaps, work)
    }

    /// `|log2(predicted / actual)|` total work at the first barrier past each work fraction.
    fn errors(snaps: &[(u64, estimate::TreeProgress)], total: u64, at: &[f64]) -> Vec<f64> {
        at.iter()
            .map(|p| {
                snaps
                    .iter()
                    .find(|(w, _)| *w as f64 >= p * total as f64)
                    .and_then(|(w, s)| s.remaining_work_sub_ticks().map(|r| (w + r) as f64))
                    .map_or(f64::INFINITY, |pred| (pred / total as f64).log2().abs())
            })
            .collect()
    }

    fn uniform(_: u32, _: u64) -> (f64, f64) {
        (1.0, 1.0)
    }

    fn skewed(_: u32, _: u64) -> (f64, f64) {
        (1.0, 2.0)
    }

    /// The root's left child is cut off at once; the right child keeps the root bound and roots
    /// a uniform subtree, so the tree weight sits at `1/2` until that subtree closes.
    fn plateau(depth: u32, _: u64) -> (f64, f64) {
        if depth == 0 { (1e9, 0.0) } else { (1.0, 1.0) }
    }

    #[test]
    fn complete_binary_trees_close_to_exactly_one_across_depths() {
        for depth in 1..=12_u32 {
            let tree = Tree {
                gains: uniform,
                leaf_depth: depth,
                incumbent: Some(f64::from(depth) + 0.5),
                order: Order::Plunge,
            };
            let (snaps, work) = run(&tree, 3);
            let last = snaps.last().map(|s| s.1).unwrap_or_default();
            assert_eq!(last.closed, estimate::node_weight(0), "depth {depth}");
            assert_eq!(last.open, 0);
            assert!((last.tree_weight() - 1.0).abs() < f64::EPSILON);
            assert_eq!(last.ppm(), 1_000_000);
            assert_eq!(last.remaining_work_sub_ticks(), Some(0));
            assert_eq!(work, (1_u64 << (depth + 1)) - 1);
            assert!(snaps.iter().rev().skip(1).all(|s| s.1.ppm() < 1_000_000));
        }
    }

    #[test]
    fn combined_forecast_error_falls_with_progress_across_shapes_orders_and_sizes() {
        let shapes: [(&str, Gains); 3] = [
            ("uniform", uniform),
            ("skewed", skewed),
            ("plateau", plateau),
        ];
        let at = [0.25, 0.5, 0.75];
        let mut all = [0.0_f64; 3];
        for (name, gains) in shapes {
            for order in [Order::Plunge, Order::BestFirst] {
                let mut family = [0.0_f64; 3];
                let mut worst_late = 0.0_f64;
                let ladder = [
                    (9_u32, None),
                    (11, Some(11.5)),
                    (12, None),
                    (13, Some(13.5)),
                ];
                for (leaf_depth, incumbent) in ladder {
                    for per_barrier in [1_usize, 4, 16] {
                        let tree = Tree {
                            gains,
                            leaf_depth,
                            incumbent,
                            order,
                        };
                        let (snaps, work) = run(&tree, per_barrier);
                        let e = errors(&snaps, work, &at);
                        for (sum, x) in family.iter_mut().zip(&e) {
                            *sum += x / 12.0;
                        }
                        worst_late = worst_late.max(e.get(2).copied().unwrap_or(f64::INFINITY));
                    }
                }
                let tag = format!("{name} {order:?}: mean {family:?}, worst late {worst_late}");
                let [early, _, late] = family;
                assert!(late < early, "{tag}");
                assert!(worst_late < 2.0, "{tag}");
                for (sum, x) in all.iter_mut().zip(&family) {
                    *sum += x / 6.0;
                }
            }
        }
        let [early, mid, late] = all;
        assert!(early > mid && mid > late, "{all:?}");
    }

    #[test]
    fn weight_is_conserved_and_monotone_and_leaf_frequency_counts_binary_equivalents() {
        let shapes: [Gains; 3] = [uniform, skewed, plateau];
        for gains in shapes {
            for order in [Order::Plunge, Order::BestFirst] {
                for per_barrier in [1_usize, 4, 16] {
                    let tree = Tree {
                        gains,
                        leaf_depth: 10,
                        incumbent: None,
                        order,
                    };
                    let (snaps, _) = run(&tree, per_barrier);
                    let mut prev = 0.0;
                    for (_, s) in &snaps {
                        assert_eq!(s.closed + s.open, estimate::node_weight(0));
                        assert!(s.tree_weight() >= prev);
                        prev = s.tree_weight();
                    }
                    assert_eq!(snaps.last().map(|s| s.1.ppm()), Some(1_000_000));
                }
            }
        }
        let mut est = estimate::TreeEstimator::default();
        let mut delta = estimate::TreeDelta::default();
        // The root splits three ways: one child re-solves unary and closes, one closes, one is
        // pruned. Three leaves over two binary-equivalent splits put `λ` at exactly 1/2.
        delta.record_step(0, [1, 1, 1]);
        delta.record_step(1, [2]);
        delta.record_step(2, []);
        delta.record_step(1, []);
        delta.record_pruned(estimate::node_weight(1), 1);
        est.merge_barrier_delta(delta);
        assert_eq!((est.delta.leaves, est.delta.splits), (3, 2));
        let nodes = (est.delta.leaves + est.delta.splits) as f64;
        assert!(((est.delta.leaves as f64 - 0.5) / nodes - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn gap_sum_follows_pushes_pops_and_incumbent_changes_in_constant_time() {
        for n in [1_u32, 10, 1000] {
            let mut bounds = estimate::BoundSum::default();
            let big = 1e9;
            for i in 0..n {
                bounds.insert(Some(big + f64::from(i % 7)));
            }
            bounds.insert(None);
            // Each bounded node is `U - z` from the incumbent, the unbounded one the root gap.
            let expect =
                |u: f64| (0..n).map(|i| u - big - f64::from(i % 7)).sum::<f64>() + (u - big);
            for u in [big + 10.0, big + 7.5] {
                let got = bounds.gap_sum(u, big);
                assert!((got - expect(u)).abs() < 1e-6 * f64::from(n), "{n} {got}");
            }
            for i in 0..n {
                bounds.remove(Some(big + f64::from(i % 7)));
            }
            assert_eq!(bounds.gap_sum(big + 10.0, big), 10.0);
            bounds.remove(None);
            assert_eq!(bounds, estimate::BoundSum::default());
        }
    }

    #[test]
    fn depths_beyond_the_fixed_point_range_still_conserve_weight() {
        let mut delta = estimate::TreeDelta::default();
        // A path down to depth 200: each node hands half its weight to a fathomed sibling.
        for d in 0..200_u32 {
            delta.record_step(d, [d + 1]);
        }
        delta.record_step(200, []);
        assert_eq!(delta.closed, estimate::node_weight(0));
        assert_eq!(estimate::node_weight(estimate::WEIGHT_BITS), 1);
        assert_eq!(estimate::node_weight(estimate::WEIGHT_BITS + 1), 0);
        assert_eq!(estimate::node_weight(u32::MAX), 0);
    }

    #[test]
    fn merge_order_and_worker_split_do_not_change_the_estimate() {
        let steps: Vec<(u32, Vec<u32>)> = (0..64_u32)
            .map(|i| {
                let kids = if i % 3 == 0 {
                    vec![]
                } else {
                    vec![i % 7 + 1, i % 7 + 1]
                };
                (i % 7, kids)
            })
            .collect();
        let mut view = estimate::FrontierView {
            incumbent: Some(5.0),
            ..estimate::FrontierView::default()
        };
        view.insert(3, Some(1.0));
        view.insert(4, None);
        let mut reference = None;
        for workers in 1..=4_usize {
            let mut deltas = vec![estimate::TreeDelta::default(); workers];
            for (i, (d, kids)) in steps.iter().enumerate() {
                if let Some(slot) = deltas.get_mut(i % workers) {
                    slot.record_step(*d, kids.iter().copied());
                }
            }
            for reversed in [false, true] {
                let mut est = estimate::TreeEstimator::default();
                let mut snaps = Vec::new();
                for barrier in 1..=3_u64 {
                    est.begin_barrier(0, barrier * 100, Some(0.0));
                    let iter: Box<dyn Iterator<Item = &estimate::TreeDelta>> = if reversed {
                        Box::new(deltas.iter().rev())
                    } else {
                        Box::new(deltas.iter())
                    };
                    for d in iter {
                        est.merge_barrier_delta(*d);
                    }
                    snaps.push(est.end_barrier(barrier * 100 + 50, &view));
                }
                assert_eq!(*reference.get_or_insert(snaps.clone()), snaps);
            }
        }
    }

    #[test]
    fn a_proof_closes_every_open_node_across_tree_sizes() {
        for depth in [1_u32, 4, 10] {
            // Plunge to `depth`, leaving one sibling open per level, then prove: they all close.
            let mut est = estimate::TreeEstimator::default();
            est.begin_barrier(0, 0, Some(0.0));
            let mut delta = estimate::TreeDelta::default();
            let mut frontier = estimate::FrontierView {
                incumbent: Some(2.0),
                ..estimate::FrontierView::default()
            };
            for d in 0..depth {
                delta.record_step(d, [d + 1, d + 1]);
                frontier.insert(d + 1, Some(1.0));
            }
            delta.record_step(depth, std::iter::empty());
            est.merge_barrier_delta(delta);
            let before = est.end_barrier(10, &frontier);
            assert!(before.ppm() < 1_000_000, "depth {depth}");
            let proven = est.close_by_proof(0, 11, &frontier);
            assert_eq!(proven.closed, estimate::node_weight(0), "depth {depth}");
            assert_eq!(proven.ppm(), 1_000_000);
            assert_eq!(proven.remaining_work_sub_ticks(), Some(0));
        }
        // A restarted generation closed before any barrier settles its root.
        let mut est = estimate::TreeEstimator::default();
        est.begin_barrier(0, 0, None);
        let mut delta = estimate::TreeDelta::default();
        delta.record_step(1, [2]);
        est.merge_barrier_delta(delta);
        let mut open = estimate::FrontierView::default();
        open.insert(1, None);
        let _ = est.end_barrier(5, &open);
        let proven = est.close_by_proof(1, 9, &estimate::FrontierView::default());
        assert_eq!(proven.closed, estimate::node_weight(0));
        assert_eq!(proven.ppm(), 1_000_000);
    }

    #[test]
    fn generation_change_restarts_the_estimate() {
        let mut est = estimate::TreeEstimator::default();
        let mut view = estimate::FrontierView::default();
        view.insert(1, Some(0.0));
        est.begin_barrier(0, 10, Some(0.0));
        let mut delta = estimate::TreeDelta::default();
        delta.record_pruned(estimate::node_weight(1), 1);
        est.merge_barrier_delta(delta);
        let before = est.end_barrier(20, &view);
        assert!((before.tree_weight() - 0.5).abs() < f64::EPSILON);
        // One observation: no forecast yet, so the remaining work is the elapsed work.
        assert_eq!(before.remaining_work_sub_ticks(), Some(10));
        assert_eq!(before.ppm(), 500_000);
        est.begin_barrier(1, 30, None);
        let mut fresh = estimate::FrontierView::default();
        fresh.insert(0, None);
        let after = est.end_barrier(30, &fresh);
        assert_eq!(after.tree_weight(), 0.0);
        assert_eq!(after.remaining_work_sub_ticks(), None);
        assert_eq!(after.ppm(), 0);
    }

    #[test]
    fn open_frontier_beyond_weight_bits_stays_open_across_depths() {
        for depth in [121_u32, 125, 160, 200] {
            let mut est = estimate::TreeEstimator::default();
            est.begin_barrier(0, 100, Some(0.0));
            let mut view = estimate::FrontierView {
                incumbent: Some(10.0),
                ..estimate::FrontierView::default()
            };
            view.insert(depth, Some(2.0));
            assert_eq!(view.weight, 0, "depth={depth}");
            let snap = est.end_barrier(200, &view);
            assert!(snap.is_started(), "depth={depth}");
            assert!(snap.ppm() < 1_000_000, "depth={depth}: {snap:?}");
            assert!(
                snap.remaining_work_sub_ticks().is_some(),
                "depth={depth}: {snap:?}"
            );

            let closed = est.close_by_proof(0, 250, &view);
            assert_eq!(closed.ppm(), 1_000_000, "depth={depth}");
            assert_eq!(closed.remaining_work_sub_ticks(), Some(0), "depth={depth}");
        }
    }

    #[test]
    fn bound_sum_preserves_unit_gap_across_large_offset_scales() {
        for scale in [1e9_f64, 1e12, 1e15] {
            for n in [1_u32, 16, 256] {
                let mut bounds = estimate::BoundSum::default();
                let mut exact_sum = 0.0_f64;
                for i in 0..n {
                    let offset = f64::from(i % 4) * 0.25;
                    bounds.insert(Some(scale + offset));
                    exact_sum += 1.0 - offset;
                }
                let got = bounds.gap_sum(scale + 1.0, scale);
                assert!(
                    (got - exact_sum).abs() < 1e-6 * f64::from(n),
                    "scale={scale} n={n}: got {got}, expected {exact_sum}"
                );
            }
        }
    }

    #[test]
    fn non_finite_gap_sum_never_becomes_zero() {
        let mut est = estimate::TreeEstimator::default();
        est.begin_barrier(0, 0, Some(-f64::MAX));
        let mut view = estimate::FrontierView {
            incumbent: Some(f64::MAX),
            ..estimate::FrontierView::default()
        };
        view.insert(1, Some(0.0));
        let _ = est.end_barrier(100, &view);
        let _ = est.end_barrier(200, &view);
        assert!(est.gap_sum.forecast().is_none());
    }

    #[test]
    fn trend_forecast_beats_fallback_immediately_after_late_series_starts() {
        let mut est = estimate::TreeEstimator::default();
        est.begin_barrier(0, 0, Some(0.0));
        let mut delta = estimate::TreeDelta::default();
        delta.record_step(0, [1, 1]);
        delta.record_step(1, []);
        est.merge_barrier_delta(delta);

        // Stalled weight series from 1M..5M sub-ticks sits on Fallback (`revision = 1.0`).
        let mut view = estimate::FrontierView::default();
        view.insert(1, Some(0.0));
        for w in [1_000_000_u64, 3_000_000, 5_000_000] {
            let _ = est.end_barrier(w, &view);
        }
        assert_eq!(
            est.weight.forecast().map(|f| f.kind),
            Some(crate::kernel::forecast::ForecastKind::Fallback)
        );

        // Incumbent arrives late at 5M; gap_sum starts over a small span (high early revision),
        // yet its Trend forecast must still beat weight's Fallback.
        view.incumbent = Some(10.0);
        let _ = est.end_barrier(5_000_000, &view);
        view.bounds.remove(Some(0.0));
        view.bounds.insert(Some(2.0));
        let _ = est.end_barrier(5_100_000, &view);
        view.bounds.remove(Some(2.0));
        view.bounds.insert(Some(4.5));
        let _ = est.end_barrier(5_200_000, &view);

        let chosen = est.best_forecast().expect("chosen forecast");
        assert_eq!(chosen.kind, crate::kernel::forecast::ForecastKind::Trend);
    }

    #[test]
    fn bound_sum_recovers_cleanly_after_extreme_span_insertion_and_removal() {
        let mut bounds = estimate::BoundSum::default();
        bounds.insert(Some(-f64::MAX));
        bounds.insert(Some(f64::MAX));
        assert_eq!(bounds, bounds, "BoundSum must stay reflexive without NaN");
        bounds.remove(Some(f64::MAX));
        assert_eq!(bounds, bounds, "BoundSum must not remain poisoned");
        let got = bounds.gap_sum(0.0, 0.0);
        assert!(got.is_finite(), "got={got}");
        assert!((got - f64::MAX).abs() <= f64::MAX * 1e-12, "got={got}");

        let mut other = estimate::BoundSum::default();
        other.insert(Some(-f64::MAX));
        assert_eq!(bounds, other);
        assert_eq!(other, bounds);
    }
}
