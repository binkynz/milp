//! Per-node strong-branching probe cache keyed by `(generation, node_id, column)` and
//! LP-change stamps.
//!
//! When a search node re-enters branching selection after forced-fixing resolves or cut rounds
//! without overtaking cached child bounds or changing the active cutoff, already-probed candidates
//! retain their dual bounds and gains so duplicate strong-branching LP solves are avoided.
//! Cache capacity is bounded smoothly via deterministic single-entry least-recently-used eviction
//! ordered by `(last_access_seq, node_key, col)`.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::problem::column;
use milp_core::space::node as space_node;
use milp_exact::number;

use crate::branch::{probe, state};

const CACHE_MAX_ENTRIES: usize = 4_096;
const MAX_REFINED_OBJ_DRIFT: f64 = 0.25;

/// Canonical node identifier pairing search generation and [`space_node::NodeId`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeKey {
    /// Search restart/epoch generation owning the node.
    pub generation: u64,
    /// Deterministic tree node identifier within the generation.
    pub node_id: space_node::NodeId,
}

impl NodeKey {
    /// Constructs a canonical [`NodeKey`].
    #[must_use]
    pub const fn new(generation: u64, node_id: space_node::NodeId) -> Self {
        Self {
            generation,
            node_id,
        }
    }
}

/// Deterministic relaxation state snapshot recorded when a strong-branching probe ran.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LpChangeStamp {
    /// Active dynamic cutting-plane count on the relaxation session.
    pub dynamic_cut_count: usize,
    /// Reversible branch-trail entry length at probe time.
    pub trail_len: usize,
    /// Active integer LP cutoff bound at probe time, if an incumbent was available.
    pub cutoff: Option<i64>,
    /// Parent relaxation resolve pass index (`0` initial, `>= 1` after local fixings).
    pub resolve_pass: usize,
}

impl LpChangeStamp {
    /// Constructs an [`LpChangeStamp`] from relaxation counters.
    #[must_use]
    pub const fn new(
        dynamic_cut_count: usize,
        trail_len: usize,
        cutoff: Option<i64>,
        resolve_pass: usize,
    ) -> Self {
        Self {
            dynamic_cut_count,
            trail_len,
            cutoff,
            resolve_pass,
        }
    }
}

/// Cached outcome summary for a single strong-branching probe arm (`Down` or `Up`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum CachedArmOutcome {
    /// Probe solved to optimality within pivot and work budgets.
    Optimal {
        /// Approximate child LP objective (`f64`, steering only).
        objective_approx: f64,
        /// Conservative exact rational dual lower bound, if computed.
        safe_bound: Option<number::Rational>,
        /// Non-negative gain above parent objective at probe time.
        gain: f64,
    },
    /// Probe arm fathomed by infeasibility or objective cutoff.
    Fathomed {
        /// Verified safe lower bound proving cutoff, when available.
        safe_bound: Option<number::Rational>,
    },
    /// Probe hit pivot or work limit before settling.
    Unsolved {
        /// Partial conservative lower bound, if available.
        partial_bound: Option<number::Rational>,
    },
}

impl CachedArmOutcome {
    /// Converts a live [`probe::ProbeArmOutcome`] into a cacheable summary.
    #[must_use]
    pub fn from_probe_arm(arm: &probe::ProbeArmOutcome) -> Self {
        match arm {
            probe::ProbeArmOutcome::Optimal {
                objective_approx,
                safe_bound,
                gain,
            } => Self::Optimal {
                objective_approx: *objective_approx,
                safe_bound: safe_bound.clone(),
                gain: *gain,
            },
            probe::ProbeArmOutcome::Infeasible { exact_bounds_only } => {
                if *exact_bounds_only {
                    Self::Fathomed { safe_bound: None }
                } else {
                    Self::Unsolved {
                        partial_bound: None,
                    }
                }
            }
            probe::ProbeArmOutcome::Cutoff { safe_bound } => Self::Fathomed {
                safe_bound: Some(safe_bound.clone()),
            },
            probe::ProbeArmOutcome::Unsolved { partial_bound } => Self::Unsolved {
                partial_bound: partial_bound.clone(),
            },
        }
    }

    /// Returns `true` when this arm proved infeasibility or objective cutoff.
    #[must_use]
    pub const fn is_fathomed(&self) -> bool {
        matches!(self, Self::Fathomed { .. })
    }

    /// Returns `true` when this arm proved infeasibility solely from exact bounds.
    #[must_use]
    pub const fn is_exact_infeasible(&self) -> bool {
        matches!(self, Self::Fathomed { safe_bound: None })
    }

    /// Returns the raw (unshifted) exact rational bound carried by this arm, if any.
    #[must_use]
    pub(crate) fn raw_safe_bound(&self) -> Option<&number::Rational> {
        match self {
            Self::Optimal { safe_bound, .. } => safe_bound.as_ref(),
            Self::Fathomed { safe_bound } => safe_bound.as_ref(),
            Self::Unsolved { partial_bound } => partial_bound.as_ref(),
        }
    }

    /// Converts any stored rational safe bound into model objective space using `objective`
    /// and `obj_offset`, returning `None` when the arm produced no exact rational bound.
    #[must_use]
    pub fn model_bound_opt(
        &self,
        objective: Option<&state::ObjectiveState>,
        obj_offset: i128,
    ) -> Option<number::Rational> {
        let raw_sb = self.raw_safe_bound()?;
        Some(match objective {
            Some(obj) => obj.snap_rational_to_lattice(raw_sb),
            None => raw_sb.clone() + number::Rational::from(obj_offset),
        })
    }

    /// Converts any stored rational safe bound into model objective space using `objective`
    /// and `obj_offset`.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    #[must_use]
    pub fn model_bound_estimate(
        &self,
        objective: Option<&state::ObjectiveState>,
        obj_offset: i128,
    ) -> number::Rational {
        self.model_bound_opt(objective, obj_offset)
            .unwrap_or_else(number::Rational::zero)
    }
}

/// Cached two-arm strong-branching probe entry for one `(NodeKey, column::Id)`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct CachedProbeEntry {
    /// Down-branch upper bound (`x <= floor_val`).
    pub floor_val: i64,
    /// Up-branch lower bound (`x >= ceil_val`).
    pub ceil_val: i64,
    /// Approximate parent relaxation objective when the probe ran.
    pub parent_obj: f64,
    /// Non-negative downward objective gain recorded at probe time.
    pub down_gain: f64,
    /// Non-negative upward objective gain recorded at probe time.
    pub up_gain: f64,
    /// Cached downward arm summary and bound.
    pub down: CachedArmOutcome,
    /// Cached upward arm summary and bound.
    pub up: CachedArmOutcome,
    /// Relaxation stamp when the probe ran.
    pub probe_stamp: LpChangeStamp,
    /// Monotonic deterministic access counter used for LRU eviction.
    pub last_access_seq: u64,
}

impl CachedProbeEntry {
    /// Builds a [`CachedProbeEntry`] from a completed [`probe::StrongProbeOutcome`].
    #[must_use]
    pub fn from_outcome(
        outcome: &probe::StrongProbeOutcome,
        parent_obj: f64,
        probe_stamp: LpChangeStamp,
    ) -> Self {
        let down = CachedArmOutcome::from_probe_arm(&outcome.down);
        let up = CachedArmOutcome::from_probe_arm(&outcome.up);
        let down_gain = arm_recorded_gain(&down, parent_obj);
        let up_gain = arm_recorded_gain(&up, parent_obj);

        Self {
            floor_val: outcome.floor_val,
            ceil_val: outcome.ceil_val,
            parent_obj,
            down_gain,
            up_gain,
            down,
            up,
            probe_stamp,
            last_access_seq: 0,
        }
    }
}

/// Classification of a [`NodeProbeCache::lookup`] match.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CacheLookupKind {
    /// Identical relaxation stamp: LP state has not changed since probing.
    ExactStamp,
    /// Same node, cutoff, and split interval after a cut round or local fixing tightened the LP.
    NodeLocalRefined,
}

/// Lookup parameters passed to [`NodeProbeCache::lookup`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CacheLookupRequest {
    /// Target node generation and identifier.
    pub node_key: NodeKey,
    /// Candidate column identifier.
    pub col: column::Id,
    /// Current down-branch split bound (`x <= floor_val`).
    pub floor_val: i64,
    /// Current up-branch split bound (`x >= ceil_val`).
    pub ceil_val: i64,
    /// Current node approximate LP objective.
    pub parent_obj: f64,
    /// Current relaxation state stamp.
    pub lp_stamp: LpChangeStamp,
}

impl CacheLookupRequest {
    /// Constructs a [`CacheLookupRequest`].
    #[must_use]
    pub const fn new(
        node_key: NodeKey,
        col: column::Id,
        floor_val: i64,
        ceil_val: i64,
        parent_obj: f64,
        lp_stamp: LpChangeStamp,
    ) -> Self {
        Self {
            node_key,
            col,
            floor_val,
            ceil_val,
            parent_obj,
            lp_stamp,
        }
    }
}

/// Successful probe hit returned by [`NodeProbeCache::lookup`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct CachedProbeHit {
    /// Whether the relaxation stamp matched identically or came from an earlier pass on the same node.
    pub kind: CacheLookupKind,
    /// Downward objective gain adjusted to `parent_obj` when refined.
    pub down_gain: f64,
    /// Upward objective gain adjusted to `parent_obj` when refined.
    pub up_gain: f64,
    /// Cached downward arm outcome and bound.
    pub down: CachedArmOutcome,
    /// Cached upward arm outcome and bound.
    pub up: CachedArmOutcome,
    /// Down-branch split upper bound.
    pub floor_val: i64,
    /// Up-branch split lower bound.
    pub ceil_val: i64,
    /// Stamp captured when the probe ran.
    pub probe_stamp: LpChangeStamp,
}

/// Deterministic hit/miss/eviction counters exposed by [`NodeProbeCache`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NodeProbeCacheStats {
    /// Exact-stamp cache hits.
    pub hits_exact: u64,
    /// Node-local refined cache hits when cuts, trail bounds, and cutoff are unchanged.
    pub hits_refined: u64,
    /// Cache misses (absent, split mismatch, cutoff/cut/trail change, or stale drift).
    pub misses: u64,
    /// Single-entry LRU evictions performed at capacity.
    pub evictions: u64,
}

/// Bounded per-node strong-branching probe cache using deterministic `BTreeMap` indexing and
/// single-entry least-recently-used eviction.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct NodeProbeCache {
    max_entries: usize,
    entries: BTreeMap<(NodeKey, column::Id), CachedProbeEntry>,
    lru_order: BTreeSet<(u64, NodeKey, column::Id)>,
    access_seq: u64,
    stats: NodeProbeCacheStats,
}

impl Default for NodeProbeCache {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl NodeProbeCache {
    /// Creates an empty cache with default capacity and drift bounds.
    #[must_use]
    pub fn with_defaults() -> Self {
        Self {
            max_entries: CACHE_MAX_ENTRIES,
            entries: BTreeMap::new(),
            lru_order: BTreeSet::new(),
            access_seq: 0,
            stats: NodeProbeCacheStats::default(),
        }
    }

    /// Number of cached `(NodeKey, column::Id)` probe records.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when zero entries are cached.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Cumulative deterministic cache telemetry.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    #[must_use]
    pub const fn stats(&self) -> NodeProbeCacheStats {
        self.stats
    }

    /// Inserts or updates a probe record for `(node_key, col)`, evicting only the single oldest
    /// LRU entry if capacity is exceeded.
    pub fn insert(&mut self, node_key: NodeKey, col: column::Id, mut entry: CachedProbeEntry) {
        let seq = self.next_seq();
        if let Some(prev) = self.entries.get(&(node_key, col)) {
            self.lru_order
                .remove(&(prev.last_access_seq, node_key, col));
        }
        entry.last_access_seq = seq;
        self.lru_order.insert((seq, node_key, col));
        self.entries.insert((node_key, col), entry);
        self.evict_excess_lru();
    }

    /// Looks up a cached probe for `req`, distinguishing exact-stamp hits from valid node-local
    /// refined hits across cut rounds or local fixings without stale cutoff/bound drift.
    pub fn lookup(&mut self, req: CacheLookupRequest) -> Option<CachedProbeHit> {
        let key = (req.node_key, req.col);
        let Some(entry) = self.entries.get(&key).cloned() else {
            self.stats.misses = self.stats.misses.saturating_add(1);
            return None;
        };
        if entry.floor_val != req.floor_val || entry.ceil_val != req.ceil_val {
            self.stats.misses = self.stats.misses.saturating_add(1);
            return None;
        }

        let (kind, down_gain, up_gain) = if entry.probe_stamp == req.lp_stamp {
            (CacheLookupKind::ExactStamp, entry.down_gain, entry.up_gain)
        } else if can_reuse_refined(&entry, req) {
            let d_gain = refined_arm_gain(&entry.down, entry.down_gain, req.parent_obj);
            let u_gain = refined_arm_gain(&entry.up, entry.up_gain, req.parent_obj);
            (CacheLookupKind::NodeLocalRefined, d_gain, u_gain)
        } else {
            self.stats.misses = self.stats.misses.saturating_add(1);
            return None;
        };

        self.touch_lru(key, entry.last_access_seq);
        match kind {
            CacheLookupKind::ExactStamp => {
                self.stats.hits_exact = self.stats.hits_exact.saturating_add(1);
            }
            CacheLookupKind::NodeLocalRefined => {
                self.stats.hits_refined = self.stats.hits_refined.saturating_add(1);
            }
        }

        Some(CachedProbeHit {
            kind,
            down_gain,
            up_gain,
            down: entry.down,
            up: entry.up,
            floor_val: entry.floor_val,
            ceil_val: entry.ceil_val,
            probe_stamp: entry.probe_stamp,
        })
    }

    /// Reads optional conservative cached child dual bounds for `(node_key, col)` matching
    /// `(floor_val, ceil_val)` without mutating LRU state or conflating absent proofs with zero.
    #[must_use]
    pub(crate) fn peek_child_bounds_opt(
        &self,
        node_key: NodeKey,
        col: column::Id,
        floor_val: i64,
        ceil_val: i64,
        objective: Option<&state::ObjectiveState>,
        obj_offset: i128,
    ) -> Option<(Option<number::Rational>, Option<number::Rational>)> {
        let entry = self.entries.get(&(node_key, col))?;
        if entry.floor_val != floor_val || entry.ceil_val != ceil_val {
            return None;
        }
        let down_est = entry.down.model_bound_opt(objective, obj_offset);
        let up_est = entry.up.model_bound_opt(objective, obj_offset);

        Some((down_est, up_est))
    }

    /// Reads conservative cached child dual bounds for `(node_key, col)` matching `(floor_val, ceil_val)`
    /// without mutating LRU state or requiring an exact LP-stamp match.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    #[must_use]
    pub fn peek_child_bounds(
        &self,
        node_key: NodeKey,
        col: column::Id,
        floor_val: i64,
        ceil_val: i64,
        objective: Option<&state::ObjectiveState>,
        obj_offset: i128,
    ) -> Option<(number::Rational, number::Rational)> {
        let (down_opt, up_opt) =
            self.peek_child_bounds_opt(node_key, col, floor_val, ceil_val, objective, obj_offset)?;

        Some((
            down_opt.unwrap_or_else(number::Rational::zero),
            up_opt.unwrap_or_else(number::Rational::zero),
        ))
    }

    /// Evicts all entries belonging to `node_key`.
    pub fn evict_node(&mut self, node_key: NodeKey) {
        let cols: Vec<(u64, column::Id)> = self
            .entries
            .range((node_key, column::Id::new(0))..=(node_key, column::Id::new(u32::MAX)))
            .map(|(&(_, col), entry)| (entry.last_access_seq, col))
            .collect();
        for (seq, col) in cols {
            self.entries.remove(&(node_key, col));
            self.lru_order.remove(&(seq, node_key, col));
        }
    }

    /// Evicts all entries whose generation strictly precedes `min_generation` via bounded
    /// `BTreeMap::range` traversal (`O(1)` when no stale generations exist).
    pub fn evict_generations_before(&mut self, min_generation: u64) {
        if min_generation == 0 || self.entries.is_empty() {
            return;
        }
        let upper_bound = (
            NodeKey::new(min_generation, space_node::NodeId::new(0, 0)),
            column::Id::new(0),
        );
        let stale: Vec<(u64, NodeKey, column::Id)> = self
            .entries
            .range(..upper_bound)
            .map(|(&(nk, col), entry)| (entry.last_access_seq, nk, col))
            .collect();
        for (seq, nk, col) in stale {
            self.entries.remove(&(nk, col));
            self.lru_order.remove(&(seq, nk, col));
        }
    }

    fn next_seq(&mut self) -> u64 {
        self.access_seq = self.access_seq.saturating_add(1);
        self.access_seq
    }

    fn touch_lru(&mut self, key: (NodeKey, column::Id), prev_seq: u64) {
        let next_seq = self.next_seq();
        self.lru_order.remove(&(prev_seq, key.0, key.1));
        self.lru_order.insert((next_seq, key.0, key.1));
        if let Some(slot) = self.entries.get_mut(&key) {
            slot.last_access_seq = next_seq;
        }
    }

    fn evict_excess_lru(&mut self) {
        while self.entries.len() > self.max_entries {
            let Some((_, nk, col)) = self.lru_order.pop_first() else {
                break;
            };
            if self.entries.remove(&(nk, col)).is_some() {
                self.stats.evictions = self.stats.evictions.saturating_add(1);
            }
        }
    }
}

fn can_reuse_refined(entry: &CachedProbeEntry, req: CacheLookupRequest) -> bool {
    // New cuts, trail tightenings, or cutoff updates can make an Optimal arm infeasible or shift
    // degenerate bounds without moving `parent_obj`; miss cleanly so the LP is re-probed.
    if req.lp_stamp.cutoff != entry.probe_stamp.cutoff
        || req.lp_stamp.dynamic_cut_count != entry.probe_stamp.dynamic_cut_count
        || req.lp_stamp.trail_len != entry.probe_stamp.trail_len
    {
        return false;
    }
    if matches!(entry.down, CachedArmOutcome::Unsolved { .. })
        || matches!(entry.up, CachedArmOutcome::Unsolved { .. })
    {
        return false;
    }
    if !entry.parent_obj.is_finite() || !req.parent_obj.is_finite() {
        return false;
    }
    if !arm_still_above_parent(&entry.down, req.parent_obj)
        || !arm_still_above_parent(&entry.up, req.parent_obj)
    {
        return false;
    }
    let scale = entry.parent_obj.abs().max(1.0);
    let abs_diff = (req.parent_obj - entry.parent_obj).abs();
    if abs_diff > MAX_REFINED_OBJ_DRIFT * scale {
        return false;
    }
    let rise = (req.parent_obj - entry.parent_obj).max(0.0);
    let min_pos_gain = match (entry.down_gain > 0.0, entry.up_gain > 0.0) {
        (true, true) => Some(entry.down_gain.min(entry.up_gain)),
        (true, false) => Some(entry.down_gain),
        (false, true) => Some(entry.up_gain),
        (false, false) => None,
    };
    min_pos_gain.is_none_or(|g| rise <= MAX_REFINED_OBJ_DRIFT * g)
}

fn arm_still_above_parent(arm: &CachedArmOutcome, new_parent_obj: f64) -> bool {
    match arm {
        CachedArmOutcome::Optimal {
            objective_approx, ..
        } => objective_approx.is_finite() && *objective_approx >= new_parent_obj - 1e-9,
        CachedArmOutcome::Fathomed { .. } => true,
        CachedArmOutcome::Unsolved { .. } => false,
    }
}

fn arm_recorded_gain(arm: &CachedArmOutcome, parent_obj: f64) -> f64 {
    match arm {
        CachedArmOutcome::Optimal {
            objective_approx,
            gain,
            ..
        } => {
            if objective_approx.is_finite() && parent_obj.is_finite() {
                (*objective_approx - parent_obj).max(0.0)
            } else if gain.is_finite() && *gain >= 0.0 {
                *gain
            } else {
                0.0
            }
        }
        CachedArmOutcome::Fathomed { .. } | CachedArmOutcome::Unsolved { .. } => 0.0,
    }
}

fn refined_arm_gain(arm: &CachedArmOutcome, recorded_gain: f64, new_parent: f64) -> f64 {
    match arm {
        CachedArmOutcome::Optimal {
            objective_approx, ..
        } => {
            if objective_approx.is_finite() && new_parent.is_finite() {
                (*objective_approx - new_parent).max(0.0)
            } else if recorded_gain.is_finite() && recorded_gain >= 0.0 {
                recorded_gain
            } else {
                0.0
            }
        }
        CachedArmOutcome::Fathomed { .. } | CachedArmOutcome::Unsolved { .. } => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::column;
    use milp_core::space::node as space_node;
    use milp_exact::number;

    use crate::branch::{probe, strong_cache};

    fn make_entry(
        parent_obj: f64,
        down_obj: f64,
        up_obj: f64,
        stamp: strong_cache::LpChangeStamp,
    ) -> strong_cache::CachedProbeEntry {
        strong_cache::CachedProbeEntry {
            floor_val: 0,
            ceil_val: 1,
            parent_obj,
            down_gain: (down_obj - parent_obj).max(0.0),
            up_gain: (up_obj - parent_obj).max(0.0),
            down: strong_cache::CachedArmOutcome::Optimal {
                objective_approx: down_obj,
                safe_bound: Some(number::Rational::from(12_i64)),
                gain: (down_obj - parent_obj).max(0.0),
            },
            up: strong_cache::CachedArmOutcome::Optimal {
                objective_approx: up_obj,
                safe_bound: Some(number::Rational::from(15_i64)),
                gain: (up_obj - parent_obj).max(0.0),
            },
            probe_stamp: stamp,
            last_access_seq: 0,
        }
    }

    #[test]
    fn exact_and_refined_hits_invalidate_on_cutoff_change_and_parent_overtake() {
        let mut cache = strong_cache::NodeProbeCache::with_defaults();
        let node = strong_cache::NodeKey::new(2, space_node::NodeId::new(1, 7));
        let c0 = column::Id::new(0);
        let stamp0 = strong_cache::LpChangeStamp::new(0, 4, None, 0);
        cache.insert(node, c0, make_entry(10.0, 12.0, 15.0, stamp0));

        let hit_exact = cache
            .lookup(strong_cache::CacheLookupRequest::new(
                node, c0, 0, 1, 10.0, stamp0,
            ))
            .unwrap();
        assert_eq!(hit_exact.kind, strong_cache::CacheLookupKind::ExactStamp);
        assert!((hit_exact.down_gain - 2.0).abs() < 1e-12);

        // Mild parent rise within the same cut/trail state (`resolve_pass: 0 -> 1`) reuses refined gains.
        let stamp_pass1 = strong_cache::LpChangeStamp::new(0, 4, None, 1);
        let hit_refined = cache
            .lookup(strong_cache::CacheLookupRequest::new(
                node,
                c0,
                0,
                1,
                10.2,
                stamp_pass1,
            ))
            .unwrap();
        assert_eq!(
            hit_refined.kind,
            strong_cache::CacheLookupKind::NodeLocalRefined
        );
        assert!((hit_refined.down_gain - 1.8).abs() < 1e-12);
        assert!((hit_refined.up_gain - 4.8).abs() < 1e-12);

        // New fixing (`trail_len`) or cut (`dynamic_cut_count`) on a degenerate LP (`rise == 0.0`)
        // MUST miss so newly infeasible arms are re-probed cleanly (Finding 4 regression).
        for stamp_changed in [
            strong_cache::LpChangeStamp::new(1, 4, None, 1),
            strong_cache::LpChangeStamp::new(0, 5, None, 1),
            strong_cache::LpChangeStamp::new(1, 5, None, 1),
            strong_cache::LpChangeStamp::new(0, 4, Some(18), 1),
        ] {
            assert!(
                cache
                    .lookup(strong_cache::CacheLookupRequest::new(
                        node,
                        c0,
                        0,
                        1,
                        10.0,
                        stamp_changed,
                    ))
                    .is_none(),
                "expected miss for stamp {stamp_changed:?}"
            );
        }

        // Parent overtake (12.2 >= 12.0) must miss cleanly.
        assert!(
            cache
                .lookup(strong_cache::CacheLookupRequest::new(
                    node,
                    c0,
                    0,
                    1,
                    12.2,
                    stamp_pass1,
                ))
                .is_none()
        );
        assert_eq!(
            cache.peek_child_bounds(node, c0, 0, 1, None, 0),
            Some((
                number::Rational::from(12_i64),
                number::Rational::from(15_i64)
            ))
        );
    }

    #[test]
    fn lru_eviction_and_bounded_range_generation_eviction_behave_smoothly() {
        for cap in [2_usize, 4, 8] {
            let mut cache = strong_cache::NodeProbeCache::with_defaults();
            cache.max_entries = cap.max(1);
            let node = strong_cache::NodeKey::new(0, space_node::NodeId::new(0, 1));
            let stamp = strong_cache::LpChangeStamp::new(0, 0, None, 0);
            for i in 0..cap {
                cache.insert(
                    node,
                    column::Id::new(u32::try_from(i).unwrap_or(0)),
                    make_entry(1.0, 2.0, 3.0, stamp),
                );
            }
            assert!(
                cache
                    .lookup(strong_cache::CacheLookupRequest::new(
                        node,
                        column::Id::new(0),
                        0,
                        1,
                        1.0,
                        stamp,
                    ))
                    .is_some()
            );
            cache.insert(
                node,
                column::Id::new(u32::try_from(cap).unwrap_or(0)),
                make_entry(1.0, 2.0, 3.0, stamp),
            );
            assert_eq!(cache.len(), cap);
            assert_eq!(cache.stats().evictions, 1);
            assert!(
                cache
                    .peek_child_bounds(node, column::Id::new(1), 0, 1, None, 0)
                    .is_none()
            );
        }

        let mut gen_cache = strong_cache::NodeProbeCache::with_defaults();
        let stamp = strong_cache::LpChangeStamp::new(0, 0, None, 0);
        let n0 = strong_cache::NodeKey::new(0, space_node::NodeId::new(0, 1));
        let n1 = strong_cache::NodeKey::new(1, space_node::NodeId::new(0, 2));
        let n2 = strong_cache::NodeKey::new(2, space_node::NodeId::new(0, 3));
        gen_cache.insert(n0, column::Id::new(0), make_entry(1.0, 2.0, 3.0, stamp));
        gen_cache.insert(n1, column::Id::new(0), make_entry(1.0, 2.0, 3.0, stamp));
        gen_cache.insert(n2, column::Id::new(0), make_entry(1.0, 2.0, 3.0, stamp));
        gen_cache.evict_generations_before(2);
        assert_eq!(gen_cache.len(), 1);
        assert!(
            gen_cache
                .peek_child_bounds(n2, column::Id::new(0), 0, 1, None, 0)
                .is_some()
        );
        gen_cache.evict_node(n2);
        assert!(gen_cache.is_empty());
    }

    #[test]
    fn non_exact_infeasible_arm_maps_to_unsolved_and_optional_bounds_distinguish_zero() {
        let non_exact = probe::ProbeArmOutcome::Infeasible {
            exact_bounds_only: false,
        };
        let cached_non_exact = strong_cache::CachedArmOutcome::from_probe_arm(&non_exact);
        assert!(!cached_non_exact.is_fathomed());
        assert!(!cached_non_exact.is_exact_infeasible());
        assert_eq!(
            cached_non_exact,
            strong_cache::CachedArmOutcome::Unsolved {
                partial_bound: None
            }
        );

        let exact_infeas = probe::ProbeArmOutcome::Infeasible {
            exact_bounds_only: true,
        };
        let cached_exact = strong_cache::CachedArmOutcome::from_probe_arm(&exact_infeas);
        assert!(cached_exact.is_fathomed());
        assert!(cached_exact.is_exact_infeasible());
        assert_eq!(cached_exact.model_bound_opt(None, -5), None);

        let proved_zero = probe::ProbeArmOutcome::Optimal {
            objective_approx: 0.0,
            safe_bound: Some(number::Rational::from(5_i64)),
            gain: 0.0,
        };
        let cached_zero = strong_cache::CachedArmOutcome::from_probe_arm(&proved_zero);
        assert_eq!(
            cached_zero.model_bound_opt(None, -5),
            Some(number::Rational::zero())
        );
    }
}
