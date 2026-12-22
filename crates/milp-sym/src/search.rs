//! Deterministic individualize-refine DFS search for group generators.
//!
//! Computes exact column automorphisms of the colored bipartite graph via
//! McKay-style leftmost trace comparison, lazy union-find orbit-partition
//! pruning over active non-singleton columns, LCA trace recovery, and strict
//! [`clock::DetClock`] work metering.
//!
//! # References
//!
//! - Brendan D. McKay and Adolfo Piperno (2014). Practical graph isomorphism, II.
//!   Journal of Symbolic Computation 60:94-112.

mod orbits;

use std::collections::BTreeMap;

use milp_core::clock;

use super::{graph, refine, verify};

/// Termination reason recorded when automorphism generator search concludes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SearchStopReason {
    /// Complete generating set explored under trace pruning.
    Exhausted,
    /// Graph initial coloring has no two columns sharing a color class.
    TrivialNoSymmetry,
    /// Reached [`milp_model::policy::SymmetryPolicy::max_generators`].
    GeneratorLimit,
    /// Reached [`milp_model::policy::SymmetryPolicy::detection_nodes`].
    NodeLimit,
    /// Reached [`milp_model::policy::SymmetryPolicy::detection_budget`].
    WorkLimit,
    /// External cancellation token triggered.
    Cancelled,
}

/// Search limits controlling generator discovery without wall-clock checks.
#[derive(Clone, Copy, Debug)]
pub struct SearchLimits {
    /// Maximum backtracking search tree nodes visited.
    pub max_nodes: usize,
    /// Maximum distinct verified generators retained.
    pub max_generators: usize,
    /// Quantized deterministic work budget sub-frame.
    pub budget: clock::QuantizedCap,
}

/// Output of generator search over `SymGraph`.
#[derive(Clone, Debug)]
pub struct SearchResult {
    /// Verified non-trivial generating permutations over problem columns.
    pub generators: Vec<verify::Permutation>,
    /// Number of backtracking tree nodes visited.
    pub nodes_visited: usize,
    /// Number of candidate permutations checked by exact verifier.
    pub candidates_checked: usize,
    /// Deterministic stopping reason.
    pub stop_reason: SearchStopReason,
}

struct ActiveColumnMap {
    cols: Vec<u32>,
    positions: Vec<usize>,
    id_of: Vec<u32>,
}

impl ActiveColumnMap {
    fn from_partition(partition: &refine::OrderedPartition, num_cols: usize) -> Self {
        let (cols, positions) = partition.active_column_layout(num_cols);
        let mut id_of = vec![u32::MAX; num_cols];
        for (idx, &col) in cols.iter().enumerate() {
            if let (Ok(id), Some(slot)) = (u32::try_from(idx), id_of.get_mut(col as usize)) {
                *slot = id;
            }
        }

        Self {
            cols,
            positions,
            id_of,
        }
    }

    fn active_id(&self, col: u32) -> Option<u32> {
        let id = self.id_of.get(col as usize).copied()?;
        (id != u32::MAX).then_some(id)
    }

    fn extract_order(&self, partition: &refine::OrderedPartition) -> Vec<u32> {
        let perm = partition.perm();
        let mut order = Vec::with_capacity(self.positions.len());
        for &pos in &self.positions {
            if let Some(&v) = perm.get(pos) {
                order.push(v);
            }
        }

        order
    }
}

struct GeneratorStore {
    list: Vec<verify::Permutation>,
    seen: BTreeMap<verify::Permutation, usize>,
}

impl GeneratorStore {
    fn new() -> Self {
        Self {
            list: Vec::new(),
            seen: BTreeMap::new(),
        }
    }

    fn len(&self) -> usize {
        self.list.len()
    }

    fn insert_indexed(&mut self, perm: &verify::Permutation) -> usize {
        if let Some(&idx) = self.seen.get(perm) {
            return idx;
        }
        let idx = self.list.len();
        self.seen.insert(perm.clone(), idx);
        self.list.push(perm.clone());

        idx
    }
}

struct LeftmostLeaf {
    col_order: Vec<u32>,
    branch_verts: Vec<u32>,
}

struct SearchPath {
    branch: Vec<u32>,
    leftmost: Option<LeftmostLeaf>,
}

#[derive(Default)]
struct SearchStats {
    nodes_visited: usize,
    candidates_checked: usize,
    stop_reason: Option<SearchStopReason>,
}

struct SearchEngine<'a> {
    sym_graph: &'a graph::SymGraph,
    verifier: &'a verify::AutomorphismVerifier,
    verify_scratch: verify::VerifyScratch,
    limits: SearchLimits,
    cancel: Option<&'a clock::CancelToken>,
    partition: refine::OrderedPartition,
    active: ActiveColumnMap,
    path: SearchPath,
    orbits: orbits::OrbitTracker,
    generators: GeneratorStore,
    stats: SearchStats,
}

/// Runs bounded deterministic symmetry generator discovery on `sym_graph`.
#[must_use]
pub fn discover_generators(
    sym_graph: &graph::SymGraph,
    verifier: &verify::AutomorphismVerifier,
    limits: SearchLimits,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> SearchResult {
    if !sym_graph.has_symmetric_candidate_columns() || sym_graph.num_cols() < 2 {
        return SearchResult {
            generators: Vec::new(),
            nodes_visited: 0,
            candidates_checked: 0,
            stop_reason: SearchStopReason::TrivialNoSymmetry,
        };
    }
    if clock::CancelToken::any_cancelled(cancel) {
        return SearchResult {
            generators: Vec::new(),
            nodes_visited: 0,
            candidates_checked: 0,
            stop_reason: SearchStopReason::Cancelled,
        };
    }

    let mut frame = clock.push_frame(limits.budget);
    let mut partition = refine::OrderedPartition::from_graph(sym_graph);
    partition.refine(sym_graph, frame.clock_mut());

    if partition.columns_discrete(sym_graph.num_cols()) {
        return SearchResult {
            generators: Vec::new(),
            nodes_visited: 1,
            candidates_checked: 0,
            stop_reason: if frame.clock_mut().is_frame_expired() {
                SearchStopReason::WorkLimit
            } else {
                SearchStopReason::TrivialNoSymmetry
            },
        };
    }

    let active = ActiveColumnMap::from_partition(&partition, sym_graph.num_cols());
    let mut engine = SearchEngine {
        sym_graph,
        verifier,
        verify_scratch: verify::VerifyScratch::default(),
        limits,
        cancel,
        partition,
        active,
        path: SearchPath {
            branch: Vec::new(),
            leftmost: None,
        },
        orbits: orbits::OrbitTracker::new(),
        generators: GeneratorStore::new(),
        stats: SearchStats::default(),
    };

    engine.partition.begin_trace_record();
    engine.explore(0, frame.clock_mut());

    SearchResult {
        generators: engine.generators.list,
        nodes_visited: engine.stats.nodes_visited,
        candidates_checked: engine.stats.candidates_checked,
        stop_reason: engine
            .stats
            .stop_reason
            .unwrap_or(SearchStopReason::Exhausted),
    }
}

impl<'a> SearchEngine<'a> {
    fn check_limits(&mut self, clock: &clock::DetClock) -> bool {
        if self.stats.stop_reason.is_some() {
            return true;
        }
        if clock::CancelToken::any_cancelled(self.cancel) {
            self.stats.stop_reason = Some(SearchStopReason::Cancelled);
            return true;
        }
        if self.generators.len() >= self.limits.max_generators {
            self.stats.stop_reason = Some(SearchStopReason::GeneratorLimit);
            return true;
        }
        if self.stats.nodes_visited >= self.limits.max_nodes {
            self.stats.stop_reason = Some(SearchStopReason::NodeLimit);
            return true;
        }
        if clock.is_frame_expired() {
            self.stats.stop_reason = Some(SearchStopReason::WorkLimit);
            return true;
        }

        false
    }

    fn explore(&mut self, depth: usize, clock: &mut clock::DetClock) -> Option<usize> {
        if self.check_limits(clock) {
            return None;
        }
        self.stats.nodes_visited = self.stats.nodes_visited.saturating_add(1);
        clock.record(clock::CounterFamily::Node, 1);

        let Some(target_cell) = self
            .partition
            .select_target_column_cell_in(&self.active.cols)
        else {
            return self.handle_leaf(clock);
        };

        let mut candidates: Vec<u32> = self.partition.cell_vertices(target_cell).to_vec();
        candidates.sort_unstable();
        if candidates.len() < 2 {
            return None;
        }

        self.orbits.reset_depth(depth);

        let node_baseline_len = self.partition.baseline_len();
        let node_trace_mode = self.partition.trace_mode();
        let mut first_in_node = true;
        for v in candidates {
            if self.check_limits(clock) {
                break;
            }
            // Unreachable for vertices of non-singleton `target_cell` (all were included in
            // `ActiveColumnMap`); skipping the orbit lookup only loses pruning, never soundness.
            if !first_in_node
                && let Some(v_id) = self.active.active_id(v)
                && self
                    .orbits
                    .representative_at(depth, v_id, &self.generators.list, &self.active)
                    != v_id
            {
                continue;
            }

            let saved_mode = self.partition.trace_mode();
            self.partition.checkpoint();
            if first_in_node && self.path.leftmost.is_none() {
                self.partition.begin_trace_record_preserve();
            } else if matches!(node_trace_mode, refine::TraceMode::Record) {
                self.partition.begin_trace_match_at(node_baseline_len);
            } else {
                self.partition.restore_trace_mode(node_trace_mode);
            }

            if self.partition.individualize(v) {
                let status = self.partition.refine(self.sym_graph, clock);
                let lca_prune = match status {
                    refine::TraceStatus::StrictlyWorse => {
                        self.partition.rollback();
                        self.partition.restore_trace_mode(saved_mode);
                        first_in_node = false;
                        continue;
                    }
                    refine::TraceStatus::StrictlyBetter => false,
                    refine::TraceStatus::Equal => true,
                };
                if lca_prune || self.path.leftmost.is_none() {
                    self.path.branch.push(v);
                    let backtrack_lca = self.explore(depth.saturating_add(1), clock);
                    self.path.branch.pop();
                    self.partition.rollback();
                    self.partition.restore_trace_mode(saved_mode);
                    first_in_node = false;
                    if let Some(target_depth) = backtrack_lca
                        && target_depth < depth
                    {
                        return Some(target_depth);
                    }
                    continue;
                }
            }

            self.partition.rollback();
            self.partition.restore_trace_mode(saved_mode);
            first_in_node = false;
        }

        None
    }

    fn handle_leaf(&mut self, clock: &mut clock::DetClock) -> Option<usize> {
        let col_order = self.active.extract_order(&self.partition);

        let Some(leftmost) = self.path.leftmost.as_ref() else {
            self.path.leftmost = Some(LeftmostLeaf {
                col_order,
                branch_verts: self.path.branch.clone(),
            });
            return None;
        };

        if col_order.len() != leftmost.col_order.len() {
            return None;
        }
        let mut support = Vec::new();
        for (&orig_c, &cur_c) in leftmost.col_order.iter().zip(col_order.iter()) {
            if orig_c != cur_c {
                support.push((orig_c, cur_c));
            }
        }
        if support.is_empty() {
            return None;
        }
        support.sort_unstable();
        let perm = verify::Permutation { support };

        self.stats.candidates_checked = self.stats.candidates_checked.saturating_add(1);
        if !self
            .verifier
            .verify_with_scratch(&perm, &mut self.verify_scratch, clock)
        {
            return None;
        }

        let gen_idx = self.generators.insert_indexed(&perm);
        // Compute McKay LCA depth as the earliest point where the current path diverges from the
        // leftmost path or `perm` moves a leftmost branch vertex, so orbits merged into
        // `orbits.depths[0..=lca]` strictly stabilize each prefix and backtracking exits any
        // non-leftmost subtree immediately without emitting coupled direct-product generators.
        let branch_diff = leftmost
            .branch_verts
            .iter()
            .zip(self.path.branch.iter())
            .position(|(&l, &b)| l != b);
        let first_moved = leftmost
            .branch_verts
            .iter()
            .position(|&v| perm.image_of(v) != v);
        let lca = match (branch_diff, first_moved) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let limit = lca
            .unwrap_or(leftmost.branch_verts.len())
            .saturating_add(1)
            .min(self.orbits.depth_len());
        self.orbits.record_event(limit, gen_idx);

        lca
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};
    use milp_model::policy;

    use crate::{graph, verify};

    fn prod_clock() -> clock::DetClock {
        clock::DetClock::new(
            clock::WorkerId::MAIN,
            policy::ExecutionPolicy::default().family_weights(),
        )
    }

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform())
    }

    /// Builds `k` disjoint circulant graphs of `m` vertices (`x_u + x_v <= 1` per edge).
    fn disjoint_circulants_problem(k: usize, m: usize, chords: &[usize]) -> problem::Problem {
        let mut b = problem::builder::Builder::new();
        let mut tag_id = 0_u32;
        let mut obj = Vec::with_capacity(k * m);
        for _ in 0..k {
            let vars: Vec<_> = (0..m).map(|_| b.add_binary().expect("bin")).collect();
            for u in 0..m {
                obj.push((vars.get(u).copied().expect("var"), 1_i64));
                for &d in chords {
                    let v = (u + d) % m;
                    let (Some(&vu), Some(&vv)) = (vars.get(u), vars.get(v)) else {
                        continue;
                    };
                    b.add_linear_domain(
                        vec![(vu, 1), (vv, 1)],
                        domain::Range::AtMost(1),
                        problem::constraint::Origin::Model(problem::constraint::Tag::new(tag_id)),
                    )
                    .expect("edge");
                    tag_id = tag_id.saturating_add(1);
                }
            }
        }
        b.objective(obj).expect("obj");
        b.build().expect("prob")
    }

    #[test]
    fn mid_search_work_limit_enforced_for_large_active_cols_and_is_prefix_deterministic() {
        // 16 x 300 = 4,800 active symmetric columns (>= default detection_nodes = 4,096).
        let prob = disjoint_circulants_problem(16, 300, &[1, 7]);
        let ctx = graph::DetectionContext::default();
        let mut build_clk = test_clock();
        let sym_graph = graph::SymGraph::from_problem(&prob, ctx, &mut build_clk).expect("graph");
        let verifier =
            verify::AutomorphismVerifier::from_problem(&prob, ctx, &mut build_clk).expect("ver");

        let tight_limits = super::SearchLimits {
            max_nodes: 4_096,
            max_generators: 128,
            budget: clock::QuantizedCap::from_ticks(976),
        };
        let wide_limits = super::SearchLimits {
            max_nodes: 4_096,
            max_generators: 128,
            budget: clock::QuantizedCap::from_ticks(2_000),
        };
        let mut clk_tight = prod_clock();
        let mut clk_wide = prod_clock();
        let res_tight =
            super::discover_generators(&sym_graph, &verifier, tight_limits, None, &mut clk_tight);
        let res_wide =
            super::discover_generators(&sym_graph, &verifier, wide_limits, None, &mut clk_wide);

        assert_eq!(res_tight.stop_reason, super::SearchStopReason::WorkLimit);
        assert_eq!(res_wide.stop_reason, super::SearchStopReason::WorkLimit);
        assert!(res_tight.nodes_visited < res_wide.nodes_visited);
        assert!(res_tight.nodes_visited < 4_096);
        assert!(!res_tight.generators.is_empty());
        assert!(res_tight.generators.len() < res_wide.generators.len());
        assert_eq!(
            res_wide.generators.get(..res_tight.generators.len()),
            Some(res_tight.generators.as_slice()),
            "tighter budget generator list must be an exact prefix of wider budget"
        );
    }

    #[test]
    fn generator_store_deduplicates_without_extra_entries() {
        let mut store = super::GeneratorStore::new();
        let p0 = verify::Permutation {
            support: vec![(0, 1), (1, 0)],
        };
        let p1 = verify::Permutation {
            support: vec![(2, 3), (3, 2)],
        };
        assert_eq!(store.insert_indexed(&p0), 0);
        assert_eq!(store.insert_indexed(&p1), 1);
        assert_eq!(store.insert_indexed(&p0), 0);
        assert_eq!(store.len(), 2);
    }
}
