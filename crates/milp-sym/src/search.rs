//! Deterministic individualize-refine DFS search for group generators.
//!
//! Computes exact column automorphisms of the colored bipartite graph via
//! McKay-style leftmost trace comparison, orbit-partition pruning along paths,
//! LCA trace recovery, and strict [`clock::DetClock`] work metering.
//!
//! # References
//!
//! - Brendan D. McKay and Adolfo Piperno (2014). Practical graph isomorphism, II.
//!   Journal of Symbolic Computation 60:94-112.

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

struct OrbitForest {
    parent: Vec<u32>,
    rep: Vec<u32>,
    rank: Vec<u16>,
}

impl OrbitForest {
    fn with_cols(num_cols: usize) -> Self {
        let parent: Vec<u32> = (0..num_cols)
            .filter_map(|i| u32::try_from(i).ok())
            .collect();
        let rep = parent.clone();

        Self {
            parent,
            rep,
            rank: vec![0; num_cols],
        }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        let mut root = x;
        while let Some(&p) = self.parent.get(root as usize) {
            if p == root {
                break;
            }
            root = p;
        }
        while x != root {
            let Some(&next) = self.parent.get(x as usize) else {
                break;
            };
            if let Some(p) = self.parent.get_mut(x as usize) {
                *p = root;
            }
            x = next;
        }

        root
    }

    fn representative(&mut self, x: u32) -> u32 {
        let r = self.find(x);

        self.rep.get(r as usize).copied().unwrap_or(r)
    }

    fn merge(&mut self, a: u32, b: u32) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        let rank_a = self.rank.get(ra as usize).copied().unwrap_or(0);
        let rank_b = self.rank.get(rb as usize).copied().unwrap_or(0);
        let rep_a = self.rep.get(ra as usize).copied().unwrap_or(ra);
        let rep_b = self.rep.get(rb as usize).copied().unwrap_or(rb);
        let min_rep = rep_a.min(rep_b);

        if rank_a < rank_b {
            if let Some(p) = self.parent.get_mut(ra as usize) {
                *p = rb;
            }
            if let Some(rp) = self.rep.get_mut(rb as usize) {
                *rp = min_rep;
            }
        } else {
            if let Some(p) = self.parent.get_mut(rb as usize) {
                *p = ra;
            }
            if let Some(rp) = self.rep.get_mut(ra as usize) {
                *rp = min_rep;
            }
            if rank_a == rank_b
                && let Some(rk) = self.rank.get_mut(ra as usize)
            {
                *rk = rk.saturating_add(1);
            }
        }

        true
    }

    fn reset(&mut self) {
        for (idx, p) in self.parent.iter_mut().enumerate() {
            let v = u32::try_from(idx).unwrap_or(u32::MAX);
            *p = v;
            if let Some(r) = self.rep.get_mut(idx) {
                *r = v;
            }
        }
        self.rank.fill(0);
    }

    fn merge_permutation(&mut self, perm: &verify::Permutation) {
        for &(c, img) in &perm.support {
            self.merge(c, img);
        }
    }
}

struct LeftmostLeaf {
    col_order: Vec<u32>,
    branch_verts: Vec<u32>,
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
    branch_path: Vec<u32>,
    leftmost: Option<LeftmostLeaf>,
    orbits_at_depth: Vec<OrbitForest>,
    generators: Vec<verify::Permutation>,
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

    let mut engine = SearchEngine {
        sym_graph,
        verifier,
        verify_scratch: verify::VerifyScratch::default(),
        limits,
        cancel,
        partition,
        branch_path: Vec::new(),
        leftmost: None,
        orbits_at_depth: Vec::new(),
        generators: Vec::new(),
        stats: SearchStats::default(),
    };

    engine.partition.begin_trace_record();
    engine.explore(0, frame.clock_mut());

    SearchResult {
        generators: engine.generators,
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

        let num_cols = self.sym_graph.num_cols();
        if self.partition.columns_discrete(num_cols) {
            return self.handle_leaf(clock);
        }

        let Some(target_cell) = self.partition.select_target_column_cell(num_cols) else {
            return self.handle_leaf(clock);
        };

        let mut candidates: Vec<u32> = self.partition.cell_vertices(target_cell).to_vec();
        candidates.sort_unstable();
        if candidates.len() < 2 {
            return None;
        }

        if self.orbits_at_depth.len() <= depth {
            self.orbits_at_depth
                .resize_with(depth.saturating_add(1), || OrbitForest::with_cols(num_cols));
        } else if let Some(forest) = self.orbits_at_depth.get_mut(depth) {
            forest.reset();
        }

        let node_baseline_len = self.partition.baseline_len();
        let node_trace_mode = self.partition.trace_mode();
        let mut first_in_node = true;
        for v in candidates {
            if self.check_limits(clock) {
                break;
            }
            if !first_in_node
                && let Some(forest) = self.orbits_at_depth.get_mut(depth)
                && forest.representative(v) != v
            {
                continue;
            }

            let saved_mode = self.partition.trace_mode();
            self.partition.checkpoint();
            if first_in_node && self.leftmost.is_none() {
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
                if lca_prune || self.leftmost.is_none() {
                    self.branch_path.push(v);
                    let backtrack_lca = self.explore(depth.saturating_add(1), clock);
                    self.branch_path.pop();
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
        let num_cols = self.sym_graph.num_cols();
        let col_order = extract_column_order(&self.partition, num_cols);

        let Some(leftmost) = self.leftmost.as_ref() else {
            self.leftmost = Some(LeftmostLeaf {
                col_order,
                branch_verts: self.branch_path.clone(),
            });
            return None;
        };

        if col_order.len() != leftmost.col_order.len() {
            return None;
        }
        let mut dense: Vec<u32> = (0..num_cols)
            .filter_map(|i| u32::try_from(i).ok())
            .collect();
        for (&orig_c, &cur_c) in leftmost.col_order.iter().zip(col_order.iter()) {
            if let Some(slot) = dense.get_mut(orig_c as usize) {
                *slot = cur_c;
            }
        }
        let perm = verify::Permutation::from_dense(&dense);
        if perm.is_identity() {
            return None;
        }

        self.stats.candidates_checked = self.stats.candidates_checked.saturating_add(1);
        if !self
            .verifier
            .verify_with_scratch(&perm, &mut self.verify_scratch, clock)
        {
            return None;
        }

        if !self.generators.contains(&perm) {
            self.generators.push(perm.clone());
        }
        // Compute McKay LCA depth as the earliest point where the current path diverges from the
        // leftmost path or `perm` moves a leftmost branch vertex, so orbits merged into
        // `orbits_at_depth[0..=lca]` strictly stabilize each prefix and backtracking exits any
        // non-leftmost subtree immediately without emitting coupled direct-product generators.
        let branch_diff = leftmost
            .branch_verts
            .iter()
            .zip(self.branch_path.iter())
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
            .min(self.orbits_at_depth.len());
        for forest in self.orbits_at_depth.iter_mut().take(limit) {
            forest.merge_permutation(&perm);
        }

        lca
    }
}

fn extract_column_order(partition: &refine::OrderedPartition, num_cols: usize) -> Vec<u32> {
    let mut order = Vec::with_capacity(num_cols);
    for &v in partition.perm() {
        if (v as usize) < num_cols {
            order.push(v);
        }
    }

    order
}
