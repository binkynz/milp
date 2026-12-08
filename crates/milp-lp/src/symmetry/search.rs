//! Deterministic leftmost-trace DFS generator search with pointwise-stabilizer-safe orbit
//! pruning and backtrack-to-LCA.
//!
//! # References
//!
//! - Brendan D. McKay, Adolfo Piperno (2014). Practical graph isomorphism, II. Journal of
//!   Symbolic Computation 60:94-112.
//! - Markus Anders, Pascal Schweitzer (2021). Parallel computation of combinatorial symmetries.
//!   In ESA 2021, LIPIcs 204, Schloss Dagstuhl, pp. 6:1-6:18.

use milp_core::clock;
use milp_core::model::problem;

use crate::symmetry::{graph, refine, verify};

/// Sparse-resettable disjoint-set forest keeping the smallest vertex index as representative.
#[derive(Clone, Debug)]
struct OrbitUnionFind {
    parent: Vec<u32>,
    min_rep: Vec<u32>,
    touched: Vec<u32>,
    dirty: Vec<bool>,
}

impl OrbitUnionFind {
    fn new(num_cols: usize) -> Self {
        let parent = (0..num_cols)
            .filter_map(|i| u32::try_from(i).ok())
            .collect();
        let min_rep = (0..num_cols)
            .filter_map(|i| u32::try_from(i).ok())
            .collect();
        Self {
            parent,
            min_rep,
            touched: Vec::new(),
            dirty: vec![false; num_cols],
        }
    }

    fn reset(&mut self) {
        for &v in &self.touched {
            let slot = usize::try_from(v).unwrap_or(usize::MAX);
            if let Some(p) = self.parent.get_mut(slot) {
                *p = v;
            }
            if let Some(r) = self.min_rep.get_mut(slot) {
                *r = v;
            }
            if let Some(d) = self.dirty.get_mut(slot) {
                *d = false;
            }
        }
        self.touched.clear();
    }

    fn find_root(&mut self, mut x: u32) -> u32 {
        let mut root = x;
        while let Some(&p) = self.parent.get(usize::try_from(root).unwrap_or(usize::MAX)) {
            if p == root {
                break;
            }
            root = p;
        }
        while x != root {
            let slot = usize::try_from(x).unwrap_or(usize::MAX);
            let next = self.parent.get(slot).copied().unwrap_or(root);
            if let Some(p) = self.parent.get_mut(slot) {
                *p = root;
            }
            x = next;
        }

        root
    }

    fn find_rep(&mut self, x: u32) -> u32 {
        let root = self.find_root(x);
        self.min_rep
            .get(usize::try_from(root).unwrap_or(usize::MAX))
            .copied()
            .unwrap_or(x)
    }

    fn mark_dirty(&mut self, x: u32) {
        let slot = usize::try_from(x).unwrap_or(usize::MAX);
        if let Some(d) = self.dirty.get_mut(slot)
            && !*d
        {
            *d = true;
            self.touched.push(x);
        }
    }

    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find_root(a);
        let rb = self.find_root(b);
        if ra == rb {
            return;
        }
        self.mark_dirty(ra);
        self.mark_dirty(rb);
        let min_a = self
            .min_rep
            .get(usize::try_from(ra).unwrap_or(usize::MAX))
            .copied()
            .unwrap_or(ra);
        let min_b = self
            .min_rep
            .get(usize::try_from(rb).unwrap_or(usize::MAX))
            .copied()
            .unwrap_or(rb);
        let merged = min_a.min(min_b);
        if let Some(p) = self
            .parent
            .get_mut(usize::try_from(rb).unwrap_or(usize::MAX))
        {
            *p = ra;
        }
        if let Some(r) = self
            .min_rep
            .get_mut(usize::try_from(ra).unwrap_or(usize::MAX))
        {
            *r = merged;
        }
    }
}

#[derive(Clone, Debug)]
struct FirstLeaf {
    path: Vec<u32>,
    col_order: Vec<u32>,
    trace: Vec<refine::TraceEvent>,
}

#[derive(Clone, Debug)]
struct SearchFrame {
    depth: usize,
    lca_on_branch: usize,
    candidates: Vec<u32>,
    next_cand_idx: usize,
    active_undo: Option<(refine::UndoMark, usize)>,
}

/// Output of generator search before structural factorization.
#[derive(Clone, Debug)]
pub(crate) struct SearchResult {
    pub(crate) generators: Vec<verify::Generator>,
    pub(crate) nodes_visited: u64,
    pub(crate) cap_reached: bool,
}

/// Searches for generating automorphisms of `problem` using `graph`.
pub(crate) fn run_search(
    problem: &problem::MipProblem,
    boxes: &[graph::ColumnBox],
    graph: &graph::SymmetryGraph,
    work_clock: &mut clock::WorkClock,
    work_limit: u64,
    node_limit: u64,
    max_generators: usize,
) -> SearchResult {
    if graph.all_cols_discrete() || max_generators == 0 || node_limit == 0 || work_limit == 0 {
        return SearchResult {
            generators: Vec::new(),
            nodes_visited: 0,
            cap_reached: false,
        };
    }

    let work_budget_end = work_clock.spent_raw().saturating_add(work_limit);
    let mut partition = refine::OrderedPartition::from_graph(graph);
    let mut cur_trace = Vec::new();
    let initial_verdict =
        partition.refine(graph, work_clock, work_budget_end, &mut cur_trace, None);
    if initial_verdict == refine::RefineVerdict::WorkCapReached {
        return SearchResult {
            generators: Vec::new(),
            nodes_visited: 1,
            cap_reached: true,
        };
    }
    if partition.all_cols_discrete() {
        return SearchResult {
            generators: Vec::new(),
            nodes_visited: 1,
            cap_reached: false,
        };
    }

    let verify_ctx = verify::VerificationContext::new(problem, boxes, graph.frozen_cols());
    let num_cols = graph.num_cols();

    let mut stack: Vec<SearchFrame> = Vec::new();
    let Some(root_cell) = partition.select_target_col_cell() else {
        return SearchResult {
            generators: Vec::new(),
            nodes_visited: 1,
            cap_reached: false,
        };
    };
    let mut root_candidates = partition.cell_slice(root_cell).to_vec();
    root_candidates.sort_unstable();
    stack.push(SearchFrame {
        depth: 0,
        lca_on_branch: 0,
        candidates: root_candidates,
        next_cand_idx: 0,
        active_undo: None,
    });

    let mut first_leaf: Option<FirstLeaf> = None;
    let mut cur_path: Vec<u32> = Vec::new();
    let mut generators: Vec<verify::Generator> = Vec::new();
    let mut uf = OrbitUnionFind::new(num_cols);
    let mut uf_cached_state: Option<(usize, usize)> = None;
    let mut unwinding_to: Option<usize> = None;
    let mut dense_image = vec![0_u32; num_cols];
    let mut cur_col_order = Vec::with_capacity(num_cols);
    let mut nodes_visited = 1_u64;
    let mut cap_reached = false;

    while let Some(frame) = stack.last_mut() {
        if let Some((mark, trace_mark)) = frame.active_undo.take() {
            cur_path.pop();
            cur_trace.truncate(trace_mark);
            partition.undo_to(mark);
        }

        if let Some(target_depth) = unwinding_to {
            if target_depth < frame.depth {
                stack.pop();
                continue;
            }
            unwinding_to = None;
            uf_cached_state = None;
        }

        if generators.len() >= max_generators {
            stack.pop();
            continue;
        }

        let depth = frame.depth;
        if uf_cached_state != Some((depth, generators.len())) {
            uf.reset();
            for generator in &generators {
                if generator.fixes_all(&cur_path) {
                    for &(from, to) in generator.mapping() {
                        uf.union(from.get(), to.get());
                    }
                }
            }
            uf_cached_state = Some((depth, generators.len()));
        }

        let Some(&cand) = frame.candidates.get(frame.next_cand_idx) else {
            stack.pop();
            continue;
        };
        frame.next_cand_idx = frame.next_cand_idx.saturating_add(1);

        if uf.find_rep(cand) < cand {
            continue;
        }

        if nodes_visited >= node_limit || work_clock.spent_raw() >= work_budget_end {
            cap_reached = true;
            break;
        }
        nodes_visited = nodes_visited.saturating_add(1);
        work_clock.record(clock::CounterFamily::Detection, 1);

        let next_lca = match &first_leaf {
            None => depth.saturating_add(1),
            Some(first) if frame.lca_on_branch == depth => {
                if first.path.get(depth) == Some(&cand) {
                    depth.saturating_add(1)
                } else {
                    depth
                }
            }
            Some(_) => frame.lca_on_branch,
        };

        let mark = partition.mark();
        let trace_mark = cur_trace.len();
        frame.active_undo = Some((mark, trace_mark));
        cur_path.push(cand);
        partition.individualize(cand);

        let ref_trace = first_leaf.as_ref().map(|f| f.trace.as_slice());
        let verdict = partition.refine(
            graph,
            work_clock,
            work_budget_end,
            &mut cur_trace,
            ref_trace,
        );
        match verdict {
            refine::RefineVerdict::WorkCapReached => {
                cap_reached = true;
                break;
            }
            refine::RefineVerdict::TraceMismatch => continue,
            refine::RefineVerdict::Match => {}
        }

        if partition.all_cols_discrete() {
            partition.collect_discrete_col_vertices(&mut cur_col_order);
            match &first_leaf {
                None => {
                    first_leaf = Some(FirstLeaf {
                        path: cur_path.clone(),
                        col_order: cur_col_order.clone(),
                        trace: cur_trace.clone(),
                    });
                }
                Some(first) => {
                    if let Some(generator) = verify_candidate_leaf(
                        problem,
                        &verify_ctx,
                        &first.col_order,
                        &cur_col_order,
                        &mut dense_image,
                        work_clock,
                    ) {
                        generators.push(generator);
                        unwinding_to = Some(next_lca);
                    }
                }
            }
            continue;
        }

        let Some(next_cell) = partition.select_target_col_cell() else {
            partition.collect_discrete_col_vertices(&mut cur_col_order);
            match &first_leaf {
                None => {
                    first_leaf = Some(FirstLeaf {
                        path: cur_path.clone(),
                        col_order: cur_col_order.clone(),
                        trace: cur_trace.clone(),
                    });
                }
                Some(first) => {
                    if let Some(generator) = verify_candidate_leaf(
                        problem,
                        &verify_ctx,
                        &first.col_order,
                        &cur_col_order,
                        &mut dense_image,
                        work_clock,
                    ) {
                        generators.push(generator);
                        unwinding_to = Some(next_lca);
                    }
                }
            }
            continue;
        };

        let mut next_candidates = partition.cell_slice(next_cell).to_vec();
        next_candidates.sort_unstable();
        stack.push(SearchFrame {
            depth: depth.saturating_add(1),
            lca_on_branch: next_lca,
            candidates: next_candidates,
            next_cand_idx: 0,
            active_undo: None,
        });
    }

    // Drain any pending undo frame if loop broke early on cap so state stays tidy.
    if cap_reached {
        for frame in stack.iter_mut().rev() {
            if let Some((mark, trace_mark)) = frame.active_undo.take() {
                cur_path.pop();
                cur_trace.truncate(trace_mark);
                partition.undo_to(mark);
            }
        }
    }

    SearchResult {
        generators,
        nodes_visited,
        cap_reached,
    }
}

fn verify_candidate_leaf(
    problem: &problem::MipProblem,
    verify_ctx: &verify::VerificationContext,
    first_col_order: &[u32],
    cur_col_order: &[u32],
    dense_image: &mut [u32],
    work_clock: &mut clock::WorkClock,
) -> Option<verify::Generator> {
    if first_col_order.len() != cur_col_order.len() || first_col_order.len() != dense_image.len() {
        return None;
    }
    for (&src_v, &dst_v) in first_col_order.iter().zip(cur_col_order.iter()) {
        if let Some(slot) = dense_image.get_mut(usize::try_from(src_v).unwrap_or(usize::MAX)) {
            *slot = dst_v;
        }
    }

    verify_ctx.verify(problem, dense_image, work_clock)
}
