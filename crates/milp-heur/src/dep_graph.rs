//! Sparse `O(deg)` dependency-graph constructive primal heuristic.
//!
//! Builds CSR out-neighbor implication lists directly from extracted
//! implications, binary cliques (with linear `O(|C|)` lazy clique triggers
//! instead of quadratic pair expansion), and two-variable binary rows, then
//! selects branching binaries using heap/bucket minimum-remaining-degree queues
//! synchronized incrementally via a `TrailSyncCursor`. Follow Achterberg (2007),
//! *Constraint Integer Programming*, PhD thesis, TU Berlin, for propagation-based
//! constructive fixing.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

use milp_core::{clock, domain, invariant, problem};
use milp_model::kernel::{model, propagation, structure, trail, trail_scope};
use milp_model::policy;

use crate::verify::completion_stage::{
    CompletionTarget, Findings, RuleOutcome, prepare_completion_context, setup, skeleton,
};
use crate::{self as heur, adapter_budget, verify};

mod graph;

pub(crate) struct DepGraphSuiteOpts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

const DEFAULT_MAX_RESTARTS: usize = 3;

struct TrailSyncCursor {
    synced_entries: usize,
    is_fixed_binary: Vec<bool>,
    live_degree: Vec<u32>,
    clique_settled: Vec<bool>,
}

impl TrailSyncCursor {
    fn new(ncols: usize, graph: &graph::SparseGraph) -> Self {
        Self {
            synced_entries: 0,
            is_fixed_binary: vec![false; ncols],
            live_degree: graph.out_degree.clone(),
            clique_settled: vec![false; graph.clique_members.len()],
        }
    }

    /// Applies the trail entries past the last synced one to the live degrees.
    ///
    /// An expired frame stops before the next entry, where a later call resumes.
    fn sync_from_trail(
        &mut self,
        graph: &graph::SparseGraph,
        trail_state: &trail::Trail,
        heap_out: &mut Vec<usize>,
        buckets: &mut DegreeBuckets,
        use_buckets: bool,
        frame: &mut clock::ClockFrame<'_>,
    ) -> clock::Budgeted<()> {
        let entries = trail_state.entries();
        if self.synced_entries > entries.len() {
            self.synced_entries = entries.len();
            return clock::Budgeted::Complete(());
        }
        for (pos, entry) in entries.iter().enumerate().skip(self.synced_entries) {
            if frame.is_expired() {
                self.synced_entries = pos;
                return clock::Budgeted::Incomplete { partial: None };
            }
            let c = entry.column.slot();
            let Some(cbox) = trail_state.box_of(entry.column) else {
                continue;
            };
            let (Some(lo), Some(hi)) = (cbox.lower.finite(), cbox.upper.finite()) else {
                continue;
            };
            if lo != hi {
                continue;
            }
            if self.is_fixed_binary.get(c).copied().unwrap_or(false) {
                continue;
            }
            if let Some(flag) = self.is_fixed_binary.get_mut(c) {
                *flag = true;
            }
            if use_buckets {
                buckets.remove(c);
            }

            let out = graph.out_edges.get(c).map_or(&[][..], Vec::as_slice);
            frame.record(
                clock::CounterFamily::Polish,
                u64::try_from(out.len().max(1)).unwrap_or(1),
            );
            for edge in out {
                if edge.cond_val == lo
                    && let Some(d) = self.live_degree.get_mut(edge.target_col)
                {
                    let next = d.saturating_sub(1);
                    if next != *d {
                        *d = next;
                        if !self
                            .is_fixed_binary
                            .get(edge.target_col)
                            .copied()
                            .unwrap_or(true)
                        {
                            if use_buckets {
                                buckets.update(edge.target_col, next);
                            } else {
                                heap_out.push(edge.target_col);
                            }
                        }
                    }
                }
            }

            for &(clq_id, active_val) in graph.clique_refs.get(c).map_or(&[][..], Vec::as_slice) {
                if lo != active_val || self.clique_settled.get(clq_id).copied().unwrap_or(true) {
                    continue;
                }
                if let Some(settled) = self.clique_settled.get_mut(clq_id) {
                    *settled = true;
                }
                let members = graph
                    .clique_members
                    .get(clq_id)
                    .map_or(&[][..], Vec::as_slice);
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(members.len().max(1)).unwrap_or(1),
                );
                for &(other, _) in members {
                    if other == c {
                        continue;
                    }
                    if let Some(d) = self.live_degree.get_mut(other) {
                        let next = d.saturating_sub(1);
                        if next != *d {
                            *d = next;
                            if !self.is_fixed_binary.get(other).copied().unwrap_or(true) {
                                if use_buckets {
                                    buckets.update(other, next);
                                } else {
                                    heap_out.push(other);
                                }
                            }
                        }
                    }
                }
            }
        }
        self.synced_entries = entries.len();

        clock::Budgeted::Complete(())
    }
}

struct DegreeBuckets {
    buckets: Vec<Vec<usize>>,
    col_bucket: Vec<Option<(usize, usize)>>,
    min_nonempty: usize,
}

impl DegreeBuckets {
    fn new(ncols: usize) -> Self {
        Self {
            buckets: vec![Vec::new(); 65],
            col_bucket: vec![None; ncols],
            min_nonempty: 0,
        }
    }

    fn insert(&mut self, col: usize, degree: u32) {
        let b = usize::try_from(degree).unwrap_or(64).min(64);
        if b >= self.buckets.len() {
            return;
        }
        let pos = self.buckets.get(b).map_or(0, Vec::len);
        if let Some(bucket) = self.buckets.get_mut(b) {
            bucket.push(col);
        }
        if let Some(slot) = self.col_bucket.get_mut(col) {
            *slot = Some((b, pos));
        }
        if b < self.min_nonempty {
            self.min_nonempty = b;
        }
    }

    fn remove(&mut self, col: usize) {
        let Some((b, pos)) = self.col_bucket.get(col).copied().flatten() else {
            return;
        };
        if let Some(bucket) = self.buckets.get_mut(b)
            && pos < bucket.len()
        {
            let _ = bucket.swap_remove(pos);
            if let Some(&moved) = bucket.get(pos)
                && let Some(m_slot) = self.col_bucket.get_mut(moved)
            {
                *m_slot = Some((b, pos));
            }
        }
        if let Some(slot) = self.col_bucket.get_mut(col) {
            *slot = None;
        }
    }

    fn update(&mut self, col: usize, next_deg: u32) {
        if self.col_bucket.get(col).copied().flatten().is_some() {
            self.remove(col);
            self.insert(col, next_deg);
        }
    }

    /// Takes a column of least degree; `Complete(None)` means that none is left.
    fn pop_min(&mut self, frame: &mut clock::ClockFrame<'_>) -> clock::Budgeted<Option<usize>> {
        while self.min_nonempty < self.buckets.len() {
            if frame.is_expired() {
                return clock::Budgeted::Incomplete { partial: None };
            }
            if let Some(bucket) = self.buckets.get_mut(self.min_nonempty)
                && let Some(col) = bucket.pop()
            {
                if let Some(slot) = self.col_bucket.get_mut(col) {
                    *slot = None;
                }
                return clock::Budgeted::Complete(Some(col));
            }
            self.min_nonempty = self.min_nonempty.saturating_add(1);
            frame.record(clock::CounterFamily::Polish, 1);
        }

        clock::Budgeted::Complete(None)
    }
}
/// Read-only inputs of one restart.
struct PassCtx<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    graph: &'a graph::SparseGraph,
    level_id: problem::objective::LevelId,
    restart: usize,
    cancel: Option<&'a clock::CancelToken>,
}

/// Unfixed binaries by live degree: a heap on the first restart, buckets on later ones.
struct BranchQueue {
    cursor: TrailSyncCursor,
    buckets: DegreeBuckets,
    use_buckets: bool,
    heap: BinaryHeap<Reverse<(u32, i64, usize)>>,
    touched: Vec<usize>,
}

impl BranchQueue {
    fn new(ctx: &PassCtx<'_>, clock: &mut clock::DetClock) -> Self {
        let ncols = ctx.km.num_cols();
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(ncols.saturating_mul(3).div_ceil(8).max(1)).unwrap_or(1),
        );
        Self {
            cursor: TrailSyncCursor::new(ncols, ctx.graph),
            buckets: DegreeBuckets::new(ncols),
            use_buckets: ctx.restart >= 1,
            heap: BinaryHeap::new(),
            touched: Vec::new(),
        }
    }

    /// Queues every binary `trail` leaves free; incomplete when the trail was not fully read.
    fn fill(
        &mut self,
        ctx: &PassCtx<'_>,
        trail: &trail::Trail,
        clock: &mut clock::DetClock,
    ) -> clock::Budgeted<()> {
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        let synced = self.read_trail(ctx.graph, trail, &mut frame);
        for &c in &ctx.graph.binary_cols {
            if frame.is_expired() {
                break;
            }
            frame.record(clock::CounterFamily::Scan, 1);
            if self.cursor.is_fixed_binary.get(c).copied().unwrap_or(false) {
                continue;
            }
            let deg = self.cursor.live_degree.get(c).copied().unwrap_or(0);
            if self.use_buckets {
                self.buckets.insert(c, deg);
            } else {
                let obj = ctx.graph.obj_coeffs.get(c).copied().unwrap_or(0);
                let score_obj = if ctx.restart == 0 { obj } else { -obj };
                self.heap.push(Reverse((deg, score_obj, c)));
            }
        }
        let _ = frame.finish();

        synced
    }

    fn read_trail(
        &mut self,
        graph: &graph::SparseGraph,
        trail: &trail::Trail,
        frame: &mut clock::ClockFrame<'_>,
    ) -> clock::Budgeted<()> {
        self.cursor.sync_from_trail(
            graph,
            trail,
            &mut self.touched,
            &mut self.buckets,
            self.use_buckets,
            frame,
        )
    }

    /// Takes a column of least live degree; `Complete(None)` means that none is left.
    fn pop_next(
        &mut self,
        graph: &graph::SparseGraph,
        clock: &mut clock::DetClock,
    ) -> clock::Budgeted<Option<usize>> {
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        let picked = if self.use_buckets {
            self.buckets.pop_min(&mut frame)
        } else {
            clock::Budgeted::Complete(self.pop_heap(graph, &mut frame))
        };
        let _ = frame.finish();

        picked
    }

    /// Pops the heap down to its first free column, requeuing entries with an outdated degree.
    fn pop_heap(
        &mut self,
        graph: &graph::SparseGraph,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<usize> {
        while let Some(Reverse((deg, _obj, col))) = self.heap.pop() {
            frame.record(clock::CounterFamily::Polish, 1);
            if self
                .cursor
                .is_fixed_binary
                .get(col)
                .copied()
                .unwrap_or(true)
            {
                continue;
            }
            if self.cursor.live_degree.get(col).copied().unwrap_or(0) == deg {
                return Some(col);
            }
            self.push_heap(graph, col);
        }

        None
    }

    fn push_heap(&mut self, graph: &graph::SparseGraph, col: usize) {
        let deg = self.cursor.live_degree.get(col).copied().unwrap_or(0);
        let obj = graph.obj_coeffs.get(col).copied().unwrap_or(0);
        self.heap.push(Reverse((deg, obj, col)));
    }

    /// Requeues the columns whose degree the newest trail entries changed; incomplete when the
    /// trail was not fully read.
    fn sync(
        &mut self,
        graph: &graph::SparseGraph,
        trail: &trail::Trail,
        clock: &mut clock::DetClock,
    ) -> clock::Budgeted<()> {
        self.touched.clear();
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        let synced = self.read_trail(graph, trail, &mut frame);
        let mut touched = std::mem::take(&mut self.touched);
        for c in touched.drain(..) {
            if !self.use_buckets && !self.cursor.is_fixed_binary.get(c).copied().unwrap_or(true) {
                self.push_heap(graph, c);
            }
        }
        self.touched = touched;
        let _ = frame.finish();

        synced
    }
}

/// How fixing one column ended.
enum FixStep {
    /// The column is absent, unbounded, or already fixed.
    Skipped,
    /// One of its values propagated without conflict.
    Fixed,
    /// Both values conflict.
    Refuted,
    /// The budget ended a propagation.
    BudgetExpired,
}

/// Fixes `col_slot` to its preferred value, else to the other one, and propagates.
fn fix_column(
    ctx: &PassCtx<'_>,
    col_slot: usize,
    trail: &mut trail::Trail,
    prop: &mut propagation::Propagation,
    clock: &mut clock::DetClock,
) -> Result<FixStep, heur::HeurError> {
    let Some(col_spec) = ctx.km.columns().get(col_slot) else {
        return Ok(FixStep::Skipped);
    };
    let Some(cbox) = trail.box_of(col_spec.id) else {
        return Ok(FixStep::Skipped);
    };
    let (Some(lo), Some(hi)) = (cbox.lower.finite(), cbox.upper.finite()) else {
        return Ok(FixStep::Skipped);
    };
    if lo == hi {
        return Ok(FixStep::Skipped);
    }

    let locks = ctx.st.locks.get(col_spec.id);
    let obj_c = ctx.graph.obj_coeffs.get(col_slot).copied().unwrap_or(0);
    let prefer_zero = match ctx.restart % 3 {
        0 => (locks.up < locks.down && obj_c >= 0) || obj_c > 0,
        1 => locks.up <= locks.down,
        _ => obj_c >= 0,
    };
    let first_val = if prefer_zero { lo } else { hi };
    let second_val = if first_val == lo { hi } else { lo };

    for &try_val in &[first_val, second_val] {
        let mut scope = trail_scope::PropagationScope::new(trail, prop);
        let side = if try_val >= hi {
            domain::Side::Lower
        } else {
            domain::Side::Upper
        };
        let lit = trail::Literal {
            column: col_spec.id,
            side,
            value: try_val,
        };
        match scope.trail_mut().push_decision(lit) {
            Ok(trail::TightenOutcome::Tightened | trail::TightenOutcome::Unchanged) => {
                let (tr_ref, prop_ref) = scope.parts();
                match prop_ref.propagate(tr_ref, ctx.st, ctx.level_id, None, clock) {
                    propagation::PropagateOutcome::Consistent { .. } => {
                        scope.commit();
                        return Ok(FixStep::Fixed);
                    }
                    propagation::PropagateOutcome::Conflict { .. } => {
                        scope.rollback_and_record(clock);
                    }
                    propagation::PropagateOutcome::BudgetExpired { .. } => {
                        scope.rollback_and_record(clock);
                        return Ok(FixStep::BudgetExpired);
                    }
                    propagation::PropagateOutcome::Invariant(err) => {
                        scope.rollback();
                        return Err(err.into());
                    }
                }
            }
            Ok(trail::TightenOutcome::Conflict) => {
                scope.rollback();
            }
            Err(_) => {
                scope.rollback();
                return Err(invariant::Error::new(&"dep_graph::push_decision").into());
            }
        }
    }

    Ok(FixStep::Refuted)
}

/// How one restart ended.
struct PassEnd {
    /// The trail holds a propagated assignment.
    consistent: bool,
    /// A budget or cancellation cut some step short.
    interrupted: bool,
}

/// Fixes binaries in queue order until none is left, a column is refuted, or the budget ends.
fn run_fixing_pass(
    ctx: &PassCtx<'_>,
    trail: &mut trail::Trail,
    prop: &mut propagation::Propagation,
    clock: &mut clock::DetClock,
) -> Result<PassEnd, heur::HeurError> {
    let mut queue = BranchQueue::new(ctx, clock);
    let mut interrupted = !queue.fill(ctx, trail, clock).is_complete();
    while !clock.is_frame_expired() && !clock::CancelToken::any_cancelled(ctx.cancel) {
        let clock::Budgeted::Complete(next_col) = queue.pop_next(ctx.graph, clock) else {
            interrupted = true;
            break;
        };
        let Some(col_slot) = next_col else {
            break;
        };
        match fix_column(ctx, col_slot, trail, prop, clock)? {
            FixStep::Skipped => {}
            FixStep::Fixed => {
                interrupted |= !queue.sync(ctx.graph, trail, clock).is_complete();
            }
            FixStep::Refuted => {
                return Ok(PassEnd {
                    consistent: false,
                    interrupted,
                });
            }
            FixStep::BudgetExpired => {
                return Ok(PassEnd {
                    consistent: false,
                    interrupted: true,
                });
            }
        }
    }

    Ok(PassEnd {
        consistent: true,
        interrupted,
    })
}

/// Integer point inside the boxes of `trail`, on the side the objective and locks prefer.
fn point_in_boxes(
    ctx: &PassCtx<'_>,
    trail: &trail::Trail,
    clock: &mut clock::DetClock,
) -> Vec<i64> {
    let ncols = ctx.km.num_cols();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut cand_vals = vec![0_i64; ncols];
    for (slot_idx, spec) in ctx.km.columns().iter().enumerate() {
        let Some(cbox) = trail.box_of(spec.id) else {
            continue;
        };
        let obj_c = ctx.graph.obj_coeffs.get(slot_idx).copied().unwrap_or(0);
        let seed = verify::initial_integer_seed_in_box(&cbox, obj_c, ctx.st.locks.get(spec.id));
        if let Some(target) = cand_vals.get_mut(slot_idx) {
            *target = seed;
        }
    }

    cand_vals
}

/// Builds the dependency graph in its own frame; `None` when the frame expires first.
fn build_graph(
    km: &model::Model,
    st: &structure::Structure,
    active_slot: usize,
    clock: &mut clock::DetClock,
) -> Option<graph::SparseGraph> {
    let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
    let graph = graph::SparseGraph::build(km, st, active_slot, &mut frame);
    let _ = frame.finish();

    graph
}

/// Fixes binaries in order of least live degree, propagating each, and keeps the best verified
/// point over the restarts, else the skeletons to complete.
///
/// [`clock::Budgeted::Complete`] means that every restart ran to its end; a run cut short hands
/// over what it found.
pub(crate) fn run_dep_graph_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    lp_policy: &policy::LpBridgePolicy,
    opts: DepGraphSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<clock::Budgeted<RuleOutcome>, heur::HeurError> {
    let target = CompletionTarget::new(
        heur::CandidateSource::Rounding,
        Some(heur::RuleFamily::DepGraph),
        opts.defer_completion,
        opts.active_slot,
    );
    let ready = match RuleOutcome::start_or_end(prepare_completion_context(
        km, st_opt, target, cancel, clock,
    )) {
        Ok(ready) => ready,
        Err(end) => return Ok(end),
    };
    let st = &*ready.st;

    let prop_setup_ops = setup::effective_prop_setup_ops(
        km,
        opts.shared_model,
        opts.root_prop,
        opts.local_boxes,
        opts.active_slot,
    );
    if !setup::setup_fits_frame(clock, prop_setup_ops) {
        return Ok(adapter_budget::cut_short(cancel, None));
    }
    let Some(graph) = build_graph(km, st, opts.active_slot, clock) else {
        return Ok(adapter_budget::cut_short(cancel, None));
    };
    if graph.binary_cols.is_empty() {
        return Ok(clock::Budgeted::Complete(RuleOutcome::None));
    }

    // Propagate the root once (or clone the settled root snapshot); every restart then undoes
    // back to this fixpoint through the trail and propagator undo logs.
    let base = setup::base_propagation(
        setup::BaseRequest {
            km,
            st,
            shared_model: opts.shared_model,
            root_prop: opts.root_prop,
            local_boxes: opts.local_boxes,
            active_slot: opts.active_slot,
            built_trail: None,
            first_run: setup::FirstRun::ToFrameEnd,
        },
        clock,
    )?;
    let base = match RuleOutcome::start_or_end(base.into_budgeted(cancel)) {
        Ok(base) => base,
        Err(end) => return Ok(end),
    };
    let (mut prop, mut cur_trail) = (base.prop, base.trail);
    let root_mark = cur_trail.mark();
    let root_len = cur_trail.len();
    let root_prop_mark = prop.mark();

    let mut found = Findings::default();
    // Set once a budget or cancellation keeps some restart from fixing every binary.
    let mut interrupted = false;
    for restart in 0..DEFAULT_MAX_RESTARTS {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            interrupted = true;
            break;
        }

        if restart > 0 {
            let undone = cur_trail.len().saturating_sub(root_len);
            cur_trail.rollback_to(root_mark);
            prop.rollback_to(root_prop_mark);
            prop.record_pending_work(clock);
            clock.record_scan(undone.max(1));
        }

        if clock.is_frame_expired() {
            interrupted = true;
            break;
        }
        let ctx = PassCtx {
            km,
            st,
            graph: &graph,
            level_id: ready.level_id,
            restart,
            cancel,
        };
        let pass = run_fixing_pass(&ctx, &mut cur_trail, &mut prop, clock)?;
        interrupted |= pass.interrupted;
        if !pass.consistent {
            continue;
        }

        // The trail holds a propagated assignment even when the pass was cut short, so its point is
        // worth certifying either way.
        let cand_vals = point_in_boxes(&ctx, &cur_trail, clock);
        let outcome =
            skeleton::complete_or_defer_i64(km, &cand_vals, lp_policy, target, cancel, clock)?;
        found.record(outcome, clock);
    }

    interrupted |= clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel);

    Ok(found.into_outcome().budgeted(interrupted, cancel))
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};
    use milp_model::kernel::{model, structure, trail};
    use milp_model::policy;

    use crate::verify;

    fn build_sparse_chain_model(n: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let mut cols = Vec::with_capacity(n);
        for _ in 0..n {
            cols.push(b.add_binary().expect("bin"));
        }
        let mut obj_terms = Vec::with_capacity(n);
        for (i, &c) in cols.iter().enumerate() {
            obj_terms.push((c, if i % 2 == 0 { 2_i64 } else { 1_i64 }));
            if let Some(&next) = cols.get(i + 1) {
                b.add_linear(
                    [(c, 1_i64), (next, 1_i64)],
                    problem::scalar::LinearRange::ge(1_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(
                        u32::try_from(i).unwrap_or(0),
                    )),
                )
                .expect("pair cover");
            }
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj_terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");

        let prob = b.build().expect("prob");
        model::Model::from_problem(&prob).expect("km")
    }

    fn run_dep_graph(
        km: &model::Model,
        st_opt: Option<&milp_model::kernel::structure::Structure>,
        lp_policy: &policy::LpBridgePolicy,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<crate::PrimalCandidate>, crate::HeurError> {
        let opts = super::DepGraphSuiteOpts {
            shared_model: None,
            root_prop: None,
            local_boxes: None,
            defer_completion: false,
            active_slot: 0,
        };
        let ended = super::run_dep_graph_in_suite(km, st_opt, lp_policy, opts, cancel, clock)?;
        match ended.into_partial() {
            Some(verify::completion_stage::RuleOutcome::Candidate(cand)) => Ok(Some(cand)),
            _ => Ok(None),
        }
    }

    #[test]
    fn dep_graph_solves_sparse_implication_and_scales_linearly() {
        let lp_pol = policy::LpBridgePolicy::default();

        let mut work_by_n = Vec::new();
        for &n in &[100_usize, 1_000_usize, 10_000_usize] {
            let km = build_sparse_chain_model(n);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(10_000_000));
            let res = run_dep_graph(&km, None, &lp_pol, None, frame.clock_mut()).expect("no error");
            let spent = frame.finish();
            assert!(res.is_some(), "must find feasible solution for n={n}");
            work_by_n.push(spent.max(1));
        }

        let w100 = work_by_n.first().copied().unwrap_or(1);
        let w10k = work_by_n.get(2).copied().unwrap_or(1);
        assert!(
            w10k <= w100.saturating_mul(250),
            "dep_graph work should scale linearly: w100={w100}, w10k={w10k}"
        );
    }

    #[test]
    fn dep_graph_aborts_promptly_on_tight_budget() {
        let km = build_sparse_chain_model(2_000);
        let lp_pol = policy::LpBridgePolicy::default();
        let mut setup_clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut setup_clk);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(5));
        let res =
            run_dep_graph(&km, Some(&st), &lp_pol, None, frame.clock_mut()).expect("clean abort");
        let spent = frame.finish();
        assert!(res.is_none());
        // The fixed model copy, propagator, and trail setup cannot fit a 5-sub-tick frame, so
        // the rule declines before paying for it instead of overshooting the deadline.
        let setup_ops = verify::completion_stage::setup::propagation_setup_ops(&km, None, None);
        assert!(
            clock::FamilyWeights::default().charge_for(clock::CounterFamily::Scan, setup_ops) > 5
        );
        assert!(
            spent <= 5_000,
            "tight budget abort overspent: {spent} (setup {setup_ops} ops must be declined)"
        );
    }

    fn main_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
    }

    #[test]
    fn interrupted_trail_sync_resumes_at_the_entry_it_stopped_before() {
        let n = 24_usize;
        let km = build_sparse_chain_model(n);
        let mut clk = main_clock();
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut frame = clk.push_frame_sub_ticks(u64::MAX / 4);
        let graph = super::graph::SparseGraph::build(&km, &st, 0, &mut frame).expect("graph");
        let _ = frame.finish();
        // Every other column at zero, which each uses up an implication of both neighbors.
        let mut tr = trail::Trail::from_model(&km);
        for spec in km.columns().iter().step_by(2) {
            assert!(tr.push_decision(trail::Literal::upper(spec.id, 0)).is_ok());
        }
        let entries = tr.entries().len();
        let sync = |cursor: &mut super::TrailSyncCursor, cap: u64| {
            let mut clk = main_clock();
            let mut frame = clk.push_frame_sub_ticks(cap);
            let mut buckets = super::DegreeBuckets::new(n);
            cursor
                .sync_from_trail(
                    &graph,
                    &tr,
                    &mut Vec::new(),
                    &mut buckets,
                    false,
                    &mut frame,
                )
                .is_complete()
        };
        let mut whole = super::TrailSyncCursor::new(n, &graph);
        assert!(sync(&mut whole, u64::MAX / 4));
        assert_ne!(whole.live_degree, graph.out_degree);

        let mut stops = Vec::new();
        for cap in (0..=16_384).step_by(64) {
            let mut cursor = super::TrailSyncCursor::new(n, &graph);
            let complete = sync(&mut cursor, cap);
            assert_eq!(complete, cursor.synced_entries == entries, "cap={cap}");
            stops.push(cursor.synced_entries);
            assert!(sync(&mut cursor, u64::MAX / 4), "cap={cap}");
            assert_eq!(cursor.synced_entries, entries, "cap={cap}");
            assert_eq!(cursor.is_fixed_binary, whole.is_fixed_binary, "cap={cap}");
            assert_eq!(cursor.live_degree, whole.live_degree, "cap={cap}");
            assert_eq!(cursor.clique_settled, whole.clique_settled, "cap={cap}");
        }
        assert!(stops.is_sorted(), "{stops:?}");
        stops.dedup();
        assert_eq!(stops, (0..=entries).collect::<Vec<_>>());
    }

    #[test]
    fn expired_bucket_pop_is_not_an_empty_queue() {
        let mut buckets = super::DegreeBuckets::new(2);
        buckets.insert(0, 40);
        let mut clk = main_clock();
        let mut pop = |buckets: &mut super::DegreeBuckets, cap: u64| {
            let mut frame = clk.push_frame_sub_ticks(cap);
            buckets.pop_min(&mut frame)
        };
        let mut unfinished = 0_u32;
        while pop(&mut buckets, 500) == (clock::Budgeted::Incomplete { partial: None }) {
            unfinished += 1;
            assert!(unfinished < 40, "each frame advances the scan");
        }
        assert!(unfinished > 0);
        assert_eq!(
            pop(&mut buckets, u64::MAX / 4),
            clock::Budgeted::Complete(None)
        );
        buckets.insert(1, 3);
        assert_eq!(
            pop(&mut buckets, 0),
            clock::Budgeted::Incomplete { partial: None }
        );
        assert_eq!(
            pop(&mut buckets, u64::MAX / 4),
            clock::Budgeted::Complete(Some(1))
        );
    }

    #[test]
    fn dep_graph_never_reports_a_cut_short_run_as_complete() {
        let km = build_sparse_chain_model(12);
        let mut clk = main_clock();
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let run = |stop: u64| {
            let mut clk = main_clock();
            let mut frame = clk.push_stop_frame_sub_ticks(stop);
            let opts = super::DepGraphSuiteOpts {
                shared_model: None,
                root_prop: None,
                local_boxes: None,
                defer_completion: false,
                active_slot: 0,
            };
            let ended = super::run_dep_graph_in_suite(
                &km,
                Some(&st),
                &policy::LpBridgePolicy::default(),
                opts,
                None,
                frame.clock_mut(),
            )
            .expect("run");
            (ended, frame.finish())
        };
        let (_, full) = run(u64::MAX / 4);
        let mut partial_candidates = 0_u32;
        for k in 0..=256_u64 {
            let stop = full * k / 256;
            let (ended, spent) = run(stop);
            assert_eq!(ended.is_complete(), spent < stop, "stop={stop}");
            partial_candidates += u32::from(matches!(
                ended,
                clock::Budgeted::Incomplete {
                    partial: Some(verify::completion_stage::RuleOutcome::Candidate(_)),
                }
            ));
        }
        assert!(run(full + 1).0.is_complete());
        assert!(partial_candidates > 0);
    }
}
