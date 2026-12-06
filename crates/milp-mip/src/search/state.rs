//! Three-tier search state architecture: immutable [`LevelContext`], coordinator-synchronized
//! [`SharedState`], and lock-free worker-local [`WorkerState`].
//!
//! Uses ordered deterministic collections (`BTreeMap`/`BTreeSet`), zero interior mutability,
//! and deterministic work clocks only. All shared mutations synchronize deterministically at epoch
//! barriers in canonical [`milp_core::clock::WorkerId`] order.
//!
//! # References
//!
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.

use std::collections::BTreeSet;
use std::sync::Arc;

use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::model::{column, level, problem, row, value};
use milp_core::space::{hold, solution, validity};
use milp_core::{clock, domain, raw, scale};
use milp_cuts::{cut, pool, scheduler};
use milp_exact::number;
use milp_lp::{node as lp_node, propagation, solver, structure};
use milp_presolve::postsolve;

use crate::candidate;
use crate::config;
use crate::search::{branch, conflict, node_store};
use crate::telemetry;

/// Level objective metadata used for cutoff calculation and dominance checks.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelCutoffConfig {
    /// Constant integer offset added to the level's linear objective.
    pub objective_offset: i128,
    /// Objective lattice step (`Some(g)` when all terms and offset lie on integer step `g`).
    pub grid: Option<i128>,
    /// Whether further lexicographic levels follow or this is the final tie-breaking level.
    pub position: level::Position,
    /// Hold rule enforced after this level settles.
    pub rule: level::Rule,
    /// Validity tag of claims derived using this level's cutoff.
    pub at_cutoff_validity: validity::Validity,
}

impl LevelCutoffConfig {
    /// Derives level cutoff metadata from `problem` at `active_level`.
    #[must_use]
    pub fn from_problem(problem: &problem::MipProblem, active_level: level::Id) -> Self {
        match problem.objectives().level(active_level) {
            Some(lvl) => {
                let view = level::View::new(active_level, lvl.position());
                Self {
                    objective_offset: lvl.offset(),
                    grid: lvl.grid(),
                    position: lvl.position(),
                    rule: lvl.rule(),
                    at_cutoff_validity: view.at_cutoff(),
                }
            }
            None => Self {
                objective_offset: 0,
                grid: None,
                position: level::Position::Last,
                rule: level::Rule::Exact,
                at_cutoff_validity: level::View::new(active_level, level::Position::Last)
                    .at_cutoff(),
            },
        }
    }

    /// Computes a sound integer LP cutoff `c^T x + offset <= cutoff` (never over-pruning tied
    /// or non-integral optima) given current `incumbent`.
    #[must_use]
    pub fn safe_lp_cutoff(&self, incumbent: &number::Rational) -> Option<i64> {
        let big = incumbent.to_big_rational();
        let is_int = incumbent.is_integer();
        let raw_i128 = if self.position == level::Position::Earlier && is_int {
            let step = self.grid.unwrap_or(0);
            if step > 0 {
                incumbent.as_i128()?.checked_sub(step)?
            } else {
                incumbent.as_i128()?
            }
        } else if is_int {
            incumbent.as_i128()?
        } else {
            // Ceiling division for non-integral incumbent avoids pruning fractional completions.
            let (q, r) = (big.numer() / big.denom(), big.numer() % big.denom());
            let ceil_big = if !r.is_zero() && !big.is_negative() {
                q + 1
            } else {
                q
            };
            ceil_big.to_i128()?
        };

        i64::try_from(raw_i128).ok()
    }
}

/// Immutable per-level search context shared across all workers (`Arc<LevelContext>`).
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LevelContext {
    /// Active working (presolved/level) MIP problem.
    pub problem: Arc<problem::MipProblem>,
    /// Unreduced original MIP problem for postsolve verification and completion.
    pub original_problem: Arc<problem::MipProblem>,
    /// Bidirectional postsolve map between `problem` and `original_problem`.
    pub postsolve: Arc<postsolve::Postsolve>,
    /// Optional unscaled raw model for independent exact checking.
    pub raw_model: Option<Arc<raw::RawModel>>,
    /// Optional rescaling map between `original_problem` and `raw_model`.
    pub rescale: Option<Arc<scale::Rescale>>,
    /// Level-filtered structural knowledge store (`Structure::filter_for_level`).
    pub structure: structure::Structure,
    /// Active lexicographic objective level identifier.
    pub active_level: level::Id,
    /// Held limits from earlier settled lexicographic levels.
    pub held_limits: Vec<hold::Hold>,
    /// Active-level cutoff and dominance metadata.
    pub cutoff_config: LevelCutoffConfig,
    /// Base level-entry validity (problem validity joined with after-hold reaches).
    pub base_validity: validity::Validity,
}

impl LevelContext {
    /// Builds an immutable [`LevelContext`] for `active_level`, filtering `raw_structure` to drop
    /// any stale level-specific or subtree-local entries.
    #[must_use]
    pub fn new(
        problem: Arc<problem::MipProblem>,
        original_problem: Arc<problem::MipProblem>,
        postsolve: Arc<postsolve::Postsolve>,
        raw_structure: &structure::Structure,
        active_level: level::Id,
        held_limits: Vec<hold::Hold>,
    ) -> Self {
        let filtered = raw_structure.filter_for_level(active_level);
        let cutoff_config = LevelCutoffConfig::from_problem(&problem, active_level);
        let base_validity = problem.validity();

        Self {
            problem,
            original_problem,
            postsolve,
            raw_model: None,
            rescale: None,
            structure: filtered,
            active_level,
            held_limits,
            cutoff_config,
            base_validity,
        }
    }

    /// Attaches optional unscaled [`raw::RawModel`] and [`scale::Rescale`] handles.
    #[must_use]
    pub fn with_raw(mut self, raw_model: Arc<raw::RawModel>, rescale: Arc<scale::Rescale>) -> Self {
        self.raw_model = Some(raw_model);
        self.rescale = Some(rescale);
        self
    }
}

/// Globally valid bound fixing shared across workers and restart generations.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GlobalFixing {
    /// Target column identifier in working coordinates.
    pub column: column::Id,
    /// Tightened bound side.
    pub side: domain::Side,
    /// Exact integer bound value.
    pub value: i64,
    /// Validity scope justifying this fixing.
    pub validity: validity::Validity,
}

impl GlobalFixing {
    /// Creates a global bound fixing.
    #[must_use]
    pub const fn new(
        column: column::Id,
        side: domain::Side,
        value: i64,
        validity: validity::Validity,
    ) -> Self {
        Self {
            column,
            side,
            value,
            validity,
        }
    }
}

/// Best verified incumbent solution committed to [`SharedState`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncumbentState {
    /// Verified primal candidate and exact rational level values.
    pub candidate: candidate::AcceptedCandidate,
    /// Canonical lexicographic comparison rank (smaller is better).
    pub rank: solution::Rank,
}

impl IncumbentState {
    /// Constructs an [`IncumbentState`] from an accepted candidate, deriving its lexicographic
    /// [`solution::Rank`] and tie-breaking vector over `problem`.
    #[must_use]
    pub fn from_accepted(
        problem: &problem::MipProblem,
        candidate: candidate::AcceptedCandidate,
    ) -> Self {
        let levels: Vec<value::Value> = candidate
            .level_values
            .iter()
            .map(rational_to_value_floor)
            .collect();
        let tie = compute_tie_vector(problem, &candidate.values);
        let rank = solution::Rank::new(levels, tie);

        Self { candidate, rank }
    }
}

/// Per-worker outputs submitted at an epoch barrier for canonical deterministic reduction.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct WorkerEpochOutput {
    /// Logical worker emitting this output.
    pub worker: clock::WorkerId,
    /// Incremental telemetry and work-clock delta.
    pub telemetry: telemetry::TelemetryDelta,
    /// Incremental pseudocost, conflict, closure, and inference delta.
    pub pseudocosts: branch::PseudocostDelta,
    /// Incremental cut-scheduler delta.
    pub cut_snapshot: scheduler::WorkerCutSnapshot,
    /// Best verified incumbent candidate found by this worker during the epoch, if any.
    pub incumbent: Option<IncumbentState>,
    /// Newly spawned open child nodes produced during the epoch.
    pub spawned_nodes: Vec<node_store::NodeRecord>,
    /// Active node ids completed (branched or fathomed) during the epoch.
    pub completed_nodes: Vec<node_store::NodeId>,
    /// Active node ids returned unsplit to the frontier.
    pub returned_nodes: Vec<node_store::NodeId>,
    /// Optional paused node-owning task held across the barrier.
    pub paused_task: Option<node_store::PausedTask>,
    /// Newly discovered globally valid bound fixings.
    pub global_fixings: Vec<GlobalFixing>,
    /// Newly derived global/level cutting planes to commit into [`pool::CutPool`].
    pub cuts: Vec<cut::Cut>,
    /// Newly learned conflict clauses `(literals, lbd, validity)`.
    pub learned_clauses: Vec<(Vec<conflict::Literal>, u16, validity::Validity)>,
}

impl WorkerEpochOutput {
    /// Creates an empty epoch output payload for `worker`.
    #[must_use]
    pub fn new(worker: clock::WorkerId) -> Self {
        Self {
            worker,
            telemetry: telemetry::TelemetryDelta::new(worker),
            pseudocosts: branch::PseudocostDelta::new(worker),
            cut_snapshot: scheduler::WorkerCutSnapshot::empty(worker),
            incumbent: None,
            spawned_nodes: Vec::new(),
            completed_nodes: Vec::new(),
            returned_nodes: Vec::new(),
            paused_task: None,
            global_fixings: Vec::new(),
            cuts: Vec::new(),
            learned_clauses: Vec::new(),
        }
    }
}

/// Global coordinator-owned solver state synchronized deterministically at epoch barriers.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SharedState {
    /// Best verified incumbent found so far, if any.
    pub incumbent: Option<IncumbentState>,
    /// Global open frontier and paused-task node store conserving dual lower bound.
    pub node_store: node_store::NodeStore,
    /// Global persistent cutting-plane pool.
    pub cut_pool: pool::CutPool,
    /// Global persistent cross-node cutting-plane scheduler.
    pub cut_scheduler: scheduler::CutScheduler,
    /// Global learned 1-UIP conflict clause database.
    pub conflict_clauses: conflict::ConflictClauseStore,
    /// Global merged pseudocosts, conflict, closure, and inference tables.
    pub pseudocosts: branch::PseudocostTable,
    /// Accumulated global bound fixings valid across the search tree.
    pub global_fixings: Vec<GlobalFixing>,
    /// Aggregated deterministic search telemetry and global clock.
    pub telemetry: telemetry::SearchTelemetry,
}

impl SharedState {
    /// Initializes [`SharedState`] from problem dimensions and [`config::EngineConfig`].
    #[must_use]
    pub fn new(num_columns: usize, cfg: &config::EngineConfig) -> Self {
        Self {
            incumbent: None,
            node_store: node_store::NodeStore::new(),
            cut_pool: pool::CutPool::new(),
            cut_scheduler: scheduler::CutScheduler::new(cfg.heur.lp_floor),
            conflict_clauses: conflict::ConflictClauseStore::new(
                usize::try_from(cfg.conflict.max_clauses).unwrap_or(conflict::DEFAULT_MAX_CLAUSES),
                usize::try_from(cfg.conflict.max_width).unwrap_or(conflict::DEFAULT_MAX_WIDTH),
            ),
            pseudocosts: branch::PseudocostTable::new(num_columns),
            global_fixings: Vec::new(),
            telemetry: telemetry::SearchTelemetry::new(
                cfg.work.family_weights(),
                cfg.heur.lp_floor,
            ),
        }
    }

    /// Returns the best exact incumbent objective value at the active level, if any.
    #[must_use]
    pub fn incumbent_objective(&self) -> Option<&number::Rational> {
        self.incumbent
            .as_ref()
            .map(|inc| &inc.candidate.active_value)
    }

    /// Offers a candidate incumbent, keeping the strictly better [`solution::Rank`].
    pub fn offer_incumbent(&mut self, cand: IncumbentState) -> bool {
        let better = self
            .incumbent
            .as_ref()
            .is_none_or(|cur| cand.rank < cur.rank);
        if better {
            self.incumbent = Some(cand);
            true
        } else {
            false
        }
    }

    /// Commits a batch of [`WorkerEpochOutput`]s in strict canonical [`clock::WorkerId`] order,
    /// conserving global dual lower bound and updating all shared tables deterministically.
    pub fn commit_epoch_barrier(
        &mut self,
        outputs: Vec<WorkerEpochOutput>,
        ctx: &LevelContext,
        cfg: &config::EngineConfig,
    ) {
        let mut sorted = outputs;
        sorted.sort_by_key(|out| out.worker);

        let mut tel_deltas = Vec::with_capacity(sorted.len());
        let mut pc_deltas = Vec::with_capacity(sorted.len());
        let mut cut_snaps = Vec::with_capacity(sorted.len());

        for mut out in sorted {
            if let Some(inc) = out.incumbent.take()
                && self.offer_incumbent(inc)
            {
                out.telemetry.incumbents_found = out.telemetry.incumbents_found.saturating_add(1);
            }

            for nid in out.completed_nodes {
                self.node_store.complete_active(nid);
            }
            for nid in out.returned_nodes {
                self.node_store.return_active(nid, &cfg.memory);
            }
            if let Some(paused) = out.paused_task {
                self.node_store.record_paused(paused);
            }
            for node in out.spawned_nodes {
                self.node_store.push_frontier(node, &cfg.memory);
            }

            for fixing in out.global_fixings {
                self.global_fixings.push(fixing);
            }
            for c in out.cuts {
                self.cut_pool.commit_cut(c, None, self.telemetry.epochs());
            }
            let live_empty = BTreeSet::new();
            for (lits, lbd, val) in out.learned_clauses {
                self.conflict_clauses
                    .insert_with_lbd(lits, lbd, val, &live_empty);
            }

            tel_deltas.push(out.telemetry);
            pc_deltas.push(out.pseudocosts);
            cut_snaps.push(out.cut_snapshot);
        }

        if let Some(inc_obj) = self.incumbent_objective().cloned() {
            let prune_equal = ctx.cutoff_config.position == level::Position::Earlier;
            self.node_store.prune_above(&inc_obj, prune_equal);
        }

        self.pseudocosts.merge_deltas(&pc_deltas);
        self.cut_scheduler.merge_workers(&cut_snaps);

        let dual_lb = self.node_store.global_lower_bound();
        let inc_ub = self.incumbent_objective().cloned();
        self.telemetry
            .commit_barrier_epoch(tel_deltas, dual_lb, inc_ub);
    }
}

/// Lock-free worker-local search state (`Send`, zero interior mutability).
#[non_exhaustive]
pub struct WorkerState {
    /// Logical worker identifier.
    pub worker_id: clock::WorkerId,
    /// Worker-local monotonic deterministic work clock.
    pub clock: clock::WorkClock,
    /// Deterministic PRNG keyed by `(seed, level, restart, worker)`.
    pub rng: clock::DeterministicRng,
    /// Warm-started search-node LP relaxation solver.
    pub node_lp: lp_node::NodeLp,
    /// Reversible exact domain trail with justification reasons.
    pub trail: conflict::DomainTrail,
    /// Worker-local cutting-plane cache.
    pub local_cuts: pool::LocalCutStore,
    /// Worker-local copy of the persistent cut scheduler.
    pub cut_scheduler: scheduler::CutScheduler,
    /// Worker-local branching scheduler.
    pub branch_scheduler: branch::BranchScheduler,
    /// Worker-strided [`node_store::NodeId`] allocator.
    pub node_allocator: node_store::WorkerNodeAllocator,
    /// Pending pseudocost delta buffered for the next epoch barrier.
    pub pending_pseudocosts: branch::PseudocostDelta,
    /// Pending telemetry delta buffered for the next epoch barrier.
    pub pending_telemetry: telemetry::TelemetryDelta,
}

impl WorkerState {
    /// Creates a new worker state initialized for `(ctx, worker_id, generation, cfg)`.
    pub fn new(
        ctx: &LevelContext,
        worker_id: clock::WorkerId,
        generation: u16,
        cfg: &config::EngineConfig,
    ) -> Result<Self, lp_node::NodeError> {
        let lp_opts = cfg.lp.to_lp_options();
        let mut node_lp = lp_node::NodeLp::new(Arc::clone(&ctx.problem), lp_opts)?;
        if let Some(lvl) = ctx.problem.objectives().level(ctx.active_level) {
            node_lp.activate_objective(lvl.objective())?;
        }
        let trail = conflict::DomainTrail::from_problem(&ctx.problem);
        let clock = clock::WorkClock::new(worker_id, cfg.work.family_weights());
        let rng = clock::DeterministicRng::new(
            cfg.seed,
            ctx.active_level.get(),
            u32::from(generation),
            worker_id,
        );

        Ok(Self {
            worker_id,
            clock,
            rng,
            node_lp,
            trail,
            local_cuts: pool::LocalCutStore::new(),
            cut_scheduler: scheduler::CutScheduler::new(cfg.heur.lp_floor),
            branch_scheduler: branch::BranchScheduler::new(),
            node_allocator: node_store::WorkerNodeAllocator::new(worker_id, 1),
            pending_pseudocosts: branch::PseudocostDelta::new(worker_id),
            pending_telemetry: telemetry::TelemetryDelta::new(worker_id),
        })
    }

    /// Runs exact `i128` activity propagation over `ctx.problem` starting from current `trail`
    /// bounds, synchronizing any newly tightened bounds back into `trail` and `node_lp`.
    pub fn propagate_activity(
        &mut self,
        ctx: &LevelContext,
        max_entries: u64,
        depth: u32,
    ) -> propagation::activity::PropagationVerdict {
        let mut prop = propagation::activity::ActivityPropagator::with_bounds(
            &ctx.problem,
            self.trail.all_bounds(),
        );
        let verdict = prop.propagate(max_entries, &mut self.clock);
        if verdict == propagation::activity::PropagationVerdict::Empty {
            return propagation::activity::PropagationVerdict::Empty;
        }

        for (col_id, col_def) in ctx.problem.columns().iter() {
            let _ = col_def;
            let Some((lo_ep, hi_ep)) = prop.bounds(col_id) else {
                continue;
            };
            let Some(cur) = self.trail.bounds(col_id) else {
                continue;
            };
            if let domain::Endpoint::Finite(lo) = lo_ep
                && lo > cur.lower()
            {
                let out = self.trail.tighten(
                    col_id,
                    domain::Side::Lower,
                    lo,
                    depth,
                    conflict::TrailReason::Propagation {
                        row: row::Id::new(0),
                    },
                    ctx.base_validity,
                );
                if out == conflict::TightenOutcome::Empty {
                    return propagation::activity::PropagationVerdict::Empty;
                }
                if out == conflict::TightenOutcome::Tightened
                    && matches!(
                        self.node_lp.tighten(col_id, domain::Side::Lower, lo),
                        Ok(solver::Tightened::Empty)
                    )
                {
                    return propagation::activity::PropagationVerdict::Empty;
                }
            }
            if let domain::Endpoint::Finite(hi) = hi_ep
                && hi < cur.upper()
            {
                let out = self.trail.tighten(
                    col_id,
                    domain::Side::Upper,
                    hi,
                    depth,
                    conflict::TrailReason::Propagation {
                        row: row::Id::new(0),
                    },
                    ctx.base_validity,
                );
                if out == conflict::TightenOutcome::Empty {
                    return propagation::activity::PropagationVerdict::Empty;
                }
                if out == conflict::TightenOutcome::Tightened
                    && matches!(
                        self.node_lp.tighten(col_id, domain::Side::Upper, hi),
                        Ok(solver::Tightened::Empty)
                    )
                {
                    return propagation::activity::PropagationVerdict::Empty;
                }
            }
        }

        propagation::activity::PropagationVerdict::Holds
    }

    /// Flushes buffered clock, telemetry, pseudocost, and cut-scheduler deltas into a
    /// [`WorkerEpochOutput`] ready for epoch barrier synchronization.
    pub fn flush_epoch_output(&mut self) -> WorkerEpochOutput {
        let mut out = WorkerEpochOutput::new(self.worker_id);
        let mut tel = self.pending_telemetry;
        tel.clock_delta = Some(self.clock.take_delta());
        out.telemetry = tel;
        self.pending_telemetry = telemetry::TelemetryDelta::new(self.worker_id);

        out.pseudocosts = std::mem::replace(
            &mut self.pending_pseudocosts,
            branch::PseudocostDelta::new(self.worker_id),
        );
        out.cut_snapshot = self.cut_scheduler.take_worker_snapshot(self.worker_id);

        out
    }
}

fn rational_to_value_floor(r: &number::Rational) -> value::Value {
    if let Some((n, d)) = r.as_ratio_i128()
        && let Some(val) = value::Value::ratio(n, d)
    {
        return val;
    }
    let big = r.to_big_rational();
    let floored = big.numer() / big.denom();

    value::Value::from(floored.to_i128().unwrap_or(i128::MAX))
}

fn compute_tie_vector(problem: &problem::MipProblem, values: &[number::Rational]) -> Vec<i64> {
    let entries = problem.tie().entries();
    if entries.is_empty() {
        return Vec::new();
    }
    let max_coord = entries
        .iter()
        .map(|e| e.coordinate().get())
        .max()
        .unwrap_or(0);
    let mut acc = vec![0_i128; usize::try_from(max_coord).unwrap_or(0).saturating_add(1)];
    for entry in entries {
        if let Some(val) = values
            .get(entry.column().slot())
            .and_then(number::Rational::as_i128)
            && let Some(slot) = acc.get_mut(usize::try_from(entry.coordinate().get()).unwrap_or(0))
        {
            *slot = slot.saturating_add(i128::from(entry.scale()).saturating_mul(val));
        }
    }

    acc.into_iter()
        .map(|v| i64::try_from(v.clamp(i128::from(i64::MIN), i128::from(i64::MAX))).unwrap_or(0))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_core::space::{node as space_node, validity};
    use milp_exact::number;
    use milp_lp::structure;
    use milp_presolve::postsolve;

    use crate::candidate;
    use crate::config;
    use crate::search::{node_store, state};

    #[test]
    fn level_context_filters_stale_structure_and_shared_barrier_is_order_independent() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let obj = b.objective(vec![(x, 1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Earlier,
        ))
        .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = Arc::new(b.build());

        let l0 = level::Id::new(0);
        let l1 = level::Id::new(1);
        let mut raw_struct = structure::Structure::new();
        raw_struct
            .cliques
            .insert(structure::graph::CliqueRecord::new(
                vec![structure::graph::BinaryLiteral::new(
                    x,
                    structure::graph::LiteralPolarity::Positive,
                )],
                structure::graph::CliqueSense::AtMostOne,
                None,
                level::View::new(l0, level::Position::Earlier).at_cutoff(),
            ));
        raw_struct
            .cliques
            .insert(structure::graph::CliqueRecord::new(
                vec![structure::graph::BinaryLiteral::new(
                    x,
                    structure::graph::LiteralPolarity::Positive,
                )],
                structure::graph::CliqueSense::AtMostOne,
                None,
                level::View::new(l0, level::Position::Earlier).after(),
            ));

        let ctx = Arc::new(state::LevelContext::new(
            Arc::clone(&problem),
            Arc::clone(&problem),
            Arc::new(postsolve::Postsolve::identity()),
            &raw_struct,
            l1,
            Vec::new(),
        ));
        // Only the After(0) clique survives at level 1; Level(0) cutoff clique was filtered out.
        assert_eq!(ctx.structure.cliques.records().len(), 1);

        let cfg = config::EngineConfig::default();
        let mut w0 = state::WorkerState::new(&ctx, clock::WorkerId::new(0), 0, &cfg).unwrap();
        let mut w1 = state::WorkerState::new(&ctx, clock::WorkerId::new(1), 0, &cfg).unwrap();
        let _ = (validity::Region::Global, row::Id::new(0));

        w0.clock.record(clock::CounterFamily::Engine, 32);
        w1.clock.record(clock::CounterFamily::Cut, 16);
        let mut out0 = w0.flush_epoch_output();
        let mut out1 = w1.flush_epoch_output();
        out0.spawned_nodes.push(node_store::NodeRecord::new(
            w0.node_allocator.next_id(),
            number::Rational::from(2),
            2.0,
            1,
            0,
            space_node::Lineage::default(),
            Vec::new(),
        ));
        out1.incumbent = Some(state::IncumbentState::from_accepted(
            &problem,
            candidate::AcceptedCandidate {
                values: vec![number::Rational::from(1)],
                raw_values: None,
                level_values: vec![number::Rational::from(1), number::Rational::from(1)],
                raw_objectives: None,
                active_value: number::Rational::from(1),
                optimality: milp_core::certificate::proof::Optimality::Proved,
            },
        ));

        let mut s_fwd = state::SharedState::new(1, &cfg);
        s_fwd.commit_epoch_barrier(vec![out0.clone(), out1.clone()], &ctx, &cfg);

        let mut s_rev = state::SharedState::new(1, &cfg);
        s_rev.commit_epoch_barrier(vec![out1, out0], &ctx, &cfg);

        assert_eq!(s_fwd.incumbent_objective(), s_rev.incumbent_objective());
        assert_eq!(
            s_fwd.node_store.global_lower_bound(),
            s_rev.node_store.global_lower_bound()
        );
        assert_eq!(s_fwd.telemetry.total_raw(), s_rev.telemetry.total_raw());
        assert_eq!(s_fwd.telemetry.node_lp_raw(), s_rev.telemetry.node_lp_raw());
    }
}
