//! Three-tier search state architecture: immutable [`LevelContext`], coordinator-synchronized
//! [`SharedState`], and lock-free worker-local [`crate::node::worker::WorkerState`].
//!
//! Uses ordered deterministic collections (`BTreeMap`/`BTreeSet`), zero interior mutability,
//! and deterministic work clocks only. All shared mutations synchronize deterministically at epoch
//! barriers in canonical [`milp_core::clock::WorkerId`] order.
//!
//! # References
//!
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::sync::Arc;

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::model::{level, problem, value};
use milp_core::space::{hold, solution, validity};
use milp_core::{clock, raw, scale};
use milp_cuts::{cut, pool, scheduler, separate};
use milp_exact::number;
use milp_lp::{structure, symmetry as lp_symmetry};
use milp_presolve::postsolve;

use crate::config;
use crate::metrics;
use crate::node::{candidate, conflict, pseudocost, reduced_costs, store, trail, worker};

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

    /// Converts a raw LP engine dual bound (`c^T x`) into a proven level objective lower bound by
    /// adding [`Self::objective_offset`] and rounding up onto [`Self::grid`] when integral.
    #[must_use]
    pub fn bound_from_safe(&self, lp_safe_bound: &number::Rational) -> number::Rational {
        let total = lp_safe_bound.clone() + number::Rational::from(self.objective_offset);
        let Some(step_val) = self.grid.filter(|&g| g >= 1) else {
            return total;
        };
        let big = total.to_big_rational();
        let numer = big.numer();
        let denom = big.denom();
        let (q, r) = (numer / denom, numer % denom);
        let ceil_big = if r.is_positive() { q + 1 } else { q };
        let aligned = if step_val == 1 {
            ceil_big
        } else {
            let step = BigInt::from(step_val);
            let rem = &ceil_big % &step;
            if rem.is_positive() {
                ceil_big + (step - rem)
            } else if rem.is_negative() {
                ceil_big - rem
            } else {
                ceil_big
            }
        };

        aligned.to_i128().map_or(total, number::Rational::from)
    }

    /// Computes a sound integer LP cutoff `c^T x <= cutoff` (in engine objective coordinates
    /// without `objective_offset`, never over-pruning tied or non-integral optima) given `incumbent`.
    #[must_use]
    pub fn safe_lp_cutoff(&self, incumbent: &number::Rational) -> Option<i64> {
        let lp_inc = incumbent.clone() - number::Rational::from(self.objective_offset);
        let big = lp_inc.to_big_rational();
        let is_int = lp_inc.is_integer();
        let raw_i128 = if self.position == level::Position::Earlier && is_int {
            let step = self.grid.unwrap_or(0);
            if step > 0 {
                lp_inc.as_i128()?.checked_sub(step)?
            } else {
                lp_inc.as_i128()?
            }
        } else if is_int {
            lp_inc.as_i128()?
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

/// Immutable working/original problem handles and postsolve/structure maps for a level solve.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LevelProblems {
    /// Active working (presolved/level) MIP problem.
    pub problem: Arc<problem::MipProblem>,
    /// Unreduced original MIP problem for postsolve verification and completion.
    pub original_problem: Arc<problem::MipProblem>,
    /// Bidirectional postsolve map between `problem` and `original_problem`.
    pub postsolve: Arc<postsolve::Postsolve>,
    /// Level-filtered structural knowledge store (`Structure::filter_for_level`).
    pub structure: structure::Structure,
    /// Precomputed immutable model-row derivation templates shared across cut rounds.
    pub base_cache: Arc<separate::BaseCache>,
}

/// Active lexicographic objective identity, holds, cutoff grid, and base validity.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LevelObjective {
    /// Active lexicographic objective level identifier.
    pub active_level: level::Id,
    /// Held limits from earlier settled lexicographic levels.
    pub held_limits: Vec<hold::Hold>,
    /// Exact arbitrary-precision held limits paired with [`Self::held_limits`].
    pub(crate) exact_held_limits: Vec<(level::Id, number::Rational)>,
    /// Active-level cutoff and dominance metadata.
    pub cutoff_config: LevelCutoffConfig,
    /// Base level-entry validity (problem validity joined with after-hold reaches).
    pub base_validity: validity::Validity,
}

/// Optional unscaled raw model and rescaling handles for independent exact verification.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct LevelRawModel {
    /// Optional unscaled raw model for independent exact checking.
    pub raw_model: Option<Arc<raw::RawModel>>,
    /// Optional rescaling map between `original_problem` and `raw_model`.
    pub rescale: Option<Arc<scale::Rescale>>,
}

/// Immutable per-level search context shared across all workers (`Arc<LevelContext>`).
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LevelContext {
    /// Working problem, unreduced original problem, postsolve map, and filtered structure.
    pub problems: LevelProblems,
    /// Active objective level, held limits, cutoff configuration, and validity scope.
    pub objective: LevelObjective,
    /// Optional unscaled raw model and rescaling handles.
    pub raw: LevelRawModel,
    /// Lazily detected symmetry components for this generation (`None` until detected or skipped).
    pub symmetry: Option<Arc<lp_symmetry::SymmetryModel>>,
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

        Self::with_filtered_structure(
            problem,
            original_problem,
            postsolve,
            filtered,
            active_level,
            held_limits,
        )
    }

    /// Builds an immutable [`LevelContext`] directly from an already level-filtered `structure`.
    #[must_use]
    pub fn with_filtered_structure(
        problem: Arc<problem::MipProblem>,
        original_problem: Arc<problem::MipProblem>,
        postsolve: Arc<postsolve::Postsolve>,
        structure: structure::Structure,
        active_level: level::Id,
        held_limits: Vec<hold::Hold>,
    ) -> Self {
        let cutoff_config = LevelCutoffConfig::from_problem(&problem, active_level);
        let mut base_validity = problem.validity();
        for h in &held_limits {
            let after_h = level::View::new(h.level(), level::Position::Earlier).after();
            base_validity = base_validity.join(after_h).unwrap_or(base_validity);
        }

        let base_cache = Arc::new(separate::BaseCache::from_problem(&problem));

        Self {
            problems: LevelProblems {
                problem,
                original_problem,
                postsolve,
                structure,
                base_cache,
            },
            objective: LevelObjective {
                active_level,
                held_limits,
                exact_held_limits: Vec::new(),
                cutoff_config,
                base_validity,
            },
            raw: LevelRawModel::default(),
            symmetry: None,
        }
    }

    /// Attaches a detected [`lp_symmetry::SymmetryModel`] for this search generation.
    #[must_use]
    pub fn with_symmetry(mut self, symmetry: Arc<lp_symmetry::SymmetryModel>) -> Self {
        self.symmetry = Some(symmetry);

        self
    }

    /// Replaces `problems.structure` and `objective.base_validity` after outer lexicographic
    /// hold-table filtering.
    #[must_use]
    pub fn with_hold_filtered(
        mut self,
        filtered_structure: structure::Structure,
        base_validity: validity::Validity,
    ) -> Self {
        self.problems.structure = filtered_structure;
        self.objective.base_validity = base_validity;
        self
    }

    /// Attaches exact arbitrary-precision held earlier-level limits.
    #[must_use]
    pub fn with_exact_held_limits(
        mut self,
        exact_held: Vec<(level::Id, number::Rational)>,
    ) -> Self {
        self.objective.exact_held_limits = exact_held;
        self
    }

    /// Updates `objective.base_validity` without altering `problems.structure`.
    #[must_use]
    pub const fn with_base_validity(mut self, base_validity: validity::Validity) -> Self {
        self.objective.base_validity = base_validity;
        self
    }

    /// Attaches optional unscaled [`raw::RawModel`] and [`scale::Rescale`] handles.
    #[must_use]
    pub fn with_raw(mut self, raw_model: Arc<raw::RawModel>, rescale: Arc<scale::Rescale>) -> Self {
        self.raw.raw_model = Some(raw_model);
        self.raw.rescale = Some(rescale);
        self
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
    /// Exact rational tie-breaking vector for lossless comparison beyond `i128` `Rank`.
    pub exact_tie: Vec<number::Rational>,
}

impl IncumbentState {
    /// Constructs an [`IncumbentState`] from an accepted candidate, deriving its lexicographic
    /// [`solution::Rank`] and exact tie-breaking vector over `problem`.
    #[must_use]
    pub fn from_accepted(
        problem: &problem::MipProblem,
        candidate: candidate::AcceptedCandidate,
    ) -> Self {
        let levels: Vec<value::Value> = candidate
            .level_values
            .iter()
            .map(worker::rational_to_value_floor)
            .collect();
        let tie = worker::compute_tie_vector(problem, &candidate.values);
        let exact_tie = worker::compute_tie_vector_exact(problem, &candidate.values);
        let rank = solution::Rank::new(levels, tie);

        Self {
            candidate,
            rank,
            exact_tie,
        }
    }

    /// Compares two verified incumbents using exact arbitrary-precision level values and tie
    /// coordinates (`Ordering::Less` means `self` is strictly better than `other`).
    #[must_use]
    pub fn cmp_exact(&self, other: &Self) -> Ordering {
        self.candidate
            .level_values
            .cmp(&other.candidate.level_values)
            .then_with(|| other.exact_tie.cmp(&self.exact_tie))
    }

    /// Returns `true` iff `self` strictly improves on `other` in exact lexicographic order.
    #[must_use]
    pub fn is_better_than(&self, other: &Self) -> bool {
        self.cmp_exact(other) == Ordering::Less
    }

    /// Compares two verified incumbents while optimizing `active_level` (`Ordering::Less` means
    /// `self` is strictly better than `other`).
    ///
    /// Compares `active_value` first, then subsequent unheld levels `(active_level + 1)..`, then
    /// `exact_tie`, and finally settled earlier levels `0..active_level`. Earlier held levels have
    /// already passed feasibility checks and must not veto strict improvements at `active_level`.
    #[must_use]
    pub fn cmp_for_level(&self, other: &Self, active_level: level::Id) -> Ordering {
        let slot = active_level.slot();
        if slot == 0
            && self.candidate.level_values.first() == Some(&self.candidate.active_value)
            && other.candidate.level_values.first() == Some(&other.candidate.active_value)
        {
            return self.cmp_exact(other);
        }
        let tail_start = slot.saturating_add(1);
        let tail_a = self.candidate.level_values.get(tail_start..).unwrap_or(&[]);
        let tail_b = other
            .candidate
            .level_values
            .get(tail_start..)
            .unwrap_or(&[]);
        let head_a = self
            .candidate
            .level_values
            .get(..slot.min(self.candidate.level_values.len()))
            .unwrap_or(&[]);
        let head_b = other
            .candidate
            .level_values
            .get(..slot.min(other.candidate.level_values.len()))
            .unwrap_or(&[]);

        self.candidate
            .active_value
            .cmp(&other.candidate.active_value)
            .then_with(|| tail_a.cmp(tail_b))
            .then_with(|| other.exact_tie.cmp(&self.exact_tie))
            .then_with(|| head_a.cmp(head_b))
    }

    /// Returns `true` iff `self` strictly improves on `other` while optimizing `active_level`.
    #[must_use]
    pub fn is_better_for_level(&self, other: &Self, active_level: level::Id) -> bool {
        self.cmp_for_level(other, active_level) == Ordering::Less
    }
}

/// Learned conflict clause record emitted by a worker during an epoch.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnedClauseRecord {
    /// Disjunction of bound literals.
    pub lits: Vec<trail::Literal>,
    /// Literal block distance (`>= 1`).
    pub lbd: u16,
    /// Level-reach and search-region validity scope.
    pub validity: validity::Validity,
}

impl LearnedClauseRecord {
    /// Creates a [`LearnedClauseRecord`].
    #[must_use]
    pub fn new(lits: Vec<trail::Literal>, lbd: u16, validity: validity::Validity) -> Self {
        Self {
            lits,
            lbd,
            validity,
        }
    }
}

/// Cut-pool, cut-scheduler, and conflict-clause updates emitted by one worker in an epoch.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct WorkerCutUpdates {
    /// Incremental cut-scheduler delta.
    pub cut_snapshot: scheduler::WorkerCutSnapshot,
    /// Inherited base pool lifecycle transitions observed in this worker's overlay.
    pub pool_delta: pool::PoolDelta,
    /// Newly derived global/level cutting planes to commit into [`pool::CutPool`].
    pub cuts: Vec<cut::Cut>,
    /// Newly learned conflict clauses.
    pub learned_clauses: Vec<LearnedClauseRecord>,
}

/// Branching pseudocost, global bound fixing, and cutting-plane/conflict learning deltas.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct WorkerLearningDelta {
    /// Incremental pseudocost, conflict, closure, and inference delta.
    pub pseudocosts: pseudocost::PseudocostDelta,
    /// Newly discovered globally valid bound fixings.
    pub global_fixings: Vec<reduced_costs::GlobalFixing>,
    /// Cut-pool, cut-scheduler, and learned-clause updates.
    pub cuts: WorkerCutUpdates,
}

/// Frontier, active, and paused node mutations produced by one worker in an epoch.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct WorkerNodeDelta {
    /// Newly spawned open child nodes produced during the epoch.
    pub spawned: Vec<store::NodeRecord>,
    /// Active node ids completed (branched or fathomed) during the epoch.
    pub completed: Vec<store::NodeId>,
    /// Active node ids returned unsplit to the frontier.
    pub returned: Vec<store::NodeId>,
    /// Optional paused node-owning task held across the barrier.
    pub paused_task: Option<store::PausedTask>,
}

/// Per-worker outputs submitted at an epoch barrier for canonical deterministic reduction.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct WorkerEpochOutput {
    /// Incremental metrics and work-clock delta (carries `worker: clock::WorkerId`).
    pub metrics: metrics::MetricsDelta,
    /// Pseudocost, global fixing, cutting-plane, and conflict-clause updates.
    pub learning: WorkerLearningDelta,
    /// Search-tree node completions, returns, spawns, and paused tasks.
    pub nodes: WorkerNodeDelta,
    /// Best verified incumbent candidate found by this worker during the epoch, if any.
    pub incumbent: Option<IncumbentState>,
}

impl WorkerEpochOutput {
    /// Creates an empty epoch output payload for `worker`.
    #[must_use]
    pub fn new(worker: clock::WorkerId) -> Self {
        Self {
            metrics: metrics::MetricsDelta::new(worker),
            learning: WorkerLearningDelta {
                pseudocosts: pseudocost::PseudocostDelta::new(worker),
                global_fixings: Vec::new(),
                cuts: WorkerCutUpdates {
                    cut_snapshot: scheduler::WorkerCutSnapshot::empty(worker),
                    pool_delta: pool::PoolDelta::new(),
                    cuts: Vec::new(),
                    learned_clauses: Vec::new(),
                },
            },
            nodes: WorkerNodeDelta::default(),
            incumbent: None,
        }
    }

    /// Returns the logical worker that emitted this output.
    #[must_use]
    pub const fn worker(&self) -> clock::WorkerId {
        self.metrics.worker
    }
}

/// Shared tree frontier, global bound fixings, and pseudocost tables.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SharedTreeState {
    /// Global open frontier and paused-task node store conserving dual lower bound.
    pub node_store: store::NodeStore,
    /// Accumulated global bound fixings valid across the search tree.
    pub global_fixings: Vec<reduced_costs::GlobalFixing>,
    /// Global merged pseudocosts, conflict, closure, and inference tables.
    pub pseudocosts: pseudocost::PseudocostTable,
}

/// Shared persistent cutting planes, scheduler, and learned conflict clause database.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SharedCutState {
    /// Global persistent cutting-plane pool.
    pub cut_pool: pool::CutPool,
    /// Global persistent cross-node cutting-plane scheduler.
    pub cut_scheduler: scheduler::CutScheduler,
    /// Global learned 1-UIP conflict clause database.
    pub conflict_clauses: conflict::ConflictClauseStore,
}

/// Global coordinator-owned solver state synchronized deterministically at epoch barriers.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SharedState {
    /// Global tree store, bound fixings, and pseudocost tables.
    pub tree: SharedTreeState,
    /// Global cut pool, cut scheduler, and conflict clause database.
    pub cuts: SharedCutState,
    /// Best verified incumbent found so far, if any.
    pub incumbent: Option<IncumbentState>,
    /// Aggregated deterministic search metrics and global clock.
    pub metrics: metrics::SearchMetrics,
    active_level: level::Id,
}

impl SharedState {
    /// Initializes [`SharedState`] from problem dimensions and [`config::EngineConfig`].
    #[must_use]
    pub fn new(num_columns: usize, cfg: &config::EngineConfig) -> Self {
        Self {
            tree: SharedTreeState {
                node_store: store::NodeStore::new(),
                global_fixings: Vec::new(),
                pseudocosts: pseudocost::PseudocostTable::new(num_columns),
            },
            cuts: SharedCutState {
                cut_pool: pool::CutPool::new().with_proof_retention(
                    if cfg.runtime.certified.is_on() {
                        pool::ProofRetention::ArchiveOnEvict
                    } else {
                        pool::ProofRetention::LiveOnly
                    },
                ),
                cut_scheduler: scheduler::CutScheduler::new(cfg.search.heur.pace.lp_floor.get()),
                conflict_clauses: conflict::ConflictClauseStore::new(
                    usize::try_from(cfg.search.conflict.limits.max_clauses.get())
                        .unwrap_or(conflict::DEFAULT_MAX_CLAUSES),
                    usize::try_from(cfg.search.conflict.limits.max_width.get())
                        .unwrap_or(conflict::DEFAULT_MAX_WIDTH),
                ),
            },
            incumbent: None,
            metrics: metrics::SearchMetrics::new(
                cfg.control.work.family_weights(),
                cfg.search.heur.pace.lp_floor.get(),
            ),
            active_level: level::Id::new(0),
        }
    }

    /// Configures the active lexicographic level used when ordering candidate incumbents.
    #[must_use]
    pub const fn with_active_level(mut self, active_level: level::Id) -> Self {
        self.active_level = active_level;
        self
    }

    /// Returns the objective value of [`Self::incumbent`] at the active level, if any.
    #[must_use]
    pub fn incumbent_objective(&self) -> Option<&number::Rational> {
        self.incumbent
            .as_ref()
            .map(|inc| &inc.candidate.active_value)
    }

    /// Offers a candidate incumbent, keeping the strictly better exact incumbent for [`Self`]'s
    /// configured active level.
    pub fn offer_incumbent(&mut self, cand: IncumbentState) -> bool {
        self.offer_incumbent_for_level(self.active_level, cand)
    }

    /// Offers a candidate incumbent under `active_level`, keeping the strictly better exact
    /// incumbent for `active_level`.
    pub fn offer_incumbent_for_level(
        &mut self,
        active_level: level::Id,
        cand: IncumbentState,
    ) -> bool {
        let better = self
            .incumbent
            .as_ref()
            .is_none_or(|cur| cand.is_better_for_level(cur, active_level));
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
        let _ = self.commit_epoch_barrier_collecting(outputs, ctx, cfg);
    }

    /// Commits a batch of [`WorkerEpochOutput`]s in strict canonical [`clock::WorkerId`] order,
    /// returning any open [`store::NodeId`]s pruned by cutoff dominance.
    pub fn commit_epoch_barrier_collecting(
        &mut self,
        outputs: Vec<WorkerEpochOutput>,
        ctx: &LevelContext,
        cfg: &config::EngineConfig,
    ) -> Vec<store::NodeId> {
        self.commit_epoch_barrier_with_summary(outputs, ctx, cfg)
            .pruned_ids
    }

    pub(crate) fn commit_epoch_barrier_with_summary(
        &mut self,
        outputs: Vec<WorkerEpochOutput>,
        ctx: &LevelContext,
        cfg: &config::EngineConfig,
    ) -> BarrierCommitSummary {
        let mut sorted = outputs;
        sorted.sort_by_key(WorkerEpochOutput::worker);

        let mut metric_deltas = Vec::with_capacity(sorted.len());
        let mut pc_deltas = Vec::with_capacity(sorted.len());
        let mut cut_snaps = Vec::with_capacity(sorted.len());
        let mut pool_deltas = Vec::new();
        let mut new_cuts = Vec::new();
        let mut all_completed = Vec::new();

        for mut out in sorted {
            if let Some(inc) = out.incumbent.take()
                && self.offer_incumbent_for_level(ctx.objective.active_level, inc)
            {
                out.metrics.tree.events.incumbents_found =
                    out.metrics.tree.events.incumbents_found.saturating_add(1);
            }

            // Insert all surviving/returned/paused replacements BEFORE completing finished parents
            // so `min_open_lower_bound` never skips over newly spawned child lower bounds.
            for nid in out.nodes.returned {
                self.tree.node_store.return_active(nid, &cfg.control.memory);
            }
            if let Some(paused) = out.nodes.paused_task {
                self.tree.node_store.record_paused_deferred(paused);
            }
            for node in out.nodes.spawned {
                self.tree
                    .node_store
                    .push_frontier(node, &cfg.control.memory);
            }
            all_completed.extend(out.nodes.completed);

            for fixing in out.learning.global_fixings {
                self.tree.global_fixings.push(fixing);
            }
            if !out.learning.cuts.pool_delta.is_empty() {
                pool_deltas.push(out.learning.cuts.pool_delta);
            }
            new_cuts.extend(out.learning.cuts.cuts);
            let live_empty = BTreeSet::new();
            for rec in out.learning.cuts.learned_clauses {
                self.cuts.conflict_clauses.insert_with_lbd(
                    rec.lits,
                    rec.lbd,
                    rec.validity,
                    &live_empty,
                );
            }

            metric_deltas.push(out.metrics);
            pc_deltas.push(out.learning.pseudocosts);
            cut_snaps.push(out.learning.cuts.cut_snapshot);
        }

        let pool_merge = if pool_deltas.is_empty() {
            pool::OverlayMergeOutcome::default()
        } else {
            self.cuts.cut_pool.merge_overlay_deltas(&pool_deltas)
        };
        for c in new_cuts {
            let _ = self
                .cuts
                .cut_pool
                .commit_cut_dedup(c, None, self.metrics.epochs());
        }

        for nid in all_completed {
            self.tree.node_store.complete_active_deferred(nid);
        }
        let inc_ub_before_prune = self.incumbent_objective().cloned();
        let _ = self
            .tree
            .node_store
            .conserve_global_lower_bound(inc_ub_before_prune.as_ref());

        let pruned_ids = if let Some(inc_obj) = inc_ub_before_prune {
            let mode = if ctx.objective.cutoff_config.position == level::Position::Earlier {
                store::CutPruneMode::AtOrAbove
            } else {
                store::CutPruneMode::StrictlyAbove
            };
            self.tree.node_store.prune_above_collecting(&inc_obj, mode)
        } else {
            Vec::new()
        };

        self.cuts.cut_scheduler.merge_workers(&cut_snaps);

        let dual_lb = self.tree.node_store.global_lower_bound();
        let inc_ub = self.incumbent_objective().cloned();
        self.metrics
            .commit_barrier_epoch(metric_deltas, dual_lb, inc_ub);
        let post_nodes = self.metrics.nodes_processed();
        self.tree.pseudocosts.merge_deltas_with_backoff(
            &pc_deltas,
            post_nodes,
            &cfg.search.branch.probing.backoff,
        );

        BarrierCommitSummary {
            pruned_ids,
            pool_merge,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct BarrierCommitSummary {
    pub(crate) pruned_ids: Vec<store::NodeId>,
    pub(crate) pool_merge: pool::OverlayMergeOutcome,
}
