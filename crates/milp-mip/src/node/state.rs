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

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::model::{column, level, problem, value};
use milp_core::space::{hold, solution, validity};
use milp_core::{clock, domain, raw, scale};
use milp_cuts::{cut, pool, scheduler};
use milp_exact::number;
use milp_lp::{node as lp_node, propagation, solver, structure};
use milp_presolve::postsolve;

use crate::config;
use crate::metrics;
use crate::node::{branch, candidate, conflict, store};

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
}

/// Active lexicographic objective identity, holds, cutoff grid, and base validity.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LevelObjective {
    /// Active lexicographic objective level identifier.
    pub active_level: level::Id,
    /// Held limits from earlier settled lexicographic levels.
    pub held_limits: Vec<hold::Hold>,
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
        let mut base_validity = problem.validity();
        for h in &held_limits {
            let after_h = level::View::new(h.level(), level::Position::Earlier).after();
            base_validity = base_validity.join(after_h).unwrap_or(base_validity);
        }

        Self {
            problems: LevelProblems {
                problem,
                original_problem,
                postsolve,
                structure: filtered,
            },
            objective: LevelObjective {
                active_level,
                held_limits,
                cutoff_config,
                base_validity,
            },
            raw: LevelRawModel::default(),
        }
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

    /// Attaches optional unscaled [`raw::RawModel`] and [`scale::Rescale`] handles.
    #[must_use]
    pub fn with_raw(mut self, raw_model: Arc<raw::RawModel>, rescale: Arc<scale::Rescale>) -> Self {
        self.raw.raw_model = Some(raw_model);
        self.raw.rescale = Some(rescale);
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

#[derive(Clone, Debug, PartialEq, Eq)]
struct RootReducedCostEntry {
    column: column::Id,
    abs_rc: number::Rational,
    anchor_side: domain::Side,
    anchor_value: i64,
    opposite_bound: i64,
}

/// Exact rational root reduced-cost table for sound global variable fixing whenever an
/// incumbent improves.
///
/// Stores only integer variables anchored at a finite bound with a non-zero proven dyadic reduced
/// cost under unrounded `raw_lp_lb = safe_bound + objective_offset`.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SafeReducedCostTable {
    raw_lp_lb: number::Rational,
    cutoff_config: LevelCutoffConfig,
    basis_validity: validity::Validity,
    entries: Vec<RootReducedCostEntry>,
}

impl SafeReducedCostTable {
    /// Captures exact anchored integer reduced costs from a root LP optimal outcome.
    #[must_use]
    pub fn from_root_outcome(
        active_level: level::Id,
        problem: &problem::MipProblem,
        cutoff_config: LevelCutoffConfig,
        basis_validity: validity::Validity,
        safe_bound: &number::Rational,
        reduced_costs: &[lp_node::SafeReducedCost],
        existing_fixings: &[GlobalFixing],
    ) -> Option<Self> {
        if reduced_costs.is_empty() {
            return None;
        }
        let n_cols = problem.columns().len();
        let mut cur_lo: Vec<i64> = problem
            .columns()
            .iter()
            .map(|(_, c)| c.bounds().lower())
            .collect();
        let mut cur_hi: Vec<i64> = problem
            .columns()
            .iter()
            .map(|(_, c)| c.bounds().upper())
            .collect();
        for fx in existing_fixings {
            if !fx.validity.reach().holds_at(active_level)
                || fx.validity.region() != validity::Region::Global
            {
                continue;
            }
            let idx = fx.column.slot();
            if idx < n_cols {
                match fx.side {
                    domain::Side::Lower => {
                        if let Some(slot) = cur_lo.get_mut(idx) {
                            *slot = (*slot).max(fx.value);
                        }
                    }
                    domain::Side::Upper => {
                        if let Some(slot) = cur_hi.get_mut(idx) {
                            *slot = (*slot).min(fx.value);
                        }
                    }
                }
            }
        }

        let mut entries = Vec::with_capacity(reduced_costs.len());
        for src in reduced_costs {
            let Some(col) = problem.columns().get(src.column) else {
                continue;
            };
            if col.integrality() != column::Integrality::Integer {
                continue;
            }
            let idx = src.column.slot();
            let lo = cur_lo.get(idx).copied().unwrap_or(col.bounds().lower());
            let hi = cur_hi.get(idx).copied().unwrap_or(col.bounds().upper());
            if lo >= hi {
                continue;
            }
            let rc_br = src.reduced_cost.to_big_rational();
            if rc_br.is_positive() {
                if col.lower().finite().is_some() {
                    entries.push(RootReducedCostEntry {
                        column: src.column,
                        abs_rc: src.reduced_cost.clone(),
                        anchor_side: domain::Side::Lower,
                        anchor_value: lo,
                        opposite_bound: hi,
                    });
                }
            } else if rc_br.is_negative() && col.upper().finite().is_some() {
                entries.push(RootReducedCostEntry {
                    column: src.column,
                    abs_rc: number::Rational::from_big(-rc_br),
                    anchor_side: domain::Side::Upper,
                    anchor_value: hi,
                    opposite_bound: lo,
                });
            }
        }

        if entries.is_empty() {
            return None;
        }
        let raw_lp_lb = safe_bound.clone() + number::Rational::from(cutoff_config.objective_offset);

        Some(Self {
            raw_lp_lb,
            cutoff_config,
            basis_validity,
            entries,
        })
    }

    /// Returns the unrounded exact root LP lower bound (including level objective offset).
    #[must_use]
    pub const fn raw_lp_lb(&self) -> &number::Rational {
        &self.raw_lp_lb
    }

    /// Derives exact sound [`GlobalFixing`]s against `incumbent`, monotonically tightening
    /// opposite bounds stored in `self` so repeated calls never emit duplicate fixings.
    pub fn derive_fixings(&mut self, incumbent: &number::Rational) -> Vec<GlobalFixing> {
        let Some(validity) = self
            .basis_validity
            .join(self.cutoff_config.at_cutoff_validity)
        else {
            return Vec::new();
        };

        let gap = incumbent.clone() - self.raw_lp_lb.clone();
        let gap_br = gap.to_big_rational();
        let non_pos_gap = !gap_br.is_positive();
        let mut derived = Vec::new();

        for entry in &mut self.entries {
            if entry.anchor_side == domain::Side::Lower
                && entry.opposite_bound <= entry.anchor_value
                || entry.anchor_side == domain::Side::Upper
                    && entry.opposite_bound >= entry.anchor_value
            {
                continue;
            }

            let Some(k_max) = (if non_pos_gap {
                Some(0_i128)
            } else {
                let ratio = &gap_br / entry.abs_rc.to_big_rational();
                let denom = ratio.denom();
                let eff_numer = match self.cutoff_config.position {
                    level::Position::Earlier => ratio.numer() - 1,
                    level::Position::Last => ratio.numer().clone(),
                };
                let (q, r) = (&eff_numer / denom, &eff_numer % denom);
                let floored = if r.is_negative() { q - 1 } else { q };
                floored.to_i128().map(|k| k.max(0))
            }) else {
                continue;
            };

            match entry.anchor_side {
                domain::Side::Lower => {
                    let Some(new_hi_128) = i128::from(entry.anchor_value).checked_add(k_max) else {
                        continue;
                    };
                    if new_hi_128 < i128::from(entry.opposite_bound)
                        && let Ok(new_hi) = i64::try_from(new_hi_128)
                        && new_hi >= entry.anchor_value
                    {
                        entry.opposite_bound = new_hi;
                        derived.push(GlobalFixing::new(
                            entry.column,
                            domain::Side::Upper,
                            new_hi,
                            validity,
                        ));
                    }
                }
                domain::Side::Upper => {
                    let Some(new_lo_128) = i128::from(entry.anchor_value).checked_sub(k_max) else {
                        continue;
                    };
                    if new_lo_128 > i128::from(entry.opposite_bound)
                        && let Ok(new_lo) = i64::try_from(new_lo_128)
                        && new_lo <= entry.anchor_value
                    {
                        entry.opposite_bound = new_lo;
                        derived.push(GlobalFixing::new(
                            entry.column,
                            domain::Side::Lower,
                            new_lo,
                            validity,
                        ));
                    }
                }
            }
        }

        derived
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

/// Cut-pool, cut-scheduler, and conflict-clause updates emitted by one worker in an epoch.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct WorkerCutUpdates {
    /// Incremental cut-scheduler delta.
    pub cut_snapshot: scheduler::WorkerCutSnapshot,
    /// Newly derived global/level cutting planes to commit into [`pool::CutPool`].
    pub cuts: Vec<cut::Cut>,
    /// Newly learned conflict clauses `(literals, lbd, validity)`.
    pub learned_clauses: Vec<(Vec<conflict::Literal>, u16, validity::Validity)>,
}

/// Branching pseudocost, global bound fixing, and cutting-plane/conflict learning deltas.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct WorkerLearningDelta {
    /// Incremental pseudocost, conflict, closure, and inference delta.
    pub pseudocosts: branch::PseudocostDelta,
    /// Newly discovered globally valid bound fixings.
    pub global_fixings: Vec<GlobalFixing>,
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
                pseudocosts: branch::PseudocostDelta::new(worker),
                global_fixings: Vec::new(),
                cuts: WorkerCutUpdates {
                    cut_snapshot: scheduler::WorkerCutSnapshot::empty(worker),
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
    pub global_fixings: Vec<GlobalFixing>,
    /// Global merged pseudocosts, conflict, closure, and inference tables.
    pub pseudocosts: branch::PseudocostTable,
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
}

impl SharedState {
    /// Initializes [`SharedState`] from problem dimensions and [`config::EngineConfig`].
    #[must_use]
    pub fn new(num_columns: usize, cfg: &config::EngineConfig) -> Self {
        Self {
            tree: SharedTreeState {
                node_store: store::NodeStore::new(),
                global_fixings: Vec::new(),
                pseudocosts: branch::PseudocostTable::new(num_columns),
            },
            cuts: SharedCutState {
                cut_pool: pool::CutPool::new(),
                cut_scheduler: scheduler::CutScheduler::new(cfg.heur.pace.lp_floor),
                conflict_clauses: conflict::ConflictClauseStore::new(
                    usize::try_from(cfg.conflict.limits.max_clauses)
                        .unwrap_or(conflict::DEFAULT_MAX_CLAUSES),
                    usize::try_from(cfg.conflict.limits.max_width)
                        .unwrap_or(conflict::DEFAULT_MAX_WIDTH),
                ),
            },
            incumbent: None,
            metrics: metrics::SearchMetrics::new(cfg.work.family_weights(), cfg.heur.pace.lp_floor),
        }
    }

    /// Returns the objective value of [`Self::incumbent`] at the active level, if any.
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
        let mut sorted = outputs;
        sorted.sort_by_key(WorkerEpochOutput::worker);

        let mut metric_deltas = Vec::with_capacity(sorted.len());
        let mut pc_deltas = Vec::with_capacity(sorted.len());
        let mut cut_snaps = Vec::with_capacity(sorted.len());
        let mut all_completed = Vec::new();

        for mut out in sorted {
            if let Some(inc) = out.incumbent.take()
                && self.offer_incumbent(inc)
            {
                out.metrics.tree.events.incumbents_found =
                    out.metrics.tree.events.incumbents_found.saturating_add(1);
            }

            // Insert all surviving/returned/paused replacements BEFORE completing finished parents
            // so `min_open_lower_bound` never skips over newly spawned child lower bounds.
            for nid in out.nodes.returned {
                self.tree.node_store.return_active(nid, &cfg.memory);
            }
            if let Some(paused) = out.nodes.paused_task {
                self.tree.node_store.record_paused_deferred(paused);
            }
            for node in out.nodes.spawned {
                self.tree.node_store.push_frontier(node, &cfg.memory);
            }
            all_completed.extend(out.nodes.completed);

            for fixing in out.learning.global_fixings {
                self.tree.global_fixings.push(fixing);
            }
            for c in out.learning.cuts.cuts {
                self.cuts
                    .cut_pool
                    .commit_cut(c, None, self.metrics.epochs());
            }
            let live_empty = BTreeSet::new();
            for (lits, lbd, val) in out.learning.cuts.learned_clauses {
                self.cuts
                    .conflict_clauses
                    .insert_with_lbd(lits, lbd, val, &live_empty);
            }

            metric_deltas.push(out.metrics);
            pc_deltas.push(out.learning.pseudocosts);
            cut_snaps.push(out.learning.cuts.cut_snapshot);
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
            let prune_equal = ctx.objective.cutoff_config.position == level::Position::Earlier;
            self.tree
                .node_store
                .prune_above_collecting(&inc_obj, prune_equal)
        } else {
            Vec::new()
        };

        self.tree.pseudocosts.merge_deltas(&pc_deltas);
        self.cuts.cut_scheduler.merge_workers(&cut_snaps);

        let dual_lb = self.tree.node_store.global_lower_bound();
        let inc_ub = self.incumbent_objective().cloned();
        self.metrics
            .commit_barrier_epoch(metric_deltas, dual_lb, inc_ub);

        pruned_ids
    }
}

/// Worker identity, monotonic work clock, deterministic PRNG, and node-ID allocator.
#[non_exhaustive]
pub struct WorkerRuntime {
    /// Logical worker identifier.
    pub worker_id: clock::WorkerId,
    /// Worker-local monotonic deterministic work clock.
    pub clock: clock::WorkClock,
    /// Deterministic PRNG keyed by `(seed, level, restart, worker)`.
    pub rng: clock::DeterministicRng,
    /// Worker-strided [`store::NodeId`] allocator.
    pub node_allocator: store::WorkerNodeAllocator,
}

/// Worker-owned node LP solver, exact activity propagator, bound trail, and local cut store.
#[non_exhaustive]
pub struct WorkerRelaxation {
    /// Warm-started search-node LP relaxation solver.
    pub node_lp: lp_node::NodeLp,
    /// Cached exact `i128` activity propagator reused cleanly across search nodes.
    pub(crate) activity_prop: propagation::activity::OwnedActivityPropagator,
    /// Reversible exact domain trail with justification reasons.
    pub trail: conflict::DomainTrail,
    /// Worker-local cutting-plane cache.
    pub local_cuts: pool::LocalCutStore,
}

/// Worker-local copies of cut and branching schedulers.
#[non_exhaustive]
pub struct WorkerPolicies {
    /// Worker-local copy of the persistent cut scheduler.
    pub cut_scheduler: scheduler::CutScheduler,
    /// Worker-local branching scheduler.
    pub branch_scheduler: branch::BranchScheduler,
}

/// Buffered worker deltas flushed into [`WorkerEpochOutput`] at each epoch barrier.
#[non_exhaustive]
pub struct WorkerPendingDeltas {
    /// Pending pseudocost delta buffered for the next epoch barrier.
    pub pseudocosts: branch::PseudocostDelta,
    /// Pending metrics delta buffered for the next epoch barrier.
    pub metrics: metrics::MetricsDelta,
}

/// Lock-free worker-local search state (`Send`, zero interior mutability).
#[non_exhaustive]
pub struct WorkerState {
    /// Identity, work clock, deterministic PRNG, and strided node allocator.
    pub runtime: WorkerRuntime,
    /// Warm-started node LP, activity propagator, reversible trail, and local cut cache.
    pub relaxation: WorkerRelaxation,
    /// Cut and branching policies.
    pub policies: WorkerPolicies,
    /// Buffered pseudocost and metrics deltas for the next barrier.
    pub pending: WorkerPendingDeltas,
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
        let mut node_lp = lp_node::NodeLp::new(Arc::clone(&ctx.problems.problem), lp_opts)?;
        if let Some(lvl) = ctx
            .problems
            .problem
            .objectives()
            .level(ctx.objective.active_level)
        {
            node_lp.activate_objective(lvl.objective())?;
        }
        let trail = conflict::DomainTrail::from_problem(&ctx.problems.problem);
        let activity_prop = propagation::activity::OwnedActivityPropagator::from_problem(
            Arc::clone(&ctx.problems.problem),
        );
        let clock = clock::WorkClock::new(worker_id, cfg.work.family_weights());
        let rng = clock::DeterministicRng::new(
            cfg.seed,
            ctx.objective.active_level.get(),
            u32::from(generation),
            worker_id,
        );

        Ok(Self {
            runtime: WorkerRuntime {
                worker_id,
                clock,
                rng,
                node_allocator: store::WorkerNodeAllocator::new(worker_id, 1),
            },
            relaxation: WorkerRelaxation {
                node_lp,
                activity_prop,
                trail,
                local_cuts: pool::LocalCutStore::new(),
            },
            policies: WorkerPolicies {
                cut_scheduler: scheduler::CutScheduler::new(cfg.heur.pace.lp_floor),
                branch_scheduler: branch::BranchScheduler::new(),
            },
            pending: WorkerPendingDeltas {
                pseudocosts: branch::PseudocostDelta::new(worker_id),
                metrics: metrics::MetricsDelta::new(worker_id),
            },
        })
    }

    /// Runs exact `i128` activity propagation over `ctx.problems.problem` starting from exact
    /// `trail` bounds, synchronizing any newly tightened bounds and row justifications back into
    /// `trail` and `node_lp`.
    pub fn propagate_activity(
        &mut self,
        ctx: &LevelContext,
        max_entries: u64,
        depth: u32,
    ) -> propagation::activity::PropagationVerdict {
        self.propagate_activity_deltas(ctx, &[], &[], max_entries, depth)
    }

    pub(crate) fn propagate_activity_deltas(
        &mut self,
        ctx: &LevelContext,
        fixings: &[GlobalFixing],
        deltas: &[store::NodeBoundDelta],
        max_entries: u64,
        depth: u32,
    ) -> propagation::activity::PropagationVerdict {
        let prop_mark = self.relaxation.activity_prop.mark();
        if depth == 0 {
            self.relaxation.activity_prop.enqueue_all();
        }
        let mut domain_empty = false;
        for fixing in fixings {
            if fixing.validity.reach().holds_at(ctx.objective.active_level)
                && fixing.validity.region() == validity::Region::Global
                && self
                    .relaxation
                    .activity_prop
                    .tighten(fixing.column, fixing.side, fixing.value)
                    == propagation::activity::PropagationVerdict::Empty
            {
                domain_empty = true;
                break;
            }
        }
        if !domain_empty {
            for delta in deltas {
                if self
                    .relaxation
                    .activity_prop
                    .tighten(delta.column, delta.side, delta.value)
                    == propagation::activity::PropagationVerdict::Empty
                {
                    domain_empty = true;
                    break;
                }
            }
        }
        let verdict = if domain_empty {
            propagation::activity::PropagationVerdict::Empty
        } else {
            let prop_before = self.runtime.clock.spent_raw();
            let v = self
                .relaxation
                .activity_prop
                .propagate(max_entries, &mut self.runtime.clock);
            let prop_spent = self.runtime.clock.spent_raw().saturating_sub(prop_before);
            self.pending
                .metrics
                .record_phase(metrics::Phase::PropagationConflict, prop_spent);
            if v == propagation::activity::PropagationVerdict::Empty {
                propagation::activity::PropagationVerdict::Empty
            } else {
                let mut res = propagation::activity::PropagationVerdict::Holds;
                for event in self.relaxation.activity_prop.propagated_bounds() {
                    let out = self.relaxation.trail.tighten(
                        event.column,
                        event.side,
                        event.value,
                        depth,
                        conflict::TrailReason::Propagation { row: event.row },
                        ctx.objective.base_validity,
                    );
                    if out == conflict::TightenOutcome::Empty {
                        res = propagation::activity::PropagationVerdict::Empty;
                        break;
                    }
                    if out == conflict::TightenOutcome::Tightened
                        && matches!(
                            self.relaxation
                                .node_lp
                                .tighten(event.column, event.side, event.value),
                            Ok(solver::Tightened::Empty)
                        )
                    {
                        res = propagation::activity::PropagationVerdict::Empty;
                        break;
                    }
                }
                res
            }
        };
        self.relaxation.activity_prop.undo(prop_mark);

        verdict
    }

    /// Flushes buffered clock, metrics, pseudocost, and cut-scheduler deltas into a
    /// [`WorkerEpochOutput`] ready for epoch barrier synchronization.
    pub fn flush_epoch_output(&mut self) -> WorkerEpochOutput {
        let wid = self.runtime.worker_id;
        let mut out = WorkerEpochOutput::new(wid);
        let mut metrics_delta = self.pending.metrics;
        metrics_delta.work.clock_delta = Some(self.runtime.clock.take_delta());
        out.metrics = metrics_delta;
        self.pending.metrics = metrics::MetricsDelta::new(wid);

        out.learning.pseudocosts = std::mem::replace(
            &mut self.pending.pseudocosts,
            branch::PseudocostDelta::new(wid),
        );
        out.learning.cuts.cut_snapshot = self.policies.cut_scheduler.take_worker_snapshot(wid);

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

    use milp_core::certificate;
    use milp_core::model::{builder, column, level, row};
    use milp_core::space::{node as space_node, validity};
    use milp_core::{clock, domain};
    use milp_exact::number;
    use milp_lp::{node as lp_node, structure};
    use milp_presolve::postsolve;

    use crate::config;
    use crate::node::{candidate, state, store};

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
        assert_eq!(ctx.problems.structure.cliques.records().len(), 1);

        let cfg = config::EngineConfig::default();
        let mut w0 = state::WorkerState::new(&ctx, clock::WorkerId::new(0), 0, &cfg).unwrap();
        let mut w1 = state::WorkerState::new(&ctx, clock::WorkerId::new(1), 0, &cfg).unwrap();
        let _ = (validity::Region::Global, row::Id::new(0));

        w0.runtime.clock.record(clock::CounterFamily::Engine, 32);
        w1.runtime.clock.record(clock::CounterFamily::Cut, 16);
        let mut out0 = w0.flush_epoch_output();
        let mut out1 = w1.flush_epoch_output();
        out0.nodes.spawned.push(store::NodeRecord::new(
            w0.runtime.node_allocator.next_id(),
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
                optimality: certificate::Optimality::Proved,
            },
        ));

        let mut s_fwd = state::SharedState::new(1, &cfg);
        s_fwd.commit_epoch_barrier(vec![out0.clone(), out1.clone()], &ctx, &cfg);

        let mut s_rev = state::SharedState::new(1, &cfg);
        s_rev.commit_epoch_barrier(vec![out1, out0], &ctx, &cfg);

        assert_eq!(s_fwd.incumbent_objective(), s_rev.incumbent_objective());
        assert_eq!(
            s_fwd.tree.node_store.global_lower_bound(),
            s_rev.tree.node_store.global_lower_bound()
        );
        assert_eq!(s_fwd.metrics.total_raw(), s_rev.metrics.total_raw());
        assert_eq!(s_fwd.metrics.node_lp_raw(), s_rev.metrics.node_lp_raw());
    }

    #[test]
    fn cutoff_config_adds_offset_and_tightens_integer_grid() {
        let cfg = state::LevelCutoffConfig {
            objective_offset: 10,
            grid: Some(2),
            position: level::Position::Earlier,
            rule: level::Rule::Exact,
            at_cutoff_validity: level::View::new(level::Id::new(0), level::Position::Earlier)
                .at_cutoff(),
        };
        let slightly_below_neg_three =
            number::Rational::new(-3_000_000_000_001, 1_000_000_000_000).unwrap();
        let cfg_unit = state::LevelCutoffConfig {
            objective_offset: 0,
            grid: Some(1),
            ..cfg
        };
        assert_eq!(
            cfg_unit.bound_from_safe(&slightly_below_neg_three),
            number::Rational::from(-3)
        );
        // -13/2 + 10 = +7/2 = 3.5 -> ceil = 4 -> multiple of 2 is 4.
        let half = number::Rational::new(-13, 2).unwrap();
        assert_eq!(cfg.bound_from_safe(&half), number::Rational::from(4));
        // -27/2 + 10 = -7/2 = -3.5 -> ceil = -3 -> aligned up to multiple of 2 is -2.
        let neg_half = number::Rational::new(-27, 2).unwrap();
        assert_eq!(cfg.bound_from_safe(&neg_half), number::Rational::from(-2));
        // Cutoff subtracts offset (10) and step (2) at Earlier position.
        assert_eq!(cfg.safe_lp_cutoff(&number::Rational::from(14)), Some(2));
    }

    #[test]
    fn safe_reduced_cost_table_fixes_within_exact_rational_gap() {
        let mut b = builder::Builder::new();
        let x0 = b
            .add_column(column::Column::bounded(0, 5, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = b
            .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
            .unwrap();
        let obj = b.objective(vec![(x0, 2), (x1, -3)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let l0 = level::Id::new(0);
        let prob = b.build();

        let cutoff_last = state::LevelCutoffConfig::from_problem(&prob, l0);
        let safe_lb = number::Rational::new(21, 2).unwrap(); // 10.5
        let rcs = vec![
            lp_node::SafeReducedCost::new(x0, number::Rational::from(2)),
            lp_node::SafeReducedCost::new(x1, number::Rational::from(-3)),
        ];
        let mut tbl = state::SafeReducedCostTable::from_root_outcome(
            l0,
            &prob,
            cutoff_last,
            prob.validity(),
            &safe_lb,
            &rcs,
            &[],
        )
        .unwrap();

        // At inc = 14.5, gap = 4.0: x0 step k<=2 (0..=2), x1 step k<=1 (2..=3).
        let fixes = tbl.derive_fixings(&number::Rational::new(29, 2).unwrap());
        assert_eq!(fixes.len(), 2);
        assert_eq!(
            fixes.first().map(|f| (f.column, f.side, f.value)),
            Some((x0, domain::Side::Upper, 2))
        );
        assert_eq!(
            fixes.get(1).map(|f| (f.column, f.side, f.value)),
            Some((x1, domain::Side::Lower, 2))
        );
        // Repeating with same incumbent produces no duplicates.
        assert!(
            tbl.derive_fixings(&number::Rational::new(29, 2).unwrap())
                .is_empty()
        );

        // Under Position::Earlier with exact gap = 4.0 and rc = 2, k=2 yields obj==inc (pruned), so x0<=1.
        let mut cutoff_earlier = cutoff_last;
        cutoff_earlier.position = level::Position::Earlier;
        let mut tbl_early = state::SafeReducedCostTable::from_root_outcome(
            l0,
            &prob,
            cutoff_earlier,
            prob.validity(),
            &safe_lb,
            &rcs,
            &[],
        )
        .unwrap();
        let early_fixes = tbl_early.derive_fixings(&number::Rational::new(29, 2).unwrap());
        assert_eq!(early_fixes.first().map(|f| f.value), Some(1));
    }
}
