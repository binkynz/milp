//! Pseudocost, hybrid, reliability, and strong-branching scheduler with shallow-depth parallel
//! probe batching.
//!
//! Computes branching candidates respecting indicator constraints and priority classes, scores
//! them via product pseudocosts blended with conflict (VSIDS), closure, and inference signals,
//! probes unreliable candidates via reversible [`milp_lp::node::NodeLp`] child solves, and
//! breaks all floating-point ties canonically (`f64::total_cmp` then column index).
//!
//! # References
//!
//! - Tobias Achterberg, Thorsten Koch, Alexander Martin (2005). Branching rules revisited.
//!   Operations Research Letters 33(1):42-54.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use std::cmp::Ordering;
use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, priority, problem};
use milp_core::space::node as space_node;
use milp_core::{clock, domain};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, solver};

use crate::config;
use crate::config::types;
use crate::node::{self, conflict};

const SCORE_FLOOR: f64 = 1e-6;
const HYBRID_SCORE_TIE_WEIGHT: f64 = 1e-6;
const CONFLICT_GROWTH: f64 = 1.05;
const RESCALE_LIMIT: f64 = 1e100;
const RESCALE_FACTOR: f64 = 1e-100;
const PPM_SCALE: u64 = 1_000_000;

/// Direction of a branching child tightening.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BranchDirection {
    /// Tighten upper bound: `x <= below`.
    Down,
    /// Tighten lower bound: `x >= below + 1`.
    Up,
}

/// Accumulated pseudocost gain observations for one side (`Down` or `Up`) of a variable.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SideRecord {
    /// Sum of observed normalized per-unit objective gains.
    pub sum: f64,
    /// Number of finite observations recorded.
    pub count: u32,
}

impl SideRecord {
    /// Records one finite non-negative unit gain `per_unit`.
    pub fn observe(&mut self, per_unit: f64) {
        if !per_unit.is_finite() || per_unit < 0.0 {
            return;
        }
        let next = self.sum + per_unit;
        if !next.is_finite() {
            return;
        }
        self.sum = next;
        self.count = self.count.saturating_add(1);
    }

    /// Merges another worker's [`SideRecord`] deterministically.
    pub fn merge(&mut self, other: SideRecord) {
        if other.count == 0 || !other.sum.is_finite() {
            return;
        }
        let next = self.sum + other.sum;
        if next.is_finite() {
            self.sum = next;
            self.count = self.count.saturating_add(other.count);
        }
    }

    /// Returns the empirical mean unit gain, or `None` when `count == 0`.
    #[must_use]
    pub fn mean(self) -> Option<f64> {
        if self.count == 0 {
            return None;
        }
        let val = self.sum / f64::from(self.count);

        val.is_finite().then_some(val)
    }
}

/// Worker-local pseudocost and conflict/inference observation delta merged at epoch barriers.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PseudocostDelta {
    /// Logical worker emitting this delta.
    pub worker: Option<clock::WorkerId>,
    /// Per-column observations `(column, direction, per_unit_gain)`.
    pub observations: Vec<(column::Id, BranchDirection, f64)>,
    /// Conflict-activity bumps `(column, weight)`.
    pub conflict_bumps: Vec<(column::Id, f64)>,
    /// Columns whose child probe closed both or one side.
    pub closures: Vec<column::Id>,
    /// Inference activity bumps `(column, count)`.
    pub inferences: Vec<(column::Id, f64)>,
}

impl PseudocostDelta {
    /// Creates an empty delta for `worker`.
    #[must_use]
    pub fn new(worker: clock::WorkerId) -> Self {
        Self {
            worker: Some(worker),
            ..Self::default()
        }
    }
}

/// Per-column pseudocost, conflict activity, closure count, and inference score table.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct PseudocostTable {
    down: Vec<SideRecord>,
    up: Vec<SideRecord>,
    all_down: SideRecord,
    all_up: SideRecord,
    conflict_score: Vec<f64>,
    conflict_bump: f64,
    conflict_max: f64,
    inference_score: Vec<f64>,
    inference_max: f64,
    closure_hits: Vec<u32>,
    updates_since_restart: u64,
}

impl PseudocostTable {
    /// Creates a zeroed [`PseudocostTable`] sized for `num_columns`.
    #[must_use]
    pub fn new(num_columns: usize) -> Self {
        Self {
            down: vec![SideRecord::default(); num_columns],
            up: vec![SideRecord::default(); num_columns],
            all_down: SideRecord::default(),
            all_up: SideRecord::default(),
            conflict_score: vec![0.0; num_columns],
            conflict_bump: 1.0,
            conflict_max: 0.0,
            inference_score: vec![0.0; num_columns],
            inference_max: 0.0,
            closure_hits: vec![0; num_columns],
            updates_since_restart: 0,
        }
    }

    /// Returns the number of columns tracked.
    #[must_use]
    pub fn num_columns(&self) -> usize {
        self.down.len()
    }

    /// Returns `true` when both `Down` and `Up` have at least `threshold` observations.
    #[must_use]
    pub fn is_reliable(&self, col: column::Id, threshold: u32) -> bool {
        let d = self.down.get(col.slot()).map_or(0, |r| r.count);
        let u = self.up.get(col.slot()).map_or(0, |r| r.count);

        d >= threshold && u >= threshold
    }

    /// Returns the fraction (in PPM) of integer columns meeting `threshold` reliability.
    #[must_use]
    pub fn reliable_fraction_ppm(&self, problem: &problem::MipProblem, threshold: u32) -> u64 {
        let mut total = 0_u64;
        let mut reliable = 0_u64;
        for (col_id, col_def) in problem.columns().iter() {
            if col_def.integrality() == column::Integrality::Integer {
                total = total.saturating_add(1);
                if self.is_reliable(col_id, threshold) {
                    reliable = reliable.saturating_add(1);
                }
            }
        }
        if total == 0 {
            return PPM_SCALE;
        }

        reliable.saturating_mul(PPM_SCALE) / total
    }

    /// Estimates objective gain for branching `col` in `dir` over fractional `distance`.
    #[must_use]
    pub fn estimate(&self, col: column::Id, dir: BranchDirection, distance: f64) -> f64 {
        if !distance.is_finite() || distance <= 0.0 {
            return 0.0;
        }
        let per_unit = match dir {
            BranchDirection::Down => self
                .down
                .get(col.slot())
                .and_then(|r| r.mean())
                .or_else(|| self.all_down.mean())
                .unwrap_or(1.0),
            BranchDirection::Up => self
                .up
                .get(col.slot())
                .and_then(|r| r.mean())
                .or_else(|| self.all_up.mean())
                .unwrap_or(1.0),
        };

        (per_unit * distance).max(0.0)
    }

    /// Observes objective gain `gain` for branching `col` in `dir` across `distance`.
    pub fn observe(&mut self, col: column::Id, dir: BranchDirection, distance: f64, gain: f64) {
        if !(distance > 0.0 && distance.is_finite() && gain.is_finite()) {
            return;
        }
        let per = gain.max(0.0) / distance;
        if !per.is_finite() {
            return;
        }
        self.observe_per_unit(col, dir, per);
    }

    /// Records a pre-normalized per-unit gain observation.
    pub fn observe_per_unit(&mut self, col: column::Id, dir: BranchDirection, per_unit: f64) {
        if !per_unit.is_finite() || per_unit < 0.0 {
            return;
        }
        match dir {
            BranchDirection::Down => {
                if let Some(slot) = self.down.get_mut(col.slot()) {
                    slot.observe(per_unit);
                }
                self.all_down.observe(per_unit);
            }
            BranchDirection::Up => {
                if let Some(slot) = self.up.get_mut(col.slot()) {
                    slot.observe(per_unit);
                }
                self.all_up.observe(per_unit);
            }
        }
        self.updates_since_restart = self.updates_since_restart.saturating_add(1);
    }

    /// Computes canonical product score `down.max(1e-6) * up.max(1e-6)`.
    #[must_use]
    pub fn product_score(down: f64, up: f64) -> f64 {
        down.max(SCORE_FLOOR) * up.max(SCORE_FLOOR)
    }

    /// Bumps conflict activity score for `col` by `conflict_bump * weight`.
    pub fn bump_conflict(&mut self, col: column::Id, weight: f64) {
        if !(weight > 0.0 && weight.is_finite()) {
            return;
        }
        let delta = self.conflict_bump * weight;
        if !delta.is_finite() {
            self.rescale_conflicts();
        }
        let delta = self.conflict_bump * weight;
        if let Some(slot) = self.conflict_score.get_mut(col.slot()) {
            let next = *slot + delta;
            if !next.is_finite() || next >= RESCALE_LIMIT {
                *slot = next;
                self.rescale_conflicts();
            } else {
                *slot = next;
                if next > self.conflict_max {
                    self.conflict_max = next;
                }
            }
            self.updates_since_restart = self.updates_since_restart.saturating_add(1);
        }
    }

    /// Advances VSIDS conflict decay (`conflict_bump *= 1.05`).
    pub fn step_conflict_decay(&mut self) {
        let next = self.conflict_bump * CONFLICT_GROWTH;
        if !next.is_finite() || next >= RESCALE_LIMIT {
            self.rescale_conflicts();
        } else {
            self.conflict_bump = next;
        }
    }

    /// Increments strong-branching closure counter for `col`.
    pub fn record_closure(&mut self, col: column::Id) {
        if let Some(slot) = self.closure_hits.get_mut(col.slot()) {
            *slot = slot.saturating_add(1);
            self.updates_since_restart = self.updates_since_restart.saturating_add(1);
        }
    }

    /// Accumulates inference score for `col`.
    pub fn record_inference(&mut self, col: column::Id, count: f64) {
        if !(count > 0.0 && count.is_finite()) {
            return;
        }
        let Some(current) = self.inference_score.get(col.slot()).copied() else {
            return;
        };
        let next = current + count;
        if !next.is_finite() || next >= RESCALE_LIMIT {
            for v in &mut self.inference_score {
                *v *= RESCALE_FACTOR;
            }
            self.inference_max *= RESCALE_FACTOR;
        }
        if let Some(slot) = self.inference_score.get_mut(col.slot()) {
            let updated = *slot + count;
            if updated.is_finite() {
                *slot = updated;
                if updated > self.inference_max {
                    self.inference_max = updated;
                }
            }
        }
    }

    /// Resets `updates_since_restart` after a search-tree restart.
    pub fn clear_restart_updates(&mut self) {
        self.updates_since_restart = 0;
    }

    /// Returns updates recorded since the last search-tree restart.
    #[must_use]
    pub const fn updates_since_restart(&self) -> u64 {
        self.updates_since_restart
    }

    /// Computes hybrid branching score matching the exact dual-mode formula.
    #[must_use]
    pub fn hybrid_score(
        &self,
        col: column::Id,
        est_down: f64,
        est_up: f64,
        dist_down: f64,
        dist_up: f64,
        mode: types::HybridBranchMode,
    ) -> f64 {
        let base = Self::product_score(est_down, est_up);
        let frac = dist_down.min(dist_up).clamp(SCORE_FLOOR, 0.5);
        let conflict = self.conflict_norm(col);
        let closure = f64::from(self.closure_hits.get(col.slot()).copied().unwrap_or(0));
        let closure_bonus = closure / (1.0 + closure);
        let inference = self.inference_norm(col);

        match mode {
            types::HybridBranchMode::UnobservedOnly => {
                let d_cnt = self.down.get(col.slot()).map_or(0, |r| r.count);
                let u_cnt = self.up.get(col.slot()).map_or(0, |r| r.count);
                if d_cnt > 0 && u_cnt > 0 {
                    base
                } else {
                    let factor = 1.0
                        + HYBRID_SCORE_TIE_WEIGHT * conflict
                        + HYBRID_SCORE_TIE_WEIGHT * closure_bonus;
                    let aux =
                        1e-13 * (conflict + 0.2 * closure_bonus + 0.1 * inference + 0.01 * frac);
                    base * factor + aux
                }
            }
            types::HybridBranchMode::Always => {
                if base > 1e-11 {
                    base
                } else {
                    base + 1e-13
                        * (0.45 * conflict + 0.25 * closure_bonus + 0.20 * inference + 0.10 * frac)
                }
            }
        }
    }

    /// Deterministically merges a slice of worker [`PseudocostDelta`]s sorted by [`clock::WorkerId`].
    pub fn merge_deltas(&mut self, deltas: &[PseudocostDelta]) {
        let mut sorted: Vec<&PseudocostDelta> = deltas.iter().collect();
        sorted.sort_by_key(|d| d.worker);

        for delta in sorted {
            for &(col, dir, per) in &delta.observations {
                self.observe_per_unit(col, dir, per);
            }
            if !delta.conflict_bumps.is_empty() {
                self.step_conflict_decay();
                for &(col, w) in &delta.conflict_bumps {
                    self.bump_conflict(col, w);
                }
            }
            for &col in &delta.closures {
                self.record_closure(col);
            }
            for &(col, cnt) in &delta.inferences {
                self.record_inference(col, cnt);
            }
        }
    }

    fn conflict_norm(&self, col: column::Id) -> f64 {
        if self.conflict_max <= 0.0 || !self.conflict_max.is_finite() {
            return 0.0;
        }
        let val = self.conflict_score.get(col.slot()).copied().unwrap_or(0.0);

        (val / self.conflict_max).clamp(0.0, 1.0)
    }

    fn inference_norm(&self, col: column::Id) -> f64 {
        if self.inference_max <= 0.0 || !self.inference_max.is_finite() {
            return 0.0;
        }
        let val = self.inference_score.get(col.slot()).copied().unwrap_or(0.0);

        (val / self.inference_max).clamp(0.0, 1.0)
    }

    fn rescale_conflicts(&mut self) {
        for slot in &mut self.conflict_score {
            *slot *= RESCALE_FACTOR;
        }
        self.conflict_bump *= RESCALE_FACTOR;
        if self.conflict_bump <= 0.0 || !self.conflict_bump.is_finite() {
            self.conflict_bump = 1.0;
        }
        self.conflict_max *= RESCALE_FACTOR;
    }
}

/// Candidate integer variable split `x <= below` vs `x >= below + 1`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BranchCandidate {
    /// Target column identifier.
    pub column: column::Id,
    /// Upper bound of the down child (`x <= below`); up child gets `x >= below + 1`.
    pub below: i64,
    /// Current LP relaxation value (steering only).
    pub lp_value: f64,
    /// Distance `lp_value - floor(lp_value)` (`Down` branch distance).
    pub dist_down: f64,
    /// Distance `ceil(lp_value) - lp_value` (`Up` branch distance).
    pub dist_up: f64,
}

impl BranchCandidate {
    /// Creates a [`BranchCandidate`] from active integer bounds `[lower, upper]` and `lp_value`.
    #[must_use]
    pub fn from_lp(column: column::Id, bounds: domain::Bounds, lp_value: f64) -> Option<Self> {
        if bounds.is_fixed() || !lp_value.is_finite() {
            return None;
        }
        let upper_minus_one = bounds.upper().checked_sub(1)?;
        if bounds.lower() > upper_minus_one {
            return None;
        }
        let floored = lp_value.floor();
        let below = if !floored.is_finite() || floored.abs() >= 9.0e15 {
            bounds.lower()
        } else {
            floored
                .to_i64()
                .unwrap_or(bounds.lower())
                .clamp(bounds.lower(), upper_minus_one)
        };
        let dist_down = (lp_value - below.to_f64().unwrap_or(0.0)).max(SCORE_FLOOR);
        let dist_up = (below.saturating_add(1).to_f64().unwrap_or(0.0) - lp_value).max(SCORE_FLOOR);

        Some(Self {
            column,
            below,
            lp_value,
            dist_down,
            dist_up,
        })
    }
}

/// Bound fixing discovered during strong branching when one child is closed.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BoundFix {
    /// Target column identifier.
    pub column: column::Id,
    /// Side tightened (`Lower` or `Upper`).
    pub side: domain::Side,
    /// Exact integer bound value.
    pub value: i64,
}

impl BoundFix {
    /// Creates a [`BoundFix`].
    #[must_use]
    pub const fn new(column: column::Id, side: domain::Side, value: i64) -> Self {
        Self {
            column,
            side,
            value,
        }
    }
}

/// Terminal branching decision returned by [`BranchScheduler`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum BranchChoice {
    /// Both child probes proved closed (infeasible or cutoff): prune the node.
    Prune,
    /// One or more variables had a child close: apply fixings and re-solve node.
    Fix(Vec<BoundFix>),
    /// Split on `candidate`, optionally carrying exact dual lower bounds observed for the two
    /// children during strong branching.
    Branch {
        /// Winning branching variable and split point.
        candidate: BranchCandidate,
        /// Optional exact dual lower bound observed for `x <= below`.
        down_bound: Option<number::Rational>,
        /// Optional exact dual lower bound observed for `x >= below + 1`.
        up_bound: Option<number::Rational>,
    },
}

/// Outcome of probing one side (`Down` or `Up`) of a candidate variable.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum SideProbeOutcome {
    /// Child LP solved to optimality with floating-point objective `objective` and optional exact
    /// dual lower bound `exact_bound`.
    Solved {
        /// Floating-point child LP objective.
        objective: f64,
        /// Exact safe dual lower bound when available.
        exact_bound: Option<number::Rational>,
    },
    /// Child LP proved infeasible or exceeded the cutoff (closed).
    Closed {
        /// Columns extracted from any global Farkas conflict row.
        learned_columns: Vec<column::Id>,
    },
    /// Child LP hit pivot budget or numerical stop without proving optimality or infeasibility.
    Unfinished {
        /// Optional exact safe dual lower bound at the stopped iterate.
        exact_bound: Option<number::Rational>,
    },
}

impl SideProbeOutcome {
    /// Returns `true` when this probe side is closed (infeasible or cutoff).
    #[must_use]
    pub const fn is_closed(&self) -> bool {
        matches!(self, Self::Closed { .. })
    }

    /// Extracts the optional exact dual lower bound from this side probe.
    #[must_use]
    pub fn exact_bound(&self) -> Option<number::Rational> {
        match self {
            Self::Solved { exact_bound, .. } | Self::Unfinished { exact_bound } => {
                exact_bound.clone()
            }
            Self::Closed { .. } => None,
        }
    }
}

/// Paired `(Down, Up)` probe outcome for a single candidate (used in shallow parallel SB batching).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeBatchResult {
    /// Candidate that was probed.
    pub candidate: BranchCandidate,
    /// Outcome of probing `x <= below`.
    pub down: SideProbeOutcome,
    /// Outcome of probing `x >= below + 1`.
    pub up: SideProbeOutcome,
}

impl ProbeBatchResult {
    /// Creates a [`ProbeBatchResult`].
    #[must_use]
    pub const fn new(
        candidate: BranchCandidate,
        down: SideProbeOutcome,
        up: SideProbeOutcome,
    ) -> Self {
        Self {
            candidate,
            down,
            up,
        }
    }
}

/// Adaptive strong-branching effort parameters computed for one node depth.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BranchBudget {
    /// Effective lookahead consecutive-fail limit.
    pub lookahead: u32,
    /// Maximum candidates probed at this node.
    pub max_probes: u32,
    /// Simplex pivot limit per child probe.
    pub probe_pivots: u32,
}

impl BranchBudget {
    /// Creates a [`BranchBudget`].
    #[must_use]
    pub const fn new(lookahead: u32, max_probes: u32, probe_pivots: u32) -> Self {
        Self {
            lookahead,
            max_probes,
            probe_pivots,
        }
    }
}

/// Context passed to [`BranchScheduler::probe_candidate`] and [`BranchScheduler::select_branch`].
#[non_exhaustive]
pub struct BranchRequest<'a> {
    /// Active branching configuration.
    pub cfg: &'a config::BranchConfig,
    /// Optional saved parent LP basis snapshot for child warm-starting.
    pub parent_basis: Option<&'a basis::BasisSnapshot>,
    /// Floating-point parent LP objective (steering only).
    pub parent_obj: f64,
    /// Optional integer objective cutoff for child probes.
    pub cutoff: Option<i64>,
    /// Active lexicographic level identifier.
    pub active_level: level::Id,
    /// Current search-tree lineage for validity filtering.
    pub lineage: &'a space_node::Lineage,
    /// Depth-adjusted probe budget limits.
    pub budget: BranchBudget,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> BranchRequest<'a> {
    /// Creates a [`BranchRequest`] for a node solve.
    #[must_use]
    pub const fn new(
        cfg: &'a config::BranchConfig,
        parent_obj: f64,
        active_level: level::Id,
        lineage: &'a space_node::Lineage,
        budget: BranchBudget,
    ) -> Self {
        Self {
            cfg,
            parent_basis: None,
            parent_obj,
            cutoff: None,
            active_level,
            lineage,
            budget,
            cancel: None,
        }
    }

    /// Attaches parent warm-start basis snapshot.
    #[must_use]
    pub const fn with_parent_basis(mut self, basis: Option<&'a basis::BasisSnapshot>) -> Self {
        self.parent_basis = basis;
        self
    }

    /// Attaches an optional integer LP cutoff and cancellation token.
    #[must_use]
    pub const fn with_cutoff_and_cancel(
        mut self,
        cutoff: Option<i64>,
        cancel: Option<&'a AtomicBool>,
    ) -> Self {
        self.cutoff = cutoff;
        self.cancel = cancel;
        self
    }
}

/// Deterministic hybrid reliability / strong-branching scheduler.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BranchScheduler;

impl BranchScheduler {
    /// Creates a [`BranchScheduler`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Computes effective lookahead, probe limit, and per-probe pivot budget for `depth`.
    #[must_use]
    pub fn budget_for_depth(
        &self,
        cfg: &config::BranchConfig,
        depth: u32,
        reliable_ppm: u64,
        sb_ticks: u64,
        effective_lp_ticks: u64,
    ) -> BranchBudget {
        let base_lookahead = cfg.lookahead.cap.get();
        if base_lookahead == 0
            || cfg.probing.pivots.base.get() == 0
            || (depth >= 2 && sb_ticks.saturating_mul(3) > effective_lp_ticks)
        {
            return BranchBudget {
                lookahead: 0,
                max_probes: 0,
                probe_pivots: 0,
            };
        }

        let scheduled_lookahead = match cfg.lookahead.schedule {
            types::LookaheadSchedule::Fixed => base_lookahead,
            types::LookaheadSchedule::DepthDecayed => match depth {
                0 => base_lookahead,
                1 | 2 => (base_lookahead / 2).max(2).min(base_lookahead),
                3..=5 => 2_u32.min(base_lookahead),
                _ => 1_u32.min(base_lookahead),
            },
        };

        let half = u64::from(cfg.lookahead.depth_half_life.max(1));
        let depth_ppm = PPM_SCALE.saturating_mul(half) / half.saturating_add(u64::from(depth));
        let target_lp = (effective_lp_ticks / 4).max(1);
        let actual_sb_ppm = sb_ticks.saturating_mul(PPM_SCALE) / target_lp;
        let min_scale = u64::from(cfg.probing.min_sb_scale_ppm.get());
        let share_ppm = if actual_sb_ppm <= PPM_SCALE {
            PPM_SCALE
        } else {
            (PPM_SCALE.saturating_mul(PPM_SCALE) / actual_sb_ppm).max(min_scale)
        };
        let rel_factor_ppm = PPM_SCALE.saturating_sub(reliable_ppm.saturating_mul(3) / 4);
        let combined_ppm =
            ((u128::from(depth_ppm) * u128::from(share_ppm) * u128::from(rel_factor_ppm))
                / 1_000_000_000_000_u128)
                .clamp(u128::from(min_scale), u128::from(PPM_SCALE));
        let combined_u64 = u64::try_from(combined_ppm).unwrap_or(PPM_SCALE);

        let lookahead_ppm = if depth <= 1 {
            (combined_u64.saturating_mul(3) + PPM_SCALE) / 4
        } else {
            combined_u64
        };
        let eff_lookahead = scale_nonzero(scheduled_lookahead, lookahead_ppm);
        let probe_mult = if depth <= 1 {
            16_u32
        } else {
            cfg.probing.budget.base_node_probes.clamp(2, 8)
        };
        let base_max_probes = eff_lookahead.saturating_mul(probe_mult);
        let max_probes = scale_nonzero(base_max_probes, combined_u64);
        let probe_pivots = cfg
            .probing
            .pivots
            .base
            .get()
            .clamp(cfg.probing.pivots.min.get(), cfg.probing.pivots.max.get());

        BranchBudget {
            lookahead: eff_lookahead,
            max_probes,
            probe_pivots,
        }
    }

    /// Collects fractional integer candidates from `iterate` and `trail`, honoring indicator
    /// violations and [`problem::MipProblem::priorities`].
    #[must_use]
    pub fn collect_candidates(
        &self,
        problem: &problem::MipProblem,
        iterate: &lp_node::view::NodeIterate<'_>,
        trail: &conflict::DomainTrail,
    ) -> Vec<BranchCandidate> {
        let ranked = problem.priorities().ranked();
        if ranked.is_empty() {
            if let Some(ind_cand) = self.find_violated_indicator(problem, iterate, trail) {
                return vec![ind_cand];
            }
            return self.unclassed_fractional(problem, iterate, trail);
        }

        let ind_cutoff = problem.priorities().indicators();
        for &class in ranked {
            if ind_cutoff.is_some_and(|ic| class >= ic) {
                break;
            }
            let cands = self.class_fractional(problem, iterate, trail, class);
            if !cands.is_empty() {
                return cands;
            }
        }
        if let Some(ind_cand) = self.find_violated_indicator(problem, iterate, trail) {
            return vec![ind_cand];
        }
        for &class in ranked {
            if ind_cutoff.is_some_and(|ic| class < ic) {
                continue;
            }
            let cands = self.class_fractional(problem, iterate, trail, class);
            if !cands.is_empty() {
                return cands;
            }
        }

        self.unclassed_fractional(problem, iterate, trail)
    }

    /// Orders candidates descending by hybrid pseudocost score with deterministic canonical
    /// tie-breaking (`f64::total_cmp` then ascending `column::Id`).
    #[must_use]
    pub fn order_candidates(
        &self,
        candidates: &[BranchCandidate],
        pseudocosts: &PseudocostTable,
        mode: types::HybridBranchMode,
    ) -> Vec<(BranchCandidate, f64)> {
        let mut scored: Vec<(BranchCandidate, f64)> = candidates
            .iter()
            .copied()
            .map(|cand| {
                let ed = pseudocosts.estimate(cand.column, BranchDirection::Down, cand.dist_down);
                let eu = pseudocosts.estimate(cand.column, BranchDirection::Up, cand.dist_up);
                let s = pseudocosts.hybrid_score(
                    cand.column,
                    ed,
                    eu,
                    cand.dist_down,
                    cand.dist_up,
                    mode,
                );
                (cand, s)
            })
            .collect();

        scored
            .sort_by(|(ca, sa), (cb, sb)| sb.total_cmp(sa).then_with(|| ca.column.cmp(&cb.column)));

        scored
    }

    /// Returns a batch of unreliable candidates for shallow-depth (`depth < parallel_sb_depth`)
    /// parallel strong-branching execution across workers.
    #[must_use]
    pub fn prepare_probe_batch(
        &self,
        cfg: &config::BranchConfig,
        ordered: &[(BranchCandidate, f64)],
        pseudocosts: &PseudocostTable,
        depth: u32,
        budget: BranchBudget,
    ) -> Vec<BranchCandidate> {
        if depth >= cfg.lookahead.parallel_sb_depth || ordered.len() <= 1 || budget.lookahead == 0 {
            return Vec::new();
        }
        let cap = usize::try_from(budget.lookahead.min(budget.max_probes)).unwrap_or(8);

        ordered
            .iter()
            .map(|(cand, _)| *cand)
            .filter(|cand| !pseudocosts.is_reliable(cand.column, cfg.reliability.get()))
            .take(cap)
            .collect()
    }

    /// Probes a single `candidate`'s `(Down, Up)` children on `lp` using `mark` / `undo` and
    /// restoring `req.parent_basis`.
    pub fn probe_candidate(
        &self,
        lp: &mut lp_node::NodeLp,
        candidate: BranchCandidate,
        req: &BranchRequest<'_>,
        clock: &mut clock::WorkClock,
    ) -> ProbeBatchResult {
        if let Some(snap) = req.parent_basis {
            let _ = lp.load_basis(snap);
        }
        let (res, _) = self.probe_candidate_warm(lp, candidate, req, clock, false);

        res
    }

    pub(crate) fn probe_candidate_warm(
        &self,
        lp: &mut lp_node::NodeLp,
        candidate: BranchCandidate,
        req: &BranchRequest<'_>,
        clock: &mut clock::WorkClock,
        reload_before: bool,
    ) -> (ProbeBatchResult, bool) {
        let (down, dirty_d) = self.probe_side_with_reload(
            lp,
            candidate,
            BranchDirection::Down,
            req,
            clock,
            reload_before,
        );
        let (up, dirty_u) =
            self.probe_side_with_reload(lp, candidate, BranchDirection::Up, req, clock, dirty_d);

        (
            ProbeBatchResult {
                candidate,
                down,
                up,
            },
            dirty_u,
        )
    }

    /// Applies precomputed `(Down, Up)` strong-branching probe results in canonical order,
    /// updating `pseudocosts` and selecting the winning [`BranchChoice`].
    pub fn reduce_probe_results(
        &self,
        ordered: &[(BranchCandidate, f64)],
        results: &[ProbeBatchResult],
        parent_obj: f64,
        pseudocosts: &mut PseudocostTable,
    ) -> Option<BranchChoice> {
        self.reduce_probe_results_with_witness(ordered, results, parent_obj, pseudocosts)
            .0
    }

    /// Applies precomputed `(Down, Up)` strong-branching probe results and also returns the
    /// witnessing [`BranchCandidate`] whenever [`BranchChoice::Prune`] is selected.
    pub(crate) fn reduce_probe_results_with_witness(
        &self,
        ordered: &[(BranchCandidate, f64)],
        results: &[ProbeBatchResult],
        parent_obj: f64,
        pseudocosts: &mut PseudocostTable,
    ) -> (Option<BranchChoice>, Option<BranchCandidate>) {
        if ordered.is_empty() {
            return (None, None);
        }
        let mut fixes: Vec<BoundFix> = Vec::new();
        let mut best: Option<(
            BranchCandidate,
            f64,
            Option<number::Rational>,
            Option<number::Rational>,
        )> = None;

        for (cand, est_score) in ordered {
            if let Some(res) = results.iter().find(|r| r.candidate.column == cand.column) {
                let d_closed = res.down.is_closed();
                let u_closed = res.up.is_closed();

                if let SideProbeOutcome::Closed { learned_columns } = &res.down
                    && !learned_columns.is_empty()
                {
                    pseudocosts.step_conflict_decay();
                    for &col in learned_columns {
                        pseudocosts.bump_conflict(col, 1.0);
                    }
                }
                if let SideProbeOutcome::Closed { learned_columns } = &res.up
                    && !learned_columns.is_empty()
                {
                    pseudocosts.step_conflict_decay();
                    for &col in learned_columns {
                        pseudocosts.bump_conflict(col, 1.0);
                    }
                }

                if d_closed && u_closed {
                    pseudocosts.record_closure(cand.column);
                    return (Some(BranchChoice::Prune), Some(*cand));
                }
                if d_closed {
                    pseudocosts.record_closure(cand.column);
                    pseudocosts.record_inference(cand.column, 1.0);
                    if let Some(next_lo) = cand.below.checked_add(1) {
                        fixes.push(BoundFix {
                            column: cand.column,
                            side: domain::Side::Lower,
                            value: next_lo,
                        });
                    }
                    continue;
                }
                if u_closed {
                    pseudocosts.record_closure(cand.column);
                    pseudocosts.record_inference(cand.column, 1.0);
                    fixes.push(BoundFix {
                        column: cand.column,
                        side: domain::Side::Upper,
                        value: cand.below,
                    });
                    continue;
                }

                let gain_down = match &res.down {
                    SideProbeOutcome::Solved { objective, .. } => {
                        let g = (*objective - parent_obj).max(0.0);
                        pseudocosts.observe(cand.column, BranchDirection::Down, cand.dist_down, g);
                        g
                    }
                    _ => pseudocosts.estimate(cand.column, BranchDirection::Down, cand.dist_down),
                };
                let gain_up = match &res.up {
                    SideProbeOutcome::Solved { objective, .. } => {
                        let g = (*objective - parent_obj).max(0.0);
                        pseudocosts.observe(cand.column, BranchDirection::Up, cand.dist_up, g);
                        g
                    }
                    _ => pseudocosts.estimate(cand.column, BranchDirection::Up, cand.dist_up),
                };

                let probed_score = PseudocostTable::product_score(gain_down, gain_up);
                let db = res.down.exact_bound();
                let ub = res.up.exact_bound();
                update_best(&mut best, *cand, probed_score, db, ub);
            } else {
                update_best(&mut best, *cand, *est_score, None, None);
            }
        }

        if !fixes.is_empty() {
            return (Some(BranchChoice::Fix(fixes)), None);
        }

        (
            best.map(
                |(candidate, _, down_bound, up_bound)| BranchChoice::Branch {
                    candidate,
                    down_bound,
                    up_bound,
                },
            ),
            None,
        )
    }

    /// Runs sequential reliability + strong-branching selection on `lp` bounded by `req.budget`
    /// and `req.cfg.probe_budget`, returning the winning [`BranchChoice`].
    pub fn select_branch(
        &self,
        lp: &mut lp_node::NodeLp,
        candidates: &[BranchCandidate],
        req: &BranchRequest<'_>,
        pseudocosts: &mut PseudocostTable,
        clock: &mut clock::WorkClock,
    ) -> Option<BranchChoice> {
        self.select_branch_counted(lp, candidates, req, pseudocosts, clock)
            .0
    }

    /// Runs sequential reliability + strong-branching selection and returns `(choice, probes_done)`.
    pub(crate) fn select_branch_counted(
        &self,
        lp: &mut lp_node::NodeLp,
        candidates: &[BranchCandidate],
        req: &BranchRequest<'_>,
        pseudocosts: &mut PseudocostTable,
        clock: &mut clock::WorkClock,
    ) -> (Option<BranchChoice>, u64) {
        let (choice, _, probes) =
            self.select_branch_counted_with_witness(lp, candidates, req, pseudocosts, clock);

        (choice, probes)
    }

    /// Runs sequential reliability + strong-branching selection, returning `(choice, pruned_cand, probes_done)`.
    pub(crate) fn select_branch_counted_with_witness(
        &self,
        lp: &mut lp_node::NodeLp,
        candidates: &[BranchCandidate],
        req: &BranchRequest<'_>,
        pseudocosts: &mut PseudocostTable,
        clock: &mut clock::WorkClock,
    ) -> (Option<BranchChoice>, Option<BranchCandidate>, u64) {
        let ordered = self.order_candidates(candidates, pseudocosts, req.cfg.hybrid);
        if ordered.is_empty() {
            return (None, None, 0);
        }
        if ordered.len() == 1 || req.budget.lookahead == 0 || req.budget.max_probes == 0 {
            let Some((cand, _)) = ordered.first().copied() else {
                return (None, None, 0);
            };
            return (
                Some(BranchChoice::Branch {
                    candidate: cand,
                    down_bound: None,
                    up_bound: None,
                }),
                None,
                0,
            );
        }

        if let Some(snap) = req.parent_basis {
            let _ = lp.load_basis(snap);
        }
        let mut frame = clock.push_frame(req.cfg.probing.budget.work.get());
        let mut results: Vec<ProbeBatchResult> = Vec::new();
        let mut fails = 0_u32;
        let mut probes_done = 0_u32;
        let mut best_score = -1.0_f64;
        let mut reload_needed = false;

        for &(cand, _) in &ordered {
            if frame.is_expired()
                || fails >= req.budget.lookahead
                || probes_done >= req.budget.max_probes
                || req
                    .cancel
                    .is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire))
            {
                break;
            }
            if pseudocosts.is_reliable(cand.column, req.cfg.reliability.get()) {
                continue;
            }
            let (res, next_reload) =
                self.probe_candidate_warm(lp, cand, req, frame.clock_mut(), reload_needed);
            reload_needed = next_reload;
            probes_done = probes_done.saturating_add(1);

            let both_closed = res.down.is_closed() && res.up.is_closed();
            let one_closed = res.down.is_closed() || res.up.is_closed();
            if both_closed {
                results.push(res);
                break;
            }
            if !one_closed {
                let gd = match &res.down {
                    SideProbeOutcome::Solved { objective, .. } => {
                        (*objective - req.parent_obj).max(0.0)
                    }
                    _ => pseudocosts.estimate(cand.column, BranchDirection::Down, cand.dist_down),
                };
                let gu = match &res.up {
                    SideProbeOutcome::Solved { objective, .. } => {
                        (*objective - req.parent_obj).max(0.0)
                    }
                    _ => pseudocosts.estimate(cand.column, BranchDirection::Up, cand.dist_up),
                };
                let sc = PseudocostTable::product_score(gd, gu);
                if sc > best_score {
                    best_score = sc;
                    fails = 0;
                } else {
                    fails = fails.saturating_add(1);
                }
            }
            results.push(res);
        }
        let _elapsed = frame.finish();

        let (choice, witness) =
            self.reduce_probe_results_with_witness(&ordered, &results, req.parent_obj, pseudocosts);

        (choice, witness, u64::from(probes_done))
    }

    fn probe_side_with_reload(
        &self,
        lp: &mut lp_node::NodeLp,
        candidate: BranchCandidate,
        dir: BranchDirection,
        req_ctx: &BranchRequest<'_>,
        clock: &mut clock::WorkClock,
        reload_basis: bool,
    ) -> (SideProbeOutcome, bool) {
        let mark = lp.mark();
        let tighten_res = match dir {
            BranchDirection::Down => {
                lp.tighten(candidate.column, domain::Side::Upper, candidate.below)
            }
            BranchDirection::Up => match candidate.below.checked_add(1) {
                Some(v) => lp.tighten(candidate.column, domain::Side::Lower, v),
                None => {
                    return (
                        SideProbeOutcome::Unfinished { exact_bound: None },
                        reload_basis,
                    );
                }
            },
        };
        match tighten_res {
            Ok(solver::Tightened::Empty) => {
                let _ = lp.undo(mark);
                return (
                    SideProbeOutcome::Closed {
                        learned_columns: Vec::new(),
                    },
                    reload_basis,
                );
            }
            Err(_) => {
                let _ = lp.undo(mark);
                return (SideProbeOutcome::Unfinished { exact_bound: None }, true);
            }
            Ok(_) => {}
        }

        if reload_basis && let Some(snap) = req_ctx.parent_basis {
            let _ = lp.load_basis(snap);
        }

        let mut req = lp_node::NodeSolveRequest::default();
        req.pivot_limit = solver::PivotLimit::new(req_ctx.budget.probe_pivots);
        req.cutoff = req_ctx.cutoff;
        req.bound_policy = lp_node::BoundEvaluationPolicy::OnDemand;

        let problem_arc = std::sync::Arc::clone(lp.problem());
        let (outcome, next_reload) = match lp.solve_with_cancel(req, clock, req_ctx.cancel) {
            Ok(out) => match out {
                lp_node::NodeOutcome::Optimal {
                    objective_approx,
                    safe_bound,
                    ..
                } => (
                    SideProbeOutcome::Solved {
                        objective: objective_approx,
                        exact_bound: safe_bound,
                    },
                    false,
                ),
                lp_node::NodeOutcome::Infeasible { farkas } => {
                    let learned_columns = conflict::ConflictAnalyzer::analyze_farkas(
                        &farkas,
                        &problem_arc,
                        req_ctx.active_level,
                        req_ctx.lineage,
                        128,
                    )
                    .map_or_else(Vec::new, |(_, cols)| cols);
                    (SideProbeOutcome::Closed { learned_columns }, false)
                }
                lp_node::NodeOutcome::Cutoff { .. } => (
                    SideProbeOutcome::Closed {
                        learned_columns: Vec::new(),
                    },
                    false,
                ),
                lp_node::NodeOutcome::Unsolved {
                    cause, safe_bound, ..
                } => (
                    SideProbeOutcome::Unfinished {
                        exact_bound: safe_bound,
                    },
                    cause == lp_node::NodeUnsolvedCause::Numerical,
                ),
                _ => (SideProbeOutcome::Unfinished { exact_bound: None }, true),
            },
            Err(_) => (SideProbeOutcome::Unfinished { exact_bound: None }, true),
        };

        let _ = lp.undo(mark);

        (outcome, next_reload)
    }

    fn find_violated_indicator(
        &self,
        problem: &problem::MipProblem,
        iterate: &lp_node::view::NodeIterate<'_>,
        trail: &conflict::DomainTrail,
    ) -> Option<BranchCandidate> {
        for ind in problem.indicators().records() {
            let lit = ind.literal();
            let Some(bounds) = trail.bounds(lit) else {
                continue;
            };
            if bounds.is_fixed() {
                continue;
            }
            let lit_val = iterate.col_value(lit).unwrap_or(0.0);
            let forced_val = iterate.col_value(ind.forced()).unwrap_or(0.0);
            if lit_val >= 1.0 - node::INTEGRALITY_EPS && forced_val > node::INTEGRALITY_EPS {
                return BranchCandidate::from_lp(lit, bounds, lit_val);
            }
        }

        None
    }

    fn class_fractional(
        &self,
        problem: &problem::MipProblem,
        iterate: &lp_node::view::NodeIterate<'_>,
        trail: &conflict::DomainTrail,
        class: priority::Class,
    ) -> Vec<BranchCandidate> {
        let mut out = Vec::new();
        for (col_id, col_def) in problem.columns().iter() {
            if col_def.integrality() != column::Integrality::Integer {
                continue;
            }
            if problem.priorities().class(col_id) != Some(class) {
                continue;
            }
            if let Some(cand) = fractional_candidate_for(col_id, iterate, trail) {
                out.push(cand);
            }
        }

        out
    }

    fn unclassed_fractional(
        &self,
        problem: &problem::MipProblem,
        iterate: &lp_node::view::NodeIterate<'_>,
        trail: &conflict::DomainTrail,
    ) -> Vec<BranchCandidate> {
        let mut out = Vec::new();
        for (col_id, col_def) in problem.columns().iter() {
            if col_def.integrality() != column::Integrality::Integer {
                continue;
            }
            if let Some(cand) = fractional_candidate_for(col_id, iterate, trail) {
                out.push(cand);
            }
        }

        out
    }
}

fn fractional_candidate_for(
    col_id: column::Id,
    iterate: &lp_node::view::NodeIterate<'_>,
    trail: &conflict::DomainTrail,
) -> Option<BranchCandidate> {
    let bounds = trail.bounds(col_id)?;
    if bounds.is_fixed() {
        return None;
    }
    let val = iterate.col_value(col_id)?;
    let dev = (val - val.round()).abs();
    if dev <= node::INTEGRALITY_EPS {
        return None;
    }

    BranchCandidate::from_lp(col_id, bounds, val)
}

fn scale_nonzero(base: u32, ppm: u64) -> u32 {
    if base == 0 {
        return 0;
    }
    let scaled = (u64::from(base).saturating_mul(ppm) + (PPM_SCALE / 2)) / PPM_SCALE;

    u32::try_from(scaled.max(1)).unwrap_or(u32::MAX)
}

fn update_best(
    best: &mut Option<(
        BranchCandidate,
        f64,
        Option<number::Rational>,
        Option<number::Rational>,
    )>,
    cand: BranchCandidate,
    score: f64,
    down_bound: Option<number::Rational>,
    up_bound: Option<number::Rational>,
) {
    let replace = match best {
        None => true,
        Some((best_cand, best_score, _, _)) => match score.total_cmp(best_score) {
            Ordering::Greater => true,
            Ordering::Equal => cand.column < best_cand.column,
            Ordering::Less => false,
        },
    };
    if replace {
        *best = Some((cand, score, down_bound, up_bound));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_core::space::node as space_node;
    use milp_lp::{basis, node as lp_node, solver};

    use crate::config;
    use crate::config::types;
    use crate::node::{branch, conflict};

    #[test]
    fn pseudocost_hybrid_scoring_and_canonical_tie_break() {
        let mut pc = branch::PseudocostTable::new(3);
        let c0 = column::Id::new(0);
        let c1 = column::Id::new(1);

        // Both unobserved: conflict bump on c1 breaks tie strictly in favor of c1.
        pc.bump_conflict(c1, 2.0);
        let s0 = pc.hybrid_score(
            c0,
            1.0,
            1.0,
            0.5,
            0.5,
            types::HybridBranchMode::UnobservedOnly,
        );
        let s1 = pc.hybrid_score(
            c1,
            1.0,
            1.0,
            0.5,
            0.5,
            types::HybridBranchMode::UnobservedOnly,
        );
        assert!(s1 > s0);

        // Once both sides are observed, UnobservedOnly uses pure product score.
        pc.observe(c1, branch::BranchDirection::Down, 0.5, 2.0);
        pc.observe(c1, branch::BranchDirection::Up, 0.5, 2.0);
        assert!(!pc.is_reliable(c1, 4));
        let pure = pc.hybrid_score(
            c1,
            2.0,
            2.0,
            0.5,
            0.5,
            types::HybridBranchMode::UnobservedOnly,
        );
        assert!((pure - 4.0).abs() < 1e-12);
    }

    #[test]
    fn strong_branching_and_parallel_batch_selection_work_end_to_end() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b.add_column(column::Column::binary().unwrap()).unwrap();
        let z = b.add_column(column::Column::binary().unwrap()).unwrap();
        b.add_row(row::Row::at_most(
            vec![(x, 1), (y, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        b.add_row(row::Row::at_most(
            vec![(y, 1), (z, 1)],
            1,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
        b.add_row(row::Row::at_most(
            vec![(x, 1), (z, 1)],
            1,
            row::Origin::Model(row::Tag::new(2)),
        ))
        .unwrap();
        let obj = b.objective(vec![(x, -1), (y, -1), (z, -1)]).unwrap();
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

        let mut nlp =
            lp_node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let out = nlp
            .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        let obj_approx = match out {
            lp_node::NodeOutcome::Optimal {
                objective_approx, ..
            } => objective_approx,
            other => panic!("expected root LP optimal, got {other:?}"),
        };
        let parent_basis = nlp.save_basis(basis::WeightRetention::Keep);
        let trail = conflict::DomainTrail::from_problem(&problem);
        let sched = branch::BranchScheduler::new();
        let cands = {
            let iter = nlp.iterate().unwrap();
            sched.collect_candidates(&problem, &iter, &trail)
        };
        assert!(!cands.is_empty());

        let cfg = config::BranchConfig::default();
        let mut pc = branch::PseudocostTable::new(3);
        let budget = sched.budget_for_depth(&cfg, 0, 0, 0, 16_384);
        let ordered = sched.order_candidates(&cands, &pc, cfg.hybrid);
        let batch = sched.prepare_probe_batch(&cfg, &ordered, &pc, 0, budget);
        assert_eq!(batch.len(), cands.len());

        let lineage = space_node::Lineage::default();
        let req = branch::BranchRequest::new(&cfg, obj_approx, level::Id::new(0), &lineage, budget)
            .with_parent_basis(Some(&parent_basis));
        let choice = sched.select_branch(&mut nlp, &cands, &req, &mut pc, &mut clk);
        assert!(choice.is_some());
    }
}
