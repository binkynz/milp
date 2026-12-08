//! Variable pseudocost tables, conflict activity decay, and deterministic delta merging.

use milp_core::clock;
use milp_core::model::{column, problem};

use crate::config::{self, types};
use crate::metrics;

pub(crate) const SCORE_FLOOR: f64 = 1e-6;
const HYBRID_SCORE_TIE_WEIGHT: f64 = 1e-6;
const CONFLICT_GROWTH: f64 = 1.05;
const RESCALE_LIMIT: f64 = 1e100;
const RESCALE_FACTOR: f64 = 1e-100;
const MAX_FRAC_DISTANCE: f64 = 0.5;
const AUX_SCORE_SCALE: f64 = 1e-13;
const ALWAYS_BASE_SCORE_THRESHOLD: f64 = 1e-11;
const UNOBS_CLOSURE_WEIGHT: f64 = 0.2;
const UNOBS_INFERENCE_WEIGHT: f64 = 0.1;
const UNOBS_FRAC_WEIGHT: f64 = 0.01;
const ALWAYS_CONFLICT_WEIGHT: f64 = 0.45;
const ALWAYS_CLOSURE_WEIGHT: f64 = 0.25;
const ALWAYS_INFERENCE_WEIGHT: f64 = 0.20;
const ALWAYS_FRAC_WEIGHT: f64 = 0.10;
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

/// Single worker pseudocost observation ready for deterministic epoch merging.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PseudocostObservation {
    /// Branched column identifier.
    pub column: column::Id,
    /// Branched child direction (`Down` or `Up`).
    pub direction: BranchDirection,
    /// Observed non-negative dual objective gain per unit bound change.
    pub per_unit_gain: f64,
}

impl PseudocostObservation {
    /// Creates a [`PseudocostObservation`].
    #[must_use]
    pub const fn new(column: column::Id, direction: BranchDirection, per_unit_gain: f64) -> Self {
        Self {
            column,
            direction,
            per_unit_gain,
        }
    }
}

/// Outcome of a strong-branching probing round used for cross-node zero-gain backoff.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SbRoundOutcome {
    /// At least one candidate closed a child branch or achieved non-trivial dual objective gain.
    Productive,
    /// No candidate closed a branch or achieved dual objective gain above tolerance.
    ZeroGain,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SbBackoffState {
    consecutive_zero_gain: u32,
    cooldown_until_node: u64,
}

/// Worker-local pseudocost and conflict/inference observation delta merged at epoch barriers.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PseudocostDelta {
    /// Logical worker emitting this delta.
    pub worker: Option<clock::WorkerId>,
    /// Per-column observations.
    pub observations: Vec<PseudocostObservation>,
    /// Conflict-activity bumps `(column, weight)`.
    pub conflict_bumps: Vec<(column::Id, f64)>,
    /// Columns whose child probe closed both or one side.
    pub closures: Vec<column::Id>,
    /// Inference activity bumps `(column, count)`.
    pub inferences: Vec<(column::Id, f64)>,
    /// Strong-branching round outcomes observed by this worker in processing order.
    pub sb_rounds: Vec<SbRoundOutcome>,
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

    /// Returns `true` when this delta contains no pseudocost, conflict, closure, inference, or SB round records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.observations.is_empty()
            && self.conflict_bumps.is_empty()
            && self.closures.is_empty()
            && self.inferences.is_empty()
            && self.sb_rounds.is_empty()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct ColumnScore {
    down: SideRecord,
    up: SideRecord,
    conflict: f64,
    inference: f64,
    closure_hits: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct GlobalScores {
    down: SideRecord,
    up: SideRecord,
    conflict_bump: f64,
    conflict_max: f64,
    inference_max: f64,
}

impl Default for GlobalScores {
    fn default() -> Self {
        Self {
            down: SideRecord::default(),
            up: SideRecord::default(),
            conflict_bump: 1.0,
            conflict_max: 0.0,
            inference_max: 0.0,
        }
    }
}

/// Per-column pseudocost, conflict activity, closure count, and inference score table.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct PseudocostTable {
    columns: Vec<ColumnScore>,
    global: GlobalScores,
    updates_since_restart: u64,
    sb_backoff: SbBackoffState,
}

impl PseudocostTable {
    /// Creates a zeroed [`PseudocostTable`] sized for `num_columns`.
    #[must_use]
    pub fn new(num_columns: usize) -> Self {
        Self {
            columns: vec![ColumnScore::default(); num_columns],
            global: GlobalScores::default(),
            updates_since_restart: 0,
            sb_backoff: SbBackoffState::default(),
        }
    }

    /// Returns the number of columns tracked.
    #[must_use]
    pub fn num_columns(&self) -> usize {
        self.columns.len()
    }

    /// Returns `true` when both `Down` and `Up` have at least `threshold` observations.
    #[must_use]
    pub fn is_reliable(&self, col: column::Id, threshold: u32) -> bool {
        self.columns
            .get(col.slot())
            .is_some_and(|c| c.down.count >= threshold && c.up.count >= threshold)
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
            return metrics::PPM_SCALE;
        }

        reliable.saturating_mul(metrics::PPM_SCALE) / total
    }

    /// Estimates objective gain for branching `col` in `dir` over fractional `distance`.
    #[must_use]
    pub fn estimate(&self, col: column::Id, dir: BranchDirection, distance: f64) -> f64 {
        if !distance.is_finite() || distance <= 0.0 {
            return 0.0;
        }
        let per_unit = match dir {
            BranchDirection::Down => self
                .columns
                .get(col.slot())
                .and_then(|r| r.down.mean())
                .or_else(|| self.global.down.mean())
                .unwrap_or(1.0),
            BranchDirection::Up => self
                .columns
                .get(col.slot())
                .and_then(|r| r.up.mean())
                .or_else(|| self.global.up.mean())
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
                if let Some(slot) = self.columns.get_mut(col.slot()) {
                    slot.down.observe(per_unit);
                }
                self.global.down.observe(per_unit);
            }
            BranchDirection::Up => {
                if let Some(slot) = self.columns.get_mut(col.slot()) {
                    slot.up.observe(per_unit);
                }
                self.global.up.observe(per_unit);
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
        let delta = self.global.conflict_bump * weight;
        if !delta.is_finite() {
            self.rescale_conflicts();
        }
        let delta = self.global.conflict_bump * weight;
        if let Some(slot) = self.columns.get_mut(col.slot()) {
            let next = slot.conflict + delta;
            if !next.is_finite() || next >= RESCALE_LIMIT {
                slot.conflict = next;
                self.rescale_conflicts();
            } else {
                slot.conflict = next;
                if next > self.global.conflict_max {
                    self.global.conflict_max = next;
                }
            }
            self.updates_since_restart = self.updates_since_restart.saturating_add(1);
        }
    }

    /// Advances VSIDS conflict decay (`conflict_bump *= 1.05`).
    pub fn step_conflict_decay(&mut self) {
        let next = self.global.conflict_bump * CONFLICT_GROWTH;
        if !next.is_finite() || next >= RESCALE_LIMIT {
            self.rescale_conflicts();
        } else {
            self.global.conflict_bump = next;
        }
    }

    /// Increments strong-branching closure counter for `col`.
    pub fn record_closure(&mut self, col: column::Id) {
        if let Some(slot) = self.columns.get_mut(col.slot()) {
            slot.closure_hits = slot.closure_hits.saturating_add(1);
            self.updates_since_restart = self.updates_since_restart.saturating_add(1);
        }
    }

    /// Accumulates inference score for `col`.
    pub fn record_inference(&mut self, col: column::Id, count: f64) {
        if !(count > 0.0 && count.is_finite()) {
            return;
        }
        let Some(current) = self.columns.get(col.slot()).map(|c| c.inference) else {
            return;
        };
        let next = current + count;
        if !next.is_finite() || next >= RESCALE_LIMIT {
            for col_score in &mut self.columns {
                col_score.inference *= RESCALE_FACTOR;
            }
            self.global.inference_max *= RESCALE_FACTOR;
        }
        if let Some(slot) = self.columns.get_mut(col.slot()) {
            let updated = slot.inference + count;
            if updated.is_finite() {
                slot.inference = updated;
                if updated > self.global.inference_max {
                    self.global.inference_max = updated;
                }
            }
        }
    }

    /// Resets `updates_since_restart` and cross-node SB backoff state after a search-tree restart.
    pub fn clear_restart_updates(&mut self) {
        self.updates_since_restart = 0;
        self.sb_backoff = SbBackoffState::default();
    }

    /// Returns the consecutive strong-branching rounds with zero dual gain.
    #[must_use]
    pub const fn sb_zero_gain_streak(&self) -> u32 {
        self.sb_backoff.consecutive_zero_gain
    }

    /// Returns the processed-node watermark until which strong branching stays in cooldown.
    #[must_use]
    pub const fn cooldown_until_node(&self) -> u64 {
        self.sb_backoff.cooldown_until_node
    }

    /// Returns `true` when cross-node zero-gain cooldown suppresses strong branching at `nodes_processed`.
    #[must_use]
    pub const fn is_sb_in_cooldown(&self, nodes_processed: u64) -> bool {
        nodes_processed < self.sb_backoff.cooldown_until_node
    }

    /// Records a strong-branching round outcome and updates exponential zero-gain cooldown.
    pub fn record_sb_round(
        &mut self,
        outcome: SbRoundOutcome,
        nodes_processed: u64,
        cfg: &config::StrongBranchBackoffConfig,
    ) {
        if cfg.enabled.is_off() {
            self.sb_backoff = SbBackoffState::default();
            return;
        }

        match outcome {
            SbRoundOutcome::Productive => {
                self.sb_backoff = SbBackoffState::default();
            }
            SbRoundOutcome::ZeroGain => {
                let streak = self.sb_backoff.consecutive_zero_gain.saturating_add(1);
                self.sb_backoff.consecutive_zero_gain = streak;
                let trigger = cfg.trigger_rounds.get();
                let base = cfg.base_cooldown_nodes.get();
                if trigger > 0 && base > 0 && streak >= trigger {
                    let shift = streak
                        .saturating_sub(trigger)
                        .min(cfg.max_backoff_shift.get());
                    let duration = base.checked_shl(shift).unwrap_or(u64::MAX);
                    let until = nodes_processed.saturating_add(duration);
                    self.sb_backoff.cooldown_until_node =
                        self.sb_backoff.cooldown_until_node.max(until);
                }
            }
        }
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
        let frac = dist_down.min(dist_up).clamp(SCORE_FLOOR, MAX_FRAC_DISTANCE);
        let conflict = self.conflict_norm(col);
        let entry = self.columns.get(col.slot());
        let closure = f64::from(entry.map_or(0, |c| c.closure_hits));
        let closure_bonus = closure / (1.0 + closure);
        let inference = self.inference_norm(col);

        match mode {
            types::HybridBranchMode::UnobservedOnly => {
                let d_cnt = entry.map_or(0, |c| c.down.count);
                let u_cnt = entry.map_or(0, |c| c.up.count);
                if d_cnt > 0 && u_cnt > 0 {
                    base
                } else {
                    let factor = 1.0
                        + HYBRID_SCORE_TIE_WEIGHT * conflict
                        + HYBRID_SCORE_TIE_WEIGHT * closure_bonus;
                    let aux = AUX_SCORE_SCALE
                        * (conflict
                            + UNOBS_CLOSURE_WEIGHT * closure_bonus
                            + UNOBS_INFERENCE_WEIGHT * inference
                            + UNOBS_FRAC_WEIGHT * frac);
                    base * factor + aux
                }
            }
            types::HybridBranchMode::Always => {
                if base > ALWAYS_BASE_SCORE_THRESHOLD {
                    base
                } else {
                    base + AUX_SCORE_SCALE
                        * (ALWAYS_CONFLICT_WEIGHT * conflict
                            + ALWAYS_CLOSURE_WEIGHT * closure_bonus
                            + ALWAYS_INFERENCE_WEIGHT * inference
                            + ALWAYS_FRAC_WEIGHT * frac)
                }
            }
        }
    }

    /// Deterministically merges a slice of worker [`PseudocostDelta`]s sorted by [`clock::WorkerId`].
    pub fn merge_deltas(&mut self, deltas: &[PseudocostDelta]) {
        self.merge_deltas_inner(deltas, None);
    }

    /// Deterministically merges worker deltas and applies strong-branching round backoff outcomes.
    pub fn merge_deltas_with_backoff(
        &mut self,
        deltas: &[PseudocostDelta],
        nodes_processed: u64,
        cfg: &config::StrongBranchBackoffConfig,
    ) {
        self.merge_deltas_inner(deltas, Some((nodes_processed, cfg)));
    }

    fn merge_deltas_inner(
        &mut self,
        deltas: &[PseudocostDelta],
        backoff: Option<(u64, &config::StrongBranchBackoffConfig)>,
    ) {
        let mut sorted: Vec<&PseudocostDelta> = deltas.iter().collect();
        sorted.sort_by_key(|d| d.worker);

        for delta in sorted {
            for &obs in &delta.observations {
                self.observe_per_unit(obs.column, obs.direction, obs.per_unit_gain);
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
            if let Some((nodes_processed, cfg)) = backoff {
                for &outcome in &delta.sb_rounds {
                    self.record_sb_round(outcome, nodes_processed, cfg);
                }
            }
        }
    }

    fn conflict_norm(&self, col: column::Id) -> f64 {
        if self.global.conflict_max <= 0.0 || !self.global.conflict_max.is_finite() {
            return 0.0;
        }
        let val = self.columns.get(col.slot()).map_or(0.0, |c| c.conflict);

        (val / self.global.conflict_max).clamp(0.0, 1.0)
    }

    fn inference_norm(&self, col: column::Id) -> f64 {
        if self.global.inference_max <= 0.0 || !self.global.inference_max.is_finite() {
            return 0.0;
        }
        let val = self.columns.get(col.slot()).map_or(0.0, |c| c.inference);

        (val / self.global.inference_max).clamp(0.0, 1.0)
    }

    fn rescale_conflicts(&mut self) {
        for slot in &mut self.columns {
            slot.conflict *= RESCALE_FACTOR;
        }
        self.global.conflict_bump *= RESCALE_FACTOR;
        if self.global.conflict_bump <= 0.0 || !self.global.conflict_bump.is_finite() {
            self.global.conflict_bump = 1.0;
        }
        self.global.conflict_max *= RESCALE_FACTOR;
    }
}
