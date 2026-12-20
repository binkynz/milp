//! Pseudocost scoring, worker-local update accumulation, deterministic directional selection,
//! normalized conflict/inference/closure steering, and strong-branching gain helpers layered over
//! [`crate::branch::PseudocostTable`].

use milp_core::problem::column;
use milp_model::policy;

use crate::branch;

/// Minimum per-arm gain floor used in product scoring (`d.max(1e-6) * u.max(1e-6)`).
pub(crate) const SCORE_FLOOR: f64 = 1e-6;
pub(crate) const EFFECTIVE_SAMPLE_CAP: u32 = 32;
pub(crate) const GLOBAL_FALLBACK_FLOOR: f64 = 1e-4;
pub(crate) const MAX_FINITE_UNIT_GAIN: f64 = 1e12;
const MAX_FINITE_UNIT_GAIN_PPM: u64 = 1_000_000_000_000_u64.saturating_mul(1_000_000);
const MIN_FRAC_DENOM: f64 = 1e-9;
const PPM_SCALE: f64 = 1_000_000.0;
const NANO_SCALE: f64 = 1_000_000_000.0;
const CONFLICT_GROWTH: f64 = 1.05;
const RESCALE_LIMIT: f64 = 1e100;
const RESCALE_FACTOR: f64 = 1e-100;
const MAX_FRAC_DISTANCE: f64 = 0.5;
const AUX_REL_SCALE: f64 = 1e-6;
const AUX_SCORE_SCALE: f64 = 1e-13;
const CLOSURE_TIE_WEIGHT: f64 = 0.2;
const FRAC_TIE_WEIGHT: f64 = 0.01;

/// Single observed unit pseudocost sample emitted from an LP branch solve or strong probe.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PseudocostObservation {
    /// Target branching column.
    pub col: column::Id,
    /// Branching arm direction observed.
    pub dir: branch::BranchDirection,
    /// Unit dual gain scaled in parts-per-million (`>= 0`).
    pub unit_gain_ppm: u64,
    /// Deterministic sub-ticks invested observing this arm.
    pub probe_work_sub_ticks: u64,
}

/// Accumulated floating-point pseudocost observations for one branching direction.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SideRecord {
    /// Sum of observed normalized per-unit objective gains.
    pub sum: f64,
    /// Number of finite non-negative observations recorded.
    pub count: u32,
}

impl SideRecord {
    /// Records one finite non-negative unit gain `per_unit` with exponential forgetting.
    pub fn observe(&mut self, per_unit: f64) {
        if !per_unit.is_finite() || per_unit < 0.0 {
            return;
        }
        let sanitized = per_unit.min(MAX_FINITE_UNIT_GAIN);
        let cap = EFFECTIVE_SAMPLE_CAP;
        if self.count < cap {
            let next = self.sum + sanitized;
            if next.is_finite() {
                self.sum = next;
                self.count = self.count.saturating_add(1);
            }
            return;
        }
        let old_mean = self.sum / f64::from(self.count.max(1));
        let next = old_mean * f64::from(cap.saturating_sub(1)) + sanitized;
        if next.is_finite() {
            self.sum = next;
            self.count = cap;
        }
    }

    fn scaled_sum_nano(self) -> u128 {
        if self.count == 0 || !self.sum.is_finite() || self.sum <= 0.0 {
            return 0;
        }
        let scaled = (self.sum * NANO_SCALE).round();
        if !scaled.is_finite() || scaled <= 0.0 || scaled >= (u128::MAX / 2) as f64 {
            return 0;
        }

        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "scaled is checked finite, non-negative, and strictly below u128::MAX / 2"
        )]
        {
            scaled as u128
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

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SteeringColumn {
    down: SideRecord,
    up: SideRecord,
    conflict: f64,
    inference: f64,
    closure_hits: u32,
    branch_inferences: [SideRecord; 2],
}

const fn direction_index(dir: branch::BranchDirection) -> usize {
    match dir {
        branch::BranchDirection::Down => 0,
        branch::BranchDirection::Up => 1,
    }
}

/// Epoch-local steering updates (full-precision pseudocost gains, VSIDS conflict bumps,
/// propagation inferences, and strong-branching closures) merged deterministically at barriers.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SteeringDelta {
    /// Full-precision per-unit objective gain observations.
    pub observations: Vec<(column::Id, branch::BranchDirection, f64)>,
    /// Conflict activity increments `(col, weight)`.
    pub conflict_bumps: Vec<(column::Id, f64)>,
    /// Inference activity increments `(col, count)`.
    pub inference_bumps: Vec<(column::Id, f64)>,
    /// Columns whose strong-branching probe fathomed one or both arms.
    pub closures: Vec<column::Id>,
    /// Propagated fixings observed after one branching decision `(col, dir, count)`.
    pub branch_inferences: Vec<(column::Id, branch::BranchDirection, f64)>,
}

impl SteeringDelta {
    /// Creates an empty steering delta.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when no steering updates have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.observations.is_empty()
            && self.conflict_bumps.is_empty()
            && self.inference_bumps.is_empty()
            && self.closures.is_empty()
            && self.branch_inferences.is_empty()
    }
}

/// Normalized conflict VSIDS, inference, closure-hit, and full-precision pseudocost table.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct SteeringTable {
    columns: Vec<Option<SteeringColumn>>,
    global_down_nano: u128,
    global_up_nano: u128,
    global_down_obs: u32,
    global_up_obs: u32,
    global_branch_inferences: [SideRecord; 2],
    conflict_bump: f64,
    conflict_max: f64,
    inference_max: f64,
}

impl Default for SteeringTable {
    fn default() -> Self {
        Self {
            columns: Vec::new(),
            global_down_nano: 0,
            global_up_nano: 0,
            global_down_obs: 0,
            global_up_obs: 0,
            global_branch_inferences: [SideRecord::default(); 2],
            conflict_bump: 1.0,
            conflict_max: 0.0,
            inference_max: 0.0,
        }
    }
}

fn ensure_steering_slot(
    columns: &mut Vec<Option<SteeringColumn>>,
    col: column::Id,
) -> Option<&mut SteeringColumn> {
    let idx = col.slot();
    if idx >= columns.len() {
        columns.resize(idx.checked_add(1)?, None);
    }
    Some(columns.get_mut(idx)?.get_or_insert_with(Default::default))
}

impl SteeringTable {
    /// Creates an empty [`SteeringTable`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a pre-normalized per-unit gain observation in full `f64` precision.
    ///
    /// Maintains global directional totals as the exact column-delta aggregate of per-column
    /// capped EMAs so barrier sync order across distinct columns is strictly commutative.
    pub fn observe_per_unit(
        &mut self,
        col: column::Id,
        dir: branch::BranchDirection,
        per_unit: f64,
    ) {
        if !per_unit.is_finite() || per_unit < 0.0 {
            return;
        }
        let Some(slot) = ensure_steering_slot(&mut self.columns, col) else {
            return;
        };
        match dir {
            branch::BranchDirection::Down => {
                let old_nano = slot.down.scaled_sum_nano();
                let old_obs = slot.down.count;
                slot.down.observe(per_unit);
                self.global_down_nano = self
                    .global_down_nano
                    .saturating_sub(old_nano)
                    .saturating_add(slot.down.scaled_sum_nano());
                self.global_down_obs = self
                    .global_down_obs
                    .saturating_sub(old_obs)
                    .saturating_add(slot.down.count);
            }
            branch::BranchDirection::Up => {
                let old_nano = slot.up.scaled_sum_nano();
                let old_obs = slot.up.count;
                slot.up.observe(per_unit);
                self.global_up_nano = self
                    .global_up_nano
                    .saturating_sub(old_nano)
                    .saturating_add(slot.up.scaled_sum_nano());
                self.global_up_obs = self
                    .global_up_obs
                    .saturating_sub(old_obs)
                    .saturating_add(slot.up.count);
            }
        }
    }

    /// Bumps conflict activity score for `col` by `conflict_bump * weight`.
    pub fn bump_conflict(&mut self, col: column::Id, weight: f64) {
        if !(weight > 0.0 && weight.is_finite()) {
            return;
        }
        let delta = if (self.conflict_bump * weight).is_finite() {
            self.conflict_bump * weight
        } else {
            self.rescale_conflicts();
            self.conflict_bump * weight
        };
        let Some(slot) = ensure_steering_slot(&mut self.columns, col) else {
            return;
        };
        let next = slot.conflict + delta;
        slot.conflict = next;
        if !next.is_finite() || next >= RESCALE_LIMIT {
            self.rescale_conflicts();
        } else if next > self.conflict_max {
            self.conflict_max = next;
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
        if let Some(slot) = ensure_steering_slot(&mut self.columns, col) {
            slot.closure_hits = slot.closure_hits.saturating_add(1);
        }
    }

    /// Accumulates inference activity score for `col`.
    pub fn record_inference(&mut self, col: column::Id, count: f64) {
        if !(count > 0.0 && count.is_finite()) {
            return;
        }
        let Some(slot) = ensure_steering_slot(&mut self.columns, col) else {
            return;
        };
        let next = slot.inference + count;
        if next.is_finite() && next < RESCALE_LIMIT {
            slot.inference = next;
            self.inference_max = self.inference_max.max(next);
            return;
        }
        for entry in self.columns.iter_mut().flatten() {
            entry.inference *= RESCALE_FACTOR;
        }
        self.inference_max *= RESCALE_FACTOR;
        if let Some(slot) = ensure_steering_slot(&mut self.columns, col)
            && (slot.inference + count).is_finite()
        {
            slot.inference += count;
            self.inference_max = self.inference_max.max(slot.inference);
        }
    }

    /// Records `count` fixings propagated right after branching `col` in direction `dir`
    /// (inference history: Achterberg, Koch, Martin (2005). Branching rules revisited.
    /// Operations Research Letters 33(1)).
    pub fn observe_branch_inferences(
        &mut self,
        col: column::Id,
        dir: branch::BranchDirection,
        count: f64,
    ) {
        let side = direction_index(dir);
        if let Some(slot) = ensure_steering_slot(&mut self.columns, col)
            && let Some(rec) = slot.branch_inferences.get_mut(side)
        {
            rec.observe(count);
        }
        if let Some(rec) = self.global_branch_inferences.get_mut(side) {
            rec.observe(count);
        }
    }

    /// Returns the direction whose branchings propagated more fixings on average for `col`, from
    /// its own history once both directions are observed, else from the global history where an
    /// unobserved direction counts as zero and wins ties so it gets observed; `None` on a tie or
    /// without data.
    #[must_use]
    pub fn inference_preferred_direction(
        &self,
        col: column::Id,
    ) -> Option<branch::BranchDirection> {
        let [own_down, own_up] = self
            .column(col)
            .map_or([SideRecord::default(); 2], |c| c.branch_inferences);
        let [down, up] = if own_down.count > 0 && own_up.count > 0 {
            [own_down, own_up]
        } else {
            self.global_branch_inferences
        };
        match (down.count, up.count) {
            (0, 0) => None,
            (0, _) if up.mean().unwrap_or(0.0) <= 0.0 => Some(branch::BranchDirection::Down),
            (_, 0) if down.mean().unwrap_or(0.0) <= 0.0 => Some(branch::BranchDirection::Up),
            _ => match down
                .mean()
                .unwrap_or(0.0)
                .total_cmp(&up.mean().unwrap_or(0.0))
            {
                std::cmp::Ordering::Less => Some(branch::BranchDirection::Up),
                std::cmp::Ordering::Greater => Some(branch::BranchDirection::Down),
                std::cmp::Ordering::Equal => None,
            },
        }
    }

    /// Returns normalized conflict activity in `[0.0, 1.0]` for pre-fetched `col_rec`.
    #[inline]
    pub(crate) fn conflict_norm_of(&self, col_rec: Option<&SteeringColumn>) -> f64 {
        if self.conflict_max <= 0.0 || !self.conflict_max.is_finite() {
            return 0.0;
        }
        let val = col_rec.map_or(0.0, |c| c.conflict);

        (val / self.conflict_max).clamp(0.0, 1.0)
    }

    /// Returns normalized conflict activity in `[0.0, 1.0]` for `col`.
    #[must_use]
    pub fn conflict_norm(&self, col: column::Id) -> f64 {
        self.conflict_norm_of(self.column(col))
    }

    /// Returns normalized inference activity in `[0.0, 1.0]` for pre-fetched `col_rec`.
    #[inline]
    pub(crate) fn inference_norm_of(&self, col_rec: Option<&SteeringColumn>) -> f64 {
        if self.inference_max <= 0.0 || !self.inference_max.is_finite() {
            return 0.0;
        }
        let val = col_rec.map_or(0.0, |c| c.inference);

        (val / self.inference_max).clamp(0.0, 1.0)
    }

    /// Returns normalized inference activity in `[0.0, 1.0]` for `col`.
    #[must_use]
    pub fn inference_norm(&self, col: column::Id) -> f64 {
        self.inference_norm_of(self.column(col))
    }

    /// Returns `true` when any finite positive conflict bump has been recorded.
    #[must_use]
    pub fn has_conflicts(&self) -> bool {
        self.conflict_max > 0.0 && self.conflict_max.is_finite()
    }

    /// Returns `true` when any finite positive inference bump has been recorded.
    #[must_use]
    pub fn has_inferences(&self) -> bool {
        self.inference_max > 0.0 && self.inference_max.is_finite()
    }

    /// Returns pre-fetched [`SteeringColumn`] record for `col`, if present.
    #[inline]
    pub(crate) fn column(&self, col: column::Id) -> Option<&SteeringColumn> {
        self.columns.get(col.slot()).and_then(Option::as_ref)
    }

    /// Returns saturating strong-branching closure bonus for pre-fetched `col_rec`.
    #[inline]
    pub(crate) fn closure_bonus_of(col_rec: Option<&SteeringColumn>) -> f64 {
        let hits = f64::from(col_rec.map_or(0, |c| c.closure_hits));
        hits / (1.0 + hits)
    }

    /// Returns saturating strong-branching closure bonus `hits / (1.0 + hits)` in `[0.0, 1.0)`.
    #[must_use]
    pub fn closure_bonus(&self, col: column::Id) -> f64 {
        Self::closure_bonus_of(self.column(col))
    }

    /// Returns raw strong-branching closure counter for `col`.
    #[must_use]
    pub fn closure_hits(&self, col: column::Id) -> u32 {
        self.column(col).map_or(0, |c| c.closure_hits)
    }

    /// Returns `(mean, count)` for pre-fetched `col_rec` in `dir` when `count > 0`.
    #[inline]
    pub(crate) fn side_mean_of(
        col_rec: Option<&SteeringColumn>,
        dir: branch::BranchDirection,
    ) -> Option<(f64, u32)> {
        let entry = col_rec?;
        let rec = match dir {
            branch::BranchDirection::Down => entry.down,
            branch::BranchDirection::Up => entry.up,
        };

        rec.mean().map(|m| (m, rec.count))
    }

    /// Returns `(mean, count)` for `col` in `dir` when at least one observation was recorded.
    #[must_use]
    pub fn side_mean(&self, col: column::Id, dir: branch::BranchDirection) -> Option<(f64, u32)> {
        Self::side_mean_of(self.column(col), dir)
    }

    /// Returns global `(mean, count)` in `dir` across all columns.
    #[must_use]
    pub fn global_mean(&self, dir: branch::BranchDirection) -> Option<(f64, u32)> {
        let (nano_sum, count) = match dir {
            branch::BranchDirection::Down => (self.global_down_nano, self.global_down_obs),
            branch::BranchDirection::Up => (self.global_up_nano, self.global_up_obs),
        };
        if count == 0 {
            return None;
        }
        let val = (nano_sum as f64 / NANO_SCALE) / f64::from(count);
        val.is_finite().then_some((val, count))
    }

    /// Deterministically merges a worker [`SteeringDelta`] into `self` in canonical `(col, dir)` order.
    pub fn merge_delta(&mut self, delta: &SteeringDelta) {
        if !delta.observations.is_empty() {
            let mut sorted = delta.observations.clone();
            sorted.sort_by_key(|&(col, dir, _)| (col, matches!(dir, branch::BranchDirection::Up)));
            for (col, dir, per_unit) in sorted {
                self.observe_per_unit(col, dir, per_unit);
            }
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
        for &(col, cnt) in &delta.inference_bumps {
            self.record_inference(col, cnt);
        }
        for &(col, dir, cnt) in &delta.branch_inferences {
            self.observe_branch_inferences(col, dir, cnt);
        }
    }

    /// Applies carried [`PendingPseudocostUpdates`] conflict and inference bumps into `self`
    /// in the same canonical `(col, dir)` observation order as [`PendingPseudocostUpdates::flush_into`].
    pub fn apply_pending(&mut self, pending: &PendingPseudocostUpdates) {
        let mut sorted = pending.observations.clone();
        sorted.sort_by_key(|o| (o.col, matches!(o.dir, branch::BranchDirection::Up)));
        for obs in sorted {
            self.observe_per_unit(obs.col, obs.dir, (obs.unit_gain_ppm as f64) / PPM_SCALE);
        }
        if !pending.conflict_bumps.is_empty() {
            self.step_conflict_decay();
            for &(col, w) in &pending.conflict_bumps {
                self.bump_conflict(col, w);
            }
        }
        for &(col, cnt) in &pending.inference_bumps {
            if cnt > 0 {
                self.record_inference(col, cnt as f64);
            }
        }
    }

    fn rescale_conflicts(&mut self) {
        for slot in self.columns.iter_mut().flatten() {
            slot.conflict *= RESCALE_FACTOR;
        }
        self.conflict_bump *= RESCALE_FACTOR;
        if self.conflict_bump <= 0.0 || !self.conflict_bump.is_finite() {
            self.conflict_bump = 1.0;
        }
        self.conflict_max *= RESCALE_FACTOR;
    }
}

/// Worker-local buffer of pseudocost observations, conflict/inference bumps, and SB round
/// outcomes flushed cleanly at epoch barriers or applied immediately in single-worker runs.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PendingPseudocostUpdates {
    /// Observed directional gain samples.
    pub observations: Vec<PseudocostObservation>,
    /// Conflict activity increments per column.
    pub conflict_bumps: Vec<(column::Id, f64)>,
    /// Inference/propagation fixing increments per column.
    pub inference_bumps: Vec<(column::Id, u64)>,
    /// Completed strong-branching rounds (`ImprovedBoundOrCutoff` vs `ZeroGain`).
    pub sb_rounds: Vec<branch::SbRoundOutcome>,
    /// Number of node steps spent under active SB zero-gain cooldown to propagate to the table.
    pub cooldown_steps: u32,
}

impl PendingPseudocostUpdates {
    /// Creates an empty delta buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Merges another worker's buffered pseudocost updates into `self` preserving deterministic order.
    pub fn merge_from(&mut self, other: Self) {
        self.observations.extend(other.observations);
        self.conflict_bumps.extend(other.conflict_bumps);
        self.inference_bumps.extend(other.inference_bumps);
        self.sb_rounds.extend(other.sb_rounds);
        self.cooldown_steps = self.cooldown_steps.saturating_add(other.cooldown_steps);
    }

    /// Applies and drains all buffered updates into `table` in canonical column/event order.
    pub fn flush_into(
        &mut self,
        table: &mut branch::PseudocostTable,
        scoring: policy::BranchScoringPolicy,
        sb_backoff: policy::SbBackoffPolicy,
    ) {
        self.observations
            .sort_by_key(|o| (o.col, matches!(o.dir, branch::BranchDirection::Up)));
        for obs in self.observations.drain(..) {
            table.record_observation(
                obs.col,
                obs.dir,
                obs.unit_gain_ppm,
                obs.probe_work_sub_ticks,
                scoring,
            );
        }
        for _ in 0..self.cooldown_steps {
            table.step_node();
        }
        self.cooldown_steps = 0;
        for round in self.sb_rounds.drain(..) {
            table.note_sb_round_outcome(round, sb_backoff);
        }
        self.conflict_bumps.clear();
        self.inference_bumps.clear();
    }
}

pub(crate) fn update_capped_ppm_side(
    mean: &mut u64,
    sum: &mut u128,
    obs: &mut u32,
    unit_gain_ppm: u64,
) {
    let cap = EFFECTIVE_SAMPLE_CAP;
    let gain_ppm = unit_gain_ppm
        .min(MAX_FINITE_UNIT_GAIN_PPM)
        .min(u64::MAX / 4);
    if *obs < cap {
        *sum = sum.saturating_add(u128::from(gain_ppm));
        *obs = obs.saturating_add(1);
    } else {
        let obs_u = u128::from((*obs).max(1));
        let keep_prod = (*sum).saturating_mul(u128::from(cap.saturating_sub(1)));
        // Round toward `gain_ppm` so 1-PPM samples climb out of zero instead of stalling on floor div.
        let decayed = if u128::from(gain_ppm).saturating_mul(obs_u) > *sum {
            keep_prod.div_ceil(obs_u)
        } else {
            keep_prod / obs_u
        };
        *sum = decayed.saturating_add(u128::from(gain_ppm));
        *obs = cap;
    }
    *mean = u64::try_from(*sum / u128::from((*obs).max(1))).unwrap_or(u64::MAX);
}

pub(crate) fn merge_capped_ppm_side(
    mean: &mut u64,
    sum: &mut u128,
    obs: &mut u32,
    peer_sum: u128,
    peer_obs: u32,
) {
    if peer_obs == 0 {
        return;
    }
    let cap = EFFECTIVE_SAMPLE_CAP;
    let combined_sum = sum.saturating_add(peer_sum);
    let combined_obs = obs.saturating_add(peer_obs);
    if combined_obs <= cap {
        *sum = combined_sum;
        *obs = combined_obs;
    } else {
        *sum = combined_sum.saturating_mul(u128::from(cap)) / u128::from(combined_obs);
        *obs = cap;
    }
    *mean = u64::try_from(*sum / u128::from((*obs).max(1))).unwrap_or(u64::MAX);
}

impl branch::PseudocostTable {
    /// Returns the global directional fallback average in float units, floored at
    /// `GLOBAL_FALLBACK_FLOOR` (or `1.0` prior to any global observations).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn global_fallback_mean(&self, dir: branch::BranchDirection) -> f64 {
        let observed = match dir {
            branch::BranchDirection::Down => self.global_down_mean_ppm(),
            branch::BranchDirection::Up => self.global_up_mean_ppm(),
        };
        observed.map_or_else(
            || 1.0_f64.max(GLOBAL_FALLBACK_FLOOR),
            |p| ((p as f64) / PPM_SCALE).max(GLOBAL_FALLBACK_FLOOR),
        )
    }
}

/// Converts a parent-to-child objective gain `(child_obj - parent_obj).max(0)` and LP fractional
/// displacement into full-precision `f64` per-unit pseudocost gain, guarding against non-finite or
/// overflowed big-M values.
#[must_use]
pub fn compute_unit_gain_f64(
    lp_value: f64,
    parent_obj: f64,
    child_obj: f64,
    dir: branch::BranchDirection,
) -> f64 {
    if !child_obj.is_finite() || !parent_obj.is_finite() {
        return 0.0;
    }
    let raw_gain = (child_obj - parent_obj).max(0.0);
    if raw_gain <= 0.0 {
        return 0.0;
    }
    let frac = fractional_step(lp_value, dir).max(MIN_FRAC_DENOM);
    let unit = raw_gain / frac;
    let max_gain = MAX_FINITE_UNIT_GAIN;
    if unit.is_finite() && unit > 0.0 {
        unit.min(max_gain)
    } else {
        max_gain
    }
}

/// Converts a parent-to-child objective gain `(child_obj - parent_obj).max(0)` and LP fractional
/// displacement into parts-per-million unit pseudocost gain.
#[must_use]
pub fn compute_unit_gain_ppm(
    lp_value: f64,
    parent_obj: f64,
    child_obj: f64,
    dir: branch::BranchDirection,
) -> u64 {
    let unit = compute_unit_gain_f64(lp_value, parent_obj, child_obj, dir);

    float_to_clamped_ppm(unit)
}

/// Pre-resolved global `(down_prior, up_prior)` unit pseudocost priors using [`SteeringTable`]
/// first when populated and falling back to [`branch::PseudocostTable`] or `1.0`.
#[inline]
pub(crate) fn resolved_global_priors(
    table: &branch::PseudocostTable,
    steering: Option<&SteeringTable>,
) -> (f64, f64) {
    let floor = GLOBAL_FALLBACK_FLOOR;
    let global_down = steering
        .and_then(|st| st.global_mean(branch::BranchDirection::Down))
        .map(|(m, _)| m.max(floor))
        .or_else(|| {
            table
                .global_down_mean_ppm()
                .map(|p| ((p as f64) / PPM_SCALE).max(floor))
        })
        .unwrap_or_else(|| 1.0_f64.max(floor));
    let global_up = steering
        .and_then(|st| st.global_mean(branch::BranchDirection::Up))
        .map(|(m, _)| m.max(floor))
        .or_else(|| {
            table
                .global_up_mean_ppm()
                .map(|p| ((p as f64) / PPM_SCALE).max(floor))
        })
        .unwrap_or_else(|| 1.0_f64.max(floor));
    (global_down, global_up)
}

/// Estimates objective gain for branching in `dir` over `distance` from pre-fetched column entries
/// and global directional prior, matching [`estimate`] bit-for-bit.
#[inline]
pub(crate) fn estimate_with_entries(
    entry: Option<&branch::PseudocostEntry>,
    st_col: Option<&SteeringColumn>,
    global_prior: f64,
    dir: branch::BranchDirection,
    distance: f64,
) -> f64 {
    if !distance.is_finite() || distance <= 0.0 {
        return 0.0;
    }
    let per_unit = SteeringTable::side_mean_of(st_col, dir)
        .filter(|&(_, cnt)| cnt > 0)
        .map(|(m, _)| m)
        .or_else(|| match dir {
            branch::BranchDirection::Down => entry
                .filter(|e| e.down_obs > 0)
                .map(|e| (e.down_ema_ppm as f64) / PPM_SCALE),
            branch::BranchDirection::Up => entry
                .filter(|e| e.up_obs > 0)
                .map(|e| (e.up_ema_ppm as f64) / PPM_SCALE),
        })
        .unwrap_or(global_prior);

    (per_unit * distance).max(0.0)
}

/// Estimates objective gain for branching `col` in `dir` over `distance`, consulting
/// full-precision [`SteeringTable`] records first whenever `count > 0` and enforcing a positive
/// floor on global per-direction fallback averages.
#[must_use]
pub fn estimate(
    table: &branch::PseudocostTable,
    steering: Option<&SteeringTable>,
    col: column::Id,
    dir: branch::BranchDirection,
    distance: f64,
) -> f64 {
    if !distance.is_finite() || distance <= 0.0 {
        return 0.0;
    }
    let floor = GLOBAL_FALLBACK_FLOOR;
    let entry = table.entry(col);
    let st_col = steering.and_then(|st| st.column(col));
    let per_unit = SteeringTable::side_mean_of(st_col, dir)
        .filter(|&(_, cnt)| cnt > 0)
        .map(|(m, _)| m)
        .or_else(|| match dir {
            branch::BranchDirection::Down => entry
                .filter(|e| e.down_obs > 0)
                .map(|e| (e.down_ema_ppm as f64) / PPM_SCALE),
            branch::BranchDirection::Up => entry
                .filter(|e| e.up_obs > 0)
                .map(|e| (e.up_ema_ppm as f64) / PPM_SCALE),
        })
        .or_else(|| {
            steering
                .and_then(|st| st.global_mean(dir))
                .map(|(m, _)| m.max(floor))
        })
        .or_else(|| match dir {
            branch::BranchDirection::Down => table
                .global_down_mean_ppm()
                .map(|p| ((p as f64) / PPM_SCALE).max(floor)),
            branch::BranchDirection::Up => table
                .global_up_mean_ppm()
                .map(|p| ((p as f64) / PPM_SCALE).max(floor)),
        })
        .unwrap_or_else(|| 1.0_f64.max(floor));

    (per_unit * distance).max(0.0)
}

/// Computes full-precision `f64` branching score `d.max(1e-6) * u.max(1e-6)` plus additive
/// normalized auxiliary tie-breaking from conflict, closure, inference, and fractionality.
#[must_use]
pub fn score_candidate(
    cand: &branch::BranchCandidate,
    entry: Option<&branch::PseudocostEntry>,
    global_priors_ppm: (Option<u64>, Option<u64>),
    steering: Option<&SteeringTable>,
    scoring: &policy::BranchScoringPolicy,
) -> (f64, branch::BranchScoreOrigin) {
    let down_frac = fractional_step(cand.lp_value, branch::BranchDirection::Down);
    let up_frac = fractional_step(cand.lp_value, branch::BranchDirection::Up);
    let floor = GLOBAL_FALLBACK_FLOOR;

    let global_down = steering
        .and_then(|st| st.global_mean(branch::BranchDirection::Down))
        .filter(|&(_, cnt)| global_priors_ppm.0.is_none() || cnt > 0)
        .map(|(m, _)| m.max(floor))
        .or_else(|| {
            global_priors_ppm
                .0
                .map(|p| ((p as f64) / PPM_SCALE).max(floor))
        })
        .unwrap_or_else(|| 1.0_f64.max(floor));
    let global_up = steering
        .and_then(|st| st.global_mean(branch::BranchDirection::Up))
        .filter(|&(_, cnt)| global_priors_ppm.1.is_none() || cnt > 0)
        .map(|(m, _)| m.max(floor))
        .or_else(|| {
            global_priors_ppm
                .1
                .map(|p| ((p as f64) / PPM_SCALE).max(floor))
        })
        .unwrap_or_else(|| 1.0_f64.max(floor));

    let down_obs_mean = steering
        .and_then(|st| st.side_mean(cand.col, branch::BranchDirection::Down))
        .filter(|&(_, cnt)| cnt > 0)
        .map(|(m, _)| m)
        .or_else(|| {
            entry
                .filter(|e| e.down_obs > 0)
                .map(|e| (e.down_ema_ppm as f64) / PPM_SCALE)
        });
    let up_obs_mean = steering
        .and_then(|st| st.side_mean(cand.col, branch::BranchDirection::Up))
        .filter(|&(_, cnt)| cnt > 0)
        .map(|(m, _)| m)
        .or_else(|| {
            entry
                .filter(|e| e.up_obs > 0)
                .map(|e| (e.up_ema_ppm as f64) / PPM_SCALE)
        });

    let (down_psi, up_psi, origin) = match (down_obs_mean, up_obs_mean) {
        (Some(d), Some(u)) => (d, u, branch::BranchScoreOrigin::PseudocostEstimate),
        (Some(d), None) => (d, global_up, branch::BranchScoreOrigin::PseudocostEstimate),
        (None, Some(u)) => (
            global_down,
            u,
            branch::BranchScoreOrigin::PseudocostEstimate,
        ),
        (None, None) => (
            global_down,
            global_up,
            branch::BranchScoreOrigin::ConflictInferenceHybrid,
        ),
    };

    let d_gain = down_psi * down_frac;
    let u_gain = up_psi * up_frac;
    let total = score_from_gains(cand, d_gain, u_gain, steering, scoring);

    (total, origin)
}

/// Computes full-precision product score `d.max(1e-6) * u.max(1e-6)` plus additive normalized
/// auxiliary tie-break from explicit `(down_gain, up_gain)` estimates using a pre-fetched column
/// steering record when available.
#[inline]
pub(crate) fn score_from_gains_with_col(
    cand: &branch::BranchCandidate,
    down_gain: f64,
    up_gain: f64,
    steering: Option<(&SteeringTable, Option<&SteeringColumn>)>,
    scoring: &policy::BranchScoringPolicy,
) -> f64 {
    let d = if down_gain.is_finite() && down_gain > 0.0 {
        down_gain
    } else {
        0.0
    };
    let u = if up_gain.is_finite() && up_gain > 0.0 {
        up_gain
    } else {
        0.0
    };
    let base = d.max(SCORE_FLOOR) * u.max(SCORE_FLOOR);

    match scoring.mode {
        policy::HybridBranchMode::Pseudocost => base,
        policy::HybridBranchMode::ReliabilityConflictInference => {
            let cand_conflict = (cand.conflict_score_ppm as f64 / PPM_SCALE).clamp(0.0, 1.0);
            let conflict_norm = match steering {
                Some((st, col_rec)) if st.has_conflicts() => st.conflict_norm_of(col_rec),
                _ => cand_conflict,
            };
            let closure_bonus =
                steering.map_or(0.0, |(_, col_rec)| SteeringTable::closure_bonus_of(col_rec));
            let cand_infer = (cand.inference_gain_ppm as f64 / PPM_SCALE).clamp(0.0, 1.0);
            let inference_norm = match steering {
                Some((st, col_rec)) if st.has_inferences() => {
                    st.inference_norm_of(col_rec).max(cand_infer)
                }
                _ => cand_infer,
            };
            let frac = fractional_step(cand.lp_value, branch::BranchDirection::Down)
                .min(fractional_step(cand.lp_value, branch::BranchDirection::Up))
                .clamp(SCORE_FLOOR, MAX_FRAC_DISTANCE);

            let conflict_w = f64::from(scoring.conflict_weight_per_mille.get()) / 1_000.0;
            let inference_w = f64::from(scoring.inference_weight_per_mille.get()) / 1_000.0;
            let aux = conflict_w * conflict_norm
                + CLOSURE_TIE_WEIGHT * closure_bonus
                + inference_w * inference_norm
                + FRAC_TIE_WEIGHT * frac;

            base * (1.0 + AUX_REL_SCALE * aux) + AUX_SCORE_SCALE * aux
        }
        _ => base,
    }
}

/// Computes full-precision product score `d.max(1e-6) * u.max(1e-6)` plus additive normalized
/// auxiliary tie-break from explicit `(down_gain, up_gain)` estimates.
#[must_use]
pub fn score_from_gains(
    cand: &branch::BranchCandidate,
    down_gain: f64,
    up_gain: f64,
    steering: Option<&SteeringTable>,
    scoring: &policy::BranchScoringPolicy,
) -> f64 {
    let steering_with_col = steering.map(|st| (st, st.column(cand.col)));

    score_from_gains_with_col(cand, down_gain, up_gain, steering_with_col, scoring)
}

/// Computes canonical product score in parts-per-million using observed directional means
/// (falling back per unobserved side to `global_priors_ppm`), preserving external compatibility.
#[must_use]
pub fn score_candidate_ppm(
    cand: &branch::BranchCandidate,
    entry: Option<&branch::PseudocostEntry>,
    global_priors_ppm: (Option<u64>, Option<u64>),
    scoring: &policy::BranchScoringPolicy,
) -> (u64, branch::BranchScoreOrigin) {
    let (score, origin) = score_candidate(cand, entry, global_priors_ppm, None, scoring);

    (float_to_clamped_ppm(score), origin)
}

/// Chooses the preferred plunge child direction (`Down` or `Up`) for candidate `cand`.
#[must_use]
pub fn preferred_direction(
    cand: &branch::BranchCandidate,
    entry: Option<&branch::PseudocostEntry>,
) -> branch::BranchDirection {
    let d_step = fractional_step(cand.lp_value, branch::BranchDirection::Down);
    let u_step = fractional_step(cand.lp_value, branch::BranchDirection::Up);
    let (d_cost, u_cost) = entry.map_or((d_step, u_step), |e| {
        (
            (e.down_ema_ppm as f64) * d_step,
            (e.up_ema_ppm as f64) * u_step,
        )
    });
    // Plunge toward the smaller expected bound deterioration (or nearest bound on exact ties).
    match d_cost.total_cmp(&u_cost) {
        std::cmp::Ordering::Less => branch::BranchDirection::Down,
        std::cmp::Ordering::Greater => branch::BranchDirection::Up,
        std::cmp::Ordering::Equal if d_step <= u_step => branch::BranchDirection::Down,
        std::cmp::Ordering::Equal => branch::BranchDirection::Up,
    }
}

/// Computes `x - floor(x)` (`Down`) or `ceil(x) - x` (`Up`), falling back cleanly to `0.5`.
#[must_use]
pub fn fractional_step(lp_value: f64, dir: branch::BranchDirection) -> f64 {
    if !lp_value.is_finite() {
        return 0.5;
    }
    let frac = lp_value - lp_value.floor();
    let clamped = frac.clamp(0.0, 1.0);
    match dir {
        branch::BranchDirection::Down => clamped.max(MIN_FRAC_DENOM),
        branch::BranchDirection::Up => (1.0 - clamped).max(MIN_FRAC_DENOM),
    }
}

pub(crate) fn float_to_clamped_ppm(value: f64) -> u64 {
    if !value.is_finite() || value <= 0.0 {
        return 0;
    }
    let scaled = value * PPM_SCALE;
    if scaled >= (u64::MAX / 4) as f64 {
        return u64::MAX / 4;
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "scaled is finite, >= 0.0, and bounded strictly below u64::MAX / 4"
    )]
    {
        scaled.round() as u64
    }
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{column, metadata};
    use milp_model::policy;

    use crate::branch::{self, pseudocost};

    #[test]
    fn inference_direction_explores_then_follows_history_across_ladder() {
        use branch::BranchDirection::{Down, Up};
        for n in [1_u32, 3, 16, 64] {
            let mut t = pseudocost::SteeringTable::new();
            let col = column::Id::new(n);
            assert_eq!(t.inference_preferred_direction(col), None);
            // A fruitless side alone hands the choice to the unobserved side.
            t.observe_branch_inferences(column::Id::new(0), Down, 0.0);
            assert_eq!(t.inference_preferred_direction(col), Some(Up));
            // A fruitful side alone beats the unobserved side (counted as zero).
            let mut u = pseudocost::SteeringTable::new();
            u.observe_branch_inferences(column::Id::new(0), Up, f64::from(n));
            assert_eq!(u.inference_preferred_direction(col), Some(Up));
            // Global means decide until `col` has both sides; then its own history wins.
            for i in 0..n {
                t.observe_branch_inferences(column::Id::new(i), Up, f64::from(n) * 8.0);
                t.observe_branch_inferences(column::Id::new(i), Down, 1.0);
            }
            assert_eq!(t.inference_preferred_direction(col), Some(Up));
            t.observe_branch_inferences(col, Down, f64::from(n) * 4.0);
            assert_eq!(t.inference_preferred_direction(col), Some(Up));
            t.observe_branch_inferences(col, Up, 0.0);
            assert_eq!(t.inference_preferred_direction(col), Some(Down));
            // Merged deltas replay the same history.
            let mut merged = pseudocost::SteeringTable::new();
            let mut delta = pseudocost::SteeringDelta::new();
            delta.branch_inferences.push((col, Down, 2.0));
            delta.branch_inferences.push((col, Up, 1.0));
            merged.merge_delta(&delta);
            assert_eq!(merged.inference_preferred_direction(col), Some(Down));
            assert_eq!(
                merged.inference_preferred_direction(column::Id::new(n + 1)),
                Some(Down)
            );
        }
    }

    #[test]
    fn preferred_direction_steers_toward_smaller_deterioration() {
        let col = column::Id::new(0);
        let cand = branch::BranchCandidate {
            col,
            lp_value: 0.35,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        let entry = branch::PseudocostEntry::from_means(1_000, 5_000, 4, 4);
        assert_eq!(
            pseudocost::preferred_direction(&cand, Some(&entry)),
            branch::BranchDirection::Down
        );

        let mut table = branch::PseudocostTable::new(11);
        let mut pending = pseudocost::PendingPseudocostUpdates::new();
        pending
            .observations
            .push(pseudocost::PseudocostObservation {
                col,
                dir: branch::BranchDirection::Up,
                unit_gain_ppm: 120_000,
                probe_work_sub_ticks: 40,
            });
        pending.flush_into(
            &mut table,
            policy::BranchScoringPolicy::default(),
            policy::SbBackoffPolicy::default(),
        );
        assert!(table.entry(col).unwrap().up_obs == 1);
    }

    #[test]
    fn score_candidate_preserves_full_f64_precision_and_normalized_auxiliary_tiebreaks() {
        let scoring = policy::BranchScoringPolicy::default();
        let cand_mid = branch::BranchCandidate {
            col: column::Id::new(0),
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        let cand_near_int_high_infer = branch::BranchCandidate {
            col: column::Id::new(1),
            lp_value: 0.01,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 500_000,
            priority_class: metadata::PriorityClass::new(0),
        };
        let cand_mid_with_infer = branch::BranchCandidate {
            inference_gain_ppm: 500_000,
            ..cand_mid.clone()
        };

        let (mid_score, mid_origin) =
            pseudocost::score_candidate(&cand_mid, None, (None, None), None, &scoring);
        let (near_score, _) = pseudocost::score_candidate(
            &cand_near_int_high_infer,
            None,
            (None, None),
            None,
            &scoring,
        );
        let (mid_infer_score, _) =
            pseudocost::score_candidate(&cand_mid_with_infer, None, (None, None), None, &scoring);

        assert_eq!(
            mid_origin,
            branch::BranchScoreOrigin::ConflictInferenceHybrid
        );
        // Unobserved 0.5 candidate (~0.25) must not be swamped by inference gain on 0.01 (~0.0099).
        assert!(
            mid_score > near_score,
            "expected midpoint ({mid_score}) > near-int with infer ({near_score})"
        );
        // Bounded secondary inference tie-break separates tied products cleanly in f64.
        assert!(mid_infer_score > mid_score);
        assert!(mid_infer_score < mid_score * 1.0001);

        // Pure product score: observed 1.0 unit gain at 0.5 yields 0.5 * 0.5 = 0.25 (250,000 PPM).
        let obs_entry = branch::PseudocostEntry::from_means(1_000_000, 1_000_000, 1, 1);
        let (obs_score, obs_origin) =
            pseudocost::score_candidate(&cand_mid, Some(&obs_entry), (None, None), None, &scoring);
        assert_eq!(obs_origin, branch::BranchScoreOrigin::PseudocostEstimate);
        assert!((obs_score - 0.25).abs() < 1e-8);
        let (obs_ppm, _) =
            pseudocost::score_candidate_ppm(&cand_mid, Some(&obs_entry), (None, None), &scoring);
        assert_eq!(obs_ppm, 250_000);

        // Sub-PPM gains (1e-4 * 1e-4 = 1e-8 vs 1e-5 * 1e-5 = 1e-10) remain strictly ordered in f64
        // instead of truncating to 0 in integer PPM.
        let mut steering = pseudocost::SteeringTable::new();
        let c_small_a = column::Id::new(10);
        let c_small_b = column::Id::new(11);
        steering.observe_per_unit(c_small_a, branch::BranchDirection::Down, 2e-4);
        steering.observe_per_unit(c_small_a, branch::BranchDirection::Up, 2e-4);
        steering.observe_per_unit(c_small_b, branch::BranchDirection::Down, 2e-5);
        steering.observe_per_unit(c_small_b, branch::BranchDirection::Up, 2e-5);
        let cand_a = branch::BranchCandidate {
            col: c_small_a,
            ..cand_mid.clone()
        };
        let cand_b = branch::BranchCandidate {
            col: c_small_b,
            ..cand_mid.clone()
        };
        let (sc_a, _) =
            pseudocost::score_candidate(&cand_a, None, (None, None), Some(&steering), &scoring);
        let (sc_b, _) =
            pseudocost::score_candidate(&cand_b, None, (None, None), Some(&steering), &scoring);
        assert!(sc_a > sc_b, "expected {sc_a} > {sc_b} for sub-PPM gains");
        assert!(sc_b > 1e-12);

        // Sub-unit symmetric gains (0.1 * 0.1 = 0.01) beat lopsided (0.5 * 1e-6 = 5e-7).
        let balanced_small = branch::PseudocostEntry::from_means(200_000, 200_000, 2, 2);
        let lopsided_zero = branch::PseudocostEntry::from_means(1_000_000, 0, 2, 2);
        let (bal_score, _) = pseudocost::score_candidate(
            &cand_mid,
            Some(&balanced_small),
            (None, None),
            None,
            &scoring,
        );
        let (lop_score, _) = pseudocost::score_candidate(
            &cand_mid_with_infer,
            Some(&lopsided_zero),
            (None, None),
            None,
            &scoring,
        );
        assert!(
            bal_score > lop_score,
            "balanced small gains ({bal_score}) must beat lopsided zero gain ({lop_score})"
        );

        let one_sided = branch::PseudocostEntry::from_means(200_000, 0, 2, 0);
        let (with_global, _) = pseudocost::score_candidate_ppm(
            &cand_mid,
            Some(&one_sided),
            (Some(200_000), Some(400_000)),
            &scoring,
        );
        assert_eq!(with_global, 20_000);

        let mut pure_pc = scoring;
        pure_pc.mode = policy::HybridBranchMode::Pseudocost;
        let (pure_score, _) =
            pseudocost::score_candidate(&cand_mid_with_infer, None, (None, None), None, &pure_pc);
        assert!((pure_score - 0.25).abs() < 1e-15);

        // VSIDS decay & normalization: later bump after step_conflict_decay outweighs earlier bump,
        // and conflict_norm stays bounded in [0, 1].
        let mut st = pseudocost::SteeringTable::new();
        let c0 = column::Id::new(0);
        let c1 = column::Id::new(1);
        st.bump_conflict(c0, 1.0);
        for _ in 0..5 {
            st.step_conflict_decay();
        }
        st.bump_conflict(c1, 1.0);
        assert!((st.conflict_norm(c1) - 1.0).abs() < 1e-12);
        assert!(st.conflict_norm(c0) < 1.0);
        st.record_closure(c0);
        assert!(st.closure_bonus(c0) > 0.0 && st.closure_bonus(c0) < 1.0);
        st.record_inference(c0, 4.0);
        st.record_inference(c1, 2.0);
        assert!((st.inference_norm(c0) - 1.0).abs() < 1e-12);
        assert!((st.inference_norm(c1) - 0.5).abs() < 1e-12);

        // Multiplicative + additive auxiliary tie-break preserves ordering both for large bases
        // (`base >= 1e3`) and for zero-gain bases (`base = 1e-12`).
        let cand_low_conf = branch::BranchCandidate {
            conflict_score_ppm: 100_000,
            ..cand_mid.clone()
        };
        let cand_high_conf = branch::BranchCandidate {
            conflict_score_ppm: 900_000,
            ..cand_mid.clone()
        };
        let large_lo = pseudocost::score_from_gains(&cand_low_conf, 1e3, 1e3, None, &scoring);
        let large_hi = pseudocost::score_from_gains(&cand_high_conf, 1e3, 1e3, None, &scoring);
        assert!(large_hi > large_lo);
        let zero_lo = pseudocost::score_from_gains(&cand_low_conf, 0.0, 0.0, None, &scoring);
        let zero_hi = pseudocost::score_from_gains(&cand_high_conf, 0.0, 0.0, None, &scoring);
        assert!(zero_hi > zero_lo);

        // SteeringTable running mean is used whenever `count > 0`, even if `count != entry_obs`.
        let mut mismatch_table = branch::PseudocostTable::new(3);
        mismatch_table.record_observation(c0, branch::BranchDirection::Down, 1_000_000, 0, scoring);
        mismatch_table.record_observation(c0, branch::BranchDirection::Down, 1_000_000, 0, scoring);
        let mut mismatch_steer = pseudocost::SteeringTable::new();
        mismatch_steer.observe_per_unit(c0, branch::BranchDirection::Down, 3.25);
        let est_down = pseudocost::estimate(
            &mismatch_table,
            Some(&mismatch_steer),
            c0,
            branch::BranchDirection::Down,
            1.0,
        );
        assert!((est_down - 3.25).abs() < 1e-12);
    }

    #[test]
    fn conflict_and_inference_weights_steer_tied_candidate_order() {
        let cand_conflict_heavy = branch::BranchCandidate {
            col: column::Id::new(0),
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 1_000_000,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        let cand_infer_heavy = branch::BranchCandidate {
            col: column::Id::new(1),
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 1_000_000,
            priority_class: metadata::PriorityClass::new(0),
        };

        let mut conflict_biased = policy::BranchScoringPolicy::default();
        conflict_biased.conflict_weight_per_mille = policy::PerMille::const_clamped(900);
        conflict_biased.inference_weight_per_mille = policy::PerMille::const_clamped(100);
        let mut infer_biased = policy::BranchScoringPolicy::default();
        infer_biased.conflict_weight_per_mille = policy::PerMille::const_clamped(100);
        infer_biased.inference_weight_per_mille = policy::PerMille::const_clamped(900);

        assert!(
            pseudocost::score_from_gains(&cand_conflict_heavy, 1.0, 1.0, None, &conflict_biased)
                > pseudocost::score_from_gains(&cand_infer_heavy, 1.0, 1.0, None, &conflict_biased)
        );
        assert!(
            pseudocost::score_from_gains(&cand_infer_heavy, 1.0, 1.0, None, &infer_biased)
                > pseudocost::score_from_gains(&cand_conflict_heavy, 1.0, 1.0, None, &infer_biased)
        );
    }

    #[test]
    fn forgetting_ema_and_small_ppm_rounding_converge_across_cap_ladder() {
        let scoring = policy::BranchScoringPolicy::default();
        let mut steering = pseudocost::SteeringTable::new();
        let mut table = branch::PseudocostTable::new(7);
        let col = column::Id::new(2);

        for _ in 0..96 {
            steering.observe_per_unit(col, branch::BranchDirection::Down, 10.0);
            table.record_observation(col, branch::BranchDirection::Down, 10_000_000, 0, scoring);
        }
        let (m1, c1) = steering
            .side_mean(col, branch::BranchDirection::Down)
            .unwrap();
        assert_eq!(c1, pseudocost::EFFECTIVE_SAMPLE_CAP);
        assert!((m1 - 10.0).abs() < 1e-6);
        assert_eq!(
            table.entry(col).unwrap().down_obs,
            pseudocost::EFFECTIVE_SAMPLE_CAP
        );

        for _ in 0..160 {
            steering.observe_per_unit(col, branch::BranchDirection::Down, 1.0);
            table.record_observation(col, branch::BranchDirection::Down, 1_000_000, 0, scoring);
        }
        let (m2, c2) = steering
            .side_mean(col, branch::BranchDirection::Down)
            .unwrap();
        assert_eq!(c2, pseudocost::EFFECTIVE_SAMPLE_CAP);
        assert!((m2 - 1.0).abs() < 0.10, "m2={m2}");
        assert!(table.entry(col).unwrap().down_ema_ppm < 1_100_000);

        // Regression: 31 zeros + 1 PPM followed by repeated 1-PPM samples climbs cleanly to 1 PPM.
        let mut stall_tbl = branch::PseudocostTable::new(11);
        let c_stall = column::Id::new(9);
        for _ in 0..31 {
            stall_tbl.record_observation(c_stall, branch::BranchDirection::Down, 0, 0, scoring);
        }
        for _ in 0..128 {
            stall_tbl.record_observation(c_stall, branch::BranchDirection::Down, 1, 0, scoring);
        }
        assert_eq!(stall_tbl.entry(c_stall).unwrap().down_ema_ppm, 1);
        for _ in 0..64 {
            stall_tbl.record_observation(c_stall, branch::BranchDirection::Down, 0, 0, scoring);
        }
        assert_eq!(stall_tbl.entry(c_stall).unwrap().down_ema_ppm, 0);
    }

    #[test]
    fn finite_gain_guards_and_positive_global_fallback_prevent_distortion() {
        let col = column::Id::new(4);
        assert_eq!(
            pseudocost::compute_unit_gain_f64(
                0.5,
                10.0,
                f64::INFINITY,
                branch::BranchDirection::Up
            ),
            0.0
        );
        assert_eq!(
            pseudocost::compute_unit_gain_f64(0.5, f64::NAN, 12.0, branch::BranchDirection::Down),
            0.0
        );
        let huge =
            pseudocost::compute_unit_gain_f64(1e-12, 0.0, 1e305, branch::BranchDirection::Down);
        assert!(huge.is_finite() && huge > 0.0 && huge <= 1e12);

        let scoring = policy::BranchScoringPolicy::default();
        let mut steering = pseudocost::SteeringTable::new();
        let mut table = branch::PseudocostTable::new(9);
        steering.observe_per_unit(column::Id::new(0), branch::BranchDirection::Down, 0.0);
        steering.observe_per_unit(column::Id::new(0), branch::BranchDirection::Up, 0.0);
        table.record_observation(
            column::Id::new(0),
            branch::BranchDirection::Down,
            0,
            0,
            scoring,
        );
        table.record_observation(
            column::Id::new(0),
            branch::BranchDirection::Up,
            0,
            0,
            scoring,
        );

        let est = pseudocost::estimate(
            &table,
            Some(&steering),
            col,
            branch::BranchDirection::Down,
            0.5,
        );
        assert!(est > 0.0);
        assert!(
            table.global_fallback_mean(branch::BranchDirection::Down)
                >= pseudocost::GLOBAL_FALLBACK_FLOOR
        );

        let cand_mid = branch::BranchCandidate {
            col,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        let cand_near = branch::BranchCandidate {
            col: column::Id::new(5),
            lp_value: 0.02,
            ..cand_mid.clone()
        };
        let (s_mid, _) = pseudocost::score_candidate(
            &cand_mid,
            None,
            table.global_directional_means_ppm(),
            Some(&steering),
            &scoring,
        );
        let (s_near, _) = pseudocost::score_candidate(
            &cand_near,
            None,
            table.global_directional_means_ppm(),
            Some(&steering),
            &scoring,
        );
        assert!(s_mid > s_near);
    }

    #[test]
    fn multi_worker_barrier_merge_delta_matches_flush_across_saturated_cols_and_l_2l() {
        let scoring = policy::BranchScoringPolicy::default();
        let backoff = policy::SbBackoffPolicy::default();
        let c0 = column::Id::new(0);
        let c1 = column::Id::new(1);
        let c2 = column::Id::new(2);
        let c3 = column::Id::new(3);

        // Finding 1 regression: saturate 4 columns (128 obs total), then have Worker 0 record
        // (c1, Down, 8.0) and Worker 1 record (c0, Down, 1.0); `merge_delta(w0); merge_delta(w1)`
        // must match sorted `flush_into` on global directional means.
        let mut table = branch::PseudocostTable::new(3);
        let mut steering = pseudocost::SteeringTable::new();
        for col in [c0, c1, c2, c3] {
            for _ in 0..pseudocost::EFFECTIVE_SAMPLE_CAP {
                table.record_observation(col, branch::BranchDirection::Down, 1_000_000, 0, scoring);
                steering.observe_per_unit(col, branch::BranchDirection::Down, 1.0);
            }
        }
        let mut d0 = pseudocost::SteeringDelta::new();
        d0.observations
            .push((c1, branch::BranchDirection::Down, 8.0));
        let mut d1 = pseudocost::SteeringDelta::new();
        d1.observations
            .push((c0, branch::BranchDirection::Down, 1.0));
        steering.merge_delta(&d0);
        steering.merge_delta(&d1);

        let mut p0 = pseudocost::PendingPseudocostUpdates::new();
        p0.observations.push(pseudocost::PseudocostObservation {
            col: c1,
            dir: branch::BranchDirection::Down,
            unit_gain_ppm: 8_000_000,
            probe_work_sub_ticks: 0,
        });
        let mut p1 = pseudocost::PendingPseudocostUpdates::new();
        p1.observations.push(pseudocost::PseudocostObservation {
            col: c0,
            dir: branch::BranchDirection::Down,
            unit_gain_ppm: 1_000_000,
            probe_work_sub_ticks: 0,
        });
        let mut merged = pseudocost::PendingPseudocostUpdates::new();
        merged.merge_from(p0);
        merged.merge_from(p1);
        merged.flush_into(&mut table, scoring, backoff);

        let (st_mean, st_cnt) = steering.global_mean(branch::BranchDirection::Down).unwrap();
        let tb_mean = table.global_down_mean_ppm().unwrap() as f64 / 1_000_000.0;
        assert_eq!(st_cnt, pseudocost::EFFECTIVE_SAMPLE_CAP * 4);
        assert!(
            (st_mean - tb_mean).abs() < 1e-6,
            "st={st_mean} tb={tb_mean}"
        );

        // L vs 2*L prefix determinism across multi-worker forgetting barriers.
        let run_epochs = |epochs: usize| {
            let mut t = branch::PseudocostTable::new(3);
            let mut s = pseudocost::SteeringTable::new();
            for ep in 0..epochs {
                let gain_ppm = if ep < 20 { 8_000_000 } else { 1_000_000 };
                let mut w0 = pseudocost::PendingPseudocostUpdates::new();
                let mut w1 = pseudocost::PendingPseudocostUpdates::new();
                let mut sd0 = pseudocost::SteeringDelta::new();
                let mut sd1 = pseudocost::SteeringDelta::new();
                for _ in 0..2 {
                    w0.observations.push(pseudocost::PseudocostObservation {
                        col: c1,
                        dir: branch::BranchDirection::Down,
                        unit_gain_ppm: gain_ppm,
                        probe_work_sub_ticks: 32,
                    });
                    w1.observations.push(pseudocost::PseudocostObservation {
                        col: c0,
                        dir: branch::BranchDirection::Down,
                        unit_gain_ppm: gain_ppm,
                        probe_work_sub_ticks: 32,
                    });
                    let f = gain_ppm as f64 / 1_000_000.0;
                    sd0.observations
                        .push((c1, branch::BranchDirection::Down, f));
                    sd1.observations
                        .push((c0, branch::BranchDirection::Down, f));
                }
                s.merge_delta(&sd0);
                s.merge_delta(&sd1);
                let mut barrier_pending = pseudocost::PendingPseudocostUpdates::new();
                barrier_pending.merge_from(w0);
                barrier_pending.merge_from(w1);
                barrier_pending.flush_into(&mut t, scoring, backoff);
            }
            (t, s)
        };
        let (t_l, s_l) = run_epochs(25);
        let (t_l2, s_l2) = run_epochs(25);
        assert_eq!(t_l, t_l2);
        assert_eq!(s_l, s_l2);
        let (t_deep, s_deep) = run_epochs(100);
        assert_eq!(
            s_deep
                .side_mean(c0, branch::BranchDirection::Down)
                .unwrap()
                .1,
            pseudocost::EFFECTIVE_SAMPLE_CAP
        );
        assert!(t_deep.entry(c0).unwrap().down_ema_ppm < 1_050_000);
    }

    #[test]
    fn prefetched_column_scoring_and_estimate_match_full_lookups_bit_for_bit() {
        let mut table = branch::PseudocostTable::new(11);
        let mut steering = pseudocost::SteeringTable::new();
        let scoring = policy::BranchScoringPolicy::default();
        let backoff = policy::SbBackoffPolicy::default();
        let c_both = column::Id::new(0);
        let c_down_only = column::Id::new(1);
        let c_none = column::Id::new(2);

        let mut pending = pseudocost::PendingPseudocostUpdates::new();
        for (c, dir, ppm) in [
            (c_both, branch::BranchDirection::Down, 2_500_000_u64),
            (c_both, branch::BranchDirection::Up, 4_000_000_u64),
            (c_down_only, branch::BranchDirection::Down, 1_250_000_u64),
        ] {
            pending
                .observations
                .push(pseudocost::PseudocostObservation {
                    col: c,
                    dir,
                    unit_gain_ppm: ppm,
                    probe_work_sub_ticks: 10,
                });
            steering.observe_per_unit(c, dir, (ppm as f64) / 1_000_000.0);
        }
        pending.flush_into(&mut table, scoring, backoff);
        steering.bump_conflict(c_both, 2.5);
        steering.record_inference(c_down_only, 3.0);
        steering.record_closure(c_both);

        let (gd, gu) = pseudocost::resolved_global_priors(&table, Some(&steering));
        let distances = [0.0_f64, 0.25, 0.5, 0.75, 1.0];
        for c in [c_both, c_down_only, c_none] {
            let entry = table.entry(c);
            let st_col = steering.column(c);
            for &dist in &distances {
                let d_fast = pseudocost::estimate_with_entries(
                    entry,
                    st_col,
                    gd,
                    branch::BranchDirection::Down,
                    dist,
                );
                let d_ref = pseudocost::estimate(
                    &table,
                    Some(&steering),
                    c,
                    branch::BranchDirection::Down,
                    dist,
                );
                assert_eq!(d_fast.to_bits(), d_ref.to_bits());

                let u_fast = pseudocost::estimate_with_entries(
                    entry,
                    st_col,
                    gu,
                    branch::BranchDirection::Up,
                    1.0 - dist,
                );
                let u_ref = pseudocost::estimate(
                    &table,
                    Some(&steering),
                    c,
                    branch::BranchDirection::Up,
                    1.0 - dist,
                );
                assert_eq!(u_fast.to_bits(), u_ref.to_bits());

                let cand = branch::BranchCandidate {
                    col: c,
                    lp_value: 0.35,
                    current_bounds: domain::Bounds::new(0, 1).unwrap(),
                    conflict_score_ppm: 100_000,
                    inference_gain_ppm: 200_000,
                    priority_class: metadata::PriorityClass::new(0),
                };
                let fast_score = pseudocost::score_from_gains_with_col(
                    &cand,
                    d_fast,
                    u_fast,
                    Some((&steering, st_col)),
                    &scoring,
                );
                let ref_score =
                    pseudocost::score_from_gains(&cand, d_ref, u_ref, Some(&steering), &scoring);
                assert_eq!(fast_score.to_bits(), ref_score.to_bits());
            }
        }
    }

    #[test]
    fn bump_conflict_and_record_inference_single_lookup_preserve_rescaling() {
        let mut st = pseudocost::SteeringTable::new();
        let c0 = column::Id::new(0);
        let c1 = column::Id::new(1);
        let c2 = column::Id::new(2);

        // Non-positive and non-finite updates are ignored without inserting entries.
        for bad in [0.0_f64, -1.0, f64::NAN, f64::INFINITY] {
            st.bump_conflict(c0, bad);
            st.record_inference(c0, bad);
        }
        assert!(st.column(c0).is_none());
        assert!(!st.has_conflicts());
        assert!(!st.has_inferences());

        // Normal updates + rescale on `>= RESCALE_LIMIT` preserve ratios and fresh-column updates.
        st.bump_conflict(c0, 2.0);
        st.bump_conflict(c0, 2.0);
        assert!((st.conflict_norm(c0) - 1.0).abs() < 1e-12);
        st.bump_conflict(c1, 5e99);
        st.bump_conflict(c1, 6e99);
        assert!(st.has_conflicts());
        assert!((st.conflict_norm(c1) - 1.0).abs() < 1e-12);
        assert!(st.conflict_norm(c0) < 1e-12);

        st.record_inference(c0, 3.0);
        st.record_inference(c0, 1.0);
        assert!((st.inference_norm(c0) - 1.0).abs() < 1e-12);
        st.record_inference(c2, 5e99);
        st.record_inference(c2, 6e99);
        assert!(st.has_inferences());
        assert!((st.inference_norm(c2) - 1.0).abs() < 1e-12);
        assert!(st.inference_norm(c0) < 1e-12);
    }
}
