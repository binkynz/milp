//! Conflict VSIDS, propagation inference, closure-hit, and full-precision pseudocost steering.

use milp_core::problem::column;

use crate::branch;

const NANO_SCALE: f64 = 1_000_000_000.0;
const CONFLICT_GROWTH: f64 = 1.05;
const RESCALE_LIMIT: f64 = 1e100;
const RESCALE_FACTOR: f64 = 1e-100;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SteeringColumn {
    down: super::SideRecord,
    up: super::SideRecord,
    conflict: f64,
    inference: f64,
    closure_hits: u32,
    branch_inferences: [super::SideRecord; 2],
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
    global_branch_inferences: [super::SideRecord; 2],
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
            global_branch_inferences: [super::SideRecord::default(); 2],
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
            .map_or([super::SideRecord::default(); 2], |c| c.branch_inferences);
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

    /// Returns normalized inference activity in `[0.0, 1.0]` for pre-fetched `col_rec`.
    #[inline]
    pub(crate) fn inference_norm_of(&self, col_rec: Option<&SteeringColumn>) -> f64 {
        if self.inference_max <= 0.0 || !self.inference_max.is_finite() {
            return 0.0;
        }
        let val = col_rec.map_or(0.0, |c| c.inference);

        (val / self.inference_max).clamp(0.0, 1.0)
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

    /// Applies carried [`super::PendingPseudocostUpdates`] conflict and inference bumps into `self`
    /// in the same canonical `(col, dir)` observation order as [`super::PendingPseudocostUpdates::flush_into`].
    pub fn apply_pending(&mut self, pending: &super::PendingPseudocostUpdates) {
        let mut sorted = pending.observations.clone();
        sorted.sort_by_key(|o| (o.col, matches!(o.dir, branch::BranchDirection::Up)));
        for obs in sorted {
            self.observe_per_unit(
                obs.col,
                obs.dir,
                (obs.unit_gain_ppm as f64) / super::PPM_SCALE,
            );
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

    /// Carries full-precision directional gain records onto a re-presolved column space:
    /// columns follow `remap`, empty (conflict/inference/closure-only) and dropped columns are
    /// discarded, global gain aggregates are recomputed strictly from kept columns, and
    /// conflict, inference, closure, and branch-inference histories are cleared.
    ///
    /// Production mappings are one-to-one; if `remap` ever maps multiple source slots to the same
    /// destination slot, the later source slot overwrites both sides and the earlier slot's
    /// contribution is removed from the global aggregates first.
    #[must_use]
    pub(crate) fn remapped(&self, mut remap: impl FnMut(column::Id) -> Option<column::Id>) -> Self {
        // Recompute globals strictly from kept columns (unlike `PseudocostTable::remapped`, which
        // keeps prior global sums).
        let mut out = Self::new();
        for (slot, col_opt) in self.columns.iter().enumerate() {
            let Some(col) = col_opt else {
                continue;
            };
            if col.down.count == 0 && col.up.count == 0 {
                continue;
            }
            let Ok(raw_col) = u32::try_from(slot) else {
                continue;
            };
            let Some(new_col) = remap(column::Id::new(raw_col)) else {
                continue;
            };
            let Some(dst) = ensure_steering_slot(&mut out.columns, new_col) else {
                continue;
            };
            out.global_down_nano = out
                .global_down_nano
                .saturating_sub(dst.down.scaled_sum_nano())
                .saturating_add(col.down.scaled_sum_nano());
            out.global_down_obs = out
                .global_down_obs
                .saturating_sub(dst.down.count)
                .saturating_add(col.down.count);
            out.global_up_nano = out
                .global_up_nano
                .saturating_sub(dst.up.scaled_sum_nano())
                .saturating_add(col.up.scaled_sum_nano());
            out.global_up_obs = out
                .global_up_obs
                .saturating_sub(dst.up.count)
                .saturating_add(col.up.count);
            dst.down = col.down;
            dst.up = col.up;
        }
        out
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
