//! Pseudocost scoring, worker-local update accumulation, deterministic directional selection,
//! and strong-branching gain helpers layered over [`crate::branch::PseudocostTable`].

use milp_core::problem::column;

use crate::branch;
use crate::policy;

const MIN_FRAC_DENOM: f64 = 1e-9;
const PPM_SCALE: f64 = 1_000_000.0;
const EPS_SCORE_FLOOR_PPM: u64 = 1_000;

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

/// Converts a parent-to-child objective gain `(child_obj - parent_obj).max(0)` and LP fractional
/// displacement into parts-per-million unit pseudocost gain.
#[must_use]
pub fn compute_unit_gain_ppm(
    lp_value: f64,
    parent_obj: f64,
    child_obj: f64,
    dir: branch::BranchDirection,
) -> u64 {
    let raw_gain = if child_obj.is_finite() && parent_obj.is_finite() {
        (child_obj - parent_obj).max(0.0)
    } else {
        0.0
    };
    let frac = fractional_step(lp_value, dir).max(MIN_FRAC_DENOM);
    let unit = (raw_gain / frac).max(0.0);
    float_to_clamped_ppm(unit)
}

/// Computes composite branch product score in parts-per-million combining expected down/up
/// objective gains with conflict and inference history weights from `scoring`.
#[must_use]
pub fn score_candidate_ppm(
    cand: &branch::BranchCandidate,
    entry: Option<&branch::PseudocostEntry>,
    scoring: &policy::BranchScoringPolicy,
) -> (u64, branch::BranchScoreOrigin) {
    let down_frac = fractional_step(cand.lp_value, branch::BranchDirection::Down);
    let up_frac = fractional_step(cand.lp_value, branch::BranchDirection::Up);
    let (down_psi, up_psi, origin) = match entry {
        Some(e) if e.down_obs > 0 || e.up_obs > 0 => (
            e.down_ema_ppm.max(EPS_SCORE_FLOOR_PPM),
            e.up_ema_ppm.max(EPS_SCORE_FLOOR_PPM),
            branch::BranchScoreOrigin::PseudocostEstimate,
        ),
        _ => (
            EPS_SCORE_FLOOR_PPM,
            EPS_SCORE_FLOOR_PPM,
            branch::BranchScoreOrigin::ConflictInferenceHybrid,
        ),
    };

    let d_gain = (down_psi as f64) * down_frac;
    let u_gain = (up_psi as f64) * up_frac;
    let base_prod = (d_gain.max(1.0) * u_gain.max(1.0)) / PPM_SCALE;
    let linear_mix = 0.5 * d_gain.min(u_gain) + 0.5 * d_gain.max(u_gain);
    let conflict_bonus = (cand.conflict_score_ppm as f64)
        * (f64::from(scoring.conflict_weight_per_mille.get()) / 1000.0);
    let infer_bonus = (cand.inference_gain_ppm as f64)
        * (f64::from(scoring.inference_weight_per_mille.get()) / 1000.0);

    let total = (base_prod + linear_mix + conflict_bonus + infer_bonus).max(0.0);

    (
        float_to_clamped_ppm(total / PPM_SCALE.max(1.0) * 1000.0),
        origin,
    )
}

/// Chooses the preferred plunge child direction (`Down` or `Up`) for candidate `cand`.
#[must_use]
pub fn preferred_direction(
    cand: &branch::BranchCandidate,
    entry: Option<&branch::PseudocostEntry>,
) -> branch::BranchDirection {
    let down_step = fractional_step(cand.lp_value, branch::BranchDirection::Down);
    let up_step = fractional_step(cand.lp_value, branch::BranchDirection::Up);
    let (d_cost, u_cost) = match entry {
        Some(e) => (
            (e.down_ema_ppm as f64) * down_step,
            (e.up_ema_ppm as f64) * up_step,
        ),
        None => (down_step, up_step),
    };
    // Plunge toward the smaller expected bound deterioration (or nearest bound on exact ties).
    match d_cost.total_cmp(&u_cost) {
        std::cmp::Ordering::Less => branch::BranchDirection::Down,
        std::cmp::Ordering::Greater => branch::BranchDirection::Up,
        std::cmp::Ordering::Equal => {
            if down_step <= up_step {
                branch::BranchDirection::Down
            } else {
                branch::BranchDirection::Up
            }
        }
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

fn float_to_clamped_ppm(value: f64) -> u64 {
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

    use crate::branch::{self, pseudocost};
    use crate::policy;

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
        let entry = branch::PseudocostEntry {
            down_ema_ppm: 1_000,
            up_ema_ppm: 5_000,
            down_obs: 4,
            up_obs: 4,
            total_probe_work_sub_ticks: 0,
        };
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
}
