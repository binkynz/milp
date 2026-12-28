//! Pseudocost scoring, worker-local update accumulation, deterministic directional selection,
//! normalized conflict/inference/closure steering, and strong-branching gain helpers layered over
//! [`crate::branch::PseudocostTable`].

use milp_core::problem::column;
use milp_core::util;
use milp_model::policy;

pub(crate) mod scoring;
pub(crate) mod steering;

pub use self::scoring::{
    compute_unit_gain_f64, estimate, fractional_step, preferred_direction, score_from_gains,
};
pub use self::steering::{SteeringDelta, SteeringTable};
use crate::branch;

/// Minimum per-arm gain floor used in product scoring (`d.max(1e-6) * u.max(1e-6)`).
pub(crate) const SCORE_FLOOR: f64 = 1e-6;
pub(crate) const EFFECTIVE_SAMPLE_CAP: u32 = 32;
pub(crate) const GLOBAL_FALLBACK_FLOOR: f64 = 1e-4;
pub(crate) const MAX_FINITE_UNIT_GAIN: f64 = 1e12;
const MAX_FINITE_UNIT_GAIN_PPM: u64 = 1_000_000_000_000_u64.saturating_mul(1_000_000);
const PPM_SCALE: f64 = 1_000_000.0;
const NANO_SCALE: f64 = 1_000_000_000.0;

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

        util::f64_to_u128_clamped(scaled)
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

    /// Rewrites every column through `remap`, dropping entries it maps to `None`. Returns `None`
    /// when nothing remains to apply.
    #[must_use]
    pub(crate) fn remap_columns(
        self,
        mut remap: impl FnMut(column::Id) -> Option<column::Id>,
    ) -> Option<Self> {
        // Exhaustive on purpose: a new buffer must state whether it holds columns.
        let Self {
            observations,
            conflict_bumps,
            inference_bumps,
            sb_rounds,
            cooldown_steps,
        } = self;
        let observations: Vec<_> = observations
            .into_iter()
            .filter_map(|obs| {
                let PseudocostObservation {
                    col,
                    dir,
                    unit_gain_ppm,
                    probe_work_sub_ticks,
                } = obs;
                Some(PseudocostObservation {
                    col: remap(col)?,
                    dir,
                    unit_gain_ppm,
                    probe_work_sub_ticks,
                })
            })
            .collect();
        let conflict_bumps: Vec<_> = conflict_bumps
            .into_iter()
            .filter_map(|(col, bump)| Some((remap(col)?, bump)))
            .collect();
        let inference_bumps: Vec<_> = inference_bumps
            .into_iter()
            .filter_map(|(col, bump)| Some((remap(col)?, bump)))
            .collect();
        let drained = observations.is_empty()
            && conflict_bumps.is_empty()
            && inference_bumps.is_empty()
            && sb_rounds.is_empty()
            && cooldown_steps == 0;

        (!drained).then_some(Self {
            observations,
            conflict_bumps,
            inference_bumps,
            sb_rounds,
            cooldown_steps,
        })
    }

    /// Applies and drains all buffered updates into `table` in canonical column/event order.
    pub fn flush_into(
        &mut self,
        table: &mut branch::PseudocostTable,
        _scoring: policy::BranchScoringPolicy,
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

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{column, metadata};
    use milp_model::policy;

    use crate::branch::{self, pseudocost};

    #[test]
    fn remap_columns_moves_kept_entries_and_reports_an_emptied_buffer() {
        let obs = |slot: u32| pseudocost::PseudocostObservation {
            col: column::Id::new(slot),
            dir: branch::BranchDirection::Up,
            unit_gain_ppm: 7,
            probe_work_sub_ticks: 3,
        };
        let id = column::Id::new;
        let mut pending = pseudocost::PendingPseudocostUpdates::new();
        pending.observations = vec![obs(2), obs(1), obs(4)];
        pending.conflict_bumps = vec![(id(1), 0.5), (id(0), 1.5)];
        pending.inference_bumps = vec![(id(6), 9), (id(3), 8)];
        pending.sb_rounds = vec![branch::SbRoundOutcome::ZeroGain];
        pending.cooldown_steps = 2;

        // Even columns move to half their slot; odd ones are dropped.
        let halve = |col: column::Id| col.get().is_multiple_of(2).then(|| id(col.get() / 2));
        let out = pending.clone().remap_columns(halve).expect("kept entries");
        assert_eq!(out.observations, vec![obs(1), obs(2)]);
        assert_eq!(out.conflict_bumps, vec![(id(0), 1.5)]);
        assert_eq!(out.inference_bumps, vec![(id(3), 9)]);
        assert_eq!(out.sb_rounds, pending.sb_rounds);
        assert_eq!(out.cooldown_steps, 2);

        // Column-free state alone keeps the buffer alive.
        let rest = pending.clone().remap_columns(|_| None).expect("rounds");
        assert_eq!(rest.cooldown_steps, 2);
        pending.sb_rounds.clear();
        assert!(pending.clone().remap_columns(|_| None).is_some());
        pending.cooldown_steps = 0;
        assert_eq!(pending.remap_columns(|_| None), None);
    }

    fn entry_from_means(
        down_mean_ppm: u64,
        up_mean_ppm: u64,
        down_obs: u32,
        up_obs: u32,
    ) -> branch::PseudocostEntry {
        branch::PseudocostEntry {
            down_ema_ppm: down_mean_ppm,
            up_ema_ppm: up_mean_ppm,
            down_sum_ppm: u128::from(down_mean_ppm).saturating_mul(u128::from(down_obs)),
            up_sum_ppm: u128::from(up_mean_ppm).saturating_mul(u128::from(up_obs)),
            down_obs,
            up_obs,
            total_probe_work_sub_ticks: 0,
        }
    }

    fn score_candidate(
        cand: &branch::BranchCandidate,
        entry: Option<&branch::PseudocostEntry>,
        global_priors_ppm: (Option<u64>, Option<u64>),
        steering: Option<&pseudocost::SteeringTable>,
        scoring: &policy::BranchScoringPolicy,
    ) -> (f64, branch::BranchScoreOrigin) {
        let down_frac = pseudocost::fractional_step(cand.lp_value, branch::BranchDirection::Down);
        let up_frac = pseudocost::fractional_step(cand.lp_value, branch::BranchDirection::Up);
        let floor = pseudocost::GLOBAL_FALLBACK_FLOOR;

        let global_down = steering
            .and_then(|st| st.global_mean(branch::BranchDirection::Down))
            .filter(|&(_, cnt)| global_priors_ppm.0.is_none() || cnt > 0)
            .map(|(m, _)| m.max(floor))
            .or_else(|| {
                global_priors_ppm
                    .0
                    .map(|p| ((p as f64) / pseudocost::PPM_SCALE).max(floor))
            })
            .unwrap_or_else(|| 1.0_f64.max(floor));
        let global_up = steering
            .and_then(|st| st.global_mean(branch::BranchDirection::Up))
            .filter(|&(_, cnt)| global_priors_ppm.1.is_none() || cnt > 0)
            .map(|(m, _)| m.max(floor))
            .or_else(|| {
                global_priors_ppm
                    .1
                    .map(|p| ((p as f64) / pseudocost::PPM_SCALE).max(floor))
            })
            .unwrap_or_else(|| 1.0_f64.max(floor));

        let down_obs_mean = steering
            .and_then(|st| st.side_mean(cand.col, branch::BranchDirection::Down))
            .filter(|&(_, cnt)| cnt > 0)
            .map(|(m, _)| m)
            .or_else(|| {
                entry
                    .filter(|e| e.down_obs > 0)
                    .map(|e| (e.down_ema_ppm as f64) / pseudocost::PPM_SCALE)
            });
        let up_obs_mean = steering
            .and_then(|st| st.side_mean(cand.col, branch::BranchDirection::Up))
            .filter(|&(_, cnt)| cnt > 0)
            .map(|(m, _)| m)
            .or_else(|| {
                entry
                    .filter(|e| e.up_obs > 0)
                    .map(|e| (e.up_ema_ppm as f64) / pseudocost::PPM_SCALE)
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
        let total = pseudocost::score_from_gains(cand, d_gain, u_gain, steering, scoring);

        (total, origin)
    }

    fn score_candidate_ppm(
        cand: &branch::BranchCandidate,
        entry: Option<&branch::PseudocostEntry>,
        global_priors_ppm: (Option<u64>, Option<u64>),
        scoring: &policy::BranchScoringPolicy,
    ) -> (u64, branch::BranchScoreOrigin) {
        let (score, origin) = score_candidate(cand, entry, global_priors_ppm, None, scoring);

        (pseudocost::scoring::float_to_clamped_ppm(score), origin)
    }

    fn global_fallback_mean(table: &branch::PseudocostTable, dir: branch::BranchDirection) -> f64 {
        let observed = match dir {
            branch::BranchDirection::Down => table.global_down_mean_ppm(),
            branch::BranchDirection::Up => table.global_up_mean_ppm(),
        };
        observed.map_or_else(
            || 1.0_f64.max(super::GLOBAL_FALLBACK_FLOOR),
            |p| ((p as f64) / super::PPM_SCALE).max(super::GLOBAL_FALLBACK_FLOOR),
        )
    }

    #[test]
    fn inference_direction_explores_then_follows_history_across_ladder() {
        for n in [1_u32, 3, 16, 64] {
            let mut t = pseudocost::SteeringTable::new();
            let col = column::Id::new(n);
            assert_eq!(t.inference_preferred_direction(col), None);
            // A fruitless side alone hands the choice to the unobserved side.
            t.observe_branch_inferences(column::Id::new(0), branch::BranchDirection::Down, 0.0);
            assert_eq!(
                t.inference_preferred_direction(col),
                Some(branch::BranchDirection::Up)
            );
            // A fruitful side alone beats the unobserved side (counted as zero).
            let mut u = pseudocost::SteeringTable::new();
            u.observe_branch_inferences(
                column::Id::new(0),
                branch::BranchDirection::Up,
                f64::from(n),
            );
            assert_eq!(
                u.inference_preferred_direction(col),
                Some(branch::BranchDirection::Up)
            );
            // Global means decide until `col` has both sides; then its own history wins.
            for i in 0..n {
                t.observe_branch_inferences(
                    column::Id::new(i),
                    branch::BranchDirection::Up,
                    f64::from(n) * 8.0,
                );
                t.observe_branch_inferences(column::Id::new(i), branch::BranchDirection::Down, 1.0);
            }
            assert_eq!(
                t.inference_preferred_direction(col),
                Some(branch::BranchDirection::Up)
            );
            t.observe_branch_inferences(col, branch::BranchDirection::Down, f64::from(n) * 4.0);
            assert_eq!(
                t.inference_preferred_direction(col),
                Some(branch::BranchDirection::Up)
            );
            t.observe_branch_inferences(col, branch::BranchDirection::Up, 0.0);
            assert_eq!(
                t.inference_preferred_direction(col),
                Some(branch::BranchDirection::Down)
            );
            // Merged deltas replay the same history.
            let mut merged = pseudocost::SteeringTable::new();
            let mut delta = pseudocost::SteeringDelta::new();
            delta
                .branch_inferences
                .push((col, branch::BranchDirection::Down, 2.0));
            delta
                .branch_inferences
                .push((col, branch::BranchDirection::Up, 1.0));
            merged.merge_delta(&delta);
            assert_eq!(
                merged.inference_preferred_direction(col),
                Some(branch::BranchDirection::Down)
            );
            assert_eq!(
                merged.inference_preferred_direction(column::Id::new(n + 1)),
                Some(branch::BranchDirection::Down)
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
        let entry = entry_from_means(1_000, 5_000, 4, 4);
        assert_eq!(
            pseudocost::preferred_direction(&cand, Some(&entry)),
            branch::BranchDirection::Down
        );

        let mut table = branch::PseudocostTable::new();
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
            ..cand_mid
        };

        let (mid_score, mid_origin) =
            score_candidate(&cand_mid, None, (None, None), None, &scoring);
        let (near_score, _) = score_candidate(
            &cand_near_int_high_infer,
            None,
            (None, None),
            None,
            &scoring,
        );
        let (mid_infer_score, _) =
            score_candidate(&cand_mid_with_infer, None, (None, None), None, &scoring);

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
        let obs_entry = entry_from_means(1_000_000, 1_000_000, 1, 1);
        let (obs_score, obs_origin) =
            score_candidate(&cand_mid, Some(&obs_entry), (None, None), None, &scoring);
        assert_eq!(obs_origin, branch::BranchScoreOrigin::PseudocostEstimate);
        assert!((obs_score - 0.25).abs() < 1e-8);
        let (obs_ppm, _) = score_candidate_ppm(&cand_mid, Some(&obs_entry), (None, None), &scoring);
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
            ..cand_mid
        };
        let cand_b = branch::BranchCandidate {
            col: c_small_b,
            ..cand_mid
        };
        let (sc_a, _) = score_candidate(&cand_a, None, (None, None), Some(&steering), &scoring);
        let (sc_b, _) = score_candidate(&cand_b, None, (None, None), Some(&steering), &scoring);
        assert!(sc_a > sc_b, "expected {sc_a} > {sc_b} for sub-PPM gains");
        assert!(sc_b > 1e-12);

        // Sub-unit symmetric gains (0.1 * 0.1 = 0.01) beat lopsided (0.5 * 1e-6 = 5e-7).
        let balanced_small = entry_from_means(200_000, 200_000, 2, 2);
        let lopsided_zero = entry_from_means(1_000_000, 0, 2, 2);
        let (bal_score, _) = score_candidate(
            &cand_mid,
            Some(&balanced_small),
            (None, None),
            None,
            &scoring,
        );
        let (lop_score, _) = score_candidate(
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

        let one_sided = entry_from_means(200_000, 0, 2, 0);
        let (with_global, _) = score_candidate_ppm(
            &cand_mid,
            Some(&one_sided),
            (Some(200_000), Some(400_000)),
            &scoring,
        );
        assert_eq!(with_global, 20_000);

        let mut pure_pc = scoring;
        pure_pc.mode = policy::HybridBranchMode::Pseudocost;
        let (pure_score, _) =
            score_candidate(&cand_mid_with_infer, None, (None, None), None, &pure_pc);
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
        assert!((st.conflict_norm_of(st.column(c1)) - 1.0).abs() < 1e-12);
        assert!(st.conflict_norm_of(st.column(c0)) < 1.0);
        st.record_closure(c0);
        let c0_bonus = pseudocost::SteeringTable::closure_bonus_of(st.column(c0));
        assert!(c0_bonus > 0.0 && c0_bonus < 1.0);
        st.record_inference(c0, 4.0);
        st.record_inference(c1, 2.0);
        assert!((st.inference_norm_of(st.column(c0)) - 1.0).abs() < 1e-12);
        assert!((st.inference_norm_of(st.column(c1)) - 0.5).abs() < 1e-12);

        // Multiplicative + additive auxiliary tie-break preserves ordering both for large bases
        // (`base >= 1e3`) and for zero-gain bases (`base = 1e-12`).
        let cand_low_conf = branch::BranchCandidate {
            conflict_score_ppm: 100_000,
            ..cand_mid
        };
        let cand_high_conf = branch::BranchCandidate {
            conflict_score_ppm: 900_000,
            ..cand_mid
        };
        let large_lo = pseudocost::score_from_gains(&cand_low_conf, 1e3, 1e3, None, &scoring);
        let large_hi = pseudocost::score_from_gains(&cand_high_conf, 1e3, 1e3, None, &scoring);
        assert!(large_hi > large_lo);
        let zero_lo = pseudocost::score_from_gains(&cand_low_conf, 0.0, 0.0, None, &scoring);
        let zero_hi = pseudocost::score_from_gains(&cand_high_conf, 0.0, 0.0, None, &scoring);
        assert!(zero_hi > zero_lo);

        // SteeringTable running mean is used whenever `count > 0`, even if `count != entry_obs`.
        let mut mismatch_table = branch::PseudocostTable::new();
        mismatch_table.record_observation(c0, branch::BranchDirection::Down, 1_000_000, 0);
        mismatch_table.record_observation(c0, branch::BranchDirection::Down, 1_000_000, 0);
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
        let mut steering = pseudocost::SteeringTable::new();
        let mut table = branch::PseudocostTable::new();
        let col = column::Id::new(2);

        for _ in 0..96 {
            steering.observe_per_unit(col, branch::BranchDirection::Down, 10.0);
            table.record_observation(col, branch::BranchDirection::Down, 10_000_000, 0);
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
            table.record_observation(col, branch::BranchDirection::Down, 1_000_000, 0);
        }
        let (m2, c2) = steering
            .side_mean(col, branch::BranchDirection::Down)
            .unwrap();
        assert_eq!(c2, pseudocost::EFFECTIVE_SAMPLE_CAP);
        assert!((m2 - 1.0).abs() < 0.10, "m2={m2}");
        assert!(table.entry(col).unwrap().down_ema_ppm < 1_100_000);

        // Regression: 31 zeros + 1 PPM followed by repeated 1-PPM samples climbs cleanly to 1 PPM.
        let mut stall_tbl = branch::PseudocostTable::new();
        let c_stall = column::Id::new(9);
        for _ in 0..31 {
            stall_tbl.record_observation(c_stall, branch::BranchDirection::Down, 0, 0);
        }
        for _ in 0..128 {
            stall_tbl.record_observation(c_stall, branch::BranchDirection::Down, 1, 0);
        }
        assert_eq!(stall_tbl.entry(c_stall).unwrap().down_ema_ppm, 1);
        for _ in 0..64 {
            stall_tbl.record_observation(c_stall, branch::BranchDirection::Down, 0, 0);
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
        let mut table = branch::PseudocostTable::new();
        steering.observe_per_unit(column::Id::new(0), branch::BranchDirection::Down, 0.0);
        steering.observe_per_unit(column::Id::new(0), branch::BranchDirection::Up, 0.0);
        table.record_observation(column::Id::new(0), branch::BranchDirection::Down, 0, 0);
        table.record_observation(column::Id::new(0), branch::BranchDirection::Up, 0, 0);

        let est = pseudocost::estimate(
            &table,
            Some(&steering),
            col,
            branch::BranchDirection::Down,
            0.5,
        );
        assert!(est > 0.0);
        assert!(
            global_fallback_mean(&table, branch::BranchDirection::Down)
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
            ..cand_mid
        };
        let (s_mid, _) = score_candidate(
            &cand_mid,
            None,
            (table.global_down_mean_ppm(), table.global_up_mean_ppm()),
            Some(&steering),
            &scoring,
        );
        let (s_near, _) = score_candidate(
            &cand_near,
            None,
            (table.global_down_mean_ppm(), table.global_up_mean_ppm()),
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
        let mut table = branch::PseudocostTable::new();
        let mut steering = pseudocost::SteeringTable::new();
        for col in [c0, c1, c2, c3] {
            for _ in 0..pseudocost::EFFECTIVE_SAMPLE_CAP {
                table.record_observation(col, branch::BranchDirection::Down, 1_000_000, 0);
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
            let mut t = branch::PseudocostTable::new();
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
        let mut table = branch::PseudocostTable::new();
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

        let (gd, gu) = pseudocost::scoring::resolved_global_priors(&table, Some(&steering));
        let distances = [0.0_f64, 0.25, 0.5, 0.75, 1.0];
        for c in [c_both, c_down_only, c_none] {
            let entry = table.entry(c);
            let st_col = steering.column(c);
            for &dist in &distances {
                let d_fast = pseudocost::scoring::estimate_with_entries(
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

                let u_fast = pseudocost::scoring::estimate_with_entries(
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
                let fast_score = pseudocost::scoring::score_from_gains_with_col(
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
        assert!((st.conflict_norm_of(st.column(c0)) - 1.0).abs() < 1e-12);
        st.bump_conflict(c1, 5e99);
        st.bump_conflict(c1, 6e99);
        assert!(st.has_conflicts());
        assert!((st.conflict_norm_of(st.column(c1)) - 1.0).abs() < 1e-12);
        assert!(st.conflict_norm_of(st.column(c0)) < 1e-12);

        st.record_inference(c0, 3.0);
        st.record_inference(c0, 1.0);
        assert!((st.inference_norm_of(st.column(c0)) - 1.0).abs() < 1e-12);
        st.record_inference(c2, 5e99);
        st.record_inference(c2, 6e99);
        assert!(st.has_inferences());
        assert!((st.inference_norm_of(st.column(c2)) - 1.0).abs() < 1e-12);
        assert!(st.inference_norm_of(st.column(c0)) < 1e-12);
    }

    #[test]
    fn steering_table_remapped_carries_gains_recomputes_globals_and_clears_aux_scores() {
        let mut st = pseudocost::SteeringTable::new();
        let id = column::Id::new;
        let down = branch::BranchDirection::Down;
        let up = branch::BranchDirection::Up;

        // Kept non-colliding column with sub-PPM precision.
        st.observe_per_unit(id(0), down, 2e-4);
        st.observe_per_unit(id(0), up, 5e-4);
        st.bump_conflict(id(0), 2.0);
        st.record_inference(id(0), 4.0);
        st.record_closure(id(0));
        st.observe_branch_inferences(id(0), down, 3.0);
        st.observe_branch_inferences(id(0), up, 1.0);

        // Two columns colliding onto destination slot 4; later slot wins without double-counting
        // globals.
        st.observe_per_unit(id(1), down, 9.0);
        st.observe_per_unit(id(1), up, 7.0);
        st.observe_per_unit(id(6), down, 1.5);
        st.observe_per_unit(id(6), up, 2.5);

        // Dropped column whose gains must leave the global means.
        st.observe_per_unit(id(2), down, 100.0);
        st.observe_per_unit(id(2), up, 200.0);

        // Aux-only column mapped to slot 5 must not allocate a slot.
        st.bump_conflict(id(3), 5.0);
        st.record_inference(id(3), 6.0);
        st.record_closure(id(3));
        st.observe_branch_inferences(id(3), up, 8.0);

        let out = st.remapped(|col| match col.get() {
            0 => Some(id(10)),
            1 | 6 => Some(id(4)),
            3 => Some(id(5)),
            _ => None,
        });

        assert_eq!(out.side_mean(id(10), down), Some((2e-4, 1)));
        assert_eq!(out.side_mean(id(10), up), Some((5e-4, 1)));
        assert_eq!(out.side_mean(id(4), down), Some((1.5, 1)));
        assert_eq!(out.side_mean(id(4), up), Some((2.5, 1)));
        assert!(out.column(id(5)).is_none());

        let (g_down, g_down_cnt) = out.global_mean(down).expect("global down");
        let (g_up, g_up_cnt) = out.global_mean(up).expect("global up");
        assert_eq!(g_down_cnt, 2);
        assert_eq!(g_up_cnt, 2);
        assert!((g_down - (2e-4 + 1.5) / 2.0).abs() < 1e-9);
        assert!((g_up - (5e-4 + 2.5) / 2.0).abs() < 1e-9);

        assert!(!out.has_conflicts());
        assert!(!out.has_inferences());
        assert_eq!(out.conflict_norm_of(out.column(id(10))), 0.0);
        assert_eq!(out.inference_norm_of(out.column(id(10))), 0.0);
        assert_eq!(
            pseudocost::SteeringTable::closure_bonus_of(out.column(id(10))),
            0.0
        );
        assert_eq!(out.inference_preferred_direction(id(10)), None);
    }
}
