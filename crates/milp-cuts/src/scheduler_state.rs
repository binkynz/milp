//! Mutable per-node, LP history, cumulative total, and flushed checkpoint state for
//! [`crate::scheduler::CutScheduler`].

use milp_core::clock;
use milp_core::model::ratio;

use crate::{cut, scheduler, settings};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RoundOrder {
    First,
    Subsequent,
}

pub(crate) const BASE_MIN_EFFICACY: f64 = 1e-4;
pub(crate) const PRESSURE_MILLE_U64: u64 = 1_000;
pub(crate) const PRESSURE_MILLE_U32: u32 = 1_000;
const PRESSURE_MILLE_F64: f64 = 1_000.0;
const EFFICACY_SEGMENT_SPAN_U32: u32 = 100;
const EFFICACY_SEGMENT_SPAN_F64: f64 = 100.0;
const EFFICACY_MAX_SEGMENT: usize = 10;
const MAX_EFFICACY: f64 = 1e-2;
const COSINE_SCALE_SLOPE: f64 = 0.5;
const COSINE_SCALE_MIN: f64 = 0.5;
const COSINE_SCALE_MAX: f64 = 1.0;
const ROUND_CAP_MIN_MILLE: u32 = 350;
const ROUND_CAP_SPAN_MILLE: u64 = 650;
const REL_GAIN_SCORE_SCALE: f64 = 100_000.0;
const MAX_REL_GAIN_SCORE: f64 = 1_000_000.0;
const GRID_STEP_BONUS: u64 = 500;
const EXPLORATION_FLOOR_WORK: u64 = 16_384;
const EXPLORATION_ROUNDS: u64 = 2;
const EXPLORATION_WEIGHT: u64 = 1_000;
const ACCEPTED_WEIGHT: u64 = 100;
const EFFICACY_BONUS_DIVISOR: u128 = 10;
const PRIOR_WEIGHT: u64 = 1;
const MIN_FAMILY_FLOOR_WORK: u64 = 4_096;
const COOLDOWN_ZERO_ROUNDS: u16 = 2;
const RETIRE_ZERO_ROUNDS: u16 = 10;
const MAX_COOLDOWN_EXP: u16 = 3;
const WAKE_REL_GAIN: f64 = 5e-3;
const MIN_ROUND_CAP_SCALE: ratio::Ratio =
    match ratio::Ratio::new(ROUND_CAP_MIN_MILLE, PRESSURE_MILLE_U32) {
        Ok(r) => r,
        Err(_) => ratio::Ratio::ZERO,
    };
const EFFICACY_KNOTS: [f64; 11] = [
    1e-4,
    1.584_893_192_461_113_4e-4,
    2.511_886_431_509_58e-4,
    3.981_071_705_534_973_5e-4,
    6.309_573_444_801_934e-4,
    1e-3,
    1.584_893_192_461_113_4e-3,
    2.511_886_431_509_58e-3,
    3.981_071_705_534_973e-3,
    6.309_573_444_801_934e-3,
    1e-2,
];

pub(crate) fn density_from_pressure(pressure: ratio::Ratio) -> (f64, f64, ratio::Ratio) {
    let num = u64::from(pressure.numerator());
    let den = u64::from(pressure.denominator().get());
    let clamped = (num.saturating_mul(PRESSURE_MILLE_U64) / den).min(PRESSURE_MILLE_U64);
    let clamped_u32 = u32::try_from(clamped).unwrap_or(PRESSURE_MILLE_U32);
    let segment = usize::try_from(clamped_u32 / EFFICACY_SEGMENT_SPAN_U32)
        .unwrap_or(EFFICACY_MAX_SEGMENT)
        .min(EFFICACY_MAX_SEGMENT);
    let min_efficacy = if segment >= EFFICACY_MAX_SEGMENT {
        MAX_EFFICACY
    } else {
        let lo = EFFICACY_KNOTS
            .get(segment)
            .copied()
            .unwrap_or(BASE_MIN_EFFICACY);
        let hi = EFFICACY_KNOTS
            .get(segment + 1)
            .copied()
            .unwrap_or(MAX_EFFICACY);
        let t = f64::from(clamped_u32 % EFFICACY_SEGMENT_SPAN_U32) / EFFICACY_SEGMENT_SPAN_F64;
        lo + (hi - lo) * t
    };
    let frac = f64::from(clamped_u32) / PRESSURE_MILLE_F64;
    let max_cosine_scale =
        (COSINE_SCALE_MAX - COSINE_SCALE_SLOPE * frac).clamp(COSINE_SCALE_MIN, COSINE_SCALE_MAX);
    let scale_milli = u32::try_from(
        PRESSURE_MILLE_U64
            .saturating_sub(clamped.saturating_mul(ROUND_CAP_SPAN_MILLE) / PRESSURE_MILLE_U64),
    )
    .unwrap_or(ROUND_CAP_MIN_MILLE);
    let round_cap_scale =
        ratio::Ratio::new(scale_milli, PRESSURE_MILLE_U32).unwrap_or(MIN_ROUND_CAP_SCALE);

    (min_efficacy, max_cosine_scale, round_cap_scale)
}

/// Active node and per-round cursor buffers inside [`scheduler::CutScheduler`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NodeRoundState {
    pub(crate) mode: scheduler::ContextMode,
    pub(crate) round_index: u64,
    pub(crate) dual_stalls: u16,
    pub(crate) round_work: [u64; cut::SEPARATOR_COUNT],
    pub(crate) round_applied: [u32; cut::SEPARATOR_COUNT],
}

impl NodeRoundState {
    pub(crate) const fn new() -> Self {
        Self {
            mode: scheduler::ContextMode::Root,
            round_index: 0,
            dual_stalls: 0,
            round_work: [0; cut::SEPARATOR_COUNT],
            round_applied: [0; cut::SEPARATOR_COUNT],
        }
    }

    pub(crate) fn enter(&mut self, mode: scheduler::ContextMode) {
        self.mode = mode;
        self.round_index = 0;
        self.dual_stalls = 0;
        self.reset_round();
    }

    pub(crate) fn reset_round(&mut self) {
        self.round_work = [0; cut::SEPARATOR_COUNT];
        self.round_applied = [0; cut::SEPARATOR_COUNT];
    }
}

/// Opening, last, and smoothed rolling LP resolve work driving separation budgets and density
/// control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LpWorkHistory {
    pub(crate) initial: u64,
    pub(crate) last: u64,
    pub(crate) rolling: u64,
}

impl LpWorkHistory {
    pub(crate) const fn new(initial_lp_work: u64) -> Self {
        Self {
            initial: initial_lp_work,
            last: initial_lp_work,
            rolling: initial_lp_work,
        }
    }

    pub(crate) fn seed_opening(&mut self, lp_work: u64) {
        if lp_work > self.last {
            self.last = lp_work;
            self.initial = self.initial.max(lp_work);
            self.rolling = self.rolling.max(lp_work);
        }
    }

    pub(crate) fn record_lp(&mut self, lp_work: u64, order: RoundOrder) {
        if lp_work > 0 {
            self.last = lp_work;
            self.rolling = if order == RoundOrder::First || self.rolling == 0 {
                lp_work
            } else {
                self.rolling.saturating_mul(3).saturating_add(lp_work) / 4
            };
        }
    }
}

/// Persistent cumulative cross-node family and work counters inside
/// [`scheduler::CutScheduler`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SchedulerTotals {
    pub(crate) stats: [scheduler::FamilyStats; cut::SEPARATOR_COUNT],
    pub(crate) nodes_visited: u64,
    pub(crate) rounds_completed: u64,
    pub(crate) total_lp_work: u64,
    pub(crate) total_cut_work: u64,
}

impl SchedulerTotals {
    pub(crate) const fn new(initial_lp_work: u64) -> Self {
        Self {
            stats: [scheduler::FamilyStats::new(); cut::SEPARATOR_COUNT],
            nodes_visited: 1,
            rounds_completed: 0,
            total_lp_work: initial_lp_work,
            total_cut_work: 0,
        }
    }

    pub(crate) fn observe(&mut self, obs: scheduler::SeparationObservation) {
        let idx = obs.slot.index();
        if let Some(entry) = self.stats.get_mut(idx) {
            entry.work_spent = entry.work_spent.saturating_add(obs.work_spent);
            entry.cuts_generated = entry
                .cuts_generated
                .saturating_add(u64::from(obs.generated));
            entry.cuts_applied = entry.cuts_applied.saturating_add(u64::from(obs.applied));
            entry.efficacy_milli_sum = entry
                .efficacy_milli_sum
                .saturating_add(u128::from(obs.efficacy_milli_sum));
        }
        self.total_cut_work = self.total_cut_work.saturating_add(obs.work_spent);
    }

    pub(crate) fn record_round(
        &mut self,
        pressure: &mut LpWorkHistory,
        round_work: &[u64; cut::SEPARATOR_COUNT],
        round_applied: &[u32; cut::SEPARATOR_COUNT],
        summary: scheduler::RoundOutcomeSummary,
    ) -> f64 {
        self.total_lp_work = self.total_lp_work.saturating_add(summary.lp_work);
        let round_order = if self.rounds_completed == 0 {
            RoundOrder::First
        } else {
            RoundOrder::Subsequent
        };
        pressure.record_lp(summary.lp_work, round_order);

        let clean_delta = if summary.dual_bound_delta.is_finite() && summary.dual_bound_delta > 0.0
        {
            summary.dual_bound_delta
        } else {
            0.0
        };
        let clean_ref = if summary.reference_gap.is_finite() && summary.reference_gap > 1.0 {
            summary.reference_gap
        } else {
            1.0
        };
        let rel_gain = clean_delta / clean_ref;
        let base_score = (rel_gain * REL_GAIN_SCORE_SCALE)
            .round()
            .clamp(0.0, MAX_REL_GAIN_SCORE) as u64;
        let step_bonus = match summary.grid_step {
            scheduler::GridStep::Stepped => GRID_STEP_BONUS,
            scheduler::GridStep::None => 0_u64,
        };
        let total_score = base_score.saturating_add(step_bonus);
        let total_applied: u64 = round_applied
            .iter()
            .map(|&c| u64::from(c))
            .fold(0_u64, u64::saturating_add);
        let wake_early =
            summary.grid_step == scheduler::GridStep::Stepped || rel_gain >= WAKE_REL_GAIN;

        for idx in 0..cut::SEPARATOR_COUNT {
            let ran_work = round_work.get(idx).copied().unwrap_or(0);
            let applied = round_applied.get(idx).copied().unwrap_or(0);
            let Some(entry) = self.stats.get_mut(idx) else {
                continue;
            };
            if applied > 0 && total_applied > 0 && total_score > 0 {
                let share = u128::from(total_score).saturating_mul(u128::from(applied))
                    / u128::from(total_applied);
                entry.dual_gain_score = entry
                    .dual_gain_score
                    .saturating_add(u64::try_from(share).unwrap_or(u64::MAX));
            }
            if applied > 0 {
                entry.zero_rounds = 0;
                entry.state = scheduler::FamilyLifecycle::Active;
            } else if ran_work > 0 {
                advance_zero_round(entry, 1);
            } else if let scheduler::FamilyLifecycle::Cooldown { rounds_left } = entry.state {
                step_cooldown(entry, rounds_left, wake_early);
            }
        }

        rel_gain
    }

    pub(crate) fn wake_all(&mut self) {
        for entry in &mut self.stats {
            entry.state = scheduler::FamilyLifecycle::Active;
            entry.zero_rounds = 0;
        }
    }

    pub(crate) fn epoch_stats(&self) -> scheduler::SchedulerEpochStats {
        let mut total_generated = 0_u64;
        let mut total_applied = 0_u64;
        for entry in &self.stats {
            total_generated = total_generated.saturating_add(entry.cuts_generated);
            total_applied = total_applied.saturating_add(entry.cuts_applied);
        }

        scheduler::SchedulerEpochStats {
            nodes_visited: self.nodes_visited,
            rounds_completed: self.rounds_completed,
            total_generated,
            total_applied,
            total_cut_work: self.total_cut_work,
            total_lp_work: self.total_lp_work,
        }
    }

    pub(crate) fn allocate_round(
        &self,
        active: settings::FamilyMask,
        round_budget: u64,
    ) -> [u64; cut::SEPARATOR_COUNT] {
        let mut weights = [0_u64; cut::SEPARATOR_COUNT];
        let mut active_count = 0_u64;
        let mut total_weight = 0_u128;

        for slot in cut::SeparatorSlot::ALL {
            let idx = slot.index();
            let Some(entry) = self.stats.get(idx) else {
                continue;
            };
            if !active.runs(slot) || entry.state != scheduler::FamilyLifecycle::Active {
                continue;
            }
            let w = self.bandit_weight(entry);
            if let Some(cell) = weights.get_mut(idx) {
                *cell = w;
            }
            active_count = active_count.saturating_add(1);
            total_weight = total_weight.saturating_add(u128::from(w));
        }

        let mut family_budgets = [0_u64; cut::SEPARATOR_COUNT];
        if active_count == 0 || total_weight == 0 {
            return family_budgets;
        }

        let min_share = (round_budget / active_count).min(MIN_FAMILY_FLOOR_WORK);
        let exploration = self.rounds_completed < EXPLORATION_ROUNDS;
        let equal_share = (round_budget / active_count.max(1)).max(1);
        for (idx, &w) in weights.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let proportional =
                u128::from(round_budget).saturating_mul(u128::from(w)) / total_weight;
            let raw = u64::try_from(proportional)
                .unwrap_or(round_budget)
                .max(min_share);
            let budget = if exploration {
                raw.max(equal_share)
            } else {
                raw
            }
            .min(round_budget);
            if let Some(cell) = family_budgets.get_mut(idx) {
                *cell = budget;
            }
        }

        family_budgets
    }

    pub(crate) fn merge_workers(
        &mut self,
        pressure: &mut LpWorkHistory,
        snapshots: &[scheduler::WorkerCutSnapshot],
    ) {
        let mut ordered: Vec<&scheduler::WorkerCutSnapshot> = snapshots.iter().collect();
        ordered.sort_by_key(|snap| snap.worker);
        for snap in ordered {
            let had_prior_rounds = self.rounds_completed > 0;
            self.nodes_visited = self.nodes_visited.saturating_add(snap.nodes_visited);
            self.rounds_completed = self.rounds_completed.saturating_add(snap.rounds_completed);
            self.total_lp_work = self.total_lp_work.saturating_add(snap.lp_work);
            self.total_cut_work = self.total_cut_work.saturating_add(snap.cut_work);
            if snap.rounds_completed > 0 && snap.lp_work > 0 {
                let order = if had_prior_rounds {
                    RoundOrder::Subsequent
                } else {
                    RoundOrder::First
                };
                let avg_lp = (snap.lp_work / snap.rounds_completed).max(1);
                pressure.record_lp(avg_lp, order);
            }
            let snap_dual_gain = snap.per_family.iter().any(|d| d.dual_gain_score > 0);
            for (dst, delta) in self.stats.iter_mut().zip(snap.per_family.iter()) {
                dst.work_spent = dst.work_spent.saturating_add(delta.work_spent);
                dst.cuts_generated = dst.cuts_generated.saturating_add(delta.cuts_generated);
                dst.cuts_applied = dst.cuts_applied.saturating_add(delta.cuts_applied);
                dst.efficacy_milli_sum = dst
                    .efficacy_milli_sum
                    .saturating_add(delta.efficacy_milli_sum);
                dst.dual_gain_score = dst.dual_gain_score.saturating_add(delta.dual_gain_score);
                if snap.rounds_completed > 0 {
                    if delta.cuts_applied > 0 {
                        dst.zero_rounds = 0;
                        dst.state = scheduler::FamilyLifecycle::Active;
                    } else if delta.work_spent > 0 {
                        let inc = u16::try_from(snap.rounds_completed.min(u64::from(u16::MAX)))
                            .unwrap_or(1)
                            .max(1);
                        advance_zero_round(dst, inc);
                    } else if let scheduler::FamilyLifecycle::Cooldown { rounds_left } = dst.state {
                        step_cooldown(dst, rounds_left, snap_dual_gain);
                    }
                }
            }
        }
    }

    fn bandit_weight(&self, entry: &scheduler::FamilyStats) -> u64 {
        if self.rounds_completed < EXPLORATION_ROUNDS || entry.work_spent < EXPLORATION_FLOOR_WORK {
            return EXPLORATION_WEIGHT;
        }
        let mean_eff_bonus =
            u64::try_from(u128::from(entry.mean_efficacy_milli()) / EFFICACY_BONUS_DIVISOR)
                .unwrap_or(u64::MAX);
        let reward = entry
            .dual_gain_score
            .saturating_add(entry.cuts_applied.saturating_mul(ACCEPTED_WEIGHT))
            .saturating_add(mean_eff_bonus)
            .saturating_add(PRIOR_WEIGHT);
        let work_k = (entry.work_spent / 1_024).max(1);

        (reward / work_k).max(1)
    }
}

/// Flushed epoch-barrier checkpoint for computing incremental [`scheduler::WorkerCutSnapshot`]
/// deltas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FlushedBaseline {
    pub(crate) stats: [scheduler::FamilyDelta; cut::SEPARATOR_COUNT],
    pub(crate) nodes: u64,
    pub(crate) rounds: u64,
    pub(crate) lp_work: u64,
    pub(crate) cut_work: u64,
}

impl FlushedBaseline {
    pub(crate) const fn new(initial_lp_work: u64) -> Self {
        Self {
            stats: [scheduler::FamilyDelta::new(); cut::SEPARATOR_COUNT],
            nodes: 0,
            rounds: 0,
            lp_work: initial_lp_work,
            cut_work: 0,
        }
    }

    pub(crate) fn from_totals(totals: &SchedulerTotals) -> Self {
        let mut stats = [scheduler::FamilyDelta::new(); cut::SEPARATOR_COUNT];
        for (dst, cur) in stats.iter_mut().zip(totals.stats.iter()) {
            *dst = scheduler::FamilyDelta {
                work_spent: cur.work_spent(),
                cuts_generated: cur.cuts_generated(),
                cuts_applied: cur.cuts_applied(),
                efficacy_milli_sum: cur.efficacy_milli_sum(),
                dual_gain_score: cur.dual_gain_score(),
            };
        }

        Self {
            stats,
            nodes: totals.nodes_visited,
            rounds: totals.rounds_completed,
            lp_work: totals.total_lp_work,
            cut_work: totals.total_cut_work,
        }
    }

    pub(crate) fn take_delta(
        &mut self,
        totals: &SchedulerTotals,
        worker: clock::WorkerId,
    ) -> scheduler::WorkerCutSnapshot {
        let mut per_family = [scheduler::FamilyDelta::new(); cut::SEPARATOR_COUNT];
        for ((dst, cur), flushed) in per_family
            .iter_mut()
            .zip(totals.stats.iter())
            .zip(self.stats.iter_mut())
        {
            *dst = scheduler::FamilyDelta {
                work_spent: cur.work_spent().saturating_sub(flushed.work_spent),
                cuts_generated: cur.cuts_generated().saturating_sub(flushed.cuts_generated),
                cuts_applied: cur.cuts_applied().saturating_sub(flushed.cuts_applied),
                efficacy_milli_sum: cur
                    .efficacy_milli_sum()
                    .saturating_sub(flushed.efficacy_milli_sum),
                dual_gain_score: cur
                    .dual_gain_score()
                    .saturating_sub(flushed.dual_gain_score),
            };
            *flushed = scheduler::FamilyDelta {
                work_spent: cur.work_spent(),
                cuts_generated: cur.cuts_generated(),
                cuts_applied: cur.cuts_applied(),
                efficacy_milli_sum: cur.efficacy_milli_sum(),
                dual_gain_score: cur.dual_gain_score(),
            };
        }
        let snap = scheduler::WorkerCutSnapshot {
            worker,
            nodes_visited: totals.nodes_visited.saturating_sub(self.nodes),
            rounds_completed: totals.rounds_completed.saturating_sub(self.rounds),
            lp_work: totals.total_lp_work.saturating_sub(self.lp_work),
            cut_work: totals.total_cut_work.saturating_sub(self.cut_work),
            per_family,
        };
        self.nodes = totals.nodes_visited;
        self.rounds = totals.rounds_completed;
        self.lp_work = totals.total_lp_work;
        self.cut_work = totals.total_cut_work;

        snap
    }
}

fn advance_zero_round(entry: &mut scheduler::FamilyStats, count: u16) {
    entry.zero_rounds = entry.zero_rounds.saturating_add(count);
    if entry.zero_rounds >= RETIRE_ZERO_ROUNDS {
        entry.state = scheduler::FamilyLifecycle::Retired;
    } else if entry.zero_rounds >= COOLDOWN_ZERO_ROUNDS {
        let exp = entry
            .zero_rounds
            .saturating_sub(COOLDOWN_ZERO_ROUNDS)
            .min(MAX_COOLDOWN_EXP);
        let rounds_left = 1_u16 << exp;
        entry.state = scheduler::FamilyLifecycle::Cooldown { rounds_left };
    }
}

fn step_cooldown(entry: &mut scheduler::FamilyStats, rounds_left: u16, wake_early: bool) {
    if wake_early || rounds_left <= 1 {
        entry.state = scheduler::FamilyLifecycle::Active;
    } else {
        entry.state = scheduler::FamilyLifecycle::Cooldown {
            rounds_left: rounds_left.saturating_sub(1),
        };
    }
}
