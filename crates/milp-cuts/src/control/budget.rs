//! Per-round and per-family deterministic work budget allocation for [`super::CutLoopController`].

use milp_core::util;
use milp_model::kernel::cut;

use super::record;
use crate::settings;

impl super::CutLoopController {
    /// Root work a family is funded with: its measured cost per accepted cut while its latest
    /// yielding round moved the bound past tail-off, else zero.
    #[must_use]
    pub fn funding_floor(&self, slot: cut::SeparatorSlot) -> u64 {
        if self.shape.mode != super::ContextMode::Root
            || !self.scheduling.funded_families.contains(slot)
        {
            return 0;
        }
        self.scheduling
            .family_cut_cost
            .get(slot.bit() as usize)
            .copied()
            .unwrap_or(0)
            .min(self.ledger.remaining_total_work)
    }

    /// Returns whether the previous completed round consisted mostly of long dense cuts.
    pub(super) const fn last_round_dense(&self) -> bool {
        self.scheduling.last_round_dense
    }

    /// Returns whether `slot` was already escalated without a cut being accepted from it since.
    pub(super) fn escalated_dry(&self, slot: cut::SeparatorSlot) -> bool {
        self.scheduling.escalated_families.contains(slot)
    }

    /// Returns separation work left in the loop ledger, before the running round is charged.
    pub(super) const fn remaining_ledger_work(&self) -> u64 {
        self.ledger.remaining_total_work
    }

    /// Attaches a deterministic priority ordering over active cutting-plane families for the next
    /// round, filling any remaining canonical slots in default order.
    #[must_use]
    pub fn with_family_order(mut self, ranked: &[cut::SeparatorSlot]) -> Self {
        let mut order = [cut::SeparatorSlot::Gomory; cut::SeparatorSlot::ALL.len()];
        let mut used = settings::FamilyMask::new(0);
        let mut cursor = 0_usize;
        for &slot in ranked {
            if !used.contains(slot)
                && let Some(dst) = order.get_mut(cursor)
            {
                *dst = slot;
                used = used.with(slot);
                cursor = cursor.saturating_add(1);
            }
        }
        for slot in [
            cut::SeparatorSlot::Gomory,
            cut::SeparatorSlot::Knapsack,
            cut::SeparatorSlot::Mir,
            cut::SeparatorSlot::Clique,
            cut::SeparatorSlot::ZeroHalf,
            cut::SeparatorSlot::Flow,
            cut::SeparatorSlot::StrongCg,
            cut::SeparatorSlot::Implied,
            cut::SeparatorSlot::Cglp,
        ] {
            if !used.contains(slot)
                && let Some(dst) = order.get_mut(cursor)
            {
                *dst = slot;
                used = used.with(slot);
                cursor = cursor.saturating_add(1);
            }
        }
        self.scheduling.family_order = Some(order);
        self
    }

    /// Returns the deterministic execution order across all nine separator slots for this context.
    #[must_use]
    pub fn separation_order(&self) -> [cut::SeparatorSlot; cut::SeparatorSlot::ALL.len()] {
        self.scheduling.family_order.unwrap_or([
            cut::SeparatorSlot::Gomory,
            cut::SeparatorSlot::Knapsack,
            cut::SeparatorSlot::Mir,
            cut::SeparatorSlot::Clique,
            cut::SeparatorSlot::ZeroHalf,
            cut::SeparatorSlot::Flow,
            cut::SeparatorSlot::StrongCg,
            cut::SeparatorSlot::Implied,
            cut::SeparatorSlot::Cglp,
        ])
    }

    /// Seeds family streak/yield priors from cumulative [`crate::pool::CutPool`] accepted cut counts so
    /// tight per-node separation rounds prioritize families already proven productive on this model.
    pub fn seed_from_pool_history(
        &mut self,
        accepted_by_slot: &[u64; cut::SeparatorSlot::ALL.len()],
    ) {
        let total: u64 = accepted_by_slot.iter().copied().sum();
        if total == 0 {
            return;
        }
        for slot in cut::SeparatorSlot::ALL {
            let acc = accepted_by_slot
                .get(slot.bit() as usize)
                .copied()
                .unwrap_or(0);
            if let Some(track) = self.state.family_track_mut(slot) {
                track.applied = acc;
                track.zero_streak = if acc == 0 { 2 } else { 0 };
            }
        }
    }

    /// Returns the current round [`super::RoundBudget`] combining smooth ROI scaling, cut cap, and
    /// nonzero limits without any abrupt row-count cutoffs.
    #[must_use]
    pub fn next_round_budget(&self) -> super::RoundBudget {
        if !self.state.cuts_active || self.ledger.remaining_total_work == 0 {
            return super::RoundBudget::new(0, 0, 0);
        }
        let base_cuts = u64::from(self.cfg.policy.budget.cuts_cap.get());
        let cuts_scaled = match self.shape.mode {
            super::ContextMode::Root => {
                // Allow up to ~1.5% (`rows / 64`) of LP rows per root round, floored at
                // `base_cuts` and capped at `2 * base_cuts` so large LPs tighten smoothly
                // without bloating small or medium models.
                let prop = util::sat_u64(self.shape.row_count / 64);
                let root_target = prop.clamp(base_cuts, base_cuts.saturating_mul(2));
                usize::try_from(root_target).unwrap_or(128).max(1)
            }
            super::ContextMode::TreeNode { .. } => {
                let scaled = base_cuts.saturating_mul(self.shape.roi_factor_ppm) / 1_000_000;
                usize::try_from(scaled).unwrap_or(64).max(1)
            }
        };
        let nnz_cap = self
            .shape
            .row_count
            .max(1)
            .saturating_add(self.shape.col_count)
            .saturating_mul(usize::try_from(self.cfg.policy.budget.nnz_mult.get()).unwrap_or(8));

        let (floor, raw_round_budget) = match self.shape.mode {
            super::ContextMode::Root => {
                let lp_anchor = self.ledger.lp_work_rolling.max(self.ledger.lp_work_initial);
                let floor = (lp_anchor / 2).clamp(super::TINY_WORK_FLOOR, super::ROOT_BASE_FLOOR);
                let lp_cut_equiv = record::lp_cut_equivalent(lp_anchor, 1);
                let raw = lp_cut_equiv.saturating_add(floor);
                (floor, raw)
            }
            super::ContextMode::TreeNode { .. } => {
                let rounds_left = u64::from(
                    self.effective_max_rounds()
                        .saturating_sub(self.state.counters.rounds_completed)
                        .max(1),
                );
                let horizon = rounds_left.min(4);
                let raw = (self.ledger.remaining_total_work / horizon).max(
                    self.ledger.remaining_total_work.min(
                        super::MIN_FAMILY_FLOOR_WORK
                            .saturating_mul(u64::from(self.cfg.families.count().max(1))),
                    ),
                );
                let floor = (self.cfg.policy.budget.work_cap_floor.sub_ticks() / 4)
                    .max(super::MIN_FAMILY_FLOOR_WORK);
                (floor, raw)
            }
        };
        let lp_ref = self
            .ledger
            .cumulative_lp_work
            .max(self.ledger.lp_work_initial);
        let lp_ref_cut = record::lp_cut_equivalent(lp_ref, 1).max(floor);
        let per_round_work = if self.state.totals.work_spent <= lp_ref_cut {
            raw_round_budget
        } else {
            let min_floor = (floor / 4).min(raw_round_budget).max(1);
            let scaled = u128::from(raw_round_budget).saturating_mul(u128::from(lp_ref_cut))
                / u128::from(self.state.totals.work_spent.max(1));
            u64::try_from(scaled)
                .unwrap_or(raw_round_budget)
                .clamp(min_floor, raw_round_budget)
        }
        .min(self.ledger.remaining_total_work);
        let funded = cut::SeparatorSlot::ALL
            .into_iter()
            .map(|slot| self.funding_floor(slot))
            .fold(0_u64, u64::saturating_add)
            .min(self.ledger.remaining_total_work);

        super::RoundBudget::new(cuts_scaled, nnz_cap.max(1), per_round_work.max(funded))
    }

    /// Records per-family yields observed during a round so unproductive separators enter a bounded
    /// cooldown window and productive families receive proportional headroom.
    pub fn observe_round_families(
        &mut self,
        generated: &[Option<usize>; cut::SeparatorSlot::ALL.len()],
        accepted: &[cut::Cut],
        work_by_family: &[Option<u64>; cut::SeparatorSlot::ALL.len()],
    ) {
        self.scheduling.last_round_dense = is_dense_round(accepted);
        let mut acc_by_slot = [0_u64; cut::SeparatorSlot::ALL.len()];
        for c in accepted {
            let idx = c.slot().bit() as usize;
            if let Some(slot_ref) = acc_by_slot.get_mut(idx) {
                *slot_ref = slot_ref.saturating_add(1);
            }
        }
        for slot in cut::SeparatorSlot::ALL {
            let idx = slot.bit() as usize;
            let acc_cnt = acc_by_slot.get(idx).copied().unwrap_or(0);
            if let Some(track) = self.state.family_track_mut(slot) {
                track.last_round_applied = acc_cnt;
            }
            let ran = generated.get(idx).copied().flatten().is_some();
            if let Some(cell) = self.scheduling.last_round_ran.get_mut(idx) {
                *cell = ran;
            }
            if acc_cnt > 0 {
                let spent = work_by_family.get(idx).copied().flatten().unwrap_or(0);
                if let Some(cost) = self.scheduling.family_cut_cost.get_mut(idx) {
                    *cost = spent.checked_div(acc_cnt).unwrap_or(spent);
                }
                if let Some(grace) = self.scheduling.family_starved_grace.get_mut(idx) {
                    *grace = 0;
                }
                self.scheduling.escalated_families =
                    self.scheduling.escalated_families.without(slot);
                if let Some(track) = self.state.family_track_mut(slot) {
                    track.zero_streak = 0;
                    track.cooldown_left = 0;
                    track.applied = track.applied.saturating_add(acc_cnt);
                }
            } else if ran {
                self.scheduling.funded_families = self.scheduling.funded_families.without(slot);
                let grace_avail = self
                    .scheduling
                    .family_starved_grace
                    .get(idx)
                    .copied()
                    .is_some_and(|g| g < super::MAX_STARVED_GRACE_ROUNDS);
                if self.scheduling.starved_families.contains(slot) && grace_avail {
                    if let Some(grace) = self.scheduling.family_starved_grace.get_mut(idx) {
                        *grace = grace.saturating_add(1);
                    }
                    if let Some(track) = self.state.family_track_mut(slot) {
                        track.zero_streak = track.zero_streak.max(1);
                        track.cooldown_left = 0;
                    }
                } else if let Some(track) = self.state.family_track_mut(slot) {
                    track.zero_streak = track.zero_streak.saturating_add(1);
                    if track.zero_streak >= super::RETIRE_ZERO_ROUNDS {
                        track.cooldown_left = 0;
                    } else if track.zero_streak >= super::COOLDOWN_ZERO_ROUNDS {
                        let exp = track
                            .zero_streak
                            .saturating_sub(super::COOLDOWN_ZERO_ROUNDS)
                            .min(super::MAX_COOLDOWN_EXP);
                        track.cooldown_left = 1_u32 << exp;
                    }
                }
            }
        }
        self.scheduling.starved_families = settings::FamilyMask::new(0);
    }

    /// Allocates deterministic per-family work budgets across active separators in `families`,
    /// reserving at least `MIN_FAMILY_FLOOR_WORK` per productive active family and smoothly
    /// tapering consecutive zero-yield families so productive generators are never starved.
    #[must_use]
    pub fn allocate_family_budgets(
        &self,
        families: settings::FamilyMask,
        total_round_work: u64,
    ) -> [Option<u64>; cut::SeparatorSlot::ALL.len()] {
        self.allocate_family_budgets_in_round(families, families, total_round_work, 1_000_000)
    }

    /// Allocates deterministic per-family work budgets for `remaining` families while evaluating
    /// productivity across `active_in_round` (avoiding end-of-round floor resets on decayed trailing
    /// separators) and smoothly scaling pure-integer families by `int_ratio_ppm`.
    #[must_use]
    pub fn allocate_family_budgets_in_round(
        &self,
        remaining: settings::FamilyMask,
        active_in_round: settings::FamilyMask,
        total_round_work: u64,
        int_ratio_ppm: u64,
    ) -> [Option<u64>; cut::SeparatorSlot::ALL.len()] {
        let active: Vec<cut::SeparatorSlot> = cut::SeparatorSlot::ALL
            .into_iter()
            .filter(|&slot| remaining.contains(slot))
            .collect();
        let mut alloc = [None; cut::SeparatorSlot::ALL.len()];
        if active.is_empty() || total_round_work == 0 {
            return alloc;
        }
        let any_productive = cut::SeparatorSlot::ALL.into_iter().any(|slot| {
            let track = self.state.family_track(slot);
            active_in_round.contains(slot) && track.zero_streak == 0 && track.cooldown_left == 0
        });
        let int_ratio_clamped = int_ratio_ppm.min(1_000_000);
        let int_scale_pm = int_ratio_clamped.saturating_mul(int_ratio_clamped) / 1_000_000_000;
        let funded_count = u64::try_from(
            active
                .iter()
                .filter(|slot| {
                    let track = self.state.family_track(**slot);
                    let streak = track.zero_streak;
                    let cd_left = track.cooldown_left;
                    let resting = streak >= super::RETIRE_ZERO_ROUNDS
                        || cd_left > 0
                        || (**slot == cut::SeparatorSlot::Gomory && !self.allows_gomory());
                    let pure_int_empty = matches!(
                        slot,
                        cut::SeparatorSlot::Clique
                            | cut::SeparatorSlot::ZeroHalf
                            | cut::SeparatorSlot::StrongCg
                    ) && int_ratio_clamped == 0;
                    !pure_int_empty && !resting
                })
                .count(),
        )
        .unwrap_or(1)
        .max(1);
        let per_floor = (total_round_work / funded_count).min(super::MIN_FAMILY_FLOOR_WORK);
        let exploration = self.state.counters.rounds_completed < super::EXPLORATION_ROUNDS;
        let explore_divisor = funded_count.clamp(1, super::EXPLORATION_FAMILY_DIVISOR_CAP);
        let equal_share = (total_round_work / explore_divisor).max(per_floor);

        // Smooth distribution: divide surplus proportionally by base weight + yield + dual gain
        // while keeping active exploration families adequately funded in early rounds.
        let mut weights: Vec<u64> = Vec::with_capacity(active.len());
        let mut floors: Vec<u64> = Vec::with_capacity(active.len());
        let mut weight_sum = 0_u64;
        for &slot in &active {
            let base_w = match slot {
                cut::SeparatorSlot::Mir
                | cut::SeparatorSlot::Knapsack
                | cut::SeparatorSlot::Gomory => super::PRIMARY_FAMILY_SHARE_NUM,
                cut::SeparatorSlot::Clique | cut::SeparatorSlot::ZeroHalf => {
                    super::STRUCTURAL_FAMILY_SHARE
                }
                cut::SeparatorSlot::Flow | cut::SeparatorSlot::StrongCg => {
                    super::CONDITIONAL_FAMILY_SHARE
                }
                cut::SeparatorSlot::Implied | cut::SeparatorSlot::Cglp => {
                    super::AUXILIARY_FAMILY_SHARE
                }
            };
            let is_pure_int = matches!(
                slot,
                cut::SeparatorSlot::Clique
                    | cut::SeparatorSlot::ZeroHalf
                    | cut::SeparatorSlot::StrongCg
            );
            let track = self.state.family_track(slot);
            let streak_u32 = track.zero_streak;
            let cd_left = track.cooldown_left;
            let resting = streak_u32 >= super::RETIRE_ZERO_ROUNDS
                || cd_left > 0
                || (slot == cut::SeparatorSlot::Gomory && !self.allows_gomory());
            let streak = u64::from(streak_u32);
            let applied = track.applied;
            let dual_gain = track.dual_gain;
            let (raw_w, raw_floor) = if resting {
                (0, 0)
            } else if (self.state.counters.rounds_completed == 0
                && streak_u32 < super::COOLDOWN_ZERO_ROUNDS)
                || streak == 0
            {
                let bonus_cap = match self.shape.mode {
                    super::ContextMode::Root => 16_u64,
                    super::ContextMode::TreeNode { .. } => 128_u64,
                };
                let gain_bonus = (dual_gain / 25).min(400);
                let bonus = applied
                    .min(bonus_cap)
                    .saturating_mul(25)
                    .saturating_add(gain_bonus);
                (base_w.saturating_mul(100).saturating_add(bonus), per_floor)
            } else if any_productive {
                let decay = 1_u64.saturating_add(streak.saturating_mul(streak).saturating_mul(8));
                (base_w.saturating_mul(100) / decay, per_floor)
            } else {
                (base_w.saturating_mul(50), per_floor)
            };
            let (w_eff, fam_floor) = if is_pure_int {
                (
                    raw_w.saturating_mul(int_scale_pm) / 1_000,
                    raw_floor.saturating_mul(int_scale_pm) / 1_000,
                )
            } else {
                (raw_w, raw_floor)
            };
            weights.push(w_eff);
            floors.push(fam_floor);
            weight_sum = weight_sum.saturating_add(w_eff);
        }

        let reserved: u64 = floors.iter().copied().fold(0_u64, u64::saturating_add);
        let last_positive = weights.iter().rposition(|&w| w > 0);
        let rem = if last_positive.is_some() {
            total_round_work.saturating_sub(reserved)
        } else {
            0
        };

        let mut distributed = 0_u64;
        let mut raw_budgets: Vec<(cut::SeparatorSlot, u64)> = Vec::with_capacity(active.len());
        let mut raw_sum = 0_u64;
        for (idx, ((&slot, &w), &fam_floor)) in active.iter().zip(&weights).zip(&floors).enumerate()
        {
            let extra = if Some(idx) == last_positive {
                rem.saturating_sub(distributed)
            } else if weight_sum == 0 || w == 0 {
                0
            } else {
                let share = rem.saturating_mul(w) / weight_sum;
                distributed = distributed.saturating_add(share);
                share
            };
            let mut budget = fam_floor.saturating_add(extra);
            if exploration && w > 0 {
                let is_pure_int = matches!(
                    slot,
                    cut::SeparatorSlot::Clique
                        | cut::SeparatorSlot::ZeroHalf
                        | cut::SeparatorSlot::StrongCg
                );
                let exp_floor = if is_pure_int {
                    equal_share.saturating_mul(int_scale_pm) / 1_000
                } else {
                    equal_share
                };
                budget = budget.max(exp_floor).min(total_round_work);
            }
            raw_sum = raw_sum.saturating_add(budget);
            raw_budgets.push((slot, budget));
        }

        if raw_sum > total_round_work && raw_sum > 0 {
            let total_u128 = u128::from(total_round_work);
            let sum_u128 = u128::from(raw_sum);
            for (slot, budget) in raw_budgets {
                let norm = u64::try_from(u128::from(budget).saturating_mul(total_u128) / sum_u128)
                    .unwrap_or(budget);
                if let Some(cell) = alloc.get_mut(slot.bit() as usize) {
                    *cell = Some(self.funded(slot, norm, total_round_work));
                }
            }
        } else {
            for (slot, budget) in raw_budgets {
                if let Some(cell) = alloc.get_mut(slot.bit() as usize) {
                    *cell = Some(self.funded(slot, budget, total_round_work));
                }
            }
        }

        alloc
    }

    fn funded(&self, slot: cut::SeparatorSlot, budget: u64, total_round_work: u64) -> u64 {
        budget.max(self.funding_floor(slot).min(total_round_work))
    }
}

/// Whether the accepted cuts average [`super::DENSE_CUT_LEN`] terms and nearly all are that long.
fn is_dense_round(accepted: &[cut::Cut]) -> bool {
    let nnz = accepted
        .iter()
        .map(|c| c.terms().len())
        .fold(0_usize, usize::saturating_add);
    let long = accepted
        .iter()
        .filter(|c| c.terms().len() >= super::DENSE_CUT_LEN)
        .count();

    !accepted.is_empty()
        && nnz >= accepted.len().saturating_mul(super::DENSE_CUT_LEN)
        && long.saturating_mul(100) >= accepted.len().saturating_mul(super::DENSE_ROUND_SHARE_PCT)
}
