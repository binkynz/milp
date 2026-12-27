//! Per-round and per-family deterministic work budget allocation for [`super::CutLoopController`].

use milp_core::util;
use milp_model::kernel::cut;

use super::record;
use crate::settings;

/// Row-based families whose starvation restores the full root round budget.
const HOLD_FAMILIES: [cut::SeparatorSlot; 2] =
    [cut::SeparatorSlot::Knapsack, cut::SeparatorSlot::Mir];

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
        for slot in super::round::SEPARATION_ORDER {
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
        self.scheduling
            .family_order
            .unwrap_or(super::round::SEPARATION_ORDER)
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
        let per_round_work =
            if self.holds_round_budget() || self.state.totals.work_spent <= lp_ref_cut {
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
                self.scheduling.yielding_families = self.scheduling.yielding_families.with(slot);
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
        self.update_budget_hold(accepted);
        self.scheduling.starved_families = settings::FamilyMask::new(0);
    }

    /// Restores the full root round budget once the taper leaves every family of
    /// [`HOLD_FAMILIES`] without a cut, and forgives the starved ones their empty round.
    ///
    /// These families scan rows at a fixed cost before their first cut, so a tapered share stops
    /// them outright. A share on which one of them still finds cuts is not what stops the other.
    /// Tableau rows are left out: their cuts are long and need no scan.
    fn update_budget_hold(&mut self, accepted: &[cut::Cut]) {
        if self.shape.mode != super::ContextMode::Root || self.shape.budget_hold.is_off() {
            return;
        }
        let found_cut = accepted
            .iter()
            .any(|cut| HOLD_FAMILIES.contains(&cut.slot()));
        let mut is_starved = false;
        for slot in HOLD_FAMILIES {
            if found_cut
                || !self.scheduling.starved_families.contains(slot)
                || !self.scheduling.yielding_families.contains(slot)
            {
                continue;
            }
            is_starved = true;
            self.scheduling.yielding_families = self.scheduling.yielding_families.without(slot);
            if let Some(track) = self.state.family_track_mut(slot) {
                track.zero_streak = 0;
                track.cooldown_left = 0;
            }
        }
        self.scheduling.budget_hold = match self.scheduling.budget_hold {
            _ if is_starved => super::BudgetHold::Starved,
            super::BudgetHold::Off => super::BudgetHold::Off,
            super::BudgetHold::Starved | super::BudgetHold::Restored => super::BudgetHold::Restored,
        };
    }

    /// Whether the next round keeps the full budget.
    fn holds_round_budget(&self) -> bool {
        match self.scheduling.budget_hold {
            super::BudgetHold::Off => false,
            super::BudgetHold::Starved => true,
            super::BudgetHold::Restored => !self.root_tailed_off(),
        }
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
        let mut alloc = [None; cut::SeparatorSlot::ALL.len()];
        let active: Vec<cut::SeparatorSlot> = cut::SeparatorSlot::ALL
            .into_iter()
            .filter(|&slot| remaining.contains(slot))
            .collect();
        if active.is_empty() || total_round_work == 0 {
            return alloc;
        }
        let int_ratio = int_ratio_ppm.min(1_000_000);
        let int_scale_pm = int_ratio.saturating_mul(int_ratio) / 1_000_000_000;
        let scaled = |slot: cut::SeparatorSlot, amount: u64| {
            if is_pure_integer(slot) {
                amount.saturating_mul(int_scale_pm) / 1_000
            } else {
                amount
            }
        };
        let funded_count = active
            .iter()
            .filter(|&&slot| !(is_pure_integer(slot) && int_ratio == 0) && !self.is_resting(slot))
            .count();
        let funded_count = util::sat_u64(funded_count).max(1);
        let floor = (total_round_work / funded_count).min(super::MIN_FAMILY_FLOOR_WORK);
        let any_productive = cut::SeparatorSlot::ALL.into_iter().any(|slot| {
            let track = self.state.family_track(slot);
            active_in_round.contains(slot) && track.zero_streak == 0 && track.cooldown_left == 0
        });
        let shares: Vec<FamilyShare> = active
            .into_iter()
            .map(|slot| {
                let is_resting = self.is_resting(slot);
                FamilyShare {
                    slot,
                    weight: scaled(slot, self.family_weight(slot, any_productive)),
                    floor: scaled(slot, if is_resting { 0 } else { floor }),
                }
            })
            .collect();

        let mut budgets = split_work(&shares, total_round_work);
        if self.state.counters.rounds_completed < super::EXPLORATION_ROUNDS {
            // Early rounds keep every weighted family close to an equal share.
            let divisor = funded_count.min(super::EXPLORATION_FAMILY_DIVISOR_CAP);
            let equal_share = (total_round_work / divisor).max(floor);
            for (budget, share) in budgets.iter_mut().zip(&shares) {
                if share.weight > 0 {
                    *budget = scaled(share.slot, equal_share)
                        .max(*budget)
                        .min(total_round_work);
                }
            }
        }

        let sum = budgets.iter().copied().fold(0_u64, u64::saturating_add);
        for (share, budget) in shares.iter().zip(budgets) {
            let fitted = if sum > total_round_work {
                let product = u128::from(budget).saturating_mul(u128::from(total_round_work));
                u64::try_from(product / u128::from(sum)).unwrap_or(budget)
            } else {
                budget
            };
            if let Some(cell) = alloc.get_mut(share.slot.bit() as usize) {
                *cell = Some(self.funded(share.slot, fitted, total_round_work));
            }
        }

        alloc
    }

    /// Whether `slot` is retired, cooling down, or barred from this context.
    fn is_resting(&self, slot: cut::SeparatorSlot) -> bool {
        let track = self.state.family_track(slot);
        track.zero_streak >= super::RETIRE_ZERO_ROUNDS
            || track.cooldown_left > 0
            || (slot == cut::SeparatorSlot::Gomory && !self.allows_gomory())
    }

    /// Share weight of `slot`: its base share, raised by past yield and dual gain while it
    /// produces and decayed by its zero streak while another family of the round does.
    fn family_weight(&self, slot: cut::SeparatorSlot, any_productive: bool) -> u64 {
        if self.is_resting(slot) {
            return 0;
        }
        let track = self.state.family_track(slot);
        let base = base_share(slot);
        let is_opening = self.state.counters.rounds_completed == 0
            && track.zero_streak < super::COOLDOWN_ZERO_ROUNDS;
        if is_opening || track.zero_streak == 0 {
            let bonus_cap = match self.shape.mode {
                super::ContextMode::Root => 16_u64,
                super::ContextMode::TreeNode { .. } => 128_u64,
            };
            let gain_bonus = (track.dual_gain / 25).min(400);
            let bonus = track
                .applied
                .min(bonus_cap)
                .saturating_mul(25)
                .saturating_add(gain_bonus);
            base.saturating_mul(100).saturating_add(bonus)
        } else if any_productive {
            let streak = u64::from(track.zero_streak);
            let decay = 1_u64.saturating_add(streak.saturating_mul(streak).saturating_mul(8));
            base.saturating_mul(100) / decay
        } else {
            base.saturating_mul(50)
        }
    }

    fn funded(&self, slot: cut::SeparatorSlot, budget: u64, total_round_work: u64) -> u64 {
        budget.max(self.funding_floor(slot).min(total_round_work))
    }
}

/// Claim of one family on the work of a round.
struct FamilyShare {
    slot: cut::SeparatorSlot,
    weight: u64,
    floor: u64,
}

/// Grants every share its floor and splits the rest of `total` by weight, the last weighted share
/// taking the rounding remainder.
fn split_work(shares: &[FamilyShare], total: u64) -> Vec<u64> {
    let reserved = shares
        .iter()
        .map(|share| share.floor)
        .fold(0_u64, u64::saturating_add);
    let weight_sum = shares
        .iter()
        .map(|share| share.weight)
        .fold(0_u64, u64::saturating_add);
    let last_weighted = shares.iter().rposition(|share| share.weight > 0);
    let surplus = total.saturating_sub(reserved);
    let mut distributed = 0_u64;

    shares
        .iter()
        .enumerate()
        .map(|(idx, share)| {
            let extra = if Some(idx) == last_weighted {
                surplus.saturating_sub(distributed)
            } else if share.weight == 0 {
                0
            } else {
                surplus.saturating_mul(share.weight) / weight_sum
            };
            distributed = distributed.saturating_add(extra);
            share.floor.saturating_add(extra)
        })
        .collect()
}

/// Whether `slot` separates only rows whose columns are all integer.
const fn is_pure_integer(slot: cut::SeparatorSlot) -> bool {
    matches!(
        slot,
        cut::SeparatorSlot::Clique | cut::SeparatorSlot::ZeroHalf | cut::SeparatorSlot::StrongCg
    )
}

const fn base_share(slot: cut::SeparatorSlot) -> u64 {
    match slot {
        cut::SeparatorSlot::Mir | cut::SeparatorSlot::Knapsack | cut::SeparatorSlot::Gomory => {
            super::PRIMARY_FAMILY_SHARE_NUM
        }
        cut::SeparatorSlot::Clique | cut::SeparatorSlot::ZeroHalf => super::STRUCTURAL_FAMILY_SHARE,
        cut::SeparatorSlot::Flow | cut::SeparatorSlot::StrongCg => super::CONDITIONAL_FAMILY_SHARE,
        cut::SeparatorSlot::Implied | cut::SeparatorSlot::Cglp => super::AUXILIARY_FAMILY_SHARE,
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
