//! Adaptive cutting-plane round pacing, family bandit budgeting, and LP-pressure feedback.
//!
//! Coordinates per-round separation work allowances, per-family online bandit tick allocation with
//! exponential cooldown and progress-driven wakeup across all nine separator slots, marginal
//! dual-gain-per-tick termination, and rolling LP-tick growth feedback for pool density control.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.
//! - F. Wesselmann, U. H. Suhl (2012). Implementing cutting plane management and selection techniques. Technical report, University of Paderborn. Optimization Online 2012/12/3714.
//! - Peter Auer, Nicolò Cesa-Bianchi, Yoav Freund, Robert E. Schapire (2002). The nonstochastic multiarmed bandit problem. SIAM Journal on Computing 32(1):48-77.

use crate::control::work;
use crate::cut::{self, families, pool};

/// Total number of tracked cutting-plane separator slots (eight [`cut::Family`] variants plus CGLP).
pub const SLOT_COUNT: usize = 9;

/// Canonical cutting-plane separator slot indexed inside [`FamilyScheduler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Slot {
    /// Lifted knapsack cover cuts.
    Knapsack,
    /// Mixed-integer rounding cuts.
    Mir,
    /// Conflict-graph clique cuts.
    Clique,
    /// `{0, 1/2}` Chvátal-Gomory cuts.
    ZeroHalf,
    /// Lifted simple generalized flow cover cuts.
    Flow,
    /// Strong Chvátal-Gomory cuts.
    StrongCg,
    /// Gomory mixed-integer tableau cuts.
    Gomory,
    /// Implied-bound cuts.
    Implied,
    /// Localized lift-and-project disjunctive cuts.
    Cglp,
}

impl Slot {
    /// All nine separator slots in canonical order.
    pub const ALL: [Slot; SLOT_COUNT] = [
        Slot::Knapsack,
        Slot::Mir,
        Slot::Clique,
        Slot::ZeroHalf,
        Slot::Flow,
        Slot::StrongCg,
        Slot::Gomory,
        Slot::Implied,
        Slot::Cglp,
    ];

    /// Returns the canonical zero-based array index in `0..SLOT_COUNT`.
    pub const fn index(self) -> usize {
        match self {
            Slot::Knapsack => 0,
            Slot::Mir => 1,
            Slot::Clique => 2,
            Slot::ZeroHalf => 3,
            Slot::Flow => 4,
            Slot::StrongCg => 5,
            Slot::Gomory => 6,
            Slot::Implied => 7,
            Slot::Cglp => 8,
        }
    }

    /// Maps a [`cut::Family`] to its scheduler slot.
    pub const fn from_family(family: cut::Family) -> Slot {
        match family {
            cut::Family::Knapsack => Slot::Knapsack,
            cut::Family::Mir => Slot::Mir,
            cut::Family::Clique => Slot::Clique,
            cut::Family::ZeroHalf => Slot::ZeroHalf,
            cut::Family::Flow => Slot::Flow,
            cut::Family::StrongCg => Slot::StrongCg,
            cut::Family::Gomory => Slot::Gomory,
            cut::Family::Implied => Slot::Implied,
        }
    }

    /// Maps an accepted [`cut::Cut`] to its originating slot, distinguishing CGLP split traces.
    pub(crate) fn from_cut(cut: &cut::Cut) -> Slot {
        match (cut.family(), cut.proof()) {
            (cut::Family::Gomory, pool::Proof::Split(_)) => Slot::Cglp,
            (family, _) => Slot::from_family(family),
        }
    }

    fn is_enabled(self, active: families::Families, cglp: CglpMode) -> bool {
        match self {
            Slot::Knapsack => active.runs(cut::Family::Knapsack),
            Slot::Mir => active.runs(cut::Family::Mir),
            Slot::Clique => active.runs(cut::Family::Clique),
            Slot::ZeroHalf => active.runs(cut::Family::ZeroHalf),
            Slot::Flow => active.runs(cut::Family::Flow),
            Slot::StrongCg => active.runs(cut::Family::StrongCg),
            Slot::Gomory => active.runs(cut::Family::Gomory),
            Slot::Implied => active.runs(cut::Family::Implied),
            Slot::Cglp => cglp == CglpMode::Active,
        }
    }
}

impl From<cut::Family> for Slot {
    fn from(family: cut::Family) -> Slot {
        Slot::from_family(family)
    }
}

/// Execution context of a cutting-plane loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ContextMode {
    /// Root relaxation cutting-plane loop.
    #[default]
    Root,
    /// Branch-and-bound tree node cutting-plane loop.
    TreeNode,
}

/// Whether CGLP split separation is eligible to run in the current round.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CglpMode {
    /// CGLP is inactive for this round.
    #[default]
    Off,
    /// CGLP is active alongside tableau separation.
    Active,
}

/// Whether the last round advanced the proven dual bound on the objective grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GridStep {
    /// No proven grid step occurred in the round.
    #[default]
    None,
    /// The proven grid bound strictly increased in the round.
    Stepped,
}

/// Online lifecycle state of a cutting-plane family within [`FamilyScheduler`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FamilyState {
    /// Eligible to receive separation ticks in the current round.
    #[default]
    Active,
    /// Temporarily skipped for `rounds_left` rounds after consecutive zero-yield rounds.
    Cooldown {
        /// Remaining rounds before automatic reactivation.
        rounds_left: u16,
    },
    /// Disabled until an explicit level reset after sustained zero-yield passes.
    Retired,
}

/// Per-family work, acceptance, and dual-gain telemetry tracked by [`FamilyScheduler`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FamilyTelemetry {
    /// Current lifecycle state (`Active`, `Cooldown`, or `Retired`).
    pub state: FamilyState,
    /// Cumulative deterministic work ticks spent by this family.
    pub ticks_spent: u64,
    /// Cumulative cuts from this family accepted into the LP.
    pub cuts_accepted: u32,
    /// Cumulative dual-gain score attributed to accepted cuts from this family.
    pub dual_gain_score: u64,
    /// Consecutive rounds where this family ran and had zero cuts accepted.
    pub zero_rounds: u16,
}

/// Dynamic pool selection thresholds derived from rolling LP solve tick growth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityControl {
    min_efficacy: f64,
    max_cosine_scale: f64,
    round_cap_scale_milli: u64,
}

impl Default for DensityControl {
    fn default() -> DensityControl {
        DensityControl {
            min_efficacy: DensityControl::BASE_MIN_EFFICACY,
            max_cosine_scale: 1.0,
            round_cap_scale_milli: 1_000,
        }
    }
}

impl DensityControl {
    const BASE_MIN_EFFICACY: f64 = 1e-4;

    /// Returns the dynamic minimum Euclidean efficacy required for a cut candidate.
    pub fn min_efficacy(self) -> f64 {
        self.min_efficacy
    }

    /// Returns the multiplicative scale applied to maximum allowed cosine parallelism in `(0.0, 1.0]`.
    pub fn max_cosine_scale(self) -> f64 {
        self.max_cosine_scale
    }

    /// Returns the per-round count cap scale in `350..=1_000` (thousandths).
    pub fn round_cap_scale_milli(self) -> u64 {
        self.round_cap_scale_milli
    }

    /// Computes dynamic density thresholds from a rolling-to-baseline LP tick ratio in thousandths.
    pub fn from_pressure_milli(pressure_milli: u64) -> DensityControl {
        let clamped = pressure_milli.min(1_000);
        let frac = clamped as f64 / 1_000.0;
        let min_efficacy = 10.0_f64.powf(-4.0 + 2.0 * frac);
        let max_cosine_scale = (1.0 - 0.5 * frac).clamp(0.5, 1.0);
        let round_cap_scale_milli = 1_000_u64.saturating_sub(clamped.saturating_mul(650) / 1_000);

        DensityControl {
            min_efficacy,
            max_cosine_scale,
            round_cap_scale_milli,
        }
    }
}

/// Per-round separation tick budget and per-family tick shares produced by [`FamilyScheduler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundAllocation {
    round_budget_ticks: u64,
    family_budgets: [u64; SLOT_COUNT],
}

impl RoundAllocation {
    /// Returns an unbounded allocation used by standalone unit tests.
    pub const fn unlimited() -> RoundAllocation {
        RoundAllocation {
            round_budget_ticks: u64::MAX,
            family_budgets: [u64::MAX; SLOT_COUNT],
        }
    }

    /// Returns the total separation tick allowance for the current round.
    pub const fn round_budget_ticks(&self) -> u64 {
        self.round_budget_ticks
    }

    /// Returns the tick budget allocated to `slot` in the current round.
    pub fn family_budget(&self, slot: Slot) -> u64 {
        self.family_budgets.get(slot.index()).copied().unwrap_or(0)
    }

    /// Converts `slot`'s tick budget into a deterministic separation-entry count using `weights`.
    pub fn family_entry_budget(&self, slot: Slot, weights: work::Weights) -> u64 {
        RoundAllocation::ticks_to_entries(self.family_budget(slot), weights)
    }

    /// Converts a separation tick allowance into an entry count using `weights`.
    pub fn ticks_to_entries(ticks: u64, weights: work::Weights) -> u64 {
        if ticks == u64::MAX {
            return u64::MAX;
        }
        let per_64 = u64::from(weights.separation_per_64.max(1));

        ticks
            .saturating_mul(64)
            .checked_div(per_64)
            .unwrap_or(u64::MAX)
    }
}

/// Adaptive round and per-family tick scheduler across all nine cutting-plane separator slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyScheduler {
    mode: ContextMode,
    telemetry: [FamilyTelemetry; SLOT_COUNT],
    total_lp_ticks: u64,
    total_cut_ticks: u64,
    consecutive_dual_stalls: u16,
    initial_lp_ticks: u64,
    last_lp_ticks: u64,
    rolling_lp_ticks: u64,
    round_index: u64,
    round_ticks: [u64; SLOT_COUNT],
    round_accepted: [u32; SLOT_COUNT],
}

impl FamilyScheduler {
    const ROOT_BASE_FLOOR: u64 = 65_536;
    const NODE_BASE_FLOOR: u64 = 16_384;
    const EXPLORATION_FLOOR_TICKS: u64 = 16_384;
    const EXPLORATION_ROUNDS: u64 = 2;
    const EXPLORATION_WEIGHT: u64 = 1_000;
    const ACCEPTED_WEIGHT: u64 = 100;
    const PRIOR_WEIGHT: u64 = 1;
    const MIN_FAMILY_FLOOR_TICKS: u64 = 4_096;
    const COOLDOWN_ZERO_ROUNDS: u16 = 2;
    const RETIRE_ZERO_ROUNDS: u16 = 10;
    const MAX_COOLDOWN_EXP: u16 = 3;
    const LP_BASELINE_FLOOR: u64 = 8_192;
    const GROWTH_LOW_MILLI: u64 = 1_250;
    const GROWTH_HIGH_MILLI: u64 = 4_000;
    const HEAVY_TICKS_THRESHOLD: u64 = 1_048_576;
    const CUT_DOMINATION_MIN_ROUND: u64 = 4;
    const MAX_CUT_TO_LP_MULTIPLE: u64 = 4;
    const CUT_DOMINATION_FLOOR_TICKS: u64 = 2_048;
    const WAKE_REL_GAIN: f64 = 5e-3;
    const MARGINAL_GAIN_PER_64K: f64 = 1e-6;

    /// Initializes a scheduler for `mode` given the opening LP solve tick count `initial_lp_ticks`.
    pub fn new(mode: ContextMode, initial_lp_ticks: u64) -> FamilyScheduler {
        FamilyScheduler {
            mode,
            telemetry: [FamilyTelemetry::default(); SLOT_COUNT],
            total_lp_ticks: initial_lp_ticks,
            total_cut_ticks: 0,
            consecutive_dual_stalls: 0,
            initial_lp_ticks,
            last_lp_ticks: initial_lp_ticks,
            rolling_lp_ticks: initial_lp_ticks,
            round_index: 0,
            round_ticks: [0; SLOT_COUNT],
            round_accepted: [0; SLOT_COUNT],
        }
    }

    /// Returns the execution context (`Root` or `TreeNode`).
    pub fn mode(&self) -> ContextMode {
        self.mode
    }

    /// Returns the full nine-slot telemetry array in canonical [`Slot::ALL`] order.
    pub fn all_telemetry(&self) -> &[FamilyTelemetry; SLOT_COUNT] {
        &self.telemetry
    }

    /// Returns telemetry for `slot`.
    pub fn telemetry(&self, slot: Slot) -> FamilyTelemetry {
        self.telemetry
            .get(slot.index())
            .copied()
            .unwrap_or_default()
    }

    /// Returns cumulative LP solve ticks recorded across the loop.
    pub fn total_lp_ticks(&self) -> u64 {
        self.total_lp_ticks
    }

    /// Returns cumulative separation ticks recorded across all families.
    pub fn total_cut_ticks(&self) -> u64 {
        self.total_cut_ticks
    }

    /// Returns the count of consecutive rounds whose marginal dual gain per tick stalled.
    pub fn consecutive_dual_stalls(&self) -> u16 {
        self.consecutive_dual_stalls
    }

    /// Returns the round index (`0` before the first round completes).
    pub fn round_index(&self) -> u64 {
        self.round_index
    }

    /// Computes the continuous separation tick budget for the upcoming round.
    pub fn round_budget_ticks(&self) -> u64 {
        let floor = self.base_floor();
        let raw_budget = self.last_lp_ticks.saturating_add(floor);
        let lp_ref = self.total_lp_ticks.max(self.initial_lp_ticks).max(floor);
        if self.total_cut_ticks <= lp_ref {
            return raw_budget;
        }
        let min_floor = (floor / 4).max(1);
        let scaled = u128::from(raw_budget).saturating_mul(u128::from(lp_ref))
            / u128::from(self.total_cut_ticks.max(1));

        u64::try_from(scaled).unwrap_or(u64::MAX).max(min_floor)
    }

    /// Allocates round and per-family separation tick budgets across active enabled slots.
    pub fn allocate(&self, active: families::Families, cglp: CglpMode) -> RoundAllocation {
        let round_budget_ticks = self.round_budget_ticks();
        let mut weights = [0_u64; SLOT_COUNT];
        let mut active_count = 0_u64;
        let mut total_weight = 0_u128;

        for slot in Slot::ALL {
            let idx = slot.index();
            let Some(telem) = self.telemetry.get(idx) else {
                continue;
            };
            if !slot.is_enabled(active, cglp) || telem.state != FamilyState::Active {
                continue;
            }
            let w = self.bandit_weight(telem);
            if let Some(cell) = weights.get_mut(idx) {
                *cell = w;
            }
            active_count = active_count.saturating_add(1);
            total_weight = total_weight.saturating_add(u128::from(w));
        }

        let mut family_budgets = [0_u64; SLOT_COUNT];
        if active_count == 0 || total_weight == 0 {
            return RoundAllocation {
                round_budget_ticks,
                family_budgets,
            };
        }

        let min_share =
            (round_budget_ticks / active_count).min(FamilyScheduler::MIN_FAMILY_FLOOR_TICKS);
        let exploration = self.round_index < FamilyScheduler::EXPLORATION_ROUNDS;
        for (idx, w) in weights.iter().enumerate() {
            if *w == 0 {
                continue;
            }
            let proportional =
                u128::from(round_budget_ticks).saturating_mul(u128::from(*w)) / total_weight;
            let raw = u64::try_from(proportional)
                .unwrap_or(round_budget_ticks)
                .max(min_share);
            // During exploration, allow active families up to a third of the round budget if
            // earlier families exit early, while total round ticks remain bounded by
            // `round_budget_ticks`.
            let budget = if exploration {
                raw.max(round_budget_ticks / 3)
            } else {
                raw
            }
            .min(round_budget_ticks);
            if let Some(cell) = family_budgets.get_mut(idx) {
                *cell = budget;
            }
        }

        RoundAllocation {
            round_budget_ticks,
            family_budgets,
        }
    }

    /// Computes a continuous Gomory trial or pass work allowance from LP tick baselines.
    pub fn gomory_allowance(
        &self,
        lp_rooted: work::Units,
        numerator: u64,
        denominator: u64,
    ) -> work::Units {
        let base = self
            .last_lp_ticks
            .max(self.initial_lp_ticks)
            .max(lp_rooted.get());
        let scaled =
            u128::from(base).saturating_mul(u128::from(numerator)) / u128::from(denominator.max(1));
        let floor = self.base_floor();

        work::Units::new(u64::try_from(scaled).unwrap_or(u64::MAX).max(floor))
    }

    /// Computes dynamic pool density thresholds from rolling LP solve tick growth.
    pub fn density_control(&self) -> DensityControl {
        let baseline = self
            .initial_lp_ticks
            .max(FamilyScheduler::LP_BASELINE_FLOOR);
        let growth_milli = self.rolling_lp_ticks.saturating_mul(1_000) / baseline;
        let pressure_milli = if growth_milli <= FamilyScheduler::GROWTH_LOW_MILLI {
            0
        } else if growth_milli >= FamilyScheduler::GROWTH_HIGH_MILLI {
            1_000
        } else {
            let span = FamilyScheduler::GROWTH_HIGH_MILLI - FamilyScheduler::GROWTH_LOW_MILLI;
            growth_milli
                .saturating_sub(FamilyScheduler::GROWTH_LOW_MILLI)
                .saturating_mul(1_000)
                / span
        };

        DensityControl::from_pressure_milli(pressure_milli)
    }

    /// Records separation ticks spent and cuts accepted for `slot` within the current round.
    pub fn observe_separation(&mut self, slot: Slot, ticks: u64, accepted: u32) {
        let idx = slot.index();
        if let Some(telem) = self.telemetry.get_mut(idx) {
            telem.ticks_spent = telem.ticks_spent.saturating_add(ticks);
            telem.cuts_accepted = telem.cuts_accepted.saturating_add(accepted);
        }
        if let Some(rt) = self.round_ticks.get_mut(idx) {
            *rt = rt.saturating_add(ticks);
        }
        if let Some(ra) = self.round_accepted.get_mut(idx) {
            *ra = ra.saturating_add(accepted);
        }
        self.total_cut_ticks = self.total_cut_ticks.saturating_add(ticks);
    }

    /// Records cuts accepted into the LP for `slot` in the current round without adding ticks.
    pub fn record_accepted(&mut self, slot: Slot, accepted: u32) {
        let idx = slot.index();
        if let Some(telem) = self.telemetry.get_mut(idx) {
            telem.cuts_accepted = telem.cuts_accepted.saturating_add(accepted);
        }
        if let Some(ra) = self.round_accepted.get_mut(idx) {
            *ra = ra.saturating_add(accepted);
        }
    }

    /// Finalizes the current round with LP resolve ticks and dual-bound gain, updating bandit rewards,
    /// family cooldowns, rolling LP ticks, and marginal stall state.
    pub fn finish_round(
        &mut self,
        lp_ticks: u64,
        dual_bound_delta: f64,
        reference: f64,
        grid_stepped: GridStep,
    ) {
        let round_cut_ticks: u64 = self
            .round_ticks
            .iter()
            .copied()
            .fold(0_u64, u64::saturating_add);
        self.total_lp_ticks = self.total_lp_ticks.saturating_add(lp_ticks);
        if lp_ticks > 0 {
            self.last_lp_ticks = lp_ticks;
            self.rolling_lp_ticks = match self.round_index == 0 || self.rolling_lp_ticks == 0 {
                true => lp_ticks,
                false => {
                    self.rolling_lp_ticks
                        .saturating_mul(3)
                        .saturating_add(lp_ticks)
                        / 4
                }
            };
        }

        let clean_delta = if dual_bound_delta.is_finite() && dual_bound_delta > 0.0 {
            dual_bound_delta
        } else {
            0.0
        };
        let clean_ref = if reference.is_finite() && reference > 1.0 {
            reference
        } else {
            1.0
        };
        let rel_gain = clean_delta / clean_ref;
        let base_score = (rel_gain * 100_000.0).round().clamp(0.0, 1_000_000.0) as u64;
        let step_bonus = match grid_stepped {
            GridStep::Stepped => 500_u64,
            GridStep::None => 0_u64,
        };
        let total_score = base_score.saturating_add(step_bonus);
        let total_accepted: u64 = self
            .round_accepted
            .iter()
            .map(|&count| u64::from(count))
            .fold(0_u64, u64::saturating_add);

        let wake_early =
            grid_stepped == GridStep::Stepped || rel_gain >= FamilyScheduler::WAKE_REL_GAIN;

        for idx in 0..SLOT_COUNT {
            let ran_ticks = self.round_ticks.get(idx).copied().unwrap_or(0);
            let accepted = self.round_accepted.get(idx).copied().unwrap_or(0);
            let Some(telem) = self.telemetry.get_mut(idx) else {
                continue;
            };
            if accepted > 0 && total_accepted > 0 && total_score > 0 {
                let share = u128::from(total_score).saturating_mul(u128::from(accepted))
                    / u128::from(total_accepted);
                telem.dual_gain_score = telem
                    .dual_gain_score
                    .saturating_add(u64::try_from(share).unwrap_or(u64::MAX));
            }
            if accepted > 0 {
                telem.zero_rounds = 0;
                telem.state = FamilyState::Active;
            } else if ran_ticks > 0 {
                telem.zero_rounds = telem.zero_rounds.saturating_add(1);
                if telem.zero_rounds >= FamilyScheduler::RETIRE_ZERO_ROUNDS {
                    telem.state = FamilyState::Retired;
                } else if telem.zero_rounds >= FamilyScheduler::COOLDOWN_ZERO_ROUNDS {
                    let exp = telem
                        .zero_rounds
                        .saturating_sub(FamilyScheduler::COOLDOWN_ZERO_ROUNDS)
                        .min(FamilyScheduler::MAX_COOLDOWN_EXP);
                    let rounds_left = 1_u16 << exp;
                    telem.state = FamilyState::Cooldown { rounds_left };
                }
            } else if let FamilyState::Cooldown { rounds_left } = telem.state {
                if wake_early || rounds_left <= 1 {
                    telem.state = FamilyState::Active;
                } else {
                    telem.state = FamilyState::Cooldown {
                        rounds_left: rounds_left.saturating_sub(1),
                    };
                }
            }
        }

        let round_total_ticks = lp_ticks.saturating_add(round_cut_ticks).max(1);
        let gain_per_64k = rel_gain * 65_536.0 / (round_total_ticks as f64);
        let marginal_stalled = clean_delta <= 0.0
            || (grid_stepped == GridStep::None
                && gain_per_64k < FamilyScheduler::MARGINAL_GAIN_PER_64K);
        self.consecutive_dual_stalls = match marginal_stalled {
            true => self.consecutive_dual_stalls.saturating_add(1),
            false => 0,
        };

        self.round_index = self.round_index.saturating_add(1);
        self.round_ticks = [0; SLOT_COUNT];
        self.round_accepted = [0; SLOT_COUNT];
    }

    /// Returns whether marginal dual bound gain per tick has stalled past the smooth horizon.
    pub fn should_stop(&self) -> bool {
        let total_ticks = self.total_lp_ticks.saturating_add(self.total_cut_ticks);
        let limit = match (
            self.mode,
            total_ticks >= FamilyScheduler::HEAVY_TICKS_THRESHOLD,
        ) {
            (ContextMode::TreeNode, _) => 1,
            (ContextMode::Root, true) => 2,
            (ContextMode::Root, false) => 3,
        };
        let cut_dominated = self.mode == ContextMode::Root
            && self.round_index >= FamilyScheduler::CUT_DOMINATION_MIN_ROUND
            && self.total_cut_ticks
                > self
                    .total_lp_ticks
                    .saturating_mul(FamilyScheduler::MAX_CUT_TO_LP_MULTIPLE)
                    .max(FamilyScheduler::CUT_DOMINATION_FLOOR_TICKS);

        self.consecutive_dual_stalls >= limit || cut_dominated
    }

    /// Wakes all cooled-down and retired families back to `Active` and resets dual-stall counts.
    pub fn reset(&mut self) {
        for telem in &mut self.telemetry {
            telem.state = FamilyState::Active;
            telem.zero_rounds = 0;
        }
        self.consecutive_dual_stalls = 0;
    }

    fn base_floor(&self) -> u64 {
        match self.mode {
            ContextMode::Root => FamilyScheduler::ROOT_BASE_FLOOR,
            ContextMode::TreeNode => FamilyScheduler::NODE_BASE_FLOOR,
        }
    }

    fn bandit_weight(&self, telem: &FamilyTelemetry) -> u64 {
        if self.round_index < FamilyScheduler::EXPLORATION_ROUNDS
            || telem.ticks_spent < FamilyScheduler::EXPLORATION_FLOOR_TICKS
        {
            return FamilyScheduler::EXPLORATION_WEIGHT;
        }
        let reward = telem
            .dual_gain_score
            .saturating_add(
                u64::from(telem.cuts_accepted).saturating_mul(FamilyScheduler::ACCEPTED_WEIGHT),
            )
            .saturating_add(FamilyScheduler::PRIOR_WEIGHT);
        let ticks_k = (telem.ticks_spent / 1_024).max(1);

        (reward / ticks_k).max(1)
    }
}

#[cfg(test)]
mod tests {
    use crate::control::work;
    use crate::cut;
    use crate::cut::families;
    use crate::cut::scheduler::{
        CglpMode, ContextMode, DensityControl, FamilyScheduler, FamilyState, GridStep, Slot,
    };

    #[test]
    fn round_budget_scales_continuously_with_lp_ticks_and_cut_share() {
        let small = FamilyScheduler::new(ContextMode::Root, 1_000);
        let medium = FamilyScheduler::new(ContextMode::Root, 50_000);
        let large = FamilyScheduler::new(ContextMode::Root, 200_000);
        assert!(small.round_budget_ticks() < medium.round_budget_ticks());
        assert!(medium.round_budget_ticks() < large.round_budget_ticks());
        assert!(small.round_budget_ticks() >= 65_536);

        let node = FamilyScheduler::new(ContextMode::TreeNode, 1_000);
        assert!(node.round_budget_ticks() < small.round_budget_ticks());

        let mut heavy_cuts = FamilyScheduler::new(ContextMode::Root, 100_000);
        heavy_cuts.observe_separation(Slot::Mir, 300_000, 10);
        assert!(heavy_cuts.round_budget_ticks() < large.round_budget_ticks());
        assert!(heavy_cuts.round_budget_ticks() >= 16_384);
    }

    #[test]
    fn bandit_budget_favors_high_yield_families_and_cools_zero_yield_exponentially() {
        let active = families::Families::of(families::Mode::On);
        let mut scheduler = FamilyScheduler::new(ContextMode::Root, 100_000);

        // Exploration rounds allocate equal weights across enabled standard families.
        let r0 = scheduler.allocate(active, CglpMode::Off);
        assert_eq!(
            r0.family_budget(Slot::Knapsack),
            r0.family_budget(Slot::Mir)
        );
        assert_eq!(r0.family_budget(Slot::Cglp), 0);

        // Round 0: MIR yields cuts and dual gain; Clique yields nothing.
        scheduler.observe_separation(Slot::Knapsack, 20_000, 3);
        scheduler.observe_separation(Slot::Mir, 20_000, 8);
        scheduler.observe_separation(Slot::Clique, 20_000, 0);
        scheduler.observe_separation(Slot::ZeroHalf, 20_000, 2);
        scheduler.finish_round(50_000, 5.0, 100.0, GridStep::Stepped);
        assert_eq!(scheduler.telemetry(Slot::Clique).state, FamilyState::Active);

        // Round 1: Clique yields nothing again -> enters Cooldown { rounds_left: 1 }.
        scheduler.observe_separation(Slot::Knapsack, 20_000, 2);
        scheduler.observe_separation(Slot::Mir, 20_000, 10);
        scheduler.observe_separation(Slot::Clique, 20_000, 0);
        scheduler.observe_separation(Slot::ZeroHalf, 20_000, 1);
        scheduler.finish_round(50_000, 4.0, 100.0, GridStep::None);
        assert_eq!(
            scheduler.telemetry(Slot::Clique).state,
            FamilyState::Cooldown { rounds_left: 1 }
        );

        let r2 = scheduler.allocate(active, CglpMode::Off);
        assert_eq!(r2.family_budget(Slot::Clique), 0);
        assert!(r2.family_budget(Slot::Mir) > r2.family_budget(Slot::ZeroHalf));

        // Round 2 (no progress wake): Clique decrements from 1 -> Active.
        scheduler.observe_separation(Slot::Mir, 20_000, 4);
        scheduler.finish_round(50_000, 0.1, 100.0, GridStep::None);
        assert_eq!(scheduler.telemetry(Slot::Clique).state, FamilyState::Active);

        // Round 3: Clique yields nothing -> zero_rounds = 3 -> exponential Cooldown { rounds_left: 2 }.
        scheduler.observe_separation(Slot::Clique, 20_000, 0);
        scheduler.finish_round(50_000, 0.1, 100.0, GridStep::None);
        assert_eq!(
            scheduler.telemetry(Slot::Clique).state,
            FamilyState::Cooldown { rounds_left: 2 }
        );

        // Progress jump wakes Cooldown early.
        scheduler.observe_separation(Slot::Mir, 20_000, 5);
        scheduler.finish_round(50_000, 2.0, 100.0, GridStep::Stepped);
        assert_eq!(scheduler.telemetry(Slot::Clique).state, FamilyState::Active);

        // Reset restores all retired/cooled families.
        for _ in 0..8 {
            scheduler.observe_separation(Slot::Clique, 10_000, 0);
            scheduler.finish_round(10_000, 0.1, 100.0, GridStep::None);
        }
        assert_eq!(
            scheduler.telemetry(Slot::Clique).state,
            FamilyState::Retired
        );
        scheduler.reset();
        assert_eq!(scheduler.telemetry(Slot::Clique).state, FamilyState::Active);
    }

    #[test]
    fn density_control_tightens_smoothly_under_lp_tick_growth() {
        let mut scheduler = FamilyScheduler::new(ContextMode::Root, 20_000);
        let base = scheduler.density_control();
        assert_eq!(base, DensityControl::default());

        // Double LP resolve ticks -> pressure engages smoothly.
        scheduler.observe_separation(Slot::Mir, 10_000, 5);
        scheduler.finish_round(50_000, 1.0, 100.0, GridStep::Stepped);
        let mid = scheduler.density_control();
        assert!(mid.min_efficacy() > base.min_efficacy());
        assert!(mid.max_cosine_scale() < base.max_cosine_scale());
        assert!(mid.round_cap_scale_milli() < base.round_cap_scale_milli());

        // Heavy 5x LP resolve ticks -> full pressure tightening.
        for _ in 0..8 {
            scheduler.observe_separation(Slot::Mir, 10_000, 5);
            scheduler.finish_round(120_000, 1.0, 100.0, GridStep::Stepped);
        }
        let high = scheduler.density_control();
        assert!(high.min_efficacy() > mid.min_efficacy());
        assert!(high.max_cosine_scale() < mid.max_cosine_scale());
        assert_eq!(high.round_cap_scale_milli(), 350);
    }

    #[test]
    fn marginal_dual_stalls_trigger_smooth_termination() {
        let mut scheduler = FamilyScheduler::new(ContextMode::Root, 100_000);
        assert!(!scheduler.should_stop());

        scheduler.observe_separation(Slot::Mir, 10_000, 2);
        scheduler.finish_round(100_000, 0.0, 100.0, GridStep::None);
        assert!(!scheduler.should_stop());

        scheduler.observe_separation(Slot::Mir, 10_000, 2);
        scheduler.finish_round(100_000, 0.0, 100.0, GridStep::None);
        assert!(!scheduler.should_stop());

        scheduler.observe_separation(Slot::Mir, 10_000, 2);
        scheduler.finish_round(100_000, 0.0, 100.0, GridStep::None);
        assert!(scheduler.should_stop());

        let mut heavy = FamilyScheduler::new(ContextMode::Root, 1_100_000);
        heavy.observe_separation(Slot::Mir, 10_000, 2);
        heavy.finish_round(100_000, 0.0, 100.0, GridStep::None);
        assert!(!heavy.should_stop());
        heavy.observe_separation(Slot::Mir, 10_000, 2);
        heavy.finish_round(100_000, 0.0, 100.0, GridStep::None);
        assert!(heavy.should_stop());

        let alloc =
            scheduler.allocate(families::Families::of(families::Mode::On), CglpMode::Active);
        assert!(alloc.family_entry_budget(Slot::Mir, work::Weights::default()) > 0);
        assert_eq!(Slot::from(cut::Family::ZeroHalf), Slot::ZeroHalf);

        // Even with positive fractional dual gains, cut work > 4x total LP work past round 4 stops cleanly.
        let mut cut_heavy = FamilyScheduler::new(ContextMode::Root, 100);
        for _ in 0..4 {
            cut_heavy.observe_separation(Slot::Mir, 1_000, 1);
            cut_heavy.finish_round(100, 1.0, 100.0, GridStep::None);
        }
        assert!(cut_heavy.should_stop());
    }
}
