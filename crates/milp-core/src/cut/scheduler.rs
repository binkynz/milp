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
use crate::model;

/// Total number of tracked cutting-plane separator slots (eight [`cut::Family`] variants plus CGLP).
pub const SLOT_COUNT: usize = 9;

/// Canonical cutting-plane separator slot indexed inside [`FamilyScheduler`].
#[non_exhaustive]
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
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ContextMode {
    /// Root relaxation cutting-plane loop.
    #[default]
    Root,
    /// Branch-and-bound tree node cutting-plane loop.
    TreeNode,
}

/// Whether CGLP split separation is eligible to run in the current round.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CglpMode {
    /// CGLP is inactive for this round.
    #[default]
    Off,
    /// CGLP is active alongside tableau separation.
    Active,
}

/// Whether the last round advanced the proven dual bound on the objective grid.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GridStep {
    /// No proven grid step occurred in the round.
    #[default]
    None,
    /// The proven grid bound strictly increased in the round.
    Stepped,
}

/// Online lifecycle state of a cutting-plane family within [`FamilyScheduler`].
#[non_exhaustive]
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
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FamilyTelemetry {
    state: FamilyState,
    ticks_spent: work::Units,
    cuts_accepted: u32,
    dual_gain_score: u64,
    zero_rounds: u16,
}

impl FamilyTelemetry {
    /// Returns the lifecycle state (`Active`, `Cooldown`, or `Retired`).
    pub fn state(self) -> FamilyState {
        self.state
    }

    /// Returns cumulative deterministic work units spent by this family.
    pub fn ticks_spent(self) -> work::Units {
        self.ticks_spent
    }

    /// Returns cumulative cuts from this family accepted into the LP.
    pub fn cuts_accepted(self) -> u32 {
        self.cuts_accepted
    }

    /// Returns cumulative dual-gain score attributed to accepted cuts from this family.
    pub fn dual_gain_score(self) -> u64 {
        self.dual_gain_score
    }

    /// Returns consecutive rounds where this family ran and had zero cuts accepted.
    pub fn zero_rounds(self) -> u16 {
        self.zero_rounds
    }
}

/// Dynamic pool selection thresholds derived from rolling LP solve tick growth.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityControl {
    min_efficacy: f64,
    max_cosine_scale: f64,
    round_cap_scale: model::ratio::Ratio,
}

impl Default for DensityControl {
    fn default() -> DensityControl {
        DensityControl {
            min_efficacy: DensityControl::BASE_MIN_EFFICACY,
            max_cosine_scale: 1.0,
            round_cap_scale: model::ratio::Ratio::new(1, 1).unwrap_or(model::ratio::Ratio::ZERO),
        }
    }
}

impl DensityControl {
    const BASE_MIN_EFFICACY: f64 = 1e-4;
    // Exact values of 10^(-4.0 + 0.2 * k) for k in 0..=10, avoiding platform libm `powf`.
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

    /// Returns the dynamic minimum Euclidean efficacy required for a cut candidate.
    pub fn min_efficacy(self) -> f64 {
        self.min_efficacy
    }

    /// Returns the multiplicative scale applied to maximum allowed cosine parallelism in `(0.0, 1.0]`.
    pub fn max_cosine_scale(self) -> f64 {
        self.max_cosine_scale
    }

    /// Returns the exact per-round count cap ratio in `[350/1000, 1]`.
    pub fn round_cap_scale(self) -> model::ratio::Ratio {
        self.round_cap_scale
    }

    /// Computes dynamic density thresholds from a rolling-to-baseline LP pressure ratio in `[0, 1]`.
    pub fn from_pressure(pressure: model::ratio::Ratio) -> DensityControl {
        let num = u64::from(pressure.numerator());
        let den = u64::from(pressure.denominator().get());
        let pressure_milli = num.saturating_mul(1_000) / den;
        let clamped = pressure_milli.min(1_000);
        let segment = usize::try_from(clamped / 100).unwrap_or(10).min(10);
        let min_efficacy = if segment >= 10 {
            1e-2
        } else {
            let lo = DensityControl::EFFICACY_KNOTS
                .get(segment)
                .copied()
                .unwrap_or(1e-4);
            let hi = DensityControl::EFFICACY_KNOTS
                .get(segment + 1)
                .copied()
                .unwrap_or(1e-2);
            let t = (clamped % 100) as f64 / 100.0;
            lo + (hi - lo) * t
        };
        let frac = clamped as f64 / 1_000.0;
        let max_cosine_scale = (1.0 - 0.5 * frac).clamp(0.5, 1.0);
        let scale_milli =
            u32::try_from(1_000_u64.saturating_sub(clamped.saturating_mul(650) / 1_000))
                .unwrap_or(350);
        let round_cap_scale =
            model::ratio::Ratio::new(scale_milli, 1_000).unwrap_or(model::ratio::Ratio::ZERO);

        DensityControl {
            min_efficacy,
            max_cosine_scale,
            round_cap_scale,
        }
    }
}

/// Per-round separation tick budget and per-family tick shares produced by [`FamilyScheduler`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundAllocation {
    round_budget: work::Units,
    family_budgets: [work::Units; SLOT_COUNT],
}

impl RoundAllocation {
    /// Returns an unbounded allocation used by standalone unit tests.
    pub const fn unlimited() -> RoundAllocation {
        RoundAllocation {
            round_budget: work::Units::new(u64::MAX),
            family_budgets: [work::Units::new(u64::MAX); SLOT_COUNT],
        }
    }

    /// Returns the total separation work allowance for the current round.
    pub const fn round_budget(&self) -> work::Units {
        self.round_budget
    }

    /// Returns the work budget allocated to `slot` in the current round.
    pub fn family_budget(&self, slot: Slot) -> work::Units {
        self.family_budgets
            .get(slot.index())
            .copied()
            .unwrap_or_else(|| work::Units::new(0))
    }

    /// Returns the remaining allocation after subtracting `round_spent` and per-slot spent work.
    pub(crate) fn remaining(
        &self,
        round_spent: work::Units,
        slot_spent: &[work::Units; SLOT_COUNT],
    ) -> RoundAllocation {
        let mut family_budgets = [work::Units::new(0); SLOT_COUNT];
        for (dst, (budget, spent)) in family_budgets
            .iter_mut()
            .zip(self.family_budgets.iter().zip(slot_spent.iter()))
        {
            *dst = budget.less(*spent);
        }

        RoundAllocation {
            round_budget: self.round_budget.less(round_spent),
            family_budgets,
        }
    }

    /// Converts `slot`'s work budget into a deterministic separation-entry count using `weights`.
    pub fn family_entry_budget(&self, slot: Slot, weights: work::Weights) -> u64 {
        RoundAllocation::ticks_to_entries(self.family_budget(slot), weights)
    }

    /// Converts a separation work allowance into an entry count using `weights`.
    pub fn ticks_to_entries(ticks: work::Units, weights: work::Weights) -> u64 {
        if ticks.get() == u64::MAX {
            return u64::MAX;
        }
        let per_64 = u64::from(weights.separation_per_64.max(1));

        ticks
            .get()
            .saturating_mul(64)
            .checked_div(per_64)
            .unwrap_or(u64::MAX)
    }
}

/// Adaptive round and per-family tick scheduler across all nine cutting-plane separator slots.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyScheduler {
    mode: ContextMode,
    telemetry: [FamilyTelemetry; SLOT_COUNT],
    total_lp_ticks: work::Units,
    total_cut_ticks: work::Units,
    consecutive_dual_stalls: u16,
    initial_lp_ticks: work::Units,
    last_lp_ticks: work::Units,
    rolling_lp_ticks: work::Units,
    round_index: u64,
    round_ticks: [work::Units; SLOT_COUNT],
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

    /// Initializes a scheduler for `mode` given the opening LP solve work `initial_lp`.
    pub fn new(mode: ContextMode, initial_lp: work::Units) -> FamilyScheduler {
        FamilyScheduler {
            mode,
            telemetry: [FamilyTelemetry::default(); SLOT_COUNT],
            total_lp_ticks: initial_lp,
            total_cut_ticks: work::Units::new(0),
            consecutive_dual_stalls: 0,
            initial_lp_ticks: initial_lp,
            last_lp_ticks: initial_lp,
            rolling_lp_ticks: initial_lp,
            round_index: 0,
            round_ticks: [work::Units::new(0); SLOT_COUNT],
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

    /// Returns cumulative LP solve work recorded across the loop.
    pub fn total_lp(&self) -> work::Units {
        self.total_lp_ticks
    }

    /// Returns cumulative separation work recorded across all families.
    pub fn total_cuts(&self) -> work::Units {
        self.total_cut_ticks
    }

    /// Returns per-slot separation work recorded so far in the active round.
    pub(crate) fn round_slot_ticks(&self) -> &[work::Units; SLOT_COUNT] {
        &self.round_ticks
    }

    /// Returns total separation work recorded so far in the active round.
    pub(crate) fn round_cut_ticks(&self) -> work::Units {
        self.round_ticks
            .iter()
            .copied()
            .fold(work::Units::new(0), work::Units::add)
    }

    /// Returns the count of consecutive rounds whose marginal dual gain per tick stalled.
    pub fn consecutive_dual_stalls(&self) -> u16 {
        self.consecutive_dual_stalls
    }

    /// Returns the round index (`0` before the first round completes).
    pub fn round_index(&self) -> u64 {
        self.round_index
    }

    /// Computes the continuous separation work budget for the upcoming round.
    pub fn round_budget(&self) -> work::Units {
        let floor = self.base_floor();
        let raw_budget = self.last_lp_ticks.get().saturating_add(floor);
        let lp_ref = self
            .total_lp_ticks
            .get()
            .max(self.initial_lp_ticks.get())
            .max(floor);
        if self.total_cut_ticks.get() <= lp_ref {
            return work::Units::new(raw_budget);
        }
        let min_floor = (floor / 4).max(1);
        let scaled = u128::from(raw_budget).saturating_mul(u128::from(lp_ref))
            / u128::from(self.total_cut_ticks.get().max(1));

        work::Units::new(u64::try_from(scaled).unwrap_or(u64::MAX).max(min_floor))
    }

    /// Allocates round and per-family separation work budgets across active enabled slots.
    pub fn allocate(&self, active: families::Families, cglp: CglpMode) -> RoundAllocation {
        let round_budget_ticks = self.round_budget().get();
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

        let mut family_budgets = [work::Units::new(0); SLOT_COUNT];
        if active_count == 0 || total_weight == 0 {
            return RoundAllocation {
                round_budget: work::Units::new(round_budget_ticks),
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
            // `round_budget`.
            let budget = if exploration {
                raw.max(round_budget_ticks / 3)
            } else {
                raw
            }
            .min(round_budget_ticks);
            if let Some(cell) = family_budgets.get_mut(idx) {
                *cell = work::Units::new(budget);
            }
        }

        RoundAllocation {
            round_budget: work::Units::new(round_budget_ticks),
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
            .get()
            .max(self.initial_lp_ticks.get())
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
            .get()
            .max(FamilyScheduler::LP_BASELINE_FLOOR);
        let growth_milli = self.rolling_lp_ticks.get().saturating_mul(1_000) / baseline;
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
        let num = u32::try_from(pressure_milli.min(1_000)).unwrap_or(1_000);
        let pressure = model::ratio::Ratio::new(num, 1_000).unwrap_or(model::ratio::Ratio::ZERO);

        DensityControl::from_pressure(pressure)
    }

    /// Records separation work spent and cuts accepted for `slot` within the current round.
    pub fn observe_separation(&mut self, slot: Slot, ticks: work::Units, accepted: u32) {
        let idx = slot.index();
        if let Some(telem) = self.telemetry.get_mut(idx) {
            telem.ticks_spent = telem.ticks_spent.add(ticks);
            telem.cuts_accepted = telem.cuts_accepted.saturating_add(accepted);
        }
        if let Some(rt) = self.round_ticks.get_mut(idx) {
            *rt = rt.add(ticks);
        }
        if let Some(ra) = self.round_accepted.get_mut(idx) {
            *ra = ra.saturating_add(accepted);
        }
        self.total_cut_ticks = self.total_cut_ticks.add(ticks);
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

    /// Finalizes the current round with LP resolve work and dual-bound gain, updating bandit rewards,
    /// family cooldowns, rolling LP ticks, and marginal stall state.
    pub fn finish_round(
        &mut self,
        lp_work: work::Units,
        dual_bound_delta: f64,
        reference: f64,
        grid_stepped: GridStep,
    ) {
        let lp_ticks = lp_work.get();
        let round_cut_ticks: u64 = self.round_cut_ticks().get();
        self.total_lp_ticks = self.total_lp_ticks.add(lp_work);
        if lp_ticks > 0 {
            self.last_lp_ticks = lp_work;
            self.rolling_lp_ticks = match self.round_index == 0 || self.rolling_lp_ticks.get() == 0
            {
                true => lp_work,
                false => work::Units::new(
                    self.rolling_lp_ticks
                        .get()
                        .saturating_mul(3)
                        .saturating_add(lp_ticks)
                        / 4,
                ),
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
            let ran_ticks = self.round_ticks.get(idx).map_or(0, |u| u.get());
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
        self.round_ticks = [work::Units::new(0); SLOT_COUNT];
        self.round_accepted = [0; SLOT_COUNT];
    }

    /// Returns whether marginal dual bound gain per tick has stalled past the smooth horizon.
    pub fn should_stop(&self) -> bool {
        let total_ticks = self.total_lp_ticks.add(self.total_cut_ticks).get();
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
            && self.total_cut_ticks.get()
                > self
                    .total_lp_ticks
                    .get()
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
            || telem.ticks_spent.get() < FamilyScheduler::EXPLORATION_FLOOR_TICKS
        {
            return FamilyScheduler::EXPLORATION_WEIGHT;
        }
        let reward = telem
            .dual_gain_score
            .saturating_add(
                u64::from(telem.cuts_accepted).saturating_mul(FamilyScheduler::ACCEPTED_WEIGHT),
            )
            .saturating_add(FamilyScheduler::PRIOR_WEIGHT);
        let ticks_k = (telem.ticks_spent.get() / 1_024).max(1);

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
        let small = FamilyScheduler::new(ContextMode::Root, work::Units::new(1_000));
        let medium = FamilyScheduler::new(ContextMode::Root, work::Units::new(50_000));
        let large = FamilyScheduler::new(ContextMode::Root, work::Units::new(200_000));
        assert!(small.round_budget() < medium.round_budget());
        assert!(medium.round_budget() < large.round_budget());
        assert!(small.round_budget().get() >= 65_536);

        let node = FamilyScheduler::new(ContextMode::TreeNode, work::Units::new(1_000));
        assert!(node.round_budget() < small.round_budget());

        let mut heavy_cuts = FamilyScheduler::new(ContextMode::Root, work::Units::new(100_000));
        heavy_cuts.observe_separation(Slot::Mir, work::Units::new(300_000), 10);
        assert!(heavy_cuts.round_budget() < large.round_budget());
        assert!(heavy_cuts.round_budget().get() >= 16_384);
    }

    #[test]
    fn bandit_budget_favors_high_yield_families_and_cools_zero_yield_exponentially() {
        let active = families::Families::of(families::Mode::On);
        let mut scheduler = FamilyScheduler::new(ContextMode::Root, work::Units::new(100_000));

        // Exploration rounds allocate equal weights across enabled standard families.
        let r0 = scheduler.allocate(active, CglpMode::Off);
        assert_eq!(
            r0.family_budget(Slot::Knapsack),
            r0.family_budget(Slot::Mir)
        );
        assert_eq!(r0.family_budget(Slot::Cglp).get(), 0);

        // Round 0: MIR yields cuts and dual gain; Clique yields nothing.
        scheduler.observe_separation(Slot::Knapsack, work::Units::new(20_000), 3);
        scheduler.observe_separation(Slot::Mir, work::Units::new(20_000), 8);
        scheduler.observe_separation(Slot::Clique, work::Units::new(20_000), 0);
        scheduler.observe_separation(Slot::ZeroHalf, work::Units::new(20_000), 2);
        scheduler.finish_round(work::Units::new(50_000), 5.0, 100.0, GridStep::Stepped);
        assert_eq!(
            scheduler.telemetry(Slot::Clique).state(),
            FamilyState::Active
        );

        // Round 1: Clique yields nothing again -> enters Cooldown { rounds_left: 1 }.
        scheduler.observe_separation(Slot::Knapsack, work::Units::new(20_000), 2);
        scheduler.observe_separation(Slot::Mir, work::Units::new(20_000), 10);
        scheduler.observe_separation(Slot::Clique, work::Units::new(20_000), 0);
        scheduler.observe_separation(Slot::ZeroHalf, work::Units::new(20_000), 1);
        scheduler.finish_round(work::Units::new(50_000), 4.0, 100.0, GridStep::None);
        assert_eq!(
            scheduler.telemetry(Slot::Clique).state(),
            FamilyState::Cooldown { rounds_left: 1 }
        );

        let r2 = scheduler.allocate(active, CglpMode::Off);
        assert_eq!(r2.family_budget(Slot::Clique).get(), 0);
        assert!(r2.family_budget(Slot::Mir) > r2.family_budget(Slot::ZeroHalf));

        // Round 2 (no progress wake): Clique decrements from 1 -> Active.
        scheduler.observe_separation(Slot::Mir, work::Units::new(20_000), 4);
        scheduler.finish_round(work::Units::new(50_000), 0.1, 100.0, GridStep::None);
        assert_eq!(
            scheduler.telemetry(Slot::Clique).state(),
            FamilyState::Active
        );

        // Round 3: Clique yields nothing -> zero_rounds = 3 -> exponential Cooldown { rounds_left: 2 }.
        scheduler.observe_separation(Slot::Clique, work::Units::new(20_000), 0);
        scheduler.finish_round(work::Units::new(50_000), 0.1, 100.0, GridStep::None);
        assert_eq!(
            scheduler.telemetry(Slot::Clique).state(),
            FamilyState::Cooldown { rounds_left: 2 }
        );

        // Progress jump wakes Cooldown early.
        scheduler.observe_separation(Slot::Mir, work::Units::new(20_000), 5);
        scheduler.finish_round(work::Units::new(50_000), 2.0, 100.0, GridStep::Stepped);
        assert_eq!(
            scheduler.telemetry(Slot::Clique).state(),
            FamilyState::Active
        );

        // Reset restores all retired/cooled families.
        for _ in 0..8 {
            scheduler.observe_separation(Slot::Clique, work::Units::new(10_000), 0);
            scheduler.finish_round(work::Units::new(10_000), 0.1, 100.0, GridStep::None);
        }
        assert_eq!(
            scheduler.telemetry(Slot::Clique).state(),
            FamilyState::Retired
        );
        scheduler.reset();
        assert_eq!(
            scheduler.telemetry(Slot::Clique).state(),
            FamilyState::Active
        );
    }

    #[test]
    fn density_control_tightens_smoothly_under_lp_tick_growth() {
        let mut scheduler = FamilyScheduler::new(ContextMode::Root, work::Units::new(20_000));
        let base = scheduler.density_control();
        assert_eq!(base, DensityControl::default());

        // Double LP resolve ticks -> pressure engages smoothly.
        scheduler.observe_separation(Slot::Mir, work::Units::new(10_000), 5);
        scheduler.finish_round(work::Units::new(50_000), 1.0, 100.0, GridStep::Stepped);
        let mid = scheduler.density_control();
        assert!(mid.min_efficacy() > base.min_efficacy());
        assert!(mid.max_cosine_scale() < base.max_cosine_scale());
        assert!(mid.round_cap_scale().approximate() < base.round_cap_scale().approximate());

        // Heavy 5x LP resolve ticks -> full pressure tightening.
        for _ in 0..8 {
            scheduler.observe_separation(Slot::Mir, work::Units::new(10_000), 5);
            scheduler.finish_round(work::Units::new(120_000), 1.0, 100.0, GridStep::Stepped);
        }
        let high = scheduler.density_control();
        assert!(high.min_efficacy() > mid.min_efficacy());
        assert!(high.max_cosine_scale() < mid.max_cosine_scale());
        assert_eq!(high.round_cap_scale().numerator(), 7);
        assert_eq!(high.round_cap_scale().denominator().get(), 20);
    }

    #[test]
    fn marginal_dual_stalls_trigger_smooth_termination() {
        let mut scheduler = FamilyScheduler::new(ContextMode::Root, work::Units::new(100_000));
        assert!(!scheduler.should_stop());

        scheduler.observe_separation(Slot::Mir, work::Units::new(10_000), 2);
        scheduler.finish_round(work::Units::new(100_000), 0.0, 100.0, GridStep::None);
        assert!(!scheduler.should_stop());

        scheduler.observe_separation(Slot::Mir, work::Units::new(10_000), 2);
        scheduler.finish_round(work::Units::new(100_000), 0.0, 100.0, GridStep::None);
        assert!(!scheduler.should_stop());

        scheduler.observe_separation(Slot::Mir, work::Units::new(10_000), 2);
        scheduler.finish_round(work::Units::new(100_000), 0.0, 100.0, GridStep::None);
        assert!(scheduler.should_stop());

        let mut heavy = FamilyScheduler::new(ContextMode::Root, work::Units::new(1_100_000));
        heavy.observe_separation(Slot::Mir, work::Units::new(10_000), 2);
        heavy.finish_round(work::Units::new(100_000), 0.0, 100.0, GridStep::None);
        assert!(!heavy.should_stop());
        heavy.observe_separation(Slot::Mir, work::Units::new(10_000), 2);
        heavy.finish_round(work::Units::new(100_000), 0.0, 100.0, GridStep::None);
        assert!(heavy.should_stop());

        let alloc =
            scheduler.allocate(families::Families::of(families::Mode::On), CglpMode::Active);
        assert!(alloc.family_entry_budget(Slot::Mir, work::Weights::default()) > 0);
        assert_eq!(Slot::from(cut::Family::ZeroHalf), Slot::ZeroHalf);

        // Even with positive fractional dual gains, cut work > 4x total LP work past round 4 stops cleanly.
        let mut cut_heavy = FamilyScheduler::new(ContextMode::Root, work::Units::new(100));
        for _ in 0..4 {
            cut_heavy.observe_separation(Slot::Mir, work::Units::new(1_000), 1);
            cut_heavy.finish_round(work::Units::new(100), 1.0, 100.0, GridStep::None);
        }
        assert!(cut_heavy.should_stop());
    }
}
