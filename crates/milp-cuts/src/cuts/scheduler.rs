//! Cut-loop controller, smooth `DetClock` + dual-bound ROI adaptation, and family work budgeting.
//!
//! Coordinates root and tree-node cutting-plane rounds using shared monotonic `(cuts_rem,
//! nnz_rem, work_rem)` budgets, smooth row-count ROI scaling (zero rectangular row walls),
//! deterministic per-family work floors reserving budget for auxiliary separators, stagnation
//! strategy escalation, single-increment `zero_rounds` merging across workers, and clean
//! flag-zeroing transitions into branching.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.

use std::collections::BTreeMap;

use milp_core::{clock, space::validity};
use milp_exact::number;
use milp_model::kernel::cut;
use milp_model::policy;

use crate::cuts::{exact, separate, settings, tree_policy};

/// Minimum deterministic work floor reserved for each active auxiliary cutting-plane family so
/// downstream generators are never starved by earlier expensive passes.
pub const MIN_FAMILY_FLOOR_WORK: u64 = clock::DetClock::work_units_to_sub_ticks(512);

const CUT_TO_LP_RATE_NUM: u64 = 5;
const CUT_TO_LP_RATE_DEN: u64 = 32;
const COOLDOWN_ZERO_ROUNDS: u32 = 4;
const RETIRE_ZERO_ROUNDS: u32 = 64;
const MAX_COOLDOWN_EXP: u32 = 3;
const WAKE_REL_GAIN: f64 = 5e-3;

const SMOOTH_ROI_PIVOT_ROWS: u128 = 2_000;
const MIN_ROI_PPM: u64 = 250_000; // 0.25 floor in parts per million
const PRIMARY_FAMILY_SHARE_NUM: u64 = 5;
const STRUCTURAL_FAMILY_SHARE: u64 = 3;
const CONDITIONAL_FAMILY_SHARE: u64 = 2;
const AUXILIARY_FAMILY_SHARE: u64 = 1;
const EXPLORATION_ROUNDS: u32 = 4;
const EXPLORATION_FAMILY_DIVISOR_CAP: u64 = 5;
const MAX_STARVED_GRACE_ROUNDS: u32 = 2;
const TINY_WORK_FLOOR: u64 = clock::DetClock::work_units_to_sub_ticks(64);
const ROOT_BASE_FLOOR: u64 = clock::DetClock::work_units_to_sub_ticks(10_240);
const GROWTH_LOW_MILLI: u64 = 1_250;
const GROWTH_HIGH_MILLI: u64 = 4_000;
const BASE_MIN_EFFICACY: f64 = 1e-4;
const MAX_DENSITY_EFFICACY: f64 = 2e-4;
const EFFICACY_KNOTS: [f64; 11] = [
    1.0e-4, 1.1e-4, 1.2e-4, 1.3e-4, 1.4e-4, 1.5e-4, 1.6e-4, 1.7e-4, 1.8e-4, 1.9e-4, 2.0e-4,
];

/// Search context governing cut-loop pass intensity and smooth tail-off limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContextMode {
    /// Root relaxation separation loop before branching begins.
    Root,
    /// Search-tree node separation pass at tree `depth`.
    TreeNode {
        /// Zero-based search-tree depth.
        depth: u32,
    },
}

/// Shared monotonic resource budget `(cuts_remaining, nnz_remaining, work_remaining)`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundBudget {
    /// Remaining accepted cuts permitted in this round.
    pub cuts_remaining: usize,
    /// Remaining matrix non-zeros permitted across accepted cuts.
    pub nnz_remaining: usize,
    /// Remaining deterministic `DetClock` sub-ticks allotted to separation work.
    pub work_remaining: u64,
}

impl RoundBudget {
    /// Creates a new [`RoundBudget`].
    #[must_use]
    pub const fn new(cuts_remaining: usize, nnz_remaining: usize, work_remaining: u64) -> Self {
        Self {
            cuts_remaining,
            nnz_remaining,
            work_remaining,
        }
    }

    /// Deducts committed cuts, nonzeros, and work monotonically (saturating at zero).
    pub fn consume(&mut self, cuts: usize, nnz: usize, work: u64) {
        self.cuts_remaining = self.cuts_remaining.saturating_sub(cuts);
        self.nnz_remaining = self.nnz_remaining.saturating_sub(nnz);
        self.work_remaining = self.work_remaining.saturating_sub(work);
    }

    /// Returns `true` when cuts or work budget has reached zero.
    #[must_use]
    pub const fn exhausted(&self) -> bool {
        self.cuts_remaining == 0 || self.work_remaining == 0
    }
}

/// Reasons a cutting-plane loop cleanly stops and hands off control to Branch-and-Cut.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StopReason {
    /// Master cuts switch disabled or round budget disabled (e.g., zero configured rounds).
    Disabled,
    /// Maximum configured root or node rounds reached smoothly.
    MaxRounds,
    /// No active family separated any violated cut in this pass.
    NoCutsFound,
    /// Work-normalized relative dual-bound gain fell below the configured ROI threshold.
    TailOff,
    /// Shared deterministic work, cut-count, or nonzero budget exhausted.
    BudgetExhausted,
    /// Cooperative cancellation flag observed.
    Cancelled,
}

/// Clean handoff state produced when transitioning out of cutting planes into branching.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchTransition {
    /// Always `false` upon transition so downstream branching sees separation flags zeroed.
    pub cuts_active: bool,
    /// Why the cut loop terminated.
    pub reason: StopReason,
    /// Total rounds completed in this controller lifetime.
    pub rounds_completed: u32,
    /// Cumulative cuts applied across rounds.
    pub total_cuts_applied: usize,
    /// Final escalation strategy reached before handoff.
    pub final_strategy: policy::CutStrategy,
}

/// Decision returned by [`CutLoopController::record_round`] after evaluating ROI and budgets.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CutLoopDecision {
    /// Continue with another separation round under updated strategy and budget.
    Continue {
        /// Escalated or maintained separation strategy for the next pass.
        strategy: policy::CutStrategy,
        /// Per-round budget allocated for the next pass.
        next_budget: RoundBudget,
    },
    /// Conclude cutting planes and hand off cleanly to Branch-and-Cut.
    Stop(BranchTransition),
}

/// Worker-local cutting-plane round summary emitted at epoch barriers for deterministic merge.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerRoundSummary {
    /// Cuts applied by this worker during the barrier epoch.
    pub cuts_applied: usize,
    /// Matrix non-zeros added by this worker during the barrier epoch.
    pub nnz_applied: usize,
    /// Deterministic separation work ticks charged by this worker during the barrier epoch.
    pub work_spent: u64,
    /// Rounds executed in this epoch (`0` or `>= 1`).
    pub rounds_completed: u32,
}

impl WorkerRoundSummary {
    /// Creates a [`WorkerRoundSummary`] emitted at an epoch synchronization barrier.
    #[must_use]
    pub const fn new(
        cuts_applied: usize,
        nnz_applied: usize,
        work_spent: u64,
        rounds_completed: u32,
    ) -> Self {
        Self {
            cuts_applied,
            nnz_applied,
            work_spent,
            rounds_completed,
        }
    }
}

/// Dynamic pool selection thresholds derived from rolling LP resolve work growth.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityControl {
    min_efficacy: f64,
    max_cosine_scale: f64,
    round_cap_scale_milli: u32,
}

impl Default for DensityControl {
    fn default() -> Self {
        Self {
            min_efficacy: BASE_MIN_EFFICACY,
            max_cosine_scale: 1.0,
            round_cap_scale_milli: 1_000,
        }
    }
}

impl DensityControl {
    /// Returns the dynamic minimum Euclidean efficacy required for candidate cuts.
    #[must_use]
    pub const fn min_efficacy(self) -> f64 {
        self.min_efficacy
    }

    /// Returns the multiplicative scale applied to maximum allowed cosine similarity in `[0.75, 1.0]`.
    #[must_use]
    pub const fn max_cosine_scale(self) -> f64 {
        self.max_cosine_scale
    }

    /// Returns the per-round cut count cap scaling factor in per-mille `[750 ..= 1_000]`.
    #[must_use]
    pub const fn round_cap_scale_milli(self) -> u32 {
        self.round_cap_scale_milli
    }

    /// Computes dynamic density thresholds from an LP pressure in `[0 ..= 1_000]` per-mille.
    #[must_use]
    pub fn from_pressure_milli(pressure_milli: u64) -> Self {
        let clamped = pressure_milli.min(1_000);
        let clamped_u32 = u32::try_from(clamped).unwrap_or(1_000);
        let segment = usize::try_from(clamped_u32 / 100).unwrap_or(10).min(10);
        let min_efficacy = if segment >= 10 {
            MAX_DENSITY_EFFICACY
        } else {
            let lo = EFFICACY_KNOTS
                .get(segment)
                .copied()
                .unwrap_or(BASE_MIN_EFFICACY);
            let hi = EFFICACY_KNOTS
                .get(segment + 1)
                .copied()
                .unwrap_or(MAX_DENSITY_EFFICACY);
            let t = f64::from(clamped_u32 % 100) / 100.0;
            lo + (hi - lo) * t
        };
        let frac = f64::from(clamped_u32) / 1_000.0;
        let max_cosine_scale = (1.0 - 0.25 * frac).clamp(0.75, 1.0);
        let round_cap_scale_milli =
            u32::try_from(1_000_u64.saturating_sub(clamped.saturating_mul(250) / 1_000))
                .unwrap_or(750)
                .clamp(750, 1_000);

        Self {
            min_efficacy,
            max_cosine_scale,
            round_cap_scale_milli,
        }
    }
}

/// Cross-round cache of static formulation inequalities, facility projections, and `DerivedVubIndex`.
/// Whether static problem equalities contain any candidate degree-2 linking column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConservationPresence {
    /// Equality topology contains no candidate degree-2 linking columns.
    Absent,
    /// Equality topology contains at least one candidate degree-2 linking column.
    Present,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct RoundStaticCache {
    pub(crate) row_sides: Vec<exact::BoundSides>,
    pub(crate) col_sides: Vec<exact::BoundSides>,
    pub(crate) problem_validity: Option<validity::Validity>,
    pub(crate) scope_validity: Option<validity::Validity>,
    pub(crate) static_bases: Vec<separate::BaseInequality>,
    pub(crate) projected_bases: Vec<separate::BaseInequality>,
    pub(crate) combined_bases: Vec<separate::BaseInequality>,
    pub(crate) combined_sig: (usize, u64),
    pub(crate) proj_ran: bool,
    pub(crate) derived_vub_sig: Option<(usize, u64)>,
    pub(crate) derived_vubs: Option<separate::DerivedVubIndex>,
    pub(crate) cons_presence: Option<ConservationPresence>,
}

/// Shared cross-round state tracking cumulative ROI, zero-cut stagnation, and budget ledger.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CutSchedulerState {
    /// Active cutting-plane strategy (may escalate smoothly upon stagnation).
    pub strategy: policy::CutStrategy,
    /// Cumulative rounds executed in the current context.
    pub rounds_completed: u32,
    /// Consecutive zero-applied-cut passes (`incremented at most once per epoch/round`).
    pub zero_rounds: u32,
    /// Consecutive dual-bound tail-off rounds below ROI threshold.
    pub stagnant_rounds: u32,
    /// Total cuts applied so far.
    pub total_cuts_applied: usize,
    /// Total non-zeros applied so far.
    pub total_nnz_applied: usize,
    /// Total deterministic separation work spent so far.
    pub total_work_spent: u64,
    /// Per-family consecutive rounds returning zero generated and applied cuts.
    pub family_zero_streak: [u32; cut::SeparatorSlot::ALL.len()],
    /// Per-family remaining cooldown rounds before reactivating after `COOLDOWN_ZERO_ROUNDS`.
    pub family_cooldown_left: [u32; cut::SeparatorSlot::ALL.len()],
    /// Cumulative accepted cuts observed per family across rounds.
    pub family_applied: [u64; cut::SeparatorSlot::ALL.len()],
    /// Cumulative dual-bound gain reward score attributed per family across rounds.
    pub family_dual_gain: [u64; cut::SeparatorSlot::ALL.len()],
    /// Accepted cuts observed per family in the most recent separation pass.
    pub last_round_applied: [u64; cut::SeparatorSlot::ALL.len()],
    /// Latest exact or rationalized dual bound recorded after resolving LP.
    pub last_bound: Option<number::Rational>,
    /// Flag cleared to `false` when transitioning to branching.
    pub cuts_active: bool,
}

impl CutSchedulerState {
    /// Creates initial [`CutSchedulerState`] for `strategy`.
    #[must_use]
    pub const fn new(strategy: policy::CutStrategy) -> Self {
        Self {
            strategy,
            rounds_completed: 0,
            zero_rounds: 0,
            stagnant_rounds: 0,
            total_cuts_applied: 0,
            total_nnz_applied: 0,
            total_work_spent: 0,
            family_zero_streak: [0; cut::SeparatorSlot::ALL.len()],
            family_cooldown_left: [0; cut::SeparatorSlot::ALL.len()],
            family_applied: [0; cut::SeparatorSlot::ALL.len()],
            family_dual_gain: [0; cut::SeparatorSlot::ALL.len()],
            last_round_applied: [0; cut::SeparatorSlot::ALL.len()],
            last_bound: None,
            cuts_active: true,
        }
    }
}

/// Smooth dual-bound ROI and `DetClock`-budgeted cutting-plane loop controller.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CutLoopController {
    cfg: settings::CutSettings,
    mode: ContextMode,
    row_count: usize,
    col_count: usize,
    root_lp_work: u64,
    lp_work_initial: u64,
    lp_work_rolling: u64,
    cumulative_lp_work: u64,
    stagnant_lp_resolve_work: u64,
    remaining_total_work: u64,
    max_rounds_override: Option<u32>,
    state: CutSchedulerState,
    roi_factor_ppm: u64,
    starved_families: settings::FamilyMask,
    family_starved_grace: [u32; cut::SeparatorSlot::ALL.len()],
    last_round_ran: [bool; cut::SeparatorSlot::ALL.len()],
    family_cut_cost: [u64; cut::SeparatorSlot::ALL.len()],
    funded_families: settings::FamilyMask,
    lp_size: Option<tree_policy::LpSizeSnapshot>,
    family_order: Option<[cut::SeparatorSlot; cut::SeparatorSlot::ALL.len()]>,
    pub(crate) round_cache: RoundStaticCache,
}

impl CutLoopController {
    /// Constructs a [`CutLoopController`] calibrated smoothly against formulation size and `root_lp_work`.
    #[must_use]
    pub fn new(
        policy: policy::CutsPolicy,
        mode: ContextMode,
        row_count: usize,
        col_count: usize,
        root_lp_work: u64,
        initial_bound: Option<number::Rational>,
    ) -> Self {
        let cfg = settings::CutSettings::from_policy(policy);
        let roi_factor_ppm = smooth_row_roi_ppm(row_count);
        let remaining_total_work =
            compute_total_cut_work(policy, mode, root_lp_work, roi_factor_ppm);

        let mut state = CutSchedulerState::new(policy.strategy);
        state.last_bound = initial_bound;
        state.cuts_active = Self::is_eligible(policy, mode);

        Self {
            cfg,
            mode,
            row_count,
            col_count,
            root_lp_work,
            lp_work_initial: root_lp_work,
            lp_work_rolling: root_lp_work,
            cumulative_lp_work: root_lp_work,
            stagnant_lp_resolve_work: 0,
            remaining_total_work,
            max_rounds_override: None,
            state,
            roi_factor_ppm,
            starved_families: settings::FamilyMask::new(0),
            family_starved_grace: [0; cut::SeparatorSlot::ALL.len()],
            last_round_ran: [false; cut::SeparatorSlot::ALL.len()],
            family_cut_cost: [0; cut::SeparatorSlot::ALL.len()],
            funded_families: settings::FamilyMask::new(0),
            lp_size: None,
            family_order: None,
            round_cache: RoundStaticCache::default(),
        }
    }

    pub(crate) const fn set_starved_families(&mut self, starved: settings::FamilyMask) {
        self.starved_families = starved;
    }

    /// Updates opening `root_lp_work` before separation rounds begin (used when the initial root LP
    /// was solved inside the cut loop itself).
    pub fn seed_root_lp_work(&mut self, root_lp_work: u64) {
        if self.state.rounds_completed > 0 {
            return;
        }
        self.root_lp_work = root_lp_work;
        self.lp_work_initial = root_lp_work;
        self.lp_work_rolling = root_lp_work;
        self.cumulative_lp_work = root_lp_work;
        self.remaining_total_work = compute_total_cut_work(
            self.cfg.policy,
            self.mode,
            root_lp_work,
            self.roi_factor_ppm,
        );
    }

    /// Sizes the total root cut budget from the measured root LP cost while round sizing keeps its
    /// seed anchor.
    pub fn anchor_total_work(&mut self, measured_root_lp_work: u64) {
        if self.state.rounds_completed > 0 || measured_root_lp_work <= self.root_lp_work {
            return;
        }
        self.remaining_total_work = compute_total_cut_work(
            self.cfg.policy,
            self.mode,
            measured_root_lp_work,
            self.roi_factor_ppm,
        );
    }

    /// Root work a family is funded with: its measured cost per accepted cut while its latest
    /// yielding round moved the bound past tail-off, else zero.
    #[must_use]
    pub fn funding_floor(&self, slot: cut::SeparatorSlot) -> u64 {
        if self.mode != ContextMode::Root || !self.funded_families.contains(slot) {
            return 0;
        }
        self.family_cut_cost
            .get(slot.bit() as usize)
            .copied()
            .unwrap_or(0)
            .min(self.remaining_total_work)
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
        self.family_order = Some(order);
        self
    }

    /// Returns the deterministic execution order across all nine separator slots for this context.
    #[must_use]
    pub fn separation_order(&self) -> [cut::SeparatorSlot; cut::SeparatorSlot::ALL.len()] {
        self.family_order.unwrap_or([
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

    /// Attaches root LP baseline `(initial_rows, initial_nnz)` for dynamic density headroom
    /// guarding.
    #[must_use]
    pub fn with_lp_baseline(mut self, initial_rows: usize, initial_nnz: usize) -> Self {
        self.lp_size = Some(tree_policy::LpSizeSnapshot::new(
            initial_rows,
            initial_nnz,
            initial_rows,
            initial_nnz,
        ));
        self
    }

    /// Sets both root baseline and current active LP row/nonzero counts for density headroom.
    pub fn set_density_baseline(
        &mut self,
        initial_rows: usize,
        initial_nnz: usize,
        current_rows: usize,
        current_nnz: usize,
    ) {
        self.lp_size = Some(tree_policy::LpSizeSnapshot::new(
            initial_rows,
            initial_nnz,
            current_rows,
            current_nnz,
        ));
    }

    /// Computes dynamic LP-density headroom relative to root LP size when baseline counts were
    /// provided.
    #[must_use]
    pub fn density_headroom(&self) -> Option<tree_policy::DensityHeadroom> {
        let snap = self.lp_size?;
        let tree_pol = tree_policy::TreeCutPolicy::from_settings(&self.cfg.tree);
        Some(tree_policy::DensityHeadroom::compute(snap, &tree_pol))
    }

    /// Computes dynamic pool density thresholds from rolling LP re-solve work growth and LP
    /// row/nonzero density headroom.
    #[must_use]
    pub fn density_control(&self) -> DensityControl {
        let baseline = self.lp_work_initial.max(TINY_WORK_FLOOR);
        let growth_milli = self.lp_work_rolling.saturating_mul(1_000) / baseline;
        let work_pressure_milli = if growth_milli <= GROWTH_LOW_MILLI {
            0
        } else if growth_milli >= GROWTH_HIGH_MILLI {
            1_000
        } else {
            let span = GROWTH_HIGH_MILLI - GROWTH_LOW_MILLI;
            growth_milli
                .saturating_sub(GROWTH_LOW_MILLI)
                .saturating_mul(1_000)
                / span
        };
        let mut control = DensityControl::from_pressure_milli(work_pressure_milli);
        if let Some(hd) = self.density_headroom() {
            let hd_eff = hd.tighten_min_efficacy(BASE_MIN_EFFICACY);
            let base_ortho = self.cfg.policy.min_ortho_per_mille.get().min(999);
            let tight_ortho = hd.tighten_min_ortho_per_mille(base_ortho);
            let base_sim = f64::from(1_000_u32.saturating_sub(base_ortho)).max(1.0);
            let hd_cos_scale =
                (f64::from(1_000_u32.saturating_sub(tight_ortho)) / base_sim).clamp(0.75, 1.0);
            let hd_cap_milli = u32::try_from(hd.scale_budget_milli())
                .unwrap_or(1_000)
                .clamp(750, 1_000);
            control.min_efficacy = control.min_efficacy.max(hd_eff);
            control.max_cosine_scale = control.max_cosine_scale.min(hd_cos_scale);
            control.round_cap_scale_milli = control.round_cap_scale_milli.min(hd_cap_milli);
        }

        control
    }

    /// Overrides the configured round limit for this context (clamped to at least 1).
    #[must_use]
    pub fn with_max_rounds(mut self, max_rounds: u32) -> Self {
        self.max_rounds_override = Some(max_rounds.max(1));
        self
    }

    /// Returns whether cutting planes should execute under `(policy, mode)` without a fixed
    /// tree-depth wall.
    #[must_use]
    pub const fn is_eligible(policy: policy::CutsPolicy, mode: ContextMode) -> bool {
        if !policy.enabled.is_on() {
            return false;
        }
        match mode {
            ContextMode::Root => policy.root_rounds.get() > 0,
            ContextMode::TreeNode { .. } => policy.node_rounds.get() > 0,
        }
    }

    /// Evaluates continuous adaptive tree-node cut eligibility via [`tree_policy::TreeCutPolicy`]
    /// without any fixed depth cliff.
    #[must_use]
    pub fn is_node_eligible(
        input: &tree_policy::TreeCutEligibilityInput<'_>,
        tracker: &tree_policy::TreeFamilyTracker,
    ) -> tree_policy::NodeCutDecision {
        tree_policy::TreeCutPolicy::from_policy(input.policy).evaluate(input, tracker)
    }

    /// Evaluates bound-distance and work-share node cut eligibility for epoch-level planning
    /// without per-worker family backoff history and without any fixed depth cliff.
    #[must_use]
    pub fn evaluate_node_eligibility(
        policy: policy::CutsPolicy,
        depth: u32,
        node_lb: Option<&number::Rational>,
        global_dual_bound: Option<&number::Rational>,
        incumbent_bound: Option<&number::Rational>,
        cum_node_lp_sub: u64,
        cum_tree_cuts_sub: u64,
    ) -> tree_policy::NodeCutDecision {
        let tracker = tree_policy::TreeFamilyTracker::new();
        let input = tree_policy::TreeCutEligibilityInput::new(policy, depth, 0)
            .with_bounds(node_lb, global_dual_bound, incumbent_bound)
            .with_domination_mode(tree_policy::IncumbentDominationMode::StrictOnly)
            .with_work(cum_node_lp_sub, cum_tree_cuts_sub);

        Self::is_node_eligible(&input, &tracker)
    }

    /// Returns the smooth ROI factor in parts per million `[250_000 ..= 1_000_000]`.
    #[must_use]
    pub const fn roi_factor_ppm(&self) -> u64 {
        self.roi_factor_ppm
    }

    /// Returns `true` when Gomory tableau separation is permitted for the active context.
    #[must_use]
    pub const fn allows_gomory(&self) -> bool {
        true
    }

    /// Returns the maximum smoothed round count allowed for this context.
    #[must_use]
    pub fn effective_max_rounds(&self) -> u32 {
        let base = match self.mode {
            ContextMode::Root => self
                .max_rounds_override
                .unwrap_or_else(|| self.cfg.policy.root_rounds.get()),
            ContextMode::TreeNode { .. } => self
                .max_rounds_override
                .unwrap_or_else(|| self.cfg.policy.node_rounds.get()),
        };
        if base == 0 {
            return 0;
        }
        // Keep full configured root rounds on inexpensive relaxations; smoothly blend toward
        // ROI-tapered limits once opening LP work grows substantial.
        let lp_floor = 64_000_000_u64;
        let lp_span = 448_000_000_u64;
        let damp_weight_ppm = if self.root_lp_work <= lp_floor {
            0_u64
        } else {
            self.root_lp_work
                .saturating_sub(lp_floor)
                .saturating_mul(1_000_000)
                .checked_div(lp_span)
                .unwrap_or(1_000_000)
                .min(1_000_000)
        };
        let roi_blend_ppm = 2_000_000_u64.saturating_add(self.roi_factor_ppm) / 3;
        let blend_ppm = (1_000_000_u64
            .saturating_sub(damp_weight_ppm)
            .saturating_mul(1_000_000)
            .saturating_add(damp_weight_ppm.saturating_mul(roi_blend_ppm)))
            / 1_000_000;
        let scaled = u64::from(base).saturating_mul(blend_ppm) / 1_000_000;

        u32::try_from(scaled).unwrap_or(base).max(1)
    }

    /// Seeds family streak/yield priors from cumulative [`crate::cuts::pool::CutPool`] accepted cut counts so
    /// tight per-node separation rounds prioritize families already proven productive on this model.
    pub fn seed_from_pool_history(
        &mut self,
        accepted_by_slot: &[u64; cut::SeparatorSlot::ALL.len()],
    ) {
        let total: u64 = accepted_by_slot.iter().copied().sum();
        if total == 0 {
            return;
        }
        for (idx, &acc) in accepted_by_slot.iter().enumerate() {
            if let Some(cell) = self.state.family_applied.get_mut(idx) {
                *cell = acc;
            }
            if let Some(streak) = self.state.family_zero_streak.get_mut(idx) {
                *streak = if acc == 0 { 2 } else { 0 };
            }
        }
    }

    /// Returns the current round [`RoundBudget`] combining smooth ROI scaling, cut cap, and
    /// nonzero limits without any abrupt row-count cutoffs.
    #[must_use]
    pub fn next_round_budget(&self) -> RoundBudget {
        if !self.state.cuts_active || self.remaining_total_work == 0 {
            return RoundBudget::new(0, 0, 0);
        }
        let base_cuts = u64::from(self.cfg.policy.budget_cuts_cap.get());
        let cuts_scaled = match self.mode {
            ContextMode::Root => {
                // Allow up to ~1.5% (`rows / 64`) of LP rows per root round, floored at
                // `base_cuts` and capped at `2 * base_cuts` so large LPs tighten smoothly
                // without bloating small or medium models.
                let prop = u64::try_from(self.row_count / 64).unwrap_or(u64::MAX);
                let root_target = prop.clamp(base_cuts, base_cuts.saturating_mul(2));
                usize::try_from(root_target).unwrap_or(128).max(1)
            }
            ContextMode::TreeNode { .. } => {
                let scaled = base_cuts.saturating_mul(self.roi_factor_ppm) / 1_000_000;
                usize::try_from(scaled).unwrap_or(64).max(1)
            }
        };
        let nnz_cap = self
            .row_count
            .max(1)
            .saturating_add(self.col_count)
            .saturating_mul(usize::try_from(self.cfg.policy.budget_nnz_mult.get()).unwrap_or(8));

        let (floor, raw_round_budget) = match self.mode {
            ContextMode::Root => {
                let lp_anchor = self.lp_work_rolling.max(self.lp_work_initial);
                let floor = (lp_anchor / 2).clamp(TINY_WORK_FLOOR, ROOT_BASE_FLOOR);
                let lp_cut_equiv =
                    lp_anchor.saturating_mul(CUT_TO_LP_RATE_NUM) / CUT_TO_LP_RATE_DEN;
                let raw = lp_cut_equiv.saturating_add(floor);
                (floor, raw)
            }
            ContextMode::TreeNode { .. } => {
                let rounds_left = u64::from(
                    self.effective_max_rounds()
                        .saturating_sub(self.state.rounds_completed)
                        .max(1),
                );
                let horizon = rounds_left.min(4);
                let raw = (self.remaining_total_work / horizon).max(
                    self.remaining_total_work.min(
                        MIN_FAMILY_FLOOR_WORK
                            .saturating_mul(u64::from(self.cfg.families.count().max(1))),
                    ),
                );
                let floor =
                    (self.cfg.policy.work_cap_floor.sub_ticks() / 4).max(MIN_FAMILY_FLOOR_WORK);
                (floor, raw)
            }
        };
        let lp_ref = self.cumulative_lp_work.max(self.lp_work_initial);
        let lp_ref_cut =
            (lp_ref.saturating_mul(CUT_TO_LP_RATE_NUM) / CUT_TO_LP_RATE_DEN).max(floor);
        let per_round_work = if self.state.total_work_spent <= lp_ref_cut {
            raw_round_budget
        } else {
            let min_floor = (floor / 4).min(raw_round_budget).max(1);
            let scaled = u128::from(raw_round_budget).saturating_mul(u128::from(lp_ref_cut))
                / u128::from(self.state.total_work_spent.max(1));
            u64::try_from(scaled)
                .unwrap_or(raw_round_budget)
                .clamp(min_floor, raw_round_budget)
        }
        .min(self.remaining_total_work);
        let funded = cut::SeparatorSlot::ALL
            .into_iter()
            .map(|slot| self.funding_floor(slot))
            .fold(0_u64, u64::saturating_add)
            .min(self.remaining_total_work);

        RoundBudget::new(cuts_scaled, nnz_cap.max(1), per_round_work.max(funded))
    }

    /// Records per-family yields observed during a round so unproductive separators enter a bounded
    /// cooldown window and productive families receive proportional headroom.
    pub fn observe_round_families(
        &mut self,
        generated: &BTreeMap<cut::SeparatorSlot, usize>,
        accepted: &[cut::Cut],
        work_by_family: &BTreeMap<cut::SeparatorSlot, u64>,
    ) {
        let mut acc_by_slot = [0_u64; cut::SeparatorSlot::ALL.len()];
        for c in accepted {
            let idx = c.slot().bit() as usize;
            if let Some(slot_ref) = acc_by_slot.get_mut(idx) {
                *slot_ref = slot_ref.saturating_add(1);
            }
        }
        self.state.last_round_applied = acc_by_slot;
        for slot in cut::SeparatorSlot::ALL {
            let idx = slot.bit() as usize;
            let acc_cnt = acc_by_slot.get(idx).copied().unwrap_or(0);
            let ran = generated.contains_key(&slot);
            if let Some(cell) = self.last_round_ran.get_mut(idx) {
                *cell = ran;
            }
            if acc_cnt > 0 {
                let spent = work_by_family.get(&slot).copied().unwrap_or(0);
                if let Some(cost) = self.family_cut_cost.get_mut(idx) {
                    *cost = spent.checked_div(acc_cnt).unwrap_or(spent);
                }
                if let Some(streak) = self.state.family_zero_streak.get_mut(idx) {
                    *streak = 0;
                }
                if let Some(cd) = self.state.family_cooldown_left.get_mut(idx) {
                    *cd = 0;
                }
                if let Some(grace) = self.family_starved_grace.get_mut(idx) {
                    *grace = 0;
                }
                if let Some(app) = self.state.family_applied.get_mut(idx) {
                    *app = app.saturating_add(acc_cnt);
                }
            } else if ran && let Some(streak) = self.state.family_zero_streak.get_mut(idx) {
                self.funded_families = self.funded_families.without(slot);
                let grace_avail = self
                    .family_starved_grace
                    .get(idx)
                    .copied()
                    .is_some_and(|g| g < MAX_STARVED_GRACE_ROUNDS);
                if self.starved_families.contains(slot) && grace_avail {
                    if let Some(grace) = self.family_starved_grace.get_mut(idx) {
                        *grace = grace.saturating_add(1);
                    }
                    *streak = (*streak).max(1);
                    if let Some(cd) = self.state.family_cooldown_left.get_mut(idx) {
                        *cd = 0;
                    }
                } else {
                    *streak = streak.saturating_add(1);
                    if let Some(cd) = self.state.family_cooldown_left.get_mut(idx) {
                        if *streak >= RETIRE_ZERO_ROUNDS {
                            *cd = 0;
                        } else if *streak >= COOLDOWN_ZERO_ROUNDS {
                            let exp = streak
                                .saturating_sub(COOLDOWN_ZERO_ROUNDS)
                                .min(MAX_COOLDOWN_EXP);
                            *cd = 1_u32 << exp;
                        }
                    }
                }
            }
        }
        self.starved_families = settings::FamilyMask::new(0);
    }

    /// Allocates deterministic per-family work budgets across active separators in `families`,
    /// reserving at least `MIN_FAMILY_FLOOR_WORK` per productive active family and smoothly
    /// tapering consecutive zero-yield families so productive generators are never starved.
    #[must_use]
    pub fn allocate_family_budgets(
        &self,
        families: settings::FamilyMask,
        total_round_work: u64,
    ) -> BTreeMap<cut::SeparatorSlot, u64> {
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
    ) -> BTreeMap<cut::SeparatorSlot, u64> {
        let active: Vec<cut::SeparatorSlot> = cut::SeparatorSlot::ALL
            .into_iter()
            .filter(|&slot| remaining.contains(slot))
            .collect();
        let mut alloc = BTreeMap::new();
        if active.is_empty() || total_round_work == 0 {
            return alloc;
        }
        let any_productive = cut::SeparatorSlot::ALL.into_iter().any(|slot| {
            let idx = slot.bit() as usize;
            active_in_round.contains(slot)
                && self.state.family_zero_streak.get(idx).copied().unwrap_or(0) == 0
                && self
                    .state
                    .family_cooldown_left
                    .get(idx)
                    .copied()
                    .unwrap_or(0)
                    == 0
        });
        let int_ratio_clamped = int_ratio_ppm.min(1_000_000);
        let int_scale_pm = int_ratio_clamped.saturating_mul(int_ratio_clamped) / 1_000_000_000;
        let funded_count = u64::try_from(
            active
                .iter()
                .filter(|slot| {
                    let idx = slot.bit() as usize;
                    let streak = self.state.family_zero_streak.get(idx).copied().unwrap_or(0);
                    let cd_left = self
                        .state
                        .family_cooldown_left
                        .get(idx)
                        .copied()
                        .unwrap_or(0);
                    let resting = streak >= RETIRE_ZERO_ROUNDS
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
        let per_floor = (total_round_work / funded_count).min(MIN_FAMILY_FLOOR_WORK);
        let exploration = self.state.rounds_completed < EXPLORATION_ROUNDS;
        let explore_divisor = funded_count.clamp(1, EXPLORATION_FAMILY_DIVISOR_CAP);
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
                | cut::SeparatorSlot::Gomory => PRIMARY_FAMILY_SHARE_NUM,
                cut::SeparatorSlot::Clique | cut::SeparatorSlot::ZeroHalf => {
                    STRUCTURAL_FAMILY_SHARE
                }
                cut::SeparatorSlot::Flow | cut::SeparatorSlot::StrongCg => CONDITIONAL_FAMILY_SHARE,
                cut::SeparatorSlot::Implied | cut::SeparatorSlot::Cglp => AUXILIARY_FAMILY_SHARE,
            };
            let is_pure_int = matches!(
                slot,
                cut::SeparatorSlot::Clique
                    | cut::SeparatorSlot::ZeroHalf
                    | cut::SeparatorSlot::StrongCg
            );
            let idx = slot.bit() as usize;
            let streak_u32 = self.state.family_zero_streak.get(idx).copied().unwrap_or(0);
            let cd_left = self
                .state
                .family_cooldown_left
                .get(idx)
                .copied()
                .unwrap_or(0);
            let resting = streak_u32 >= RETIRE_ZERO_ROUNDS
                || cd_left > 0
                || (slot == cut::SeparatorSlot::Gomory && !self.allows_gomory());
            let streak = u64::from(streak_u32);
            let applied = self.state.family_applied.get(idx).copied().unwrap_or(0);
            let dual_gain = self.state.family_dual_gain.get(idx).copied().unwrap_or(0);
            let (raw_w, raw_floor) = if resting {
                (0, 0)
            } else if (self.state.rounds_completed == 0 && streak_u32 < COOLDOWN_ZERO_ROUNDS)
                || streak == 0
            {
                let bonus_cap = match self.mode {
                    ContextMode::Root => 16_u64,
                    ContextMode::TreeNode { .. } => 128_u64,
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
                alloc.insert(slot, self.funded(slot, norm, total_round_work));
            }
        } else {
            for (slot, budget) in raw_budgets {
                alloc.insert(slot, self.funded(slot, budget, total_round_work));
            }
        }

        alloc
    }

    fn funded(&self, slot: cut::SeparatorSlot, budget: u64, total_round_work: u64) -> u64 {
        budget.max(self.funding_floor(slot).min(total_round_work))
    }

    /// Evaluates one completed separation round and decides whether to continue or cleanly transition
    /// into branching with `cuts_active == false`.
    pub fn record_round(
        &mut self,
        cuts_applied: usize,
        nnz_applied: usize,
        work_spent: u64,
        new_bound: Option<&number::Rational>,
        incumbent_bound: Option<&number::Rational>,
        cancelled: bool,
    ) -> CutLoopDecision {
        self.record_round_with_roi_work(
            cuts_applied,
            nnz_applied,
            (work_spent, work_spent),
            new_bound,
            incumbent_bound,
            cancelled,
        )
    }

    /// Separation and full ROI work accounted on a single cutting-plane round.
    #[must_use]
    pub fn record_round_with_roi_work(
        &mut self,
        cuts_applied: usize,
        nnz_applied: usize,
        work: (u64, u64),
        new_bound: Option<&number::Rational>,
        incumbent_bound: Option<&number::Rational>,
        cancelled: bool,
    ) -> CutLoopDecision {
        let (sep_work, roi_work) = work;
        if cancelled {
            return CutLoopDecision::Stop(self.finish(StopReason::Cancelled));
        }
        if !self.state.cuts_active {
            return CutLoopDecision::Stop(self.finish(StopReason::Disabled));
        }

        self.state.rounds_completed = self.state.rounds_completed.saturating_add(1);
        self.state.total_cuts_applied = self.state.total_cuts_applied.saturating_add(cuts_applied);
        self.state.total_nnz_applied = self.state.total_nnz_applied.saturating_add(nnz_applied);
        self.state.total_work_spent = self.state.total_work_spent.saturating_add(sep_work);

        let lp_resolve_work = roi_work.saturating_sub(sep_work);
        if lp_resolve_work > 0 {
            self.cumulative_lp_work = self.cumulative_lp_work.saturating_add(lp_resolve_work);
            self.lp_work_rolling = if self.lp_work_rolling == 0 {
                lp_resolve_work
            } else {
                self.lp_work_rolling
                    .saturating_mul(3)
                    .saturating_add(lp_resolve_work)
                    / 4
            };
        }

        if cuts_applied == 0 {
            self.remaining_total_work = self.remaining_total_work.saturating_sub(sep_work);
            self.state.zero_rounds = self.state.zero_rounds.saturating_add(1);
            return CutLoopDecision::Stop(self.finish(StopReason::NoCutsFound));
        }
        self.state.zero_rounds = 0;

        let tail_eval = self.evaluate_tail_off(roi_work, new_bound, incumbent_bound);
        self.update_funding(tail_eval.tail_off);
        self.attribute_dual_gain(tail_eval.rel_gain);
        self.step_family_cooldowns(tail_eval.rel_gain);
        self.remaining_total_work = self.remaining_total_work.saturating_sub(sep_work);
        if let Some(b) = new_bound {
            self.state.last_bound = Some(b.clone());
        }
        if self.remaining_total_work == 0 {
            return CutLoopDecision::Stop(self.finish(StopReason::BudgetExhausted));
        }

        let dom_lp_share = (self.cumulative_lp_work.saturating_mul(5) / 8).max(TINY_WORK_FLOOR);
        let cut_dominated = self.mode == ContextMode::Root
            && self.state.rounds_completed >= 2
            && tail_eval.tail_off
            && !tail_eval.strict_positive_gain
            && self.state.total_work_spent > dom_lp_share;
        if cut_dominated {
            return CutLoopDecision::Stop(self.finish(StopReason::BudgetExhausted));
        }

        let resolve_stall_cap = self.root_lp_work.saturating_mul(2).max(TINY_WORK_FLOOR);
        if !tail_eval.tail_off {
            self.state.stagnant_rounds = 0;
            self.stagnant_lp_resolve_work = 0;
        } else if self.mode == ContextMode::Root && tail_eval.strict_positive_gain {
            self.state.stagnant_rounds = 0;
            self.stagnant_lp_resolve_work = self
                .stagnant_lp_resolve_work
                .saturating_add(lp_resolve_work);
            if self.stagnant_lp_resolve_work >= resolve_stall_cap {
                return CutLoopDecision::Stop(self.finish(StopReason::TailOff));
            }
            self.state.strategy = escalate_strategy(self.state.strategy);
        } else {
            self.stagnant_lp_resolve_work = self
                .stagnant_lp_resolve_work
                .saturating_add(lp_resolve_work);
            self.state.stagnant_rounds = self.state.stagnant_rounds.saturating_add(1);
            let zero_gain_resolve_cap = if self.state.stagnant_rounds >= 2 {
                self.root_lp_work
                    .max(self.cfg.policy.work_cap_floor.sub_ticks() / 2)
                    .max(TINY_WORK_FLOOR)
            } else {
                resolve_stall_cap
            };
            if self.state.stagnant_rounds >= self.cfg.policy.stagnation_rounds.get()
                || (self.mode == ContextMode::Root
                    && self.stagnant_lp_resolve_work >= zero_gain_resolve_cap)
            {
                return CutLoopDecision::Stop(self.finish(StopReason::TailOff));
            }
            self.state.strategy = escalate_strategy(self.state.strategy);
        }

        if self.state.rounds_completed >= self.effective_max_rounds() {
            return CutLoopDecision::Stop(self.finish(StopReason::MaxRounds));
        }

        CutLoopDecision::Continue {
            strategy: self.state.strategy,
            next_budget: self.next_round_budget(),
        }
    }

    /// Merges synchronized worker round summaries into `dst` at a deterministic epoch barrier.
    ///
    /// Aggregates total cuts, nonzeros, and work across workers and advances `dst.zero_rounds` by
    /// **at most 1** per round/epoch rather than summing worker round counts.
    pub fn merge_workers(dst: &mut CutSchedulerState, workers: &[WorkerRoundSummary]) {
        let mut total_cuts = 0_usize;
        let mut total_nnz = 0_usize;
        let mut total_work = 0_u64;
        let mut any_rounds = false;

        for w in workers {
            total_cuts = total_cuts.saturating_add(w.cuts_applied);
            total_nnz = total_nnz.saturating_add(w.nnz_applied);
            total_work = total_work.saturating_add(w.work_spent);
            if w.rounds_completed > 0 {
                any_rounds = true;
            }
        }

        if !any_rounds {
            return;
        }

        dst.rounds_completed = dst.rounds_completed.saturating_add(1);
        dst.total_cuts_applied = dst.total_cuts_applied.saturating_add(total_cuts);
        dst.total_nnz_applied = dst.total_nnz_applied.saturating_add(total_nnz);
        dst.total_work_spent = dst.total_work_spent.saturating_add(total_work);
        if total_cuts == 0 {
            dst.zero_rounds = dst.zero_rounds.saturating_add(1);
        } else {
            dst.zero_rounds = 0;
        }
    }

    /// Returns read-only snapshot of current controller state.
    #[must_use]
    pub const fn state(&self) -> &CutSchedulerState {
        &self.state
    }

    fn step_family_cooldowns(&mut self, rel_gain: f64) {
        let wake_early = rel_gain.is_finite() && rel_gain >= WAKE_REL_GAIN;
        for idx in 0..cut::SeparatorSlot::ALL.len() {
            let ran = self.last_round_ran.get(idx).copied().unwrap_or(false);
            if let Some(cell) = self.last_round_ran.get_mut(idx) {
                *cell = false;
            }
            if ran {
                continue;
            }
            let streak = self.state.family_zero_streak.get(idx).copied().unwrap_or(0);
            if streak >= RETIRE_ZERO_ROUNDS {
                continue;
            }
            if let Some(cd) = self.state.family_cooldown_left.get_mut(idx)
                && *cd > 0
            {
                if wake_early || *cd <= 1 {
                    *cd = 0;
                } else {
                    *cd = cd.saturating_sub(1);
                }
            }
        }
    }

    /// Families that yielded in a round clearing tail-off stay funded; a tail-off round unfunds
    /// them.
    fn update_funding(&mut self, tail_off: bool) {
        for slot in cut::SeparatorSlot::ALL {
            let yielded = self
                .state
                .last_round_applied
                .get(slot.bit() as usize)
                .is_some_and(|&n| n > 0);
            if !yielded {
                continue;
            }
            self.funded_families = if tail_off {
                self.funded_families.without(slot)
            } else {
                self.funded_families.with(slot)
            };
        }
    }

    fn attribute_dual_gain(&mut self, rel_gain: f64) {
        if !rel_gain.is_finite() || rel_gain <= 0.0 {
            return;
        }
        let total_applied: u64 = self
            .state
            .last_round_applied
            .iter()
            .copied()
            .fold(0_u64, u64::saturating_add);
        if total_applied == 0 {
            return;
        }
        let total_score = (rel_gain * 100_000.0).round().clamp(0.0, 1_000_000.0) as u64;
        if total_score == 0 {
            return;
        }
        for (dst, &applied) in self
            .state
            .family_dual_gain
            .iter_mut()
            .zip(self.state.last_round_applied.iter())
        {
            if applied > 0 {
                let share = u128::from(total_score).saturating_mul(u128::from(applied))
                    / u128::from(total_applied);
                *dst = dst.saturating_add(u64::try_from(share).unwrap_or(u64::MAX));
            }
        }
    }

    /// Evaluates smooth work-normalized relative gain checks across both Root and TreeNode modes
    /// aligned with `stagnation_rounds`, distinguishing strict zero-gain from sub-threshold progress.
    fn evaluate_tail_off(
        &self,
        work_spent: u64,
        new_bound: Option<&number::Rational>,
        incumbent_bound: Option<&number::Rational>,
    ) -> TailOffEval {
        let (Some(prev), Some(curr)) = (&self.state.last_bound, new_bound) else {
            return TailOffEval {
                tail_off: false,
                rel_gain: 0.0,
                strict_positive_gain: false,
            };
        };
        let prev_f = prev.to_f64_lossy();
        let curr_f = curr.to_f64_lossy();
        let gain = curr_f - prev_f;
        if !gain.is_finite() || gain <= 0.0 {
            return TailOffEval {
                tail_off: true,
                rel_gain: 0.0,
                strict_positive_gain: false,
            };
        }
        let prev_scale = prev_f.abs().max(1.0);
        let base_rel = gain / prev_scale;
        let rel_gain = match incumbent_bound {
            Some(inc) => {
                let inc_f = inc.to_f64_lossy();
                let gap = (inc_f - prev_f).abs();
                if gap > 1e-9 && inc_f > prev_f {
                    base_rel.max(gain / gap)
                } else {
                    base_rel
                }
            }
            None => base_rel,
        };
        let strict_positive_gain = rel_gain > 1e-9;
        let base_req = f64::from(self.cfg.policy.tail_off_rel_ppm.get()) * 1e-6;
        let work_ratio = if self.root_lp_work > 0 {
            ((work_spent as f64) / (self.root_lp_work as f64)).clamp(0.25, 4.0)
        } else {
            1.0
        };
        let roi_scale =
            f64::from(u32::try_from(self.roi_factor_ppm).unwrap_or(500_000)) / 1_000_000.0;
        let threshold = match self.cfg.policy.tail_off_mode {
            policy::CutTailOffMode::FixedRelative => base_req,
            policy::CutTailOffMode::ScaleAwareRelative => {
                base_req * (roi_scale * work_ratio.sqrt()).clamp(0.25, 1.5)
            }
            // `CutTailOffMode` is `#[non_exhaustive]`; retain fixed relative floor in release.
            other => {
                debug_assert!(false, "unhandled CutTailOffMode variant: {other:?}");
                base_req
            }
        };

        TailOffEval {
            tail_off: rel_gain < threshold,
            rel_gain,
            strict_positive_gain,
        }
    }

    fn finish(&mut self, reason: StopReason) -> BranchTransition {
        self.state.cuts_active = false;
        BranchTransition {
            cuts_active: false,
            reason,
            rounds_completed: self.state.rounds_completed,
            total_cuts_applied: self.state.total_cuts_applied,
            final_strategy: self.state.strategy,
        }
    }
}

struct TailOffEval {
    tail_off: bool,
    rel_gain: f64,
    strict_positive_gain: bool,
}

fn compute_total_cut_work(
    policy: policy::CutsPolicy,
    mode: ContextMode,
    root_lp_work: u64,
    roi_factor_ppm: u64,
) -> u64 {
    let floor_work = policy.work_cap_floor.sub_ticks();
    match mode {
        ContextMode::Root => {
            let mult = u64::from(policy.work_cap_multiple.get());
            let lp_scaled = root_lp_work.saturating_mul(mult).max(TINY_WORK_FLOOR);
            let raw = if floor_work == 0 {
                lp_scaled
            } else {
                let root_floor = root_lp_work
                    .saturating_mul(4)
                    .clamp(TINY_WORK_FLOOR, floor_work);
                lp_scaled.max(root_floor)
            };
            let scaled = u64::try_from(
                u128::from(raw).saturating_mul(u128::from(roi_factor_ppm)) / 1_000_000,
            )
            .unwrap_or(raw);

            scaled.max(TINY_WORK_FLOOR)
        }
        ContextMode::TreeNode { .. } => {
            let mult_work = root_lp_work.saturating_mul(u64::from(policy.work_cap_multiple.get()));
            let scaled_mult = mult_work.saturating_mul(roi_factor_ppm) / 1_000_000;

            scaled_mult.max(floor_work).max(MIN_FAMILY_FLOOR_WORK)
        }
    }
}

/// Smooth continuously decreasing ROI factor in ppm (`1_000_000 * pivot / (pivot + rows)` clamped
/// above `MIN_ROI_PPM`), eliminating abrupt step cliffs across 500 / 1_500 / 3_000+ rows.
#[must_use]
pub fn smooth_row_roi_ppm(row_count: usize) -> u64 {
    let rows = u128::try_from(row_count).unwrap_or(u128::MAX);
    let num = SMOOTH_ROI_PIVOT_ROWS.saturating_mul(1_000_000);
    let den = SMOOTH_ROI_PIVOT_ROWS.saturating_add(rows).max(1);
    let scaled = u64::try_from(num / den).unwrap_or(MIN_ROI_PPM);

    scaled.clamp(MIN_ROI_PPM, 1_000_000)
}

const fn escalate_strategy(current: policy::CutStrategy) -> policy::CutStrategy {
    match current {
        policy::CutStrategy::Conservative => policy::CutStrategy::Balanced,
        policy::CutStrategy::Balanced | policy::CutStrategy::Aggressive => {
            policy::CutStrategy::Aggressive
        }
        // `CutStrategy` is `#[non_exhaustive]`; preserve unknown variants unchanged in `const fn`.
        _ => current,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_core::problem::{column, constraint};
    use milp_core::space::{node, validity};
    use milp_core::{clock, domain};
    use milp_exact::number;
    use milp_model::kernel::{cut, cut_proof};
    use milp_model::policy;

    use crate::cuts::{scheduler, settings};

    fn gomory_cuts(count: u64) -> Vec<cut::Cut> {
        (0..count)
            .map(|i| {
                let proof = cut_proof::CutProof::combined(
                    validity::Validity::below(node::NodeId::new(0, 0)),
                    cut_proof::CombinedProof::new(
                        vec![(
                            cut_proof::RowPremise::problem(
                                constraint::Id::new(0),
                                domain::Side::Upper,
                                1,
                                1,
                            ),
                            1,
                        )],
                        Vec::new(),
                        1,
                        cut_proof::RoundMode::Exact,
                    ),
                );
                let col = column::Id::new(u32::try_from(i).expect("col"));
                cut::Cut::new(cut::SeparatorSlot::Gomory, vec![(col, 1)], 0, proof).expect("cut")
            })
            .collect()
    }

    fn yield_round(
        ctrl: &mut scheduler::CutLoopController,
        count: u64,
        spent: u64,
        bound: i64,
    ) -> scheduler::CutLoopDecision {
        let generated = BTreeMap::from([(
            cut::SeparatorSlot::Gomory,
            usize::try_from(count).expect("count"),
        )]);
        let work = BTreeMap::from([(cut::SeparatorSlot::Gomory, spent)]);
        ctrl.observe_round_families(&generated, &gomory_cuts(count), &work);
        ctrl.record_round_with_roi_work(
            usize::try_from(count).expect("count"),
            1,
            (spent, spent),
            Some(&number::Rational::from(bound)),
            None,
            false,
        )
    }

    #[test]
    fn productive_family_is_funded_at_its_measured_cut_cost_until_it_tails_off_or_dries_up() {
        let pol = policy::CutsPolicy::default();
        let gomory = settings::FamilyMask::new(0).with(cut::SeparatorSlot::Gomory);
        let seed = clock::DetClock::work_units_to_sub_ticks(4_096);
        for cost_wu in [256_u64, 16_384, 1_048_576] {
            for count in 1_u64..=3 {
                let cost = clock::DetClock::work_units_to_sub_ticks(cost_wu);
                let new_ctrl = || {
                    let mut ctrl = scheduler::CutLoopController::new(
                        pol,
                        scheduler::ContextMode::Root,
                        40,
                        80_000,
                        seed,
                        Some(number::Rational::from(1_000_i64)),
                    )
                    .with_max_rounds(16);
                    ctrl.anchor_total_work(cost.saturating_mul(16));
                    ctrl
                };
                let mut ctrl = new_ctrl();
                assert_eq!(ctrl.funding_floor(cut::SeparatorSlot::Gomory), 0);
                let dec = yield_round(&mut ctrl, count, cost.saturating_mul(count), 1_100);
                assert!(matches!(dec, scheduler::CutLoopDecision::Continue { .. }));
                let floor = ctrl.funding_floor(cut::SeparatorSlot::Gomory);
                assert_eq!(
                    floor,
                    cost.min(ctrl.remaining_total_work),
                    "{cost_wu}/{count}"
                );
                let budget = ctrl.next_round_budget();
                assert!(budget.work_remaining >= floor);
                let alloc = ctrl.allocate_family_budgets(gomory, budget.work_remaining);
                assert!(alloc.get(&cut::SeparatorSlot::Gomory).copied().unwrap_or(0) >= floor);

                // A funded round that yields nothing spends the grace.
                let none = BTreeMap::from([(cut::SeparatorSlot::Gomory, 0_usize)]);
                ctrl.observe_round_families(&none, &[], &BTreeMap::new());
                assert_eq!(ctrl.funding_floor(cut::SeparatorSlot::Gomory), 0);

                // A yielding round that leaves the bound in tail-off unfunds the family too.
                let mut flat = new_ctrl();
                let _ = yield_round(&mut flat, count, cost.saturating_mul(count), 1_100);
                let _ = yield_round(&mut flat, count, cost.saturating_mul(count), 1_100);
                assert_eq!(flat.funding_floor(cut::SeparatorSlot::Gomory), 0);
            }
        }

        // Tree-node rounds are priced by the tree and never draw root funding.
        let mut node_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::TreeNode { depth: 1 },
            40,
            80_000,
            seed,
            Some(number::Rational::from(1_000_i64)),
        );
        let _ = yield_round(&mut node_ctrl, 1, seed, 1_100);
        assert_eq!(node_ctrl.funding_floor(cut::SeparatorSlot::Gomory), 0);
    }

    #[test]
    fn root_total_cut_work_follows_the_measured_root_lp_above_the_seed() {
        let pol = policy::CutsPolicy::default();
        for seed_wu in [1_024_u64, 65_536, 524_288] {
            let seed = clock::DetClock::work_units_to_sub_ticks(seed_wu);
            let mut prev = 0;
            for mult in [1_u64, 2, 3] {
                let mut ctrl = scheduler::CutLoopController::new(
                    pol,
                    scheduler::ContextMode::Root,
                    40,
                    80_000,
                    seed,
                    None,
                );
                let seeded = ctrl.remaining_total_work;
                ctrl.anchor_total_work(seed.saturating_mul(mult));
                assert!(ctrl.remaining_total_work >= seeded);
                assert!(ctrl.remaining_total_work > prev);
                assert_eq!(mult == 1, ctrl.remaining_total_work == seeded);
                prev = ctrl.remaining_total_work;
            }
        }
    }

    #[test]
    fn smooth_roi_factor_tapers_monotonically_without_row_cliffs() {
        let at_500 = scheduler::smooth_row_roi_ppm(500);
        let at_1500 = scheduler::smooth_row_roi_ppm(1_500);
        let at_1850 = scheduler::smooth_row_roi_ppm(1_850);
        let at_1851 = scheduler::smooth_row_roi_ppm(1_851);
        let at_2500 = scheduler::smooth_row_roi_ppm(2_500);
        let at_2501 = scheduler::smooth_row_roi_ppm(2_501);
        let at_3000 = scheduler::smooth_row_roi_ppm(3_000);

        assert!(at_500 > at_1500);
        assert!(at_1500 > at_1850);
        assert!(at_1850 - at_1851 <= 500);
        assert!(at_2500 - at_2501 <= 500);
        assert!(at_1500 > at_3000);
        assert!(at_3000 >= 250_000);
    }

    #[test]
    fn merge_workers_advances_zero_rounds_at_most_once_per_epoch() {
        let mut state = scheduler::CutSchedulerState::new(policy::CutStrategy::Balanced);
        let workers = [
            scheduler::WorkerRoundSummary {
                cuts_applied: 0,
                nnz_applied: 0,
                work_spent: 100,
                rounds_completed: 3,
            },
            scheduler::WorkerRoundSummary {
                cuts_applied: 0,
                nnz_applied: 0,
                work_spent: 200,
                rounds_completed: 5,
            },
        ];
        scheduler::CutLoopController::merge_workers(&mut state, &workers);
        assert_eq!(state.zero_rounds, 1);
        assert_eq!(state.rounds_completed, 1);
        assert_eq!(state.total_work_spent, 300);
    }

    #[test]
    fn with_max_rounds_and_lp_work_damping_taper_smoothly() {
        let pol = policy::CutsPolicy::default();
        let low_lp = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            500,
            500,
            1_000_000,
            None,
        )
        .with_max_rounds(20);
        let high_lp = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            5_000,
            5_000,
            600_000_000,
            None,
        )
        .with_max_rounds(20);

        assert_eq!(low_lp.effective_max_rounds(), 20);
        assert!(high_lp.effective_max_rounds() < 20);
        assert!(high_lp.effective_max_rounds() >= 1);
    }

    #[test]
    fn seed_from_pool_history_sets_productive_and_idle_streaks() {
        let mut ctrl = scheduler::CutLoopController::new(
            policy::CutsPolicy::default(),
            scheduler::ContextMode::TreeNode { depth: 1 },
            100,
            100,
            50_000,
            None,
        );
        let mut counts = [0_u64; cut::SeparatorSlot::ALL.len()];
        let flow_idx = usize::try_from(cut::SeparatorSlot::Flow.bit()).unwrap_or(0);
        let knap_idx = usize::try_from(cut::SeparatorSlot::Knapsack.bit()).unwrap_or(0);
        if let Some(cell) = counts.get_mut(flow_idx) {
            *cell = 12;
        }
        ctrl.seed_from_pool_history(&counts);

        assert_eq!(ctrl.state().family_applied.get(flow_idx).copied(), Some(12));
        assert_eq!(
            ctrl.state().family_zero_streak.get(flow_idx).copied(),
            Some(0)
        );
        assert_eq!(
            ctrl.state().family_zero_streak.get(knap_idx).copied(),
            Some(2)
        );
    }

    #[test]
    fn loose_primal_incumbent_does_not_trigger_premature_tail_off() {
        let mut ctrl = scheduler::CutLoopController::new(
            policy::CutsPolicy::default(),
            scheduler::ContextMode::Root,
            200,
            200,
            100_000,
            Some(number::Rational::from(10_i64)),
        )
        .with_max_rounds(10);
        let inc = number::Rational::from(10_000_000_i64);
        let b1 = number::Rational::from(11_i64);
        let dec1 = ctrl.record_round(2, 10, 50_000, Some(&b1), Some(&inc), false);
        assert!(matches!(dec1, scheduler::CutLoopDecision::Continue { .. }));

        // Gain of 1 from 11 -> 12 has ~9% base relative gain even though gap to `inc` is ~1e7.
        let b2 = number::Rational::from(12_i64);
        let dec2 = ctrl.record_round(2, 10, 50_000, Some(&b2), Some(&inc), false);
        assert!(matches!(dec2, scheduler::CutLoopDecision::Continue { .. }));
    }

    #[test]
    fn round_zero_front_loads_budget_and_survives_degenerate_lp_resolve_cost() {
        let mut pol = policy::CutsPolicy::default();
        pol.stagnation_rounds = policy::PositiveCount::const_new(2);
        let root_lp = clock::DetClock::work_units_to_sub_ticks(100_000);
        let mut ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            1_000,
            1_000,
            root_lp,
            Some(number::Rational::from(100_i64)),
        );
        let r0 = ctrl.next_round_budget();
        // Round 0 converts `lp_anchor` using the 5/32 Cut-rate ratio plus ROOT_BASE_FLOOR
        // (100_000 * 5 / 32 + 10_240 = 25_865 WU) and keeps `budget_cuts_cap` (64) for 1_000 rows.
        assert_eq!(r0.cuts_remaining, 64);
        assert_eq!(
            r0.work_remaining,
            clock::DetClock::work_units_to_sub_ticks(25_865)
        );

        // Moderate separation + LP resolve work fits within budget and tails off after stagnation_rounds (2)
        // when at least 16 cuts are applied, or immediately on round >= 2 when < min_applied cuts apply with zero gain.
        let mod_lp_work = clock::DetClock::work_units_to_sub_ticks(4_000);
        let sep_work = clock::DetClock::work_units_to_sub_ticks(2_000);
        let same = number::Rational::from(100_i64);
        for round in 0..1 {
            let dec = ctrl.record_round_with_roi_work(
                16,
                64,
                (sep_work, sep_work.saturating_add(mod_lp_work)),
                Some(&same),
                None,
                false,
            );
            assert!(
                matches!(dec, scheduler::CutLoopDecision::Continue { .. }),
                "expected Continue on plateau round {round}, got {dec:?}"
            );
        }
        assert_eq!(ctrl.state().strategy, policy::CutStrategy::Aggressive);
        let dec_final = ctrl.record_round_with_roi_work(
            16,
            64,
            (sep_work, sep_work.saturating_add(mod_lp_work)),
            Some(&same),
            None,
            false,
        );
        assert!(matches!(
            dec_final,
            scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                reason: scheduler::StopReason::TailOff,
                ..
            })
        ));

        // Small-yield non-improving root rounds (`cuts_applied = 4`) escalate cleanly through
        // `stagnation_rounds` (2) rather than aborting immediately on round 0.
        let mut small_yield_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            1_000,
            1_000,
            root_lp,
            Some(number::Rational::from(100_i64)),
        );
        let dec_r0 = small_yield_ctrl.record_round_with_roi_work(
            4,
            20,
            (sep_work, sep_work.saturating_add(mod_lp_work)),
            Some(&same),
            None,
            false,
        );
        assert!(matches!(
            dec_r0,
            scheduler::CutLoopDecision::Continue { .. }
        ));
        assert_eq!(
            small_yield_ctrl.state().strategy,
            policy::CutStrategy::Aggressive
        );
        let dec_r1 = small_yield_ctrl.record_round_with_roi_work(
            4,
            20,
            (sep_work, sep_work.saturating_add(mod_lp_work)),
            Some(&same),
            None,
            false,
        );
        assert!(matches!(
            dec_r1,
            scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                reason: scheduler::StopReason::TailOff,
                ..
            })
        ));

        // Large LP resolve cost (above remaining_total_work, within 4x total root LP cap)
        // on a productive improving round must NOT drain remaining_total_work.
        let mut productive_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            1_000,
            1_000,
            root_lp,
            Some(number::Rational::from(100_i64)),
        );
        let large_lp_work = clock::DetClock::work_units_to_sub_ticks(250_000);
        let improved = number::Rational::from(110_i64);
        let dec_prod = productive_ctrl.record_round_with_roi_work(
            4,
            20,
            (sep_work, sep_work.saturating_add(large_lp_work)),
            Some(&improved),
            None,
            false,
        );
        assert!(matches!(
            dec_prod,
            scheduler::CutLoopDecision::Continue { .. }
        ));
        // Productive improving rounds continue smoothly even past 4x opening root LP work.
        let improved_more = number::Rational::from(120_i64);
        let dec_lp_cap = productive_ctrl.record_round_with_roi_work(
            4,
            20,
            (sep_work, sep_work.saturating_add(large_lp_work)),
            Some(&improved_more),
            None,
            false,
        );
        assert!(matches!(
            dec_lp_cap,
            scheduler::CutLoopDecision::Continue { .. }
        ));

        // Expensive LP resolve cost on a stagnant round (within 4x total cap) stops via resolve_stall_cap.
        let mut stagnant_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            1_000,
            1_000,
            root_lp,
            Some(number::Rational::from(100_i64)),
        );
        let stall_lp_work = clock::DetClock::work_units_to_sub_ticks(280_000);
        let dec_stall = stagnant_ctrl.record_round_with_roi_work(
            4,
            20,
            (sep_work, sep_work.saturating_add(stall_lp_work)),
            Some(&same),
            None,
            false,
        );
        assert!(matches!(
            dec_stall,
            scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                reason: scheduler::StopReason::TailOff,
                ..
            })
        ));
    }

    #[test]
    fn root_cut_work_floor_and_strict_progress_tail_off_resist_premature_stop() {
        let mut pol = policy::CutsPolicy::default();
        pol.stagnation_rounds = policy::PositiveCount::const_new(2);
        // Small opening LPs (500 WU) scale their round separation floor proportionally to
        // `lp_anchor` (bounded between 64 WU and 10_240 WU) without inflating tiny blocks 20x.
        let tiny_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            50,
            50,
            clock::DetClock::work_units_to_sub_ticks(500),
            None,
        );
        let tiny_budget = tiny_ctrl.next_round_budget();
        assert!(
            tiny_budget.work_remaining >= clock::DetClock::work_units_to_sub_ticks(64),
            "expected >= 64 WU tiny round-0 floor, got {}",
            tiny_budget.work_remaining
        );
        assert!(
            tiny_budget.work_remaining <= clock::DetClock::work_units_to_sub_ticks(1_000),
            "expected proportional tiny round-0 budget <= 1_000 WU, got {}",
            tiny_budget.work_remaining
        );

        let real_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            50,
            50,
            clock::DetClock::work_units_to_sub_ticks(32_768),
            None,
        );
        let real_budget = real_ctrl.next_round_budget();
        assert!(
            real_budget.work_remaining >= clock::DetClock::work_units_to_sub_ticks(15_000),
            "expected >= 15k WU round-0 floor from 65_536 WU cut cap floor / 4, got {}",
            real_budget.work_remaining
        );

        // Real dual-bound progress above `tail_off_rel_ppm` keeps `stagnant_rounds == 0`,
        // and large-row root rounds keep full `budget_cuts_cap` (128) while scaling LP anchor by 5/32.
        let mut large_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            10_000,
            10_000,
            clock::DetClock::work_units_to_sub_ticks(524_288),
            Some(number::Rational::from(10_000_i64)),
        );
        let large_budget = large_ctrl.next_round_budget();
        assert_eq!(large_budget.cuts_remaining, 128);
        assert_eq!(
            large_budget.work_remaining,
            clock::DetClock::work_units_to_sub_ticks(92_160)
        );
        let lp_step = clock::DetClock::work_units_to_sub_ticks(10_000);
        let sep_step = clock::DetClock::work_units_to_sub_ticks(2_000);
        for step in 1_i64..=3 {
            let next_b = number::Rational::from(10_000_i64 + step * 25);
            let dec = large_ctrl.record_round_with_roi_work(
                4,
                20,
                (sep_step, sep_step + lp_step),
                Some(&next_b),
                None,
                false,
            );
            assert!(matches!(dec, scheduler::CutLoopDecision::Continue { .. }));
            assert_eq!(large_ctrl.state().stagnant_rounds, 0);
        }

        // With >= 16 cuts applied, microscopic sub-1e-9 progress counts as stagnant and
        // escalates strategy without halving family cooldown streaks until `stagnation_rounds` (4).
        let mut micro_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            10_000,
            10_000,
            clock::DetClock::work_units_to_sub_ticks(524_288),
            Some(number::Rational::from(10_000_i64)),
        );
        let mut zero_gen = std::collections::BTreeMap::new();
        zero_gen.insert(cut::SeparatorSlot::Cglp, 0);
        micro_ctrl.observe_round_families(&zero_gen, &[], &BTreeMap::new());
        micro_ctrl.observe_round_families(&zero_gen, &[], &BTreeMap::new());
        let cglp_idx = usize::try_from(cut::SeparatorSlot::Cglp.bit()).unwrap_or(0);
        assert_eq!(
            micro_ctrl.state().family_zero_streak.get(cglp_idx).copied(),
            Some(2)
        );

        let micro_b1 =
            number::Rational::new(10_000_000_000_001_i128, 1_000_000_000_i128).expect("micro_b1");
        let micro_dec1 = micro_ctrl.record_round_with_roi_work(
            16,
            64,
            (sep_step, sep_step + lp_step),
            Some(&micro_b1),
            None,
            false,
        );
        assert!(matches!(
            micro_dec1,
            scheduler::CutLoopDecision::Continue { .. }
        ));
        assert_eq!(micro_ctrl.state().stagnant_rounds, 1);
        assert_eq!(micro_ctrl.state().strategy, policy::CutStrategy::Aggressive);
        assert_eq!(
            micro_ctrl.state().family_zero_streak.get(cglp_idx).copied(),
            Some(2)
        );

        let micro_b2 =
            number::Rational::new(10_000_000_000_002_i128, 1_000_000_000_i128).expect("micro_b2");
        let micro_dec2 = micro_ctrl.record_round_with_roi_work(
            16,
            64,
            (sep_step, sep_step + lp_step),
            Some(&micro_b2),
            None,
            false,
        );
        assert!(matches!(
            micro_dec2,
            scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                reason: scheduler::StopReason::TailOff,
                ..
            })
        ));
        assert_eq!(micro_ctrl.state().stagnant_rounds, 2);

        // Non-improving round with `< 16` cuts escalates on round 0 and stops at `stagnation_rounds` (2).
        let mut small_row_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            126,
            126,
            clock::DetClock::work_units_to_sub_ticks(64_000),
            Some(number::Rational::from(100_i64)),
        );
        let same_small = number::Rational::from(100_i64);
        assert!(matches!(
            small_row_ctrl.record_round_with_roi_work(
                7,
                28,
                (sep_step, sep_step + lp_step),
                Some(&same_small),
                None,
                false,
            ),
            scheduler::CutLoopDecision::Continue { .. }
        ));
        assert!(matches!(
            small_row_ctrl.record_round_with_roi_work(
                7,
                28,
                (sep_step, sep_step + lp_step),
                Some(&same_small),
                None,
                false,
            ),
            scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                reason: scheduler::StopReason::TailOff,
                ..
            })
        ));

        // Normalized exploration round 0 never exceeds 100% of `round_budget` and preserves floors.
        let explore_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            10_000,
            10_000,
            clock::DetClock::work_units_to_sub_ticks(524_288),
            Some(number::Rational::from(10_000_i64)),
        );
        let round_budget = clock::DetClock::work_units_to_sub_ticks(15_000);
        let alloc = explore_ctrl.allocate_family_budgets(settings::FamilyMask::ALL, round_budget);
        let total_alloc: u64 = alloc.values().copied().sum();
        assert!(
            total_alloc <= round_budget,
            "exploration allocation exceeded 100% of round budget: {total_alloc} > {round_budget}"
        );
        for slot in [
            cut::SeparatorSlot::Gomory,
            cut::SeparatorSlot::Knapsack,
            cut::SeparatorSlot::Mir,
            cut::SeparatorSlot::Flow,
        ] {
            let fam = alloc.get(&slot).copied().unwrap_or(0);
            assert!(
                fam >= clock::DetClock::work_units_to_sub_ticks(1_500),
                "family {slot:?} diluted below 1.5k WU on early round: {fam}"
            );
        }

        // Hyperbolic throttling scales down `next_round_budget` smoothly once cumulative cut work > lp_ref.
        let mut throttle_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            100,
            100,
            clock::DetClock::work_units_to_sub_ticks(100_000),
            Some(number::Rational::from(100_i64)),
        );
        let before_throttle = throttle_ctrl.next_round_budget().work_remaining;
        let big_sep = clock::DetClock::work_units_to_sub_ticks(150_000);
        let next_good = number::Rational::from(110_i64);
        let dec_throttle = throttle_ctrl.record_round_with_roi_work(
            20,
            80,
            (big_sep, big_sep),
            Some(&next_good),
            None,
            false,
        );
        if let scheduler::CutLoopDecision::Continue { next_budget, .. } = dec_throttle {
            assert!(
                next_budget.work_remaining < before_throttle,
                "expected hyperbolic throttling to reduce budget once cut work > lp_ref ({} >= {})",
                next_budget.work_remaining,
                before_throttle
            );
        } else {
            panic!("expected Continue under hyperbolic throttling, got {dec_throttle:?}");
        }
    }

    #[test]
    fn root_tiny_gain_continues_beyond_three_rounds_and_keeps_stall_lp() {
        let pol = policy::CutsPolicy::default();
        let root_lp = clock::DetClock::work_units_to_sub_ticks(150_000);
        let mut root_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            200,
            200,
            root_lp,
            Some(number::Rational::from(1_000_i64)),
        )
        .with_max_rounds(16);
        let sep_work = clock::DetClock::work_units_to_sub_ticks(2_048);
        let mod_lp = clock::DetClock::work_units_to_sub_ticks(16_384);

        // Consecutive strict-positive tiny-gain rounds (`rel_gain = 1e-5 < 1e-4`, yet `> 1e-9`)
        // continue beyond 3 rounds without incrementing `stagnant_rounds`, bounded by budget/stall LP.
        for step in 1_i128..=5 {
            let b = number::Rational::new(100_000 + step, 100).expect("rat");
            let dec = root_ctrl.record_round_with_roi_work(
                4,
                16,
                (sep_work, sep_work.saturating_add(mod_lp)),
                Some(&b),
                None,
                false,
            );
            assert!(
                matches!(dec, scheduler::CutLoopDecision::Continue { .. }),
                "expected Continue on climbing tiny-gain step {step}, got {dec:?}"
            );
            assert_eq!(root_ctrl.state().stagnant_rounds, 0);
        }
        assert_eq!(root_ctrl.state().strategy, policy::CutStrategy::Aggressive);

        // Microscopic `< tail_off_rel_ppm` gain does NOT reset `stagnant_lp_resolve_work`, so
        // expensive resolves accumulate into `resolve_stall_cap`, whereas real progress (`>= 1e-4`) resets it.
        let mut tiny_stall_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            200,
            200,
            root_lp,
            Some(number::Rational::from(1_000_i64)),
        )
        .with_max_rounds(16);
        let half_cap_lp = clock::DetClock::work_units_to_sub_ticks(160_000);
        let tiny_b1 = number::Rational::new(100_001, 100).expect("tiny_b1");
        let tiny_dec1 = tiny_stall_ctrl.record_round_with_roi_work(
            16,
            64,
            (sep_work, sep_work.saturating_add(half_cap_lp)),
            Some(&tiny_b1),
            None,
            false,
        );
        assert!(matches!(
            tiny_dec1,
            scheduler::CutLoopDecision::Continue { .. }
        ));
        let tiny_b2 = number::Rational::new(100_002, 100).expect("tiny_b2");
        let tiny_dec2 = tiny_stall_ctrl.record_round_with_roi_work(
            16,
            64,
            (sep_work, sep_work.saturating_add(half_cap_lp)),
            Some(&tiny_b2),
            None,
            false,
        );
        assert!(matches!(
            tiny_dec2,
            scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                reason: scheduler::StopReason::TailOff,
                ..
            })
        ));

        // Improving round clearing configured `tail_off_rel_ppm` (1e-3) resets stall LP counter
        // instead of prematurely hitting `resolve_stall_cap`; a sub-threshold gain triggers it.
        let mut stall_pol = pol;
        stall_pol.tail_off_rel_ppm = policy::RatioPpm::const_clamped(1_000);
        let mut stall_ctrl = scheduler::CutLoopController::new(
            stall_pol,
            scheduler::ContextMode::Root,
            200,
            200,
            root_lp,
            Some(number::Rational::from(1_000_i64)),
        )
        .with_max_rounds(16);
        let stall_lp = clock::DetClock::work_units_to_sub_ticks(310_000);
        let good_b = number::Rational::from(1_002_i64);
        let dec_good = stall_ctrl.record_round_with_roi_work(
            16,
            64,
            (sep_work, sep_work.saturating_add(stall_lp)),
            Some(&good_b),
            None,
            false,
        );
        assert!(matches!(
            dec_good,
            scheduler::CutLoopDecision::Continue { .. }
        ));
        let dec_stall = stall_ctrl.record_round_with_roi_work(
            16,
            64,
            (sep_work, sep_work.saturating_add(stall_lp)),
            Some(&good_b),
            None,
            false,
        );
        assert!(matches!(
            dec_stall,
            scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                reason: scheduler::StopReason::TailOff,
                ..
            })
        ));

        // Root mode honors configured `tail_off_rel_ppm` directly (no silent 1e-4 clamp):
        // a 2e-4 relative gain tails off at 1_000 ppm, yet clears the floor at 100 ppm.
        let rel_2e4 = number::Rational::new(10_002, 10).expect("rel_2e4");
        let mut strict_floor_pol = pol;
        strict_floor_pol.tail_off_rel_ppm = policy::RatioPpm::const_clamped(1_000);
        strict_floor_pol.tail_off_mode = policy::CutTailOffMode::FixedRelative;
        let mut strict_high_ctrl = scheduler::CutLoopController::new(
            strict_floor_pol,
            scheduler::ContextMode::Root,
            200,
            200,
            root_lp,
            Some(number::Rational::from(1_000_i64)),
        )
        .with_max_rounds(16);
        let dec_tail = strict_high_ctrl.record_round_with_roi_work(
            16,
            64,
            (sep_work, sep_work.saturating_add(stall_lp)),
            Some(&rel_2e4),
            None,
            false,
        );
        assert!(
            matches!(
                dec_tail,
                scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                    reason: scheduler::StopReason::TailOff,
                    ..
                })
            ),
            "Root mode must honor 1_000 ppm tail-off floor instead of clamping to 1e-4"
        );
        let mut low_floor_pol = strict_floor_pol;
        low_floor_pol.tail_off_rel_ppm = policy::RatioPpm::const_clamped(100);
        let mut strict_low_ctrl = scheduler::CutLoopController::new(
            low_floor_pol,
            scheduler::ContextMode::Root,
            200,
            200,
            root_lp,
            Some(number::Rational::from(1_000_i64)),
        )
        .with_max_rounds(16);
        let dec_keep = strict_low_ctrl.record_round_with_roi_work(
            16,
            64,
            (sep_work, sep_work.saturating_add(stall_lp)),
            Some(&rel_2e4),
            None,
            false,
        );
        assert!(
            matches!(dec_keep, scheduler::CutLoopDecision::Continue { .. }),
            "2e-4 gain must clear a configured 100 ppm tail-off floor"
        );

        // Generated candidates that are all rejected (`acc_cnt == 0`) must NOT reset streak or earn credit.
        let mut reject_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            200,
            200,
            root_lp,
            None,
        );
        let mut gen_rejected = std::collections::BTreeMap::new();
        gen_rejected.insert(cut::SeparatorSlot::Mir, 5);
        for _ in 0..4 {
            reject_ctrl.observe_round_families(&gen_rejected, &[], &BTreeMap::new());
        }
        let mir_idx = usize::try_from(cut::SeparatorSlot::Mir.bit()).unwrap_or(0);
        assert_eq!(
            reject_ctrl.state().family_applied.get(mir_idx).copied(),
            Some(0)
        );
        assert_eq!(
            reject_ctrl.state().family_zero_streak.get(mir_idx).copied(),
            Some(4)
        );
        assert!(
            reject_ctrl
                .state()
                .family_cooldown_left
                .get(mir_idx)
                .copied()
                .unwrap_or(0)
                > 0
        );

        // Budget-starved families get bounded grace rounds before smoothly entering cooldown.
        let mut starve_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            200,
            200,
            root_lp,
            None,
        );
        let mut gen_map = std::collections::BTreeMap::new();
        gen_map.insert(cut::SeparatorSlot::Mir, 2);
        gen_map.insert(cut::SeparatorSlot::Implied, 0);
        let starved_mask = settings::FamilyMask::new(1_u32 << cut::SeparatorSlot::Implied.bit());
        for _ in 0..2 {
            starve_ctrl.set_starved_families(starved_mask);
            starve_ctrl.observe_round_families(&gen_map, &[], &BTreeMap::new());
        }
        let imp_idx = usize::try_from(cut::SeparatorSlot::Implied.bit()).unwrap_or(0);
        assert_eq!(
            starve_ctrl.state().family_zero_streak.get(imp_idx).copied(),
            Some(1)
        );
        let alloc = starve_ctrl.allocate_family_budgets(
            settings::FamilyMask::ALL,
            clock::DetClock::work_units_to_sub_ticks(20_000),
        );
        assert!(
            alloc
                .get(&cut::SeparatorSlot::Implied)
                .copied()
                .unwrap_or(0)
                > 0
        );
        for _ in 0..4 {
            starve_ctrl.set_starved_families(starved_mask);
            starve_ctrl.observe_round_families(&gen_map, &[], &BTreeMap::new());
        }
        assert!(
            starve_ctrl
                .state()
                .family_cooldown_left
                .get(imp_idx)
                .copied()
                .unwrap_or(0)
                > 0,
            "persistently starved family must still cool down once grace expires"
        );

        // TreeNode mode still honors full `tail_off_rel_ppm` (`1e-3`) immediately.
        let mut node_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::TreeNode { depth: 1 },
            200,
            200,
            root_lp,
            Some(number::Rational::from(1_000_i64)),
        )
        .with_max_rounds(16);
        let nb1 = number::Rational::new(10_001, 10).expect("nb1");
        let ndec1 = node_ctrl.record_round_with_roi_work(
            4,
            16,
            (sep_work, sep_work.saturating_add(sep_work)),
            Some(&nb1),
            None,
            false,
        );
        assert!(matches!(ndec1, scheduler::CutLoopDecision::Continue { .. }));
        assert_eq!(node_ctrl.state().stagnant_rounds, 1);
    }

    #[test]
    fn family_cooldown_window_wakes_on_expiry_or_progress_and_retires_at_64() {
        let pol = policy::CutsPolicy::default();
        let root_lp = clock::DetClock::work_units_to_sub_ticks(100_000);
        let mut ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            200,
            200,
            root_lp,
            Some(number::Rational::from(100_i64)),
        )
        .with_max_rounds(100);
        let cglp_idx = usize::try_from(cut::SeparatorSlot::Cglp.bit()).unwrap_or(0);
        let round_budget = clock::DetClock::work_units_to_sub_ticks(40_000);
        let sep_work = clock::DetClock::work_units_to_sub_ticks(1_000);

        let mut zero_cglp = std::collections::BTreeMap::new();
        zero_cglp.insert(cut::SeparatorSlot::Mir, 2);
        zero_cglp.insert(cut::SeparatorSlot::Cglp, 0);

        // Streaks 1..3 keep Cglp funded (no permanent death at streak >= 2).
        for step in 1_u32..=3 {
            ctrl.observe_round_families(&zero_cglp, &[], &BTreeMap::new());
            assert_eq!(
                ctrl.state().family_zero_streak.get(cglp_idx).copied(),
                Some(step)
            );
            assert_eq!(
                ctrl.state().family_cooldown_left.get(cglp_idx).copied(),
                Some(0)
            );
            let alloc = ctrl.allocate_family_budgets(settings::FamilyMask::ALL, round_budget);
            assert!(
                alloc.get(&cut::SeparatorSlot::Cglp).copied().unwrap_or(0) > 0,
                "Cglp must stay funded at streak {step}"
            );
        }

        // Streak 4 puts Cglp into cooldown; a later 0.5%+ bound gain wakes it early.
        ctrl.observe_round_families(&zero_cglp, &[], &BTreeMap::new());
        assert_eq!(
            ctrl.state().family_zero_streak.get(cglp_idx).copied(),
            Some(4)
        );
        assert!(
            ctrl.state()
                .family_cooldown_left
                .get(cglp_idx)
                .copied()
                .unwrap_or(0)
                > 0
        );
        let alloc_cool = ctrl.allocate_family_budgets(settings::FamilyMask::ALL, round_budget);
        assert_eq!(alloc_cool.get(&cut::SeparatorSlot::Cglp).copied(), Some(0));

        // Simulate next round where Cglp did not run and bound jumped by >= 5e-3 (`100 -> 101`).
        let mut only_mir = std::collections::BTreeMap::new();
        only_mir.insert(cut::SeparatorSlot::Mir, 2);
        ctrl.observe_round_families(&only_mir, &[], &BTreeMap::new());
        let jump_b = number::Rational::from(101_i64);
        let _ = ctrl.record_round_with_roi_work(
            2,
            10,
            (sep_work, sep_work),
            Some(&jump_b),
            None,
            false,
        );
        assert_eq!(
            ctrl.state().family_cooldown_left.get(cglp_idx).copied(),
            Some(0)
        );

        // Drive streak to 64 -> permanently retired even after a large bound jump.
        for _ in 4..64 {
            ctrl.observe_round_families(&zero_cglp, &[], &BTreeMap::new());
        }
        assert_eq!(
            ctrl.state().family_zero_streak.get(cglp_idx).copied(),
            Some(64)
        );
        ctrl.observe_round_families(&only_mir, &[], &BTreeMap::new());
        let jump_b2 = number::Rational::from(110_i64);
        let _ = ctrl.record_round_with_roi_work(
            2,
            10,
            (sep_work, sep_work),
            Some(&jump_b2),
            None,
            false,
        );
        let alloc_retired = ctrl.allocate_family_budgets(settings::FamilyMask::ALL, round_budget);
        assert_eq!(
            alloc_retired.get(&cut::SeparatorSlot::Cglp).copied(),
            Some(0)
        );
    }

    #[test]
    fn root_gomory_stays_enabled_beyond_three_passes_and_cut_domination_scales_at_five_eighths() {
        let mut pol = policy::CutsPolicy::default();
        pol.work_cap_multiple = policy::PositiveCount::const_new(10);
        let root_lp = clock::DetClock::work_units_to_sub_ticks(100_000);
        let mut ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            200,
            200,
            root_lp,
            Some(number::Rational::from(100_i64)),
        )
        .with_max_rounds(10);

        // `work_cap_multiple = 10` is honored directly without silent clamping.
        let mut expected_b = 100_i64;
        let sep_work = clock::DetClock::work_units_to_sub_ticks(1_000);
        let lp_work = clock::DetClock::work_units_to_sub_ticks(10_000);
        for round in 0..4 {
            assert!(ctrl.allows_gomory(), "round {round} should allow Gomory");
            let alloc = ctrl.allocate_family_budgets(
                settings::FamilyMask::ALL,
                clock::DetClock::work_units_to_sub_ticks(10_240),
            );
            assert!(alloc.get(&cut::SeparatorSlot::Gomory).copied().unwrap_or(0) > 0);
            expected_b += 10;
            let b = number::Rational::from(expected_b);
            let dec = ctrl.record_round_with_roi_work(
                16,
                64,
                (sep_work, sep_work + lp_work),
                Some(&b),
                None,
                false,
            );
            assert!(matches!(dec, scheduler::CutLoopDecision::Continue { .. }));
        }

        // Beyond 3 root rounds, Gomory remains enabled and retires via normal zero-streak cooldown.
        assert!(ctrl.allows_gomory());
        let alloc_r4 = ctrl.allocate_family_budgets(
            settings::FamilyMask::ALL,
            clock::DetClock::work_units_to_sub_ticks(10_240),
        );
        assert!(
            alloc_r4
                .get(&cut::SeparatorSlot::Gomory)
                .copied()
                .unwrap_or(0)
                > 0
        );

        // Strong bound progress (`!tail_eval.tail_off`) must NOT stop as `cut_dominated` even when
        // `total_work_spent > 0.625 * cumulative_lp_work`; once bound progress tails off, it stops.
        let mut dom_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            200,
            200,
            root_lp,
            Some(number::Rational::from(100_i64)),
        )
        .with_max_rounds(10);
        let dom_sep = clock::DetClock::work_units_to_sub_ticks(20_000);
        for step in 1_i64..=4 {
            let dec = dom_ctrl.record_round_with_roi_work(
                16,
                64,
                (dom_sep, dom_sep),
                Some(&number::Rational::from(100 + step * 10)),
                None,
                false,
            );
            assert!(
                matches!(dec, scheduler::CutLoopDecision::Continue { .. }),
                "strong bound progress must continue even past 5/8 LP work share on round {step}"
            );
        }
        // Slow strictly-positive bound progress (`tail_off == true && strict_positive_gain == true`)
        // must NOT stop as `cut_dominated`; once bound gain drops to zero (`140 -> 140`), it stops.
        let slow_gain = number::Rational::new(140_001_i128, 1_000_i128).expect("slow gain");
        let dec_slow = dom_ctrl.record_round_with_roi_work(
            16,
            64,
            (dom_sep, dom_sep),
            Some(&slow_gain),
            None,
            false,
        );
        assert!(
            matches!(dec_slow, scheduler::CutLoopDecision::Continue { .. }),
            "strictly positive bound progress must not trigger cut_dominated stop"
        );
        let dec_dom = dom_ctrl.record_round_with_roi_work(
            16,
            64,
            (dom_sep, dom_sep),
            Some(&slow_gain),
            None,
            false,
        );
        assert!(matches!(
            dec_dom,
            scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                reason: scheduler::StopReason::BudgetExhausted,
                ..
            })
        ));

        // Total work cap honors `work_cap_multiple = 10` directly (~909_090 WU after 200-row ROI).
        let mut cap_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            200,
            200,
            root_lp,
            Some(number::Rational::from(100_i64)),
        );
        let mid_sep = clock::DetClock::work_units_to_sub_ticks(400_000);
        let dec_mid = cap_ctrl.record_round_with_roi_work(
            16,
            64,
            (mid_sep, mid_sep),
            Some(&number::Rational::from(120_i64)),
            None,
            false,
        );
        assert!(
            matches!(dec_mid, scheduler::CutLoopDecision::Continue { .. }),
            "work_cap_multiple = 10 must not be clamped at 4x LP work"
        );
        let extra_sep = clock::DetClock::work_units_to_sub_ticks(600_000);
        let dec_cap = cap_ctrl.record_round_with_roi_work(
            16,
            64,
            (extra_sep, extra_sep),
            Some(&number::Rational::from(140_i64)),
            None,
            false,
        );
        assert!(matches!(
            dec_cap,
            scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                reason: scheduler::StopReason::BudgetExhausted,
                ..
            })
        ));
    }

    #[test]
    fn root_total_cut_work_scales_smoothly_with_row_roi_across_row_counts() {
        let pol = policy::CutsPolicy::default();
        let root_lp = clock::DetClock::work_units_to_sub_ticks(100_000);
        let work_at = |rows: usize| {
            scheduler::CutLoopController::new(
                pol,
                scheduler::ContextMode::Root,
                rows,
                rows,
                root_lp,
                None,
            )
            .remaining_total_work
        };

        let w_200 = work_at(200);
        let w_1000 = work_at(1_000);
        let w_2000 = work_at(2_000);
        let w_5000 = work_at(5_000);
        let w_10000 = work_at(10_000);

        assert!(w_200 > w_1000);
        assert!(w_1000 > w_2000);
        assert!(w_2000 > w_5000);
        assert!(w_5000 > w_10000);
        assert!(w_10000 >= super::TINY_WORK_FLOOR);
        assert_eq!(w_2000, clock::DetClock::work_units_to_sub_ticks(100_000));

        let w_1999 = work_at(1_999);
        let w_2001 = work_at(2_001);
        assert!(
            w_1999.saturating_sub(w_2001) <= w_1999 / 500,
            "unexpected cliff around 2_000 rows: {w_1999} vs {w_2001}"
        );
    }

    #[test]
    fn root_cuts_cap_scales_proportionally_with_row_count_without_changing_tree_nodes() {
        let pol = policy::CutsPolicy::default();
        let root_lp = clock::DetClock::work_units_to_sub_ticks(100_000);
        let ladder = [
            (40_usize, 64_usize),
            (1_000, 64),
            (4_096, 64),
            (5_120, 80),
            (6_400, 100),
            (8_192, 128),
            (20_000, 128),
        ];
        for (rows, expected_root_cuts) in ladder {
            let root_ctrl = scheduler::CutLoopController::new(
                pol,
                scheduler::ContextMode::Root,
                rows,
                rows,
                root_lp,
                None,
            );
            assert_eq!(
                root_ctrl.next_round_budget().cuts_remaining,
                expected_root_cuts,
                "root cuts cap mismatch at rows={rows}"
            );
            let node_ctrl = scheduler::CutLoopController::new(
                pol,
                scheduler::ContextMode::TreeNode { depth: 4 },
                rows,
                rows,
                root_lp,
                None,
            );
            assert!(
                node_ctrl.next_round_budget().cuts_remaining <= 64,
                "tree-node cuts cap must not inherit root proportional scaling at rows={rows}"
            );
        }
    }

    #[test]
    fn adaptive_tree_node_eligibility_replaces_depth_cliff_with_bound_distance_and_density_guard() {
        use crate::cuts::tree_policy;

        let pol = policy::CutsPolicy::default();
        assert!(scheduler::CutLoopController::is_eligible(
            pol,
            scheduler::ContextMode::TreeNode { depth: 20 }
        ));
        assert!(scheduler::CutLoopController::is_eligible(
            pol,
            scheduler::ContextMode::TreeNode { depth: 100 }
        ));

        let best = number::Rational::from(100_i64);
        let inc = number::Rational::from(120_i64);
        let deep_dec = scheduler::CutLoopController::evaluate_node_eligibility(
            pol,
            20,
            Some(&best),
            Some(&best),
            Some(&inc),
            0,
            0,
        );
        assert!(deep_dec.is_eligible());

        let far = number::Rational::from(115_i64);
        let shallow_far_dec = scheduler::CutLoopController::evaluate_node_eligibility(
            pol,
            2,
            Some(&far),
            Some(&best),
            Some(&inc),
            0,
            0,
        );
        assert!(!shallow_far_dec.is_eligible());
        assert_eq!(
            shallow_far_dec.eligibility,
            tree_policy::NodeCutEligibility::FarFromGlobalBound
        );

        let mut ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::TreeNode { depth: 20 },
            100,
            100,
            clock::DetClock::work_units_to_sub_ticks(16_384),
            Some(best),
        )
        .with_lp_baseline(100, 400);
        let base_dc = ctrl.density_control();
        let mut prev_eff = base_dc.min_efficacy();
        let mut prev_cos = base_dc.max_cosine_scale();
        for factor in [12_usize, 15, 20, 25] {
            ctrl.set_density_baseline(100, 400, 100 * factor / 10, 400 * factor / 10);
            let dc = ctrl.density_control();
            assert!(dc.min_efficacy() >= prev_eff);
            assert!(dc.max_cosine_scale() <= prev_cos);
            prev_eff = dc.min_efficacy();
            prev_cos = dc.max_cosine_scale();
        }
        assert!(prev_eff > base_dc.min_efficacy());
        assert!(prev_cos < base_dc.max_cosine_scale());

        let ranked_ctrl =
            ctrl.with_family_order(&[cut::SeparatorSlot::Implied, cut::SeparatorSlot::Mir]);
        let ord = ranked_ctrl.separation_order();
        assert_eq!(ord.first().copied(), Some(cut::SeparatorSlot::Implied));
        assert_eq!(ord.get(1).copied(), Some(cut::SeparatorSlot::Mir));
    }

    #[test]
    fn root_zero_gain_resolve_cap_stops_expensive_third_stagnant_round_across_lp_ladder() {
        let pol = policy::CutsPolicy::default();
        assert_eq!(pol.stagnation_rounds.get(), 3);
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let same = number::Rational::from(100_i64);

        // Cheap root LP (`6_310 WU`) with modest zero-gain resolve cost (`11_819 WU < work_cap_floor/2`)
        // continues past `stagnant_rounds == 2` so strategy escalation can break flat bounds.
        let mut cheap_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            100,
            200,
            wu(6_310),
            Some(same.clone()),
        )
        .with_max_rounds(8);
        let cheap_sep = wu(2_000);
        let cheap_lp = wu(6_000);
        assert!(matches!(
            cheap_ctrl.record_round_with_roi_work(
                16,
                64,
                (cheap_sep, cheap_sep + cheap_lp),
                Some(&same),
                None,
                false,
            ),
            scheduler::CutLoopDecision::Continue { .. }
        ));
        assert!(matches!(
            cheap_ctrl.record_round_with_roi_work(
                16,
                64,
                (cheap_sep, cheap_sep + cheap_lp),
                Some(&same),
                None,
                false,
            ),
            scheduler::CutLoopDecision::Continue { .. }
        ));

        // Expensive root LP (`524_288 WU`) where two zero-gain rounds already exceed
        // `root_lp_work` stops at `stagnant_rounds == 2` before a third costly round bloats the LP.
        let mut exp_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            873,
            13_030,
            wu(524_288),
            Some(same.clone()),
        )
        .with_max_rounds(8);
        let exp_sep = wu(100_000);
        assert!(matches!(
            exp_ctrl.record_round_with_roi_work(
                51,
                939,
                (exp_sep, exp_sep + wu(287_350)),
                Some(&same),
                None,
                false,
            ),
            scheduler::CutLoopDecision::Continue { .. }
        ));
        assert!(matches!(
            exp_ctrl.record_round_with_roi_work(
                56,
                4_257,
                (exp_sep, exp_sep + wu(590_298)),
                Some(&same),
                None,
                false,
            ),
            scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                reason: scheduler::StopReason::TailOff,
                ..
            })
        ));
    }
}
