//! Cut-loop controller, smooth `DetClock` + dual-bound ROI adaptation, and family work budgeting.
//!
//! Coordinates root and tree-node cutting-plane rounds using shared monotonic `(cuts_rem,
//! nnz_rem, work_rem)` budgets, smooth row-count ROI scaling (zero rectangular row walls),
//! deterministic per-family work floors reserving budget for auxiliary separators,
//! single-increment `zero_rounds` merging across workers, and clean flag-zeroing transitions into
//! branching.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.

mod budget;
mod record;
pub mod round;
mod support;
pub mod tree_policy;
mod types;

use milp_core::problem::objective;
use milp_core::space::validity;
use milp_core::{clock, util};
use milp_exact::number;
use milp_model::ablation;
use milp_model::kernel::{cut, enum_table};
use milp_model::policy;

use crate::families::flow::twin;
use crate::families::mir::cycle;
use crate::{env, exact, separator, settings, vub};

pub use self::record::smooth_row_roi_ppm;
pub use self::types::{
    BranchTransition, ContextMode, CutLoopDecision, DensityControl, RoundBudget, StopReason,
    WorkerRoundSummary,
};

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
const MIN_ROI_PPM: u64 = 250_000;
const PRIMARY_FAMILY_SHARE_NUM: u64 = 5;
const STRUCTURAL_FAMILY_SHARE: u64 = 3;
const CONDITIONAL_FAMILY_SHARE: u64 = 2;
const AUXILIARY_FAMILY_SHARE: u64 = 1;
const EXPLORATION_ROUNDS: u32 = 4;
const EXPLORATION_FAMILY_DIVISOR_CAP: u64 = 5;
const MAX_STARVED_GRACE_ROUNDS: u32 = 2;
/// Cut length counted as long, and the mean length a dense round must reach.
const DENSE_CUT_LEN: usize = 100;
/// Share of long cuts that makes a round dense, in percent.
const DENSE_ROUND_SHARE_PCT: usize = 90;
const TINY_WORK_FLOOR: u64 = clock::DetClock::work_units_to_sub_ticks(64);
const ROOT_BASE_FLOOR: u64 = clock::DetClock::work_units_to_sub_ticks(10_240);
const GROWTH_LOW_MILLI: u64 = 1_250;
const GROWTH_HIGH_MILLI: u64 = 4_000;
const BASE_MIN_EFFICACY: f64 = 1e-4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConservationPresence {
    /// Equality topology contains no candidate degree-2 linking columns.
    Absent,
    /// Equality topology contains at least one candidate degree-2 linking column.
    Present,
}

#[derive(Clone, Debug)]
pub(crate) struct CachedDerivedVubs {
    pub(crate) sig: (usize, u64),
    pub(crate) certified: policy::CertifiedMode,
    pub(crate) index: vub::DerivedVubIndex,
}

/// Twin capacity rows with the column sides, scope, and level their scan read.
#[derive(Clone, Debug)]
pub(crate) struct CachedTwins {
    pub(crate) col_sides: Vec<exact::BoundSides>,
    pub(crate) scope_validity: validity::Validity,
    pub(crate) level: objective::LevelId,
    pub(crate) index: twin::TwinIndex,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct RoundStaticCache {
    pub(crate) row_sides: Vec<exact::BoundSides>,
    pub(crate) col_sides: Vec<exact::BoundSides>,
    pub(crate) problem_validity: Option<validity::Validity>,
    pub(crate) scope_validity: Option<validity::Validity>,
    pub(crate) static_bases: Vec<env::BaseInequality>,
    pub(crate) projected_bases: Vec<env::BaseInequality>,
    pub(crate) combined_bases: Vec<env::BaseInequality>,
    pub(crate) combined_sig: (usize, u64),
    pub(crate) proj_ran: bool,
    pub(crate) derived_vubs: Option<CachedDerivedVubs>,
    pub(crate) cons_presence: Option<ConservationPresence>,
    pub(crate) twins: Option<CachedTwins>,
    pub(crate) cycles: Option<cycle::CycleIndex>,
}

impl RoundStaticCache {
    /// Installs the outcome of a facility projection, `None` when it has yet to run, and drops
    /// everything built from the previous one.
    fn set_projection(&mut self, projected: Option<Vec<env::BaseInequality>>) {
        self.proj_ran = projected.is_some();
        self.projected_bases = projected.unwrap_or_default();
        self.combined_bases.clear();
        self.combined_sig = (0, 0);
        self.derived_vubs = None;
    }
}

/// Per-family adaptive tracking metrics stored inside [`CutSchedulerState`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FamilyTrack {
    /// Consecutive rounds returning zero generated and applied cuts.
    pub zero_streak: u32,
    /// Remaining cooldown rounds before reactivating after cooldown triggers.
    pub cooldown_left: u32,
    /// Cumulative accepted cuts observed across rounds.
    pub applied: u64,
    /// Cumulative dual-bound gain reward score attributed across rounds.
    pub dual_gain: u64,
    /// Accepted cuts observed in the most recent separation pass.
    pub last_round_applied: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RoundCounters {
    rounds_completed: u32,
    zero_rounds: u32,
    stagnant_rounds: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AppliedTotals {
    cuts: usize,
    nnz: usize,
    work_spent: u64,
}

/// Shared cross-round state tracking cumulative ROI, zero-cut stagnation, and budget ledger.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CutSchedulerState {
    strategy: policy::CutStrategy,
    counters: RoundCounters,
    totals: AppliedTotals,
    families:
        enum_table::EnumTable<ablation::CutFamily, FamilyTrack, { ablation::CutFamily::COUNT }>,
    last_bound: Option<number::Rational>,
    cuts_active: bool,
}

impl CutSchedulerState {
    /// Creates initial [`CutSchedulerState`] for `strategy`.
    #[must_use]
    pub const fn new(strategy: policy::CutStrategy) -> Self {
        Self {
            strategy,
            counters: RoundCounters {
                rounds_completed: 0,
                zero_rounds: 0,
                stagnant_rounds: 0,
            },
            totals: AppliedTotals {
                cuts: 0,
                nnz: 0,
                work_spent: 0,
            },
            families: enum_table::EnumTable::new(
                [FamilyTrack {
                    zero_streak: 0,
                    cooldown_left: 0,
                    applied: 0,
                    dual_gain: 0,
                    last_round_applied: 0,
                }; ablation::CutFamily::COUNT],
            ),
            last_bound: None,
            cuts_active: true,
        }
    }

    /// Returns the configured cutting-plane strategy.
    #[must_use]
    pub const fn strategy(&self) -> policy::CutStrategy {
        self.strategy
    }

    /// Returns cumulative rounds executed in the current context.
    #[must_use]
    pub const fn rounds_completed(&self) -> u32 {
        self.counters.rounds_completed
    }

    /// Returns consecutive zero-applied-cut passes.
    #[must_use]
    pub const fn zero_rounds(&self) -> u32 {
        self.counters.zero_rounds
    }

    /// Returns consecutive dual-bound tail-off rounds below ROI threshold.
    #[must_use]
    pub const fn stagnant_rounds(&self) -> u32 {
        self.counters.stagnant_rounds
    }

    /// Returns total cuts applied so far.
    #[must_use]
    pub const fn total_cuts_applied(&self) -> usize {
        self.totals.cuts
    }

    /// Returns total non-zeros applied so far.
    #[must_use]
    pub const fn total_nnz_applied(&self) -> usize {
        self.totals.nnz
    }

    /// Returns total deterministic separation work spent so far.
    #[must_use]
    pub const fn total_work_spent(&self) -> u64 {
        self.totals.work_spent
    }

    /// Returns whether cutting-plane separation remains active before handoff to branching.
    #[must_use]
    pub const fn cuts_active(&self) -> bool {
        self.cuts_active
    }

    /// Updates whether cutting-plane separation remains active.
    pub const fn set_cuts_active(&mut self, active: bool) {
        self.cuts_active = active;
    }

    /// Returns the latest exact dual bound recorded after resolving LP.
    #[must_use]
    pub const fn last_bound(&self) -> Option<&number::Rational> {
        self.last_bound.as_ref()
    }

    /// Returns per-family adaptive tracking metrics for `slot`.
    #[must_use]
    pub fn family_track(&self, slot: cut::SeparatorSlot) -> FamilyTrack {
        self.families
            .get(separator::slot_to_family(slot))
            .copied()
            .unwrap_or_default()
    }

    pub(crate) fn family_track_mut(
        &mut self,
        slot: cut::SeparatorSlot,
    ) -> Option<&mut FamilyTrack> {
        self.families.get_mut(separator::slot_to_family(slot)).ok()
    }

    /// Returns cumulative accepted cuts observed for `slot`.
    #[must_use]
    pub fn family_applied(&self, slot: cut::SeparatorSlot) -> u64 {
        self.family_track(slot).applied
    }

    /// Records a single tree-node separation round outcome cleanly inside this state.
    pub fn record_tree_round(
        &mut self,
        cuts_applied: usize,
        nnz_applied: usize,
        total_work_spent: u64,
        stagnant_improved: bool,
        controller_state: &CutSchedulerState,
    ) {
        self.counters.rounds_completed = self.counters.rounds_completed.saturating_add(1);
        self.totals.cuts = self.totals.cuts.saturating_add(cuts_applied);
        self.totals.nnz = self.totals.nnz.saturating_add(nnz_applied);
        self.totals.work_spent = total_work_spent;
        if cuts_applied > 0 {
            self.counters.zero_rounds = 0;
            if stagnant_improved {
                self.counters.stagnant_rounds = 0;
            } else {
                self.counters.stagnant_rounds = self.counters.stagnant_rounds.saturating_add(1);
            }
        } else {
            self.counters.zero_rounds = self.counters.zero_rounds.saturating_add(1);
        }
        for slot in cut::SeparatorSlot::ALL {
            let src = controller_state.family_track(slot);
            if let Some(dst) = self.family_track_mut(slot) {
                dst.zero_streak = src.zero_streak;
                dst.applied = src.applied;
                dst.dual_gain = src.dual_gain;
                dst.last_round_applied = src.last_round_applied;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ProblemShape {
    mode: ContextMode,
    row_count: usize,
    col_count: usize,
    roi_factor_ppm: u64,
    max_rounds_override: Option<u32>,
    budget_hold: policy::Switch,
    lp_size: Option<tree_policy::LpSizeSnapshot>,
}

#[derive(Clone, Copy, Debug)]
struct LpWorkLedger {
    root_lp_work: u64,
    lp_work_initial: u64,
    lp_work_rolling: u64,
    cumulative_lp_work: u64,
    stagnant_lp_resolve_work: u64,
    remaining_total_work: u64,
}

/// Whether root rounds keep their full budget instead of tapering with the cut work spent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BudgetHold {
    /// The budget tapers.
    Off,
    /// The taper just cut a yielding family short, so that round says nothing about tail-off.
    Starved,
    /// The full budget is back until the bound tails off.
    Restored,
}

#[derive(Clone, Debug)]
struct FamilyScheduling {
    starved_families: settings::FamilyMask,
    escalated_families: settings::FamilyMask,
    funded_families: settings::FamilyMask,
    /// Families with an accepted cut since they last ran out of work.
    yielding_families: settings::FamilyMask,
    budget_hold: BudgetHold,
    family_starved_grace: [u32; cut::SeparatorSlot::ALL.len()],
    last_round_ran: [bool; cut::SeparatorSlot::ALL.len()],
    last_round_dense: bool,
    family_cut_cost: [u64; cut::SeparatorSlot::ALL.len()],
    family_order: Option<[cut::SeparatorSlot; cut::SeparatorSlot::ALL.len()]>,
}

/// Smooth dual-bound ROI and `DetClock`-budgeted cutting-plane loop controller.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CutLoopController {
    cfg: settings::CutSettings,
    shape: ProblemShape,
    ledger: LpWorkLedger,
    scheduling: FamilyScheduling,
    state: CutSchedulerState,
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
            record::compute_total_cut_work(policy, mode, root_lp_work, roi_factor_ppm);

        let mut state = CutSchedulerState::new(policy.strategy);
        state.last_bound = initial_bound;
        state.cuts_active = Self::is_eligible(policy, mode);

        Self {
            cfg,
            shape: ProblemShape {
                mode,
                row_count,
                col_count,
                roi_factor_ppm,
                max_rounds_override: None,
                budget_hold: policy::Switch::Off,
                lp_size: None,
            },
            ledger: LpWorkLedger {
                root_lp_work,
                lp_work_initial: root_lp_work,
                lp_work_rolling: root_lp_work,
                cumulative_lp_work: root_lp_work,
                stagnant_lp_resolve_work: 0,
                remaining_total_work,
            },
            scheduling: FamilyScheduling {
                starved_families: settings::FamilyMask::new(0),
                escalated_families: settings::FamilyMask::new(0),
                funded_families: settings::FamilyMask::new(0),
                yielding_families: settings::FamilyMask::new(0),
                budget_hold: BudgetHold::Off,
                family_starved_grace: [0; cut::SeparatorSlot::ALL.len()],
                last_round_ran: [false; cut::SeparatorSlot::ALL.len()],
                last_round_dense: false,
                family_cut_cost: [0; cut::SeparatorSlot::ALL.len()],
                family_order: None,
            },
            state,
            round_cache: RoundStaticCache::default(),
        }
    }

    pub(crate) const fn set_starved_families(&mut self, starved: settings::FamilyMask) {
        self.scheduling.starved_families = starved;
    }

    pub(crate) const fn note_escalated_families(&mut self, escalated: settings::FamilyMask) {
        self.scheduling.escalated_families =
            settings::FamilyMask::new(self.scheduling.escalated_families.bits() | escalated.bits());
    }

    /// Updates opening `root_lp_work` before separation rounds begin (used when the initial root LP
    /// was solved inside the cut loop itself).
    pub fn seed_root_lp_work(&mut self, root_lp_work: u64) {
        if self.state.counters.rounds_completed > 0 {
            return;
        }
        self.ledger.root_lp_work = root_lp_work;
        self.ledger.lp_work_initial = root_lp_work;
        self.ledger.lp_work_rolling = root_lp_work;
        self.ledger.cumulative_lp_work = root_lp_work;
        self.ledger.remaining_total_work = record::compute_total_cut_work(
            self.cfg.policy,
            self.shape.mode,
            root_lp_work,
            self.shape.roi_factor_ppm,
        );
    }

    /// Sizes the total root cut budget from the measured root LP cost while round sizing keeps its
    /// seed anchor.
    pub fn anchor_total_work(&mut self, measured_root_lp_work: u64) {
        if self.state.counters.rounds_completed > 0
            || measured_root_lp_work <= self.ledger.root_lp_work
        {
            return;
        }
        self.ledger.remaining_total_work = record::compute_total_cut_work(
            self.cfg.policy,
            self.shape.mode,
            measured_root_lp_work,
            self.shape.roi_factor_ppm,
        );
    }

    /// Attaches root LP baseline `(initial_rows, initial_nnz)` for dynamic density headroom
    /// guarding.
    #[must_use]
    pub fn with_lp_baseline(mut self, initial_rows: usize, initial_nnz: usize) -> Self {
        self.shape.lp_size = Some(tree_policy::LpSizeSnapshot::new(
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
        self.shape.lp_size = Some(tree_policy::LpSizeSnapshot::new(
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
        let snap = self.shape.lp_size?;
        let tree_pol = tree_policy::TreeCutPolicy::from_settings(&self.cfg.tree);
        Some(tree_policy::DensityHeadroom::compute(snap, &tree_pol))
    }

    /// Computes dynamic pool density thresholds from rolling LP re-solve work growth and LP
    /// row/nonzero density headroom.
    #[must_use]
    pub fn density_control(&self) -> DensityControl {
        let baseline = self.ledger.lp_work_initial.max(TINY_WORK_FLOOR);
        let growth_milli = u64::from(util::ratio_per_mille_u64(
            self.ledger.lp_work_rolling,
            baseline,
        ));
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
        self.shape.max_rounds_override = Some(max_rounds.max(1));
        self
    }

    /// Sets whether root rounds get their full budget back once the taper leaves the knapsack and
    /// MIR passes, one of which yielded before, without a cut (off by default).
    #[must_use]
    pub const fn with_budget_hold(mut self, budget_hold: policy::Switch) -> Self {
        self.shape.budget_hold = budget_hold;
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
        self.shape.roi_factor_ppm
    }

    /// Returns `true` when Gomory tableau separation is permitted for the active context.
    #[must_use]
    pub const fn allows_gomory(&self) -> bool {
        true
    }

    /// Returns the maximum smoothed round count allowed for this context.
    #[must_use]
    pub fn effective_max_rounds(&self) -> u32 {
        let base = match self.shape.mode {
            ContextMode::Root => self
                .shape
                .max_rounds_override
                .unwrap_or_else(|| self.cfg.policy.root_rounds.get()),
            ContextMode::TreeNode { .. } => self
                .shape
                .max_rounds_override
                .unwrap_or_else(|| self.cfg.policy.node_rounds.get()),
        };
        if base == 0 {
            return 0;
        }
        let lp_floor = 64_000_000_u64;
        let lp_span = 448_000_000_u64;
        let damp_weight_ppm = if self.ledger.root_lp_work <= lp_floor {
            0_u64
        } else {
            self.ledger
                .root_lp_work
                .saturating_sub(lp_floor)
                .saturating_mul(1_000_000)
                .checked_div(lp_span)
                .unwrap_or(1_000_000)
                .min(1_000_000)
        };
        let roi_blend_ppm = 2_000_000_u64.saturating_add(self.shape.roi_factor_ppm) / 3;
        let blend_ppm = (1_000_000_u64
            .saturating_sub(damp_weight_ppm)
            .saturating_mul(1_000_000)
            .saturating_add(damp_weight_ppm.saturating_mul(roi_blend_ppm)))
            / 1_000_000;
        let scaled = u64::from(base).saturating_mul(blend_ppm) / 1_000_000;

        u32::try_from(scaled).unwrap_or(base).max(1)
    }

    /// Returns read-only snapshot of current controller state.
    #[must_use]
    pub const fn state(&self) -> &CutSchedulerState {
        &self.state
    }
}

#[cfg(test)]
mod tests;
