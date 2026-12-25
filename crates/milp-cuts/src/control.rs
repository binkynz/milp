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

use milp_core::space::validity;
use milp_core::{clock, util};
use milp_exact::number;
use milp_model::ablation;
use milp_model::kernel::{cut, enum_table};
use milp_model::policy;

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

#[derive(Clone, Debug)]
struct FamilyScheduling {
    starved_families: settings::FamilyMask,
    escalated_families: settings::FamilyMask,
    funded_families: settings::FamilyMask,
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
mod tests {
    use milp_core::problem::{column, constraint};
    use milp_core::space::{node, validity};
    use milp_core::{clock, domain};
    use milp_exact::number;
    use milp_model::kernel::{cut, cut_proof};
    use milp_model::policy;

    use crate::{control as scheduler, settings};

    fn gomory_cuts(count: u64) -> Vec<cut::Cut> {
        (0..count).map(|i| gomory_cut(i, 1)).collect()
    }

    fn gomory_cut(first_col: u64, len: u64) -> cut::Cut {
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
        let terms = (first_col..first_col.saturating_add(len))
            .map(|c| (column::Id::new(u32::try_from(c).expect("col")), 1))
            .collect();
        cut::Cut::new(cut::SeparatorSlot::Gomory, terms, 0, proof).expect("cut")
    }

    // One round applying cuts of the given lengths and moving the bound from 1_000 to `bound`.
    fn round_with_lengths(
        mode: scheduler::ContextMode,
        lengths: &[u64],
        bound: i64,
    ) -> scheduler::CutLoopDecision {
        let mut pol = policy::CutsPolicy::default();
        pol.node_rounds = policy::BoundCount::const_new(4);
        let mut ctrl = scheduler::CutLoopController::new(
            pol,
            mode,
            1_000,
            1_000,
            clock::DetClock::work_units_to_sub_ticks(4_096),
            Some(number::Rational::from(1_000_i64)),
        );
        let cuts: Vec<cut::Cut> = lengths.iter().map(|&len| gomory_cut(0, len)).collect();
        let generated = slot_map(&[(cut::SeparatorSlot::Gomory, cuts.len())]);
        let work = slot_map(&[(cut::SeparatorSlot::Gomory, 1)]);
        ctrl.observe_round_families(&generated, &cuts, &work);
        ctrl.record_round_with_roi_work(
            cuts.len(),
            1,
            (1, 1),
            Some(&number::Rational::from(bound)),
            None,
            false,
        )
    }

    #[test]
    fn tailing_root_round_stops_only_when_its_cuts_are_dense() {
        let root = scheduler::ContextMode::Root;
        let stops = |mode, lengths: &[u64], bound| {
            matches!(
                round_with_lengths(mode, lengths, bound),
                scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                    reason: scheduler::StopReason::TailOff,
                    ..
                })
            )
        };
        for count in [1_usize, 10, 40] {
            assert!(stops(root, &vec![100; count], 1_000), "{count}");
            assert!(!stops(root, &vec![99; count], 1_000), "{count}");
            // A dense round that still moves the bound keeps the loop running.
            assert!(!stops(root, &vec![100; count], 1_100), "{count}");
            assert!(
                !stops(
                    scheduler::ContextMode::TreeNode { depth: 1 },
                    &vec![100; count],
                    1_000
                ),
                "{count}"
            );
        }
        // One very long cut lifts the mean, but not the share of long cuts.
        let mut lengths = vec![1; 9];
        lengths.push(5_000);
        assert!(!stops(root, &lengths, 1_000));
        let mut lengths = vec![200; 9];
        lengths.push(1);
        assert!(stops(root, &lengths, 1_000));
        assert!(!stops(root, &[], 1_000));
    }

    fn slot_map<T: Copy>(
        entries: &[(cut::SeparatorSlot, T)],
    ) -> [Option<T>; cut::SeparatorSlot::ALL.len()] {
        let mut out = [None; cut::SeparatorSlot::ALL.len()];
        for &(slot, val) in entries {
            if let Some(cell) = out.get_mut(slot.bit() as usize) {
                *cell = Some(val);
            }
        }
        out
    }

    fn yield_round(
        ctrl: &mut scheduler::CutLoopController,
        count: u64,
        spent: u64,
        bound: i64,
    ) -> scheduler::CutLoopDecision {
        let generated = slot_map(&[(
            cut::SeparatorSlot::Gomory,
            usize::try_from(count).expect("count"),
        )]);
        let work = slot_map(&[(cut::SeparatorSlot::Gomory, spent)]);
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
                    cost.min(ctrl.ledger.remaining_total_work),
                    "{cost_wu}/{count}"
                );
                let budget = ctrl.next_round_budget();
                assert!(budget.work_remaining >= floor);
                let alloc = ctrl.allocate_family_budgets(gomory, budget.work_remaining);
                assert!(
                    alloc
                        .get(cut::SeparatorSlot::Gomory.bit() as usize)
                        .copied()
                        .flatten()
                        .unwrap_or(0)
                        >= floor
                );

                // A funded round that yields nothing spends the grace.
                let none = slot_map(&[(cut::SeparatorSlot::Gomory, 0_usize)]);
                let empty_work = [None; cut::SeparatorSlot::ALL.len()];
                ctrl.observe_round_families(&none, &[], &empty_work);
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
                let seeded = ctrl.ledger.remaining_total_work;
                ctrl.anchor_total_work(seed.saturating_mul(mult));
                assert!(ctrl.ledger.remaining_total_work >= seeded);
                assert!(ctrl.ledger.remaining_total_work > prev);
                assert_eq!(mult == 1, ctrl.ledger.remaining_total_work == seeded);
                prev = ctrl.ledger.remaining_total_work;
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
        assert_eq!(state.zero_rounds(), 1);
        assert_eq!(state.rounds_completed(), 1);
        assert_eq!(state.total_work_spent(), 300);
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

        assert_eq!(
            ctrl.state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(flow_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .applied,
            12
        );
        assert_eq!(
            ctrl.state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(flow_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .zero_streak,
            0
        );
        assert_eq!(
            ctrl.state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(knap_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .zero_streak,
            2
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
        pol.tail_off.stagnation_rounds = policy::PositiveCount::const_new(2);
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

        // Small-yield non-improving root rounds (`cuts_applied = 4`) continue through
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
        pol.tail_off.stagnation_rounds = policy::PositiveCount::const_new(2);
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
            assert_eq!(large_ctrl.state().stagnant_rounds(), 0);
        }

        // With >= 16 cuts applied, microscopic sub-1e-9 progress counts as stagnant
        // without halving family cooldown streaks until `stagnation_rounds` (4).
        let mut micro_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            10_000,
            10_000,
            clock::DetClock::work_units_to_sub_ticks(524_288),
            Some(number::Rational::from(10_000_i64)),
        );
        let zero_gen = slot_map(&[(cut::SeparatorSlot::Cglp, 0_usize)]);
        let empty_work = [None; cut::SeparatorSlot::ALL.len()];
        micro_ctrl.observe_round_families(&zero_gen, &[], &empty_work);
        micro_ctrl.observe_round_families(&zero_gen, &[], &empty_work);
        let cglp_idx = usize::try_from(cut::SeparatorSlot::Cglp.bit()).unwrap_or(0);
        assert_eq!(
            micro_ctrl
                .state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(cglp_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .zero_streak,
            2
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
        assert_eq!(micro_ctrl.state().stagnant_rounds(), 1);
        assert_eq!(
            micro_ctrl
                .state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(cglp_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .zero_streak,
            2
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
        assert_eq!(micro_ctrl.state().stagnant_rounds(), 2);

        // Non-improving round with `< 16` cuts continues on round 0 and stops at `stagnation_rounds` (2).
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
        let total_alloc: u64 = alloc.iter().copied().flatten().sum();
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
            let fam = alloc
                .get(slot.bit() as usize)
                .copied()
                .flatten()
                .unwrap_or(0);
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
    fn root_slow_progress_keeps_the_loop_while_noise_gain_counts_as_stagnant() {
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

        // Tail-off rounds that still make slow progress (`rel_gain = 3e-4 > 1e-4`) continue beyond
        // 3 rounds without incrementing `stagnant_rounds`, bounded by budget/stall LP.
        for step in 1_i128..=5 {
            let b = number::Rational::new(100_000 + 30 * step, 100).expect("rat");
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
                "expected Continue on slow-progress step {step}, got {dec:?}"
            );
            assert_eq!(root_ctrl.state().stagnant_rounds(), 0);
        }

        // Gains at noise level (`rel_gain = 1e-5 < 1e-4`) count as stagnant and stop on round 3.
        let mut noise_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            200,
            200,
            root_lp,
            Some(number::Rational::from(1_000_i64)),
        )
        .with_max_rounds(16);
        for step in 1_i128..=3 {
            let b = number::Rational::new(100_000 + step, 100).expect("rat");
            let dec = noise_ctrl.record_round_with_roi_work(
                4,
                16,
                (sep_work, sep_work.saturating_add(mod_lp)),
                Some(&b),
                None,
                false,
            );
            assert_eq!(i128::from(noise_ctrl.state().stagnant_rounds()), step);
            assert_eq!(
                matches!(
                    dec,
                    scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                        reason: scheduler::StopReason::TailOff,
                        ..
                    })
                ),
                step == 3,
                "round {step} returned {dec:?}"
            );
        }

        // The same bound step is progress once it closes a visible share of a tight gap,
        // landing strictly inside `(MIN_PROGRESS_REL_GAIN, threshold)` so the tail-off
        // progress branch itself is exercised (`base_rel = 1e-5`, `gain / gap = 2e-4`).
        let mut gap_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            200,
            200,
            root_lp,
            Some(number::Rational::from(1_000_i64)),
        );
        let near_inc = number::Rational::from(1_050_i64);
        let gap_dec = gap_ctrl.record_round_with_roi_work(
            4,
            16,
            (sep_work, sep_work.saturating_add(mod_lp)),
            Some(&number::Rational::new(100_001, 100).expect("rat")),
            Some(&near_inc),
            false,
        );
        assert!(matches!(
            gap_dec,
            scheduler::CutLoopDecision::Continue { .. }
        ));
        assert_eq!(gap_ctrl.state().stagnant_rounds(), 0);

        // Slow `< tail_off_rel_ppm` gain does NOT reset `stagnant_lp_resolve_work`, so
        // expensive resolves accumulate into `resolve_stall_cap`; only a gain past tail-off resets it.
        let mut tiny_stall_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            200,
            200,
            root_lp,
            Some(number::Rational::from(1_000_i64)),
        )
        .with_max_rounds(16);
        let half_cap_lp = clock::DetClock::work_units_to_sub_ticks(80_000);
        let tiny_b1 = number::Rational::new(100_030, 100).expect("tiny_b1");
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
        let tiny_b2 = number::Rational::new(100_060, 100).expect("tiny_b2");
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
        stall_pol.tail_off.rel_ppm = policy::RatioPpm::const_clamped(1_000);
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
        strict_floor_pol.tail_off.rel_ppm = policy::RatioPpm::const_clamped(1_000);
        strict_floor_pol.tail_off.mode = policy::CutTailOffMode::FixedRelative;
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
        low_floor_pol.tail_off.rel_ppm = policy::RatioPpm::const_clamped(100);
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
        let gen_rejected = slot_map(&[(cut::SeparatorSlot::Mir, 5_usize)]);
        let empty_work = [None; cut::SeparatorSlot::ALL.len()];
        for _ in 0..4 {
            reject_ctrl.observe_round_families(&gen_rejected, &[], &empty_work);
        }
        let mir_idx = usize::try_from(cut::SeparatorSlot::Mir.bit()).unwrap_or(0);
        assert_eq!(
            reject_ctrl
                .state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(mir_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .applied,
            0
        );
        assert_eq!(
            reject_ctrl
                .state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(mir_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .zero_streak,
            4
        );
        assert!(
            reject_ctrl
                .state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(mir_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .cooldown_left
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
        let gen_map = slot_map(&[
            (cut::SeparatorSlot::Mir, 2_usize),
            (cut::SeparatorSlot::Implied, 0_usize),
        ]);
        let starved_mask = settings::FamilyMask::new(1_u32 << cut::SeparatorSlot::Implied.bit());
        for _ in 0..2 {
            starve_ctrl.set_starved_families(starved_mask);
            starve_ctrl.observe_round_families(&gen_map, &[], &empty_work);
        }
        let imp_idx = usize::try_from(cut::SeparatorSlot::Implied.bit()).unwrap_or(0);
        assert_eq!(
            starve_ctrl
                .state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(imp_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .zero_streak,
            1
        );
        let alloc = starve_ctrl.allocate_family_budgets(
            settings::FamilyMask::ALL,
            clock::DetClock::work_units_to_sub_ticks(20_000),
        );
        assert!(
            alloc
                .get(cut::SeparatorSlot::Implied.bit() as usize)
                .copied()
                .flatten()
                .unwrap_or(0)
                > 0
        );
        for _ in 0..4 {
            starve_ctrl.set_starved_families(starved_mask);
            starve_ctrl.observe_round_families(&gen_map, &[], &empty_work);
        }
        assert!(
            starve_ctrl
                .state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(imp_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .cooldown_left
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
        assert_eq!(node_ctrl.state().stagnant_rounds(), 1);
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

        let zero_cglp = slot_map(&[
            (cut::SeparatorSlot::Mir, 2_usize),
            (cut::SeparatorSlot::Cglp, 0_usize),
        ]);
        let empty_work = [None; cut::SeparatorSlot::ALL.len()];

        // Streaks 1..3 keep Cglp funded (no permanent death at streak >= 2).
        for step in 1_u32..=3 {
            ctrl.observe_round_families(&zero_cglp, &[], &empty_work);
            assert_eq!(
                ctrl.state()
                    .family_track(
                        cut::SeparatorSlot::ALL
                            .get(cglp_idx)
                            .copied()
                            .unwrap_or(cut::SeparatorSlot::Gomory)
                    )
                    .zero_streak,
                step
            );
            assert_eq!(
                ctrl.state()
                    .family_track(
                        cut::SeparatorSlot::ALL
                            .get(cglp_idx)
                            .copied()
                            .unwrap_or(cut::SeparatorSlot::Gomory)
                    )
                    .cooldown_left,
                0
            );
            let alloc = ctrl.allocate_family_budgets(settings::FamilyMask::ALL, round_budget);
            assert!(
                alloc
                    .get(cut::SeparatorSlot::Cglp.bit() as usize)
                    .copied()
                    .flatten()
                    .unwrap_or(0)
                    > 0,
                "Cglp must stay funded at streak {step}"
            );
        }

        // Streak 4 puts Cglp into cooldown; a later 0.5%+ bound gain wakes it early.
        ctrl.observe_round_families(&zero_cglp, &[], &empty_work);
        assert_eq!(
            ctrl.state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(cglp_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .zero_streak,
            4
        );
        assert!(
            ctrl.state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(cglp_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .cooldown_left
                > 0
        );
        let alloc_cool = ctrl.allocate_family_budgets(settings::FamilyMask::ALL, round_budget);
        assert_eq!(
            alloc_cool
                .get(cut::SeparatorSlot::Cglp.bit() as usize)
                .copied()
                .flatten(),
            Some(0)
        );

        // Simulate next round where Cglp did not run and bound jumped by >= 5e-3 (`100 -> 101`).
        let only_mir = slot_map(&[(cut::SeparatorSlot::Mir, 2_usize)]);
        ctrl.observe_round_families(&only_mir, &[], &empty_work);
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
            ctrl.state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(cglp_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .cooldown_left,
            0
        );

        // Drive streak to 64 -> permanently retired even after a large bound jump.
        for _ in 4..64 {
            ctrl.observe_round_families(&zero_cglp, &[], &empty_work);
        }
        assert_eq!(
            ctrl.state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(cglp_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .zero_streak,
            64
        );
        ctrl.observe_round_families(&only_mir, &[], &empty_work);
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
            alloc_retired
                .get(cut::SeparatorSlot::Cglp.bit() as usize)
                .copied()
                .flatten(),
            Some(0)
        );
    }

    #[test]
    fn root_gomory_stays_enabled_beyond_three_passes_and_cut_domination_scales_at_five_eighths() {
        let mut pol = policy::CutsPolicy::default();
        pol.budget.work_cap_multiple = policy::PositiveCount::const_new(10);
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
            assert!(
                alloc
                    .get(cut::SeparatorSlot::Gomory.bit() as usize)
                    .copied()
                    .flatten()
                    .unwrap_or(0)
                    > 0
            );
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
                .get(cut::SeparatorSlot::Gomory.bit() as usize)
                .copied()
                .flatten()
                .unwrap_or(0)
                > 0
        );

        // Strong bound progress (`!tail_eval.tail_off`) must NOT stop as `cut_dominated` even when
        // `total_work_spent > 5/16 * cumulative_lp_work`; once bound progress tails off, it stops.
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
                "strong bound progress must continue even past 5/16 LP work share on round {step}"
            );
        }
        // Slow bound progress above noise (`tail_off == true && strict_positive_gain == true`)
        // must NOT stop as `cut_dominated`; a noise-level gain (`140.030 -> 140.031`, ~7.1e-6)
        // stops just like zero gain.
        let slow_gain = number::Rational::new(140_030_i128, 1_000_i128).expect("slow gain");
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
            "slow bound progress must not trigger cut_dominated stop"
        );
        let noise_gain = number::Rational::new(140_031_i128, 1_000_i128).expect("noise gain");
        let dec_dom = dom_ctrl.record_round_with_roi_work(
            16,
            64,
            (dom_sep, dom_sep),
            Some(&noise_gain),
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
    fn zero_gain_root_round_stops_once_cut_work_passes_twice_its_lp_rate() {
        let pol = policy::CutsPolicy::default();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let bound = |v: i64| number::Rational::from(v);

        // Two rounds of `resolve` LP work on a 100_000 WU root put the limit at 5/16 of the total.
        let second_round = |sep: u64, second_bound: i64| {
            let mut ctrl = scheduler::CutLoopController::new(
                pol,
                scheduler::ContextMode::Root,
                200,
                200,
                wu(100_000),
                Some(bound(100)),
            )
            .with_max_rounds(10);
            let resolve = wu(30_000);
            let first = ctrl.record_round_with_roi_work(
                16,
                64,
                (sep, sep + resolve),
                Some(&bound(110)),
                None,
                false,
            );
            assert!(matches!(first, scheduler::CutLoopDecision::Continue { .. }));
            ctrl.record_round_with_roi_work(
                16,
                64,
                (sep, sep + resolve),
                Some(&bound(second_bound)),
                None,
                false,
            )
        };

        // 160_000 WU of LP work admits 50_000 WU of cut work.
        assert!(matches!(
            second_round(wu(25_000), 110),
            scheduler::CutLoopDecision::Continue { .. }
        ));
        assert!(matches!(
            second_round(wu(25_001), 110),
            scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                reason: scheduler::StopReason::BudgetExhausted,
                ..
            })
        ));
        // A moving bound keeps the loop alive at the same spend.
        assert!(matches!(
            second_round(wu(25_001), 120),
            scheduler::CutLoopDecision::Continue { .. }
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
            .ledger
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
        use crate::control::tree_policy;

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
        assert_eq!(pol.tail_off.stagnation_rounds.get(), 3);
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let same = number::Rational::from(100_i64);

        // Cheap root LP (`6_310 WU`) with modest zero-gain resolve cost (`11_819 WU < work_cap_floor/2`)
        // continues past `stagnant_rounds == 2`.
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
