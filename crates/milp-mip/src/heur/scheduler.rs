//! Deterministic credit-account and ROI-driven primal heuristic scheduler.
//!
//! Replaces static rule rings and discrete phase-budget step walls with a
//! unified per-family credit account and empirical ROI estimator coupled to
//! [`regime::SearchRegime`]. Credit replenishes smoothly in proportion to
//! deterministic `DetClock` LP work (never wall clock or remaining budget) and
//! throttles via exponential miss backoff and continuous gap decay without
//! abrupt count cliffs or table resets.
//!
//! Ranking uses `f64::total_cmp` on cost-normalized, regime-weighted ROI scores
//! with canonical [`policy::HeuristicSlot`] tie-breaking to guarantee strict
//! prefix and thread-count determinism. Follows Berthold (2006), *Primal
//! Heuristics for Mixed Integer Programs*, TU Berlin, and Hendel, Miltenberger,
//! and Witzig (2018), *Adaptive Algorithmic Behavior for Solving Mixed Integer
//! Programs Using Bandit Algorithms*, Operations Research Proceedings.

use std::cmp::Ordering;

use milp_core::clock;

use crate::heur::{self, ledger};
use crate::kernel::{metrics, regime};
use crate::policy;

const DEFAULT_STD_LP_SHARE_MIN: f64 = 0.06;
const DEFAULT_STD_LP_SHARE_MAX: f64 = 0.16;
const DEFAULT_LNS_LP_SHARE_MIN: f64 = 0.08;
const DEFAULT_LNS_LP_SHARE_MAX: f64 = 0.18;
const DEFAULT_STD_INIT_WU: u64 = 16_384;
const DEFAULT_LNS_INIT_WU: u64 = 262_144;
const DEFAULT_LIVE_DIVE_LP_SHARE: f64 = 0.025;
const DEFAULT_LIVE_DIVE_MIN_WU: u64 = 2_048;
const DEFAULT_LIVE_DIVE_MAX_WU: u64 = 32_768;
const DEFAULT_LIVE_DIVE_WARMUP_NODE_LP_WU: u64 = 32_768;
const DEFAULT_ROI_EMA_ALPHA: f64 = 0.30;
const DEFAULT_GAP_DECAY_RATE: f64 = 1.50;
const DEFAULT_ROI_PRIOR: f64 = 0.20;
const DEFAULT_MAX_MISS_BACKOFF_SHIFT: u32 = 5;
const DEFAULT_MAX_LNS_BACKOFF_SHIFT: u32 = 3;

/// Whether a heuristic invocation discovered or improved a verified incumbent.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum IncumbentOutcome {
    /// No verified improving solution was discovered.
    #[default]
    NoImprovement,
    /// At least one verified primal solution was discovered or improved.
    FoundIncumbent,
}

impl IncumbentOutcome {
    /// Converts an optional incumbent candidate into [`IncumbentOutcome`].
    #[must_use]
    pub const fn from_option<T>(candidate: Option<&T>) -> Self {
        if candidate.is_some() {
            Self::FoundIncumbent
        } else {
            Self::NoImprovement
        }
    }

    /// Maps into [`heur::SlotOutcome`] for 49-slot ledger accounting.
    #[must_use]
    pub const fn to_slot_outcome(self) -> heur::SlotOutcome {
        match self {
            Self::NoImprovement => heur::SlotOutcome::NoSolution,
            Self::FoundIncumbent => heur::SlotOutcome::FoundSolution,
        }
    }
}

/// Whether a fresh fractional tree-node snapshot has arrived since the previous check.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SnapshotFreshness {
    /// No new fractional tree snapshot is available.
    #[default]
    Stale,
    /// At least one fresh fractional snapshot is ready.
    Fresh,
}

/// Structural applicability class of a heuristic rule family.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RuleEligibility {
    /// Lightweight constructive rule applicable with or without an incumbent.
    Constructive,
    /// Exploratory discovery rule boosted when [`regime::IncumbentState::Absent`].
    Discovery,
    /// Incumbent-improving rule requiring [`regime::IncumbentState::Present`].
    Improvement,
    /// Post-search polishing rule excluded from live tree scheduling.
    PostSearchOnly,
}

impl RuleEligibility {
    /// Classifies `rule` uniformly without static rule-ring slices.
    #[must_use]
    pub const fn of(rule: ledger::RuleFamily) -> Self {
        use ledger::RuleFamily as RF;
        match rule {
            RF::Rounding
            | RF::LockFixing
            | RF::Shift
            | RF::DepGraph
            | RF::RapidClique
            | RF::IntervalSweep
            | RF::SetCover => Self::Constructive,
            RF::FeasibilityJump | RF::FeasibilityPump | RF::Dive(_) | RF::Rens => Self::Discovery,
            RF::CutoffJump
            | RF::Rins
            | RF::Dins
            | RF::LocalBranching
            | RF::Proximity
            | RF::Crossover => Self::Improvement,
            RF::Polish => Self::PostSearchOnly,
        }
    }

    /// Returns `true` when `rule` is structurally eligible under `incumbent`.
    #[must_use]
    pub const fn is_eligible(self, incumbent: regime::IncumbentState) -> bool {
        match self {
            Self::Constructive | Self::Discovery => true,
            Self::Improvement => incumbent.is_present(),
            Self::PostSearchOnly => false,
        }
    }
}

/// Deterministic `DetClock`-normalized parameters governing [`HeurScheduler`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchedulerConfig {
    /// Minimum LP work share accrued to Standard heuristics at near-closed gaps.
    pub std_lp_share_min: f64,
    /// Maximum LP work share accrued to Standard heuristics at open gaps.
    pub std_lp_share_max: f64,
    /// Minimum LP work share accrued to LNS sub-MIP heuristics at tight gaps.
    pub lns_lp_share_min: f64,
    /// Maximum LP work share accrued to LNS sub-MIP heuristics at open gaps.
    pub lns_lp_share_max: f64,
    /// Initial setup credit allowance for Standard rules in sub-ticks.
    pub std_initial_credit_sub_ticks: u64,
    /// Initial setup credit allowance for LNS rules in sub-ticks.
    pub lns_initial_credit_sub_ticks: u64,
    /// Fraction of node LP work accrued to live-node warm-basis diving.
    pub live_dive_lp_share: f64,
    /// Minimum `DetClock` budget for one live-node warm-basis dive.
    pub live_dive_min_sub_ticks: u64,
    /// Maximum `DetClock` budget for one live-node warm-basis dive.
    pub live_dive_max_sub_ticks: u64,
    /// Smoothing factor `alpha` in `(0, 1]` for empirical ROI EMA updates.
    pub roi_ema_alpha: f64,
    /// Exponential decay rate throttling discovery rules as relative gap closes.
    pub gap_decay_rate: f64,
    /// Maximum shift exponent for consecutive miss backoff on Standard rules.
    pub max_miss_backoff_shift: u32,
    /// Maximum shift exponent for consecutive miss backoff on LNS rules.
    pub max_lns_backoff_shift: u32,
}

impl SchedulerConfig {
    /// Derives [`SchedulerConfig`] directly from [`policy::HeurPolicy`] without duplicating
    /// or contradicting [`policy::LedgerPolicy`] shares, initial credits, or backoff caps.
    #[must_use]
    pub fn from_heur_policy(heur_policy: &policy::HeurPolicy) -> Self {
        let lp = &heur_policy.ledger;
        let def_lp = policy::LedgerPolicy::default();
        let share_scale = (f64::from(lp.global_share_per_mille.get())
            / f64::from(def_lp.global_share_per_mille.get().max(1)))
        .clamp(0.0, 4.0);
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let std_init = if share_scale == 0.0 {
            0
        } else {
            let num = u128::from(wu(DEFAULT_STD_INIT_WU))
                .saturating_mul(u128::from(lp.first_call_min_surplus.sub_ticks()));
            let den = u128::from(def_lp.first_call_min_surplus.sub_ticks().max(1));
            u64::try_from(num / den).unwrap_or(u64::MAX)
        };
        let lns_init = if share_scale == 0.0 {
            0
        } else {
            lp.root_base_budget.sub_ticks().saturating_mul(2)
        };
        let max_miss = u32::from(lp.miss_backoff_max_shift.get());
        let max_lns = max_miss.min(DEFAULT_MAX_LNS_BACKOFF_SHIFT);
        Self {
            std_lp_share_min: DEFAULT_STD_LP_SHARE_MIN * share_scale,
            std_lp_share_max: DEFAULT_STD_LP_SHARE_MAX * share_scale,
            lns_lp_share_min: DEFAULT_LNS_LP_SHARE_MIN * share_scale,
            lns_lp_share_max: DEFAULT_LNS_LP_SHARE_MAX * share_scale,
            std_initial_credit_sub_ticks: std_init,
            lns_initial_credit_sub_ticks: lns_init,
            live_dive_lp_share: DEFAULT_LIVE_DIVE_LP_SHARE * share_scale.clamp(0.25, 2.0),
            live_dive_min_sub_ticks: wu(DEFAULT_LIVE_DIVE_MIN_WU),
            live_dive_max_sub_ticks: wu(DEFAULT_LIVE_DIVE_MAX_WU),
            roi_ema_alpha: DEFAULT_ROI_EMA_ALPHA,
            gap_decay_rate: DEFAULT_GAP_DECAY_RATE,
            max_miss_backoff_shift: max_miss,
            max_lns_backoff_shift: max_lns,
        }
    }
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        Self {
            std_lp_share_min: DEFAULT_STD_LP_SHARE_MIN,
            std_lp_share_max: DEFAULT_STD_LP_SHARE_MAX,
            lns_lp_share_min: DEFAULT_LNS_LP_SHARE_MIN,
            lns_lp_share_max: DEFAULT_LNS_LP_SHARE_MAX,
            std_initial_credit_sub_ticks: wu(DEFAULT_STD_INIT_WU),
            lns_initial_credit_sub_ticks: wu(DEFAULT_LNS_INIT_WU),
            live_dive_lp_share: DEFAULT_LIVE_DIVE_LP_SHARE,
            live_dive_min_sub_ticks: wu(DEFAULT_LIVE_DIVE_MIN_WU),
            live_dive_max_sub_ticks: wu(DEFAULT_LIVE_DIVE_MAX_WU),
            roi_ema_alpha: DEFAULT_ROI_EMA_ALPHA,
            gap_decay_rate: DEFAULT_GAP_DECAY_RATE,
            max_miss_backoff_shift: DEFAULT_MAX_MISS_BACKOFF_SHIFT,
            max_lns_backoff_shift: DEFAULT_MAX_LNS_BACKOFF_SHIFT,
        }
    }
}

/// Per-family deterministic ROI and invocation tracking state.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FamilyAccount {
    /// Exponential moving average of empirical gap/primal ROI per log-work unit.
    pub ema_roi: f64,
    /// Total invocations recorded on this slot.
    pub calls: u64,
    /// Total invocations producing a verified improving incumbent.
    pub successes: u64,
    /// Consecutive invocations without improvement (throttles smoothly via `2^-misses`).
    pub consecutive_misses: u32,
    /// Cumulative `DetClock` sub-ticks spent by this family.
    pub work_spent_sub_ticks: u64,
    /// LP work axis checkpoint at the most recent invocation.
    pub last_lp_axis_sub_ticks: u64,
    /// Maximum relative objective improvement observed across hits (PPM).
    pub(crate) best_improvement_ppm: u64,
}

impl Default for FamilyAccount {
    fn default() -> Self {
        Self {
            ema_roi: DEFAULT_ROI_PRIOR,
            calls: 0,
            successes: 0,
            consecutive_misses: 0,
            work_spent_sub_ticks: 0,
            last_lp_axis_sub_ticks: 0,
            best_improvement_ppm: 0,
        }
    }
}

/// Inputs reconstructing [`HeurScheduler`] deterministically from coordinator/worker state.
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct SchedulerSeed<'a> {
    /// Committed 49-slot heuristic ROI ledger.
    pub ledger: &'a heur::HeuristicLedger,
    /// Committed cumulative search metrics.
    pub search_metrics: &'a metrics::Metrics,
    /// Deterministic regime snapshot.
    pub regime: &'a regime::SearchRegime,
    /// Heuristic policy parameters.
    pub heur_policy: &'a policy::HeurPolicy,
    /// Sub-MIP work already attributed to the root stage.
    pub root_sub_mip_sub_ticks: u64,
    /// Cumulative `DetClock` sub-ticks already spent in inline live-node diving on this worker.
    pub live_dive_spent_sub_ticks: u64,
    /// Number of verified incumbents currently stored in the incumbent kernel pool.
    pub incumbent_pool_len: usize,
    /// Number of active worker slots (`>= 1`) sharing global epoch budgets.
    pub num_workers: usize,
}

/// Outcome report recorded into [`HeurScheduler::record_outcome`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeuristicOutcome {
    /// Target heuristic rule slot (`1..=48`).
    pub slot: policy::HeuristicSlot,
    /// Whether the invocation discovered/improved an incumbent.
    pub outcome: IncumbentOutcome,
    /// Relative gap closed in `[0.0, 1.0]` (`1.0` on first discovery when applicable).
    pub gap_closed_frac: f64,
    /// Honest `DetClock` sub-ticks consumed by the call.
    pub work_spent_sub_ticks: u64,
    /// Cumulative LP axis sub-ticks at invocation completion.
    pub lp_axis_sub_ticks: u64,
}

impl HeuristicOutcome {
    /// Builds a deterministic outcome record for `slot`.
    #[must_use]
    pub fn new(
        slot: policy::HeuristicSlot,
        outcome: IncumbentOutcome,
        gap_closed_frac: f64,
        work_spent_sub_ticks: u64,
        lp_axis_sub_ticks: u64,
    ) -> Self {
        let clamped_gap = if gap_closed_frac.is_finite() {
            gap_closed_frac.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            slot,
            outcome,
            gap_closed_frac: clamped_gap,
            work_spent_sub_ticks,
            lp_axis_sub_ticks,
        }
    }
}

/// Model-size and history cost query passed to [`HeurScheduler::select_best_tree_rule`].
pub trait TreeCostModel {
    /// Smallest useful `DetClock` budget in sub-ticks for a Standard rule.
    fn min_useful_sub_ticks(&self, rule: ledger::RuleFamily) -> u64;

    /// Work in sub-ticks needed for one useful call of an LNS rule.
    fn lns_need_sub_ticks(&self, rule: ledger::RuleFamily) -> u64;
}

/// Inputs governing deterministic tree-epoch rule selection.
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct TreeSelectionRequest<'a> {
    /// Zero-based coordinator epoch index.
    pub epoch_index: u64,
    /// Optional class restriction (`Standard` vs `Lns`).
    pub class_filter: Option<heur::LnsClass>,
    /// Cumulative node LP work in sub-ticks.
    pub node_lp_sub_ticks: u64,
    /// Cumulative root LP work in sub-ticks.
    pub root_lp_sub_ticks: u64,
    /// Total search work in sub-ticks (excluding `NodeOverhead`).
    pub total_search_work_sub_ticks: u64,
    /// Total branch-and-bound nodes explored.
    pub tree_nodes_explored: u64,
    /// Whether a fresh fractional tree-node snapshot has arrived since the last RENS pass.
    pub frac_snapshot_freshness: SnapshotFreshness,
    /// Current deterministic [`regime::SearchRegime`].
    pub regime: &'a regime::SearchRegime,
    /// Shared 49-slot ROI ledger.
    pub ledger: &'a heur::HeuristicLedger,
    /// Validated heuristic policy.
    pub heur_policy: &'a policy::HeurPolicy,
    /// Model-size useful cost oracle.
    pub cost_model: &'a dyn TreeCostModel,
    /// Number of verified incumbents currently stored in the incumbent kernel pool.
    pub incumbent_pool_len: usize,
}

/// Selected tree heuristic slot and its bounded deterministic budget.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlannedTreeRule {
    /// Selected heuristic rule family.
    pub rule: ledger::RuleFamily,
    /// Ledger slot owning `rule`.
    pub slot: policy::HeuristicSlot,
    /// Maximum sub-tick cap admitted from remaining pool credit.
    pub cap_sub_ticks: u64,
    /// Cost-normalized, regime-weighted empirical ROI score used to rank `rule`.
    pub score: f64,
}

/// Credit-gated authorization for an inline live-node warm-basis dive.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveDiveGrant {
    /// Selected diving arm (`Guided`, `Pseudocost`, `Fractional`, ...).
    pub arm: ledger::DiveArm,
    /// Ledger slot owning `arm`.
    pub slot: policy::HeuristicSlot,
    /// Bounded `DetClock` sub-tick budget for the dive.
    pub budget_sub_ticks: u64,
}

/// Cost and LP-freshness context passed into [`HeurScheduler::score_rule`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuleScoreContext {
    /// Cumulative LP axis work in sub-ticks.
    pub lp_axis_sub_ticks: u64,
    /// Active LP cooldown for the evaluated rule in sub-ticks (`0` if unthrottled).
    pub cooldown_sub_ticks: u64,
    /// Expected cost of one invocation in sub-ticks (`>= 1`).
    pub expected_cost_sub_ticks: u64,
}

/// Unified deterministic credit-account and ROI scheduler across all 49 heuristic slots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeurScheduler {
    config: SchedulerConfig,
    accounts: [FamilyAccount; policy::HEURISTIC_SLOT_COUNT],
    live_dive_accounts: [FamilyAccount; ledger::DiveArm::ALL.len()],
    live_dive_windows: [heur::BanditWindowRing; ledger::DiveArm::ALL.len()],
    std_pool_credit_sub_ticks: u64,
    lns_pool_credit_sub_ticks: u64,
    live_dive_credit_sub_ticks: u64,
    last_live_dive_lp_sub_ticks: u64,
    seeded_incumbent_pool_len: Option<usize>,
    priority_boost_slots: policy::HeuristicMask,
    priority_boost_mult: policy::ScalePerMille,
}

impl Default for HeurScheduler {
    fn default() -> Self {
        Self::new(SchedulerConfig::default())
    }
}

impl HeurScheduler {
    /// Constructs a fresh scheduler seeded with initial setup credit allowances.
    #[must_use]
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            accounts: [FamilyAccount::default(); policy::HEURISTIC_SLOT_COUNT],
            live_dive_accounts: [FamilyAccount::default(); ledger::DiveArm::ALL.len()],
            live_dive_windows: [heur::BanditWindowRing::new(); ledger::DiveArm::ALL.len()],
            std_pool_credit_sub_ticks: config.std_initial_credit_sub_ticks,
            lns_pool_credit_sub_ticks: config.lns_initial_credit_sub_ticks,
            live_dive_credit_sub_ticks: config.live_dive_min_sub_ticks,
            last_live_dive_lp_sub_ticks: 0,
            seeded_incumbent_pool_len: None,
            priority_boost_slots: policy::HeuristicMask::EMPTY,
            priority_boost_mult: policy::ScalePerMille::DOUBLE,
        }
    }

    /// Configures slot priority ROI boost from [`policy::LedgerPolicy`].
    #[must_use]
    pub(crate) const fn with_priority_boost(
        mut self,
        slots: policy::HeuristicMask,
        mult: policy::ScalePerMille,
    ) -> Self {
        self.priority_boost_slots = slots;
        self.priority_boost_mult = mult;
        self
    }

    /// Reconstructs a deterministic credit-account snapshot from committed state.
    #[must_use]
    pub fn from_ledger_and_metrics(seed: SchedulerSeed<'_>, config: SchedulerConfig) -> Self {
        let mut sched = Self::new(config).with_priority_boost(
            seed.heur_policy.ledger.priority_boost_slots,
            seed.heur_policy.ledger.priority_boost_mult,
        );
        sched.seeded_incumbent_pool_len = Some(seed.incumbent_pool_len);
        if seed.heur_policy.enabled.is_off() || seed.regime.is_gap_closed() {
            sched.std_pool_credit_sub_ticks = 0;
            sched.lns_pool_credit_sub_ticks = 0;
            sched.live_dive_credit_sub_ticks = 0;
            return sched;
        }

        let node_lp_sub = seed.search_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
        let root_lp_sub = seed.search_metrics.phase_sub_ticks(metrics::Phase::RootLp);
        let tree_heur_sub = seed
            .search_metrics
            .phase_sub_ticks(metrics::Phase::TreeHeuristics);
        let live_dive_global_sub = seed
            .ledger
            .live_dive_work_spent_sub_ticks()
            .max(seed.live_dive_spent_sub_ticks);
        let periodic_tree_heur_sub = tree_heur_sub.saturating_sub(live_dive_global_sub);
        let tree_sub_mip_sub = seed
            .search_metrics
            .phase_sub_ticks(metrics::Phase::SubMip)
            .saturating_sub(seed.root_sub_mip_sub_ticks);

        let w = seed.regime.steering();
        let root_weight = 0.25 + 0.25 * w.normalized_gap;
        let lp_ref = node_lp_sub.saturating_add(scale_sub_ticks(root_lp_sub, root_weight));

        let urgency_blend =
            (0.40 * w.normalized_gap + 0.30 * w.primal_urgency + 0.30 * w.primal_weight)
                .clamp(0.0, 1.0);
        let std_share = config.std_lp_share_min
            + (config.std_lp_share_max - config.std_lp_share_min) * urgency_blend;
        let lns_share = config.lns_lp_share_min
            + (config.lns_lp_share_max - config.lns_lp_share_min) * urgency_blend;

        let std_init = scale_sub_ticks(
            config.std_initial_credit_sub_ticks,
            0.35 + 0.65 * w.normalized_gap,
        );
        let lns_init = scale_sub_ticks(
            config.lns_initial_credit_sub_ticks,
            0.50 + 0.50 * w.normalized_gap,
        );

        let std_pool_cap = std_init.saturating_add(scale_sub_ticks(lp_ref, std_share));
        let lns_pool_cap = lns_init.saturating_add(scale_sub_ticks(lp_ref, lns_share));
        sched.std_pool_credit_sub_ticks = std_pool_cap.saturating_sub(periodic_tree_heur_sub);
        sched.lns_pool_credit_sub_ticks = lns_pool_cap.saturating_sub(tree_sub_mip_sub);

        let live_share =
            config.live_dive_lp_share * (0.40 + 0.50 * w.primal_urgency + 0.35 * w.primal_weight);
        let live_cap = config
            .live_dive_min_sub_ticks
            .saturating_add(scale_sub_ticks(node_lp_sub, live_share));
        let workers = u64::try_from(seed.num_workers.max(1)).unwrap_or(1);
        sched.live_dive_credit_sub_ticks = (live_cap.saturating_sub(live_dive_global_sub)
            / workers)
            .min(config.live_dive_max_sub_ticks.saturating_mul(2));
        sched.last_live_dive_lp_sub_ticks = node_lp_sub;

        for desc in ledger::RULE_DESCRIPTORS {
            let stat = seed.ledger.slot(desc.slot);
            if let Some(acc) = sched.accounts.get_mut(desc.slot.index()) {
                acc.calls = stat.calls;
                acc.successes = stat.successes;
                acc.consecutive_misses = stat.consecutive_misses;
                acc.work_spent_sub_ticks = stat.work_spent_sub_ticks;
                acc.last_lp_axis_sub_ticks = stat.tree_lp_checkpoint_sub_ticks;
                acc.best_improvement_ppm = stat.best_improvement_ppm;
                acc.ema_roi = empirical_roi_with_alpha(stat, config.roi_ema_alpha);
            }
        }
        let dive_fam_stat = seed.ledger.slot(ledger::DIVE_FAMILY_SLOT);
        if let Some(acc) = sched.accounts.get_mut(ledger::DIVE_FAMILY_SLOT.index()) {
            acc.calls = dive_fam_stat.calls;
            acc.successes = dive_fam_stat.successes;
            acc.consecutive_misses = dive_fam_stat.consecutive_misses;
            acc.work_spent_sub_ticks = dive_fam_stat.work_spent_sub_ticks;
            acc.last_lp_axis_sub_ticks = dive_fam_stat.tree_lp_checkpoint_sub_ticks;
            acc.best_improvement_ppm = dive_fam_stat.best_improvement_ppm;
            acc.ema_roi = empirical_roi_with_alpha(dive_fam_stat, config.roi_ema_alpha);
        }
        for arm in ledger::DiveArm::ALL {
            let stat = seed.ledger.slot(ledger::live_dive_slot(arm));
            if let Some(acc) = sched.live_dive_accounts.get_mut(arm.index()) {
                acc.calls = stat.calls;
                acc.successes = stat.successes;
                acc.consecutive_misses = stat.consecutive_misses;
                acc.work_spent_sub_ticks = stat.work_spent_sub_ticks;
                acc.last_lp_axis_sub_ticks = stat.tree_lp_checkpoint_sub_ticks;
                acc.best_improvement_ppm = stat.best_improvement_ppm;
                acc.ema_roi = empirical_roi_with_alpha(stat, config.roi_ema_alpha);
            }
            if let (Some(dst), Some(src)) = (
                sched.live_dive_windows.get_mut(arm.index()),
                seed.ledger.arm_window(arm.index(), true),
            ) {
                *dst = *src;
            }
        }

        sched
    }

    /// Records an honest periodic heuristic invocation outcome, updating ROI EMA, misses, and pool spend.
    #[cfg(test)]
    pub(crate) fn record_outcome(&mut self, outcome: HeuristicOutcome) {
        let idx = outcome.slot.index();
        match ledger::slot_lns_class(outcome.slot) {
            heur::LnsClass::Standard => {
                self.std_pool_credit_sub_ticks = self
                    .std_pool_credit_sub_ticks
                    .saturating_sub(outcome.work_spent_sub_ticks);
            }
            heur::LnsClass::Lns => {
                self.lns_pool_credit_sub_ticks = self
                    .lns_pool_credit_sub_ticks
                    .saturating_sub(outcome.work_spent_sub_ticks);
            }
        }

        let Some(acc) = self.accounts.get_mut(idx) else {
            return;
        };
        apply_outcome_to_account(acc, outcome, self.config.roi_ema_alpha);
    }

    /// Records an inline live-node warm-basis dive outcome on isolated live-dive tracking,
    /// refunding unused `(granted_budget - spent)` back into `live_dive_credit_sub_ticks` without
    /// touching periodic `std_pool`, `lns_pool`, or periodic `RuleFamily::Dive(arm)` accounts.
    pub fn record_live_dive_outcome(&mut self, grant: LiveDiveGrant, outcome: HeuristicOutcome) {
        let ceiling = self.config.live_dive_max_sub_ticks.saturating_mul(2);
        if outcome.work_spent_sub_ticks <= grant.budget_sub_ticks {
            let refund = grant
                .budget_sub_ticks
                .saturating_sub(outcome.work_spent_sub_ticks);
            self.live_dive_credit_sub_ticks = self
                .live_dive_credit_sub_ticks
                .saturating_add(refund)
                .min(ceiling);
        } else {
            let overrun = outcome
                .work_spent_sub_ticks
                .saturating_sub(grant.budget_sub_ticks);
            self.live_dive_credit_sub_ticks =
                self.live_dive_credit_sub_ticks.saturating_sub(overrun);
        }

        if let Some(ring) = self.live_dive_windows.get_mut(grant.arm.index()) {
            let delta = heur::LedgerDelta::new(
                ledger::live_dive_slot(grant.arm),
                outcome.work_spent_sub_ticks,
                match outcome.outcome {
                    IncumbentOutcome::FoundIncumbent => heur::SlotOutcome::FoundSolution,
                    IncumbentOutcome::NoImprovement => heur::SlotOutcome::NoSolution,
                },
                (outcome.gap_closed_frac.clamp(0.0, 1.0) * 1_000_000.0).round() as u64,
            );
            ring.push(heur::BanditWindowSample::from_delta(delta));
        }

        let Some(acc) = self.live_dive_accounts.get_mut(grant.arm.index()) else {
            return;
        };
        apply_outcome_to_account(acc, outcome, self.config.roi_ema_alpha);
    }

    /// Returns the account record for `slot`.
    #[must_use]
    pub fn account(&self, slot: policy::HeuristicSlot) -> FamilyAccount {
        self.accounts.get(slot.index()).copied().unwrap_or_default()
    }

    /// Returns the isolated live-node diving account record for `arm`.
    #[must_use]
    pub fn live_dive_account(&self, arm: ledger::DiveArm) -> FamilyAccount {
        self.live_dive_accounts
            .get(arm.index())
            .copied()
            .unwrap_or_default()
    }

    /// Remaining Standard-class credit pool in sub-ticks.
    #[must_use]
    pub const fn std_pool_credit_sub_ticks(&self) -> u64 {
        self.std_pool_credit_sub_ticks
    }

    /// Remaining LNS-class credit pool in sub-ticks.
    #[must_use]
    pub const fn lns_pool_credit_sub_ticks(&self) -> u64 {
        self.lns_pool_credit_sub_ticks
    }

    /// Remaining live-node warm-basis dive credit in sub-ticks.
    #[must_use]
    pub const fn live_dive_credit_sub_ticks(&self) -> u64 {
        self.live_dive_credit_sub_ticks
    }

    /// Computes the deterministic, cost-normalized, regime-weighted ROI score for `rule`.
    #[must_use]
    pub fn score_rule(
        &self,
        rule: ledger::RuleFamily,
        regime: &regime::SearchRegime,
        ctx: RuleScoreContext,
    ) -> f64 {
        self.score_account_for_rule(self.account(rule.slot()), rule, regime, ctx)
    }

    fn score_account_for_rule(
        &self,
        acc: FamilyAccount,
        rule: ledger::RuleFamily,
        regime: &regime::SearchRegime,
        ctx: RuleScoreContext,
    ) -> f64 {
        let w = regime.steering();
        let elig = RuleEligibility::of(rule);

        let role_weight = match elig {
            RuleEligibility::Constructive => {
                let fast_prior = if acc.calls == 0
                    && matches!(
                        rule,
                        ledger::RuleFamily::DepGraph
                            | ledger::RuleFamily::RapidClique
                            | ledger::RuleFamily::IntervalSweep
                            | ledger::RuleFamily::SetCover
                    ) {
                    0.85
                } else {
                    1.0
                };
                fast_prior * (0.52 + 0.42 * w.primal_urgency + 0.28 * w.primal_weight)
            }
            RuleEligibility::Discovery => {
                let gap_decay = if regime.incumbent_state().is_absent() {
                    1.0
                } else {
                    (-self.config.gap_decay_rate * (1.0 - w.normalized_gap)).exp()
                };
                let pre_inc_rens_scale =
                    if rule == ledger::RuleFamily::Rens && regime.incumbent_state().is_absent() {
                        0.75
                    } else {
                        1.0
                    };
                (0.52 + 0.44 * w.primal_urgency + 0.28 * w.primal_weight)
                    * gap_decay
                    * pre_inc_rens_scale
            }
            RuleEligibility::Improvement => {
                if regime.incumbent_state().is_absent() {
                    return 0.0;
                }
                let aggr_norm = w.aggressiveness.clamp(0.25, 1.5);
                0.50 + 0.45 * w.normalized_gap
                    + 0.25 * aggr_norm * w.dual_urgency
                    + 0.15 * w.dual_weight
            }
            RuleEligibility::PostSearchOnly => return 0.0,
        };

        let explore_bonus = 0.20 / ((acc.calls as f64) + 1.0).sqrt();
        let laplace_rate =
            ((acc.successes.saturating_add(1)) as f64) / ((acc.calls.saturating_add(2)) as f64);
        let cost_wu = clock::DetClock::sub_ticks_to_work_units(ctx.expected_cost_sub_ticks.max(1))
            .max(1) as f64;
        let cost_norm = 1.0 / (1.0 + 0.05 * cost_wu.log2().max(1.0));
        let base_roi = (0.65 * acc.ema_roi + 0.35 * laplace_rate + explore_bonus) * cost_norm;

        let max_shift = match rule.lns_class() {
            heur::LnsClass::Standard => self.config.max_miss_backoff_shift,
            heur::LnsClass::Lns => self.config.max_lns_backoff_shift,
        };
        let shift = i32::try_from(acc.consecutive_misses.min(max_shift)).unwrap_or(5);
        let backoff = 0.5_f64.powi(shift);

        let idle_lp = ctx
            .lp_axis_sub_ticks
            .saturating_sub(acc.last_lp_axis_sub_ticks);
        let freshness = if ctx.cooldown_sub_ticks > 0 {
            1.0 + 0.35 * ((idle_lp as f64) / (ctx.cooldown_sub_ticks as f64)).min(6.0)
        } else {
            1.0
        };

        let priority_boost = if self.priority_boost_slots.contains(rule.slot()) {
            (f64::from(self.priority_boost_mult.get()) / 1_000.0).max(0.0)
        } else {
            1.0
        };

        (base_roi * role_weight * backoff * freshness * priority_boost).max(0.0)
    }

    /// Selects the highest-ranked due and affordable tree heuristic rule without head-of-line
    /// blocking of cheap `Standard` rules, unifying all 8 periodic `Dive` arms via [`ledger::DiveBandit`].
    #[must_use]
    pub fn select_best_tree_rule(&self, req: &TreeSelectionRequest<'_>) -> Option<PlannedTreeRule> {
        if req.heur_policy.enabled.is_off() || req.regime.is_gap_closed() {
            return None;
        }
        let incumbent_state = req.regime.incumbent_state();
        let has_incumbent = incumbent_state.is_present();
        let effective_pool_len = self
            .seeded_incumbent_pool_len
            .map_or(req.incumbent_pool_len, |n| n.min(req.incumbent_pool_len));

        let mut best_lns: Option<PlannedTreeRule> = None;
        let mut best_std: Option<PlannedTreeRule> = None;

        for desc in ledger::RULE_DESCRIPTORS {
            let (rule, slot, due_slot, score_acc) = match desc.rule {
                // Collapse all 8 periodic Dive arms (11..=18) into one bandit-selected entry.
                ledger::RuleFamily::Dive(ledger::DiveArm::Fractional) => {
                    let Some(arm) = ledger::DiveBandit::select_arm_from_ledger(
                        req.ledger,
                        false,
                        &req.heur_policy.dive_and_pump,
                        u8::MAX,
                    ) else {
                        continue;
                    };
                    let chosen = ledger::RuleFamily::Dive(arm);
                    let fam_stat = req.ledger.slot(ledger::DIVE_FAMILY_SLOT);
                    let use_fam = fam_stat.tree_calls > 0;
                    let acc = if use_fam {
                        self.account(ledger::DIVE_FAMILY_SLOT)
                    } else {
                        self.account(chosen.slot())
                    };
                    let due = if use_fam {
                        ledger::DIVE_FAMILY_SLOT
                    } else {
                        chosen.slot()
                    };
                    (chosen, chosen.slot(), due, acc)
                }
                ledger::RuleFamily::Dive(_) => continue,
                other => (other, desc.slot, desc.slot, self.account(desc.slot)),
            };
            let lns_class = desc.lns_class;
            if req.class_filter.is_some_and(|filter| lns_class != filter) {
                continue;
            }
            if !is_rule_policy_enabled(rule, req.heur_policy) {
                continue;
            }
            if !RuleEligibility::of(rule).is_eligible(incumbent_state) {
                continue;
            }
            if rule == ledger::RuleFamily::Crossover && effective_pool_len < 2 {
                continue;
            }
            if rule == ledger::RuleFamily::Rens
                && (!has_incumbent || req.epoch_index == 1)
                && req.frac_snapshot_freshness != SnapshotFreshness::Fresh
            {
                continue;
            }

            let due_lp_sub = ledger::tree_lp_axis_sub_ticks(
                lns_class == heur::LnsClass::Lns,
                req.node_lp_sub_ticks,
                req.root_lp_sub_ticks,
            );
            if !req.ledger.is_tree_slot_due(
                due_slot,
                due_lp_sub,
                has_incumbent,
                &req.heur_policy.ledger,
            ) {
                continue;
            }

            let (cap_sub_ticks, expected_cost_sub_ticks) = match lns_class {
                heur::LnsClass::Lns => {
                    let lns_need = req.cost_model.lns_need_sub_ticks(rule);
                    let rem = self.lns_pool_credit_sub_ticks;
                    if rem < lns_need {
                        continue;
                    }
                    (rem, lns_need.max(1))
                }
                heur::LnsClass::Standard => {
                    let rem = self.std_pool_credit_sub_ticks;
                    let floor = req.cost_model.min_useful_sub_ticks(rule);
                    if rem < floor {
                        continue;
                    }
                    (rem, floor.max(1))
                }
            };

            let base_cooldown = ledger::base_tree_cooldown_sub_ticks(due_slot, has_incumbent);
            let score = self.score_account_for_rule(
                score_acc,
                rule,
                req.regime,
                RuleScoreContext {
                    lp_axis_sub_ticks: due_lp_sub,
                    cooldown_sub_ticks: base_cooldown,
                    expected_cost_sub_ticks,
                },
            );
            let candidate = PlannedTreeRule {
                rule,
                slot,
                cap_sub_ticks,
                score,
            };
            let wins_over = |cur: &PlannedTreeRule| {
                candidate.score.total_cmp(&cur.score) == Ordering::Greater
                    || (candidate.score.total_cmp(&cur.score) == Ordering::Equal
                        && candidate.slot < cur.slot)
            };
            match lns_class {
                heur::LnsClass::Standard => {
                    if best_std.as_ref().is_none_or(wins_over) {
                        best_std = Some(candidate);
                    }
                }
                heur::LnsClass::Lns => {
                    if best_lns.as_ref().is_none_or(wins_over) {
                        best_lns = Some(candidate);
                    }
                }
            }
        }

        match (best_lns, best_std) {
            (Some(lns), Some(std)) => {
                if std.score.total_cmp(&lns.score) == Ordering::Greater
                    || (std.score.total_cmp(&lns.score) == Ordering::Equal && std.slot < lns.slot)
                {
                    Some(std)
                } else {
                    Some(lns)
                }
            }
            (lns, None) => lns,
            (None, std) => std,
        }
    }

    /// Evaluates whether live-node warm-basis diving is credit-funded at the current node.
    #[must_use]
    pub fn grant_live_dive_credit(
        &mut self,
        node_lp_sub_ticks: u64,
        regime: &regime::SearchRegime,
        heur_policy: &policy::HeurPolicy,
    ) -> Option<LiveDiveGrant> {
        if heur_policy.enabled.is_off()
            || regime.is_gap_closed()
            || node_lp_sub_ticks
                < clock::DetClock::work_units_to_sub_ticks(DEFAULT_LIVE_DIVE_WARMUP_NODE_LP_WU)
        {
            return None;
        }
        let w = regime.steering();
        let lp_delta = node_lp_sub_ticks.saturating_sub(self.last_live_dive_lp_sub_ticks);
        if lp_delta > 0 {
            let live_share = self.config.live_dive_lp_share
                * (0.40 + 0.50 * w.primal_urgency + 0.35 * w.primal_weight);
            self.live_dive_credit_sub_ticks = self
                .live_dive_credit_sub_ticks
                .saturating_add(scale_sub_ticks(lp_delta, live_share))
                .min(self.config.live_dive_max_sub_ticks.saturating_mul(2));
            self.last_live_dive_lp_sub_ticks = node_lp_sub_ticks;
        }

        let calls = ledger::DiveArm::ALL.map(|arm| self.live_dive_account(arm).calls);
        let arm = ledger::DiveBandit::select_arm_from_windows(
            &self.live_dive_windows,
            &calls,
            &heur_policy.dive_and_pump,
            u8::MAX,
        )?;
        let slot = ledger::RuleFamily::Dive(arm).slot();
        let miss_shift = self.live_dive_account(arm).consecutive_misses.min(4);
        let min_cost = self
            .config
            .live_dive_min_sub_ticks
            .checked_shl(miss_shift)
            .unwrap_or(self.config.live_dive_max_sub_ticks)
            .min(self.config.live_dive_max_sub_ticks);
        if self.live_dive_credit_sub_ticks < min_cost {
            return None;
        }
        let desired = scale_sub_ticks(
            self.live_dive_credit_sub_ticks,
            (0.40 + 0.40 * w.primal_urgency).clamp(0.25, 0.85),
        )
        .clamp(min_cost, self.config.live_dive_max_sub_ticks);
        let budget = desired.min(self.live_dive_credit_sub_ticks);
        self.live_dive_credit_sub_ticks = self.live_dive_credit_sub_ticks.saturating_sub(budget);
        Some(LiveDiveGrant {
            arm,
            slot,
            budget_sub_ticks: budget,
        })
    }
}

fn apply_outcome_to_account(
    acc: &mut FamilyAccount,
    outcome: HeuristicOutcome,
    roi_ema_alpha: f64,
) {
    acc.calls = acc.calls.saturating_add(1);
    acc.work_spent_sub_ticks = acc
        .work_spent_sub_ticks
        .saturating_add(outcome.work_spent_sub_ticks);
    acc.last_lp_axis_sub_ticks = acc.last_lp_axis_sub_ticks.max(outcome.lp_axis_sub_ticks);

    let inst_roi = match outcome.outcome {
        IncumbentOutcome::FoundIncumbent => {
            acc.successes = acc.successes.saturating_add(1);
            acc.consecutive_misses = 0;
            let imp_ppm = (outcome.gap_closed_frac.clamp(0.0, 1.0) * 1_000_000.0).round() as u64;
            acc.best_improvement_ppm = acc.best_improvement_ppm.max(imp_ppm);
            let work_wu = clock::DetClock::sub_ticks_to_work_units(outcome.work_spent_sub_ticks)
                .max(1) as f64;
            ((1.0 + 2.0 * outcome.gap_closed_frac.clamp(0.0, 1.0))
                / (1.0 + 0.15 * work_wu.log2().max(1.0)))
            .clamp(0.25, 4.0)
        }
        IncumbentOutcome::NoImprovement => {
            acc.consecutive_misses = acc.consecutive_misses.saturating_add(1);
            0.0
        }
    };
    let alpha = roi_ema_alpha.clamp(0.01, 1.0);
    acc.ema_roi = (1.0 - alpha) * acc.ema_roi + alpha * inst_roi;
}

const fn is_rule_policy_enabled(
    rule: ledger::RuleFamily,
    heur_policy: &policy::HeurPolicy,
) -> bool {
    let sub = &heur_policy.submip;
    match rule {
        ledger::RuleFamily::FeasibilityPump => {
            heur_policy.dive_and_pump.feasibility_pump_enabled.is_on()
        }
        ledger::RuleFamily::Rens => sub.enabled.is_on() && sub.rens_enabled.is_on(),
        ledger::RuleFamily::Rins => sub.enabled.is_on() && sub.rins_enabled.is_on(),
        ledger::RuleFamily::Crossover => sub.enabled.is_on() && sub.crossover_enabled.is_on(),
        ledger::RuleFamily::Dins => sub.enabled.is_on() && sub.dins_enabled.is_on(),
        ledger::RuleFamily::LocalBranching | ledger::RuleFamily::Proximity => {
            sub.enabled.is_on() && sub.local_branching_enabled.is_on()
        }
        ledger::RuleFamily::Polish => heur_policy.polish_submip_enabled.is_on(),
        _ => true,
    }
}

fn empirical_roi_with_alpha(stat: heur::SlotStats, roi_ema_alpha: f64) -> f64 {
    if stat.calls == 0 {
        return DEFAULT_ROI_PRIOR;
    }
    let obs = empirical_roi_from_stats(stat);
    let alpha = roi_ema_alpha.clamp(0.01, 1.0);
    let prior_weight = (1.0 - alpha).powi(i32::try_from(stat.calls.min(32)).unwrap_or(32));
    ((1.0 - prior_weight) * obs + prior_weight * DEFAULT_ROI_PRIOR).clamp(0.01, 4.0)
}

fn empirical_roi_from_stats(stat: heur::SlotStats) -> f64 {
    if stat.calls == 0 {
        return DEFAULT_ROI_PRIOR;
    }
    let hit_rate = (stat.successes as f64) / (stat.calls as f64);
    let imp_bonus = ((stat.best_improvement_ppm as f64) / 1_000_000.0).clamp(0.0, 1.0);
    let work_wu = clock::DetClock::sub_ticks_to_work_units(stat.work_spent_sub_ticks).max(1) as f64;
    let scale = 1.0 + 0.15 * work_wu.log2().max(1.0);
    if stat.successes > 0 {
        ((0.6 + 1.5 * hit_rate + imp_bonus * hit_rate) / scale).clamp(0.10, 4.0)
    } else {
        (0.25 * DEFAULT_ROI_PRIOR / scale).clamp(0.01, DEFAULT_ROI_PRIOR)
    }
}

fn scale_sub_ticks(sub_ticks: u64, factor: f64) -> u64 {
    if sub_ticks == 0 || !factor.is_finite() || factor <= 0.0 {
        return 0;
    }
    ((sub_ticks as f64) * factor)
        .round()
        .clamp(0.0, u64::MAX as f64) as u64
}

#[cfg(test)]
mod tests {
    use milp_core::clock;

    use crate::heur::{self, ledger, scheduler};
    use crate::kernel::{metrics, regime};
    use crate::policy;

    #[test]
    fn live_dive_isolates_accounts_and_refunds_unused_budget() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let hp = policy::HeurPolicy::default();
        let cfg = scheduler::SchedulerConfig::default();
        let m = metrics::Metrics::new();
        let mut hl_per = heur::HeuristicLedger::new();
        let div_slot = ledger::RuleFamily::Dive(ledger::DiveArm::Fractional).slot();
        hl_per.record_tree_call(div_slot, wu(500_000));
        let r_open = regime::SearchRegime::default();
        let r_closed = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(10.0),
            Some(0),
            Some(10.0),
            &m,
            &hl_per,
            regime::RegimeConfig::default(),
        );
        let seed_fn = |hl: &heur::HeuristicLedger, mx: &metrics::Metrics, nw: usize| {
            let s = scheduler::SchedulerSeed {
                ledger: hl,
                search_metrics: mx,
                regime: &r_open,
                heur_policy: &hp,
                root_sub_mip_sub_ticks: 0,
                live_dive_spent_sub_ticks: 0,
                incumbent_pool_len: 0,
                num_workers: nw,
            };
            scheduler::HeurScheduler::from_ledger_and_metrics(s, cfg)
        };
        let mut sched = seed_fn(&hl_per, &m, 1);
        let (std0, lns0) = (
            sched.std_pool_credit_sub_ticks(),
            sched.lns_pool_credit_sub_ticks(),
        );
        let g1 = sched
            .grant_live_dive_credit(wu(100_000), &r_open, &hp)
            .expect("g");
        assert!(g1.budget_sub_ticks >= cfg.live_dive_min_sub_ticks);
        let after = sched.live_dive_credit_sub_ticks();
        let spent = wu(512).min(g1.budget_sub_ticks);
        let out = scheduler::HeuristicOutcome::new(
            ledger::live_dive_slot(g1.arm),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            spent,
            wu(100_000),
        );
        sched.record_live_dive_outcome(g1, out);
        let exp = after + g1.budget_sub_ticks - spent;
        assert_eq!(sched.live_dive_credit_sub_ticks(), exp);
        let pools = (
            sched.std_pool_credit_sub_ticks(),
            sched.lns_pool_credit_sub_ticks(),
        );
        assert_eq!(pools, (std0, lns0));
        let per_calls = sched.account(ledger::RuleFamily::Dive(g1.arm).slot()).calls;
        assert_eq!(per_calls, 0);
        let acc = sched.live_dive_account(g1.arm);
        assert_eq!((acc.calls, acc.consecutive_misses), (1, 1));
        assert!(
            sched
                .grant_live_dive_credit(wu(100_000), &r_open, &hp)
                .is_some()
        );
        assert!(
            sched
                .grant_live_dive_credit(wu(65_536), &r_closed, &hp)
                .is_none()
        );

        let (mut hl_live, mut m_live, mut m_zero) = (heur::HeuristicLedger::new(), m.clone(), m);
        hl_live.record_live_dive_work(wu(50_000));
        m_live.record_phase(metrics::Phase::NodeLp, wu(64_000));
        m_live.record_phase(metrics::Phase::TreeHeuristics, wu(50_000));
        m_zero.record_phase(metrics::Phase::NodeLp, wu(64_000));
        let s_live = seed_fn(&hl_live, &m_live, 1);
        let s_zero = seed_fn(&heur::HeuristicLedger::new(), &m_zero, 1);
        assert_eq!(
            s_live.std_pool_credit_sub_ticks(),
            s_zero.std_pool_credit_sub_ticks()
        );
        assert_eq!(s_live.live_dive_credit_sub_ticks(), 0);
    }

    struct TestCosts {
        dive_cost: u64,
        std_cost: u64,
        lns_cost: u64,
    }

    impl scheduler::TreeCostModel for TestCosts {
        fn min_useful_sub_ticks(&self, rule: ledger::RuleFamily) -> u64 {
            match rule {
                ledger::RuleFamily::Dive(_) => self.dive_cost,
                _ => self.std_cost,
            }
        }

        fn lns_need_sub_ticks(&self, _rule: ledger::RuleFamily) -> u64 {
            self.lns_cost
        }
    }

    #[test]
    fn pre_incumbent_non_starvation_dive_pooling_and_boost_switches() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let r_open = regime::SearchRegime::default();
        let hl = heur::HeuristicLedger::new();
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, wu(1_048_576));

        let mut hp = policy::HeurPolicy::default();
        hp.ledger.priority_boost_slots =
            policy::HeuristicMask::EMPTY.with_slot(ledger::RuleFamily::Rounding.slot());
        hp.ledger.priority_boost_mult = policy::ScalePerMille::DOUBLE;

        for &nw in &[1_usize, 4] {
            let cfg = scheduler::SchedulerConfig::from_heur_policy(&hp);
            let sched = scheduler::HeurScheduler::from_ledger_and_metrics(
                scheduler::SchedulerSeed {
                    ledger: &hl,
                    search_metrics: &m,
                    regime: &r_open,
                    heur_policy: &hp,
                    root_sub_mip_sub_ticks: 0,
                    live_dive_spent_sub_ticks: 0,
                    incumbent_pool_len: 0,
                    num_workers: nw,
                },
                cfg,
            );

            // Cheap affordable Standard rules (Shift/Rounding/FeasibilityJump) are not blocked
            // when a more expensive Dive candidate cannot afford its floor on a smaller credit.
            let dive_expensive = TestCosts {
                dive_cost: u64::MAX / 4,
                std_cost: wu(2_048),
                lns_cost: wu(32_768),
            };
            let picked = sched.select_best_tree_rule(&scheduler::TreeSelectionRequest {
                epoch_index: 0,
                class_filter: Some(heur::LnsClass::Standard),
                node_lp_sub_ticks: wu(1_048_576),
                root_lp_sub_ticks: wu(131_072),
                total_search_work_sub_ticks: wu(1_048_576),
                tree_nodes_explored: 0,
                frac_snapshot_freshness: scheduler::SnapshotFreshness::Stale,
                regime: &r_open,
                ledger: &hl,
                heur_policy: &hp,
                cost_model: &dive_expensive,
                incumbent_pool_len: 0,
            });
            assert!(
                matches!(
                    picked.map(|p| p.rule),
                    Some(
                        ledger::RuleFamily::Shift
                            | ledger::RuleFamily::FeasibilityJump
                            | ledger::RuleFamily::Rounding
                            | ledger::RuleFamily::LockFixing
                            | ledger::RuleFamily::DepGraph
                            | ledger::RuleFamily::RapidClique
                            | ledger::RuleFamily::IntervalSweep
                            | ledger::RuleFamily::SetCover
                    )
                ),
                "nw={nw}: affordable Standard rule must not suffer head-of-line blocking: got {picked:?}"
            );
        }

        // SubMipPolicy::rens_enabled == Off suppresses RENS even with large LNS credit.
        let mut hp_no_rens = policy::HeurPolicy::default();
        hp_no_rens.submip.rens_enabled = policy::Switch::Off;
        let r_wide = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(10.0),
            Some(1),
            Some(20.0),
            &m,
            &hl,
            regime::RegimeConfig::default(),
        );
        let sched_no_rens = scheduler::HeurScheduler::from_ledger_and_metrics(
            scheduler::SchedulerSeed {
                ledger: &hl,
                search_metrics: &m,
                regime: &r_wide,
                heur_policy: &hp_no_rens,
                root_sub_mip_sub_ticks: 0,
                live_dive_spent_sub_ticks: 0,
                incumbent_pool_len: 1,
                num_workers: 1,
            },
            scheduler::SchedulerConfig::from_heur_policy(&hp_no_rens),
        );
        let lns_costs = TestCosts {
            dive_cost: wu(2_048),
            std_cost: wu(2_048),
            lns_cost: wu(1_024),
        };
        let lns_pick = sched_no_rens.select_best_tree_rule(&scheduler::TreeSelectionRequest {
            epoch_index: 10,
            class_filter: Some(heur::LnsClass::Lns),
            node_lp_sub_ticks: wu(1_048_576),
            root_lp_sub_ticks: wu(131_072),
            total_search_work_sub_ticks: wu(1_048_576),
            tree_nodes_explored: 10,
            frac_snapshot_freshness: scheduler::SnapshotFreshness::Fresh,
            regime: &r_wide,
            ledger: &hl,
            heur_policy: &hp_no_rens,
            cost_model: &lns_costs,
            incumbent_pool_len: 1,
        });
        assert_ne!(lns_pick.map(|p| p.rule), Some(ledger::RuleFamily::Rens));
    }

    #[test]
    fn priority_boost_slots_and_mult_alter_tree_rule_winner() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let hl = heur::HeuristicLedger::new();
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, wu(1_048_576));
        let reg = regime::SearchRegime::default();
        let costs = TestCosts {
            dive_cost: u64::MAX / 4,
            std_cost: wu(2_048),
            lns_cost: wu(32_768),
        };
        let base_hp = policy::HeurPolicy::default();
        let base_sched = scheduler::HeurScheduler::from_ledger_and_metrics(
            scheduler::SchedulerSeed {
                ledger: &hl,
                search_metrics: &m,
                regime: &reg,
                heur_policy: &base_hp,
                root_sub_mip_sub_ticks: 0,
                live_dive_spent_sub_ticks: 0,
                incumbent_pool_len: 0,
                num_workers: 1,
            },
            scheduler::SchedulerConfig::from_heur_policy(&base_hp),
        );
        let base_pick = base_sched
            .select_best_tree_rule(&scheduler::TreeSelectionRequest {
                epoch_index: 0,
                class_filter: Some(heur::LnsClass::Standard),
                node_lp_sub_ticks: wu(1_048_576),
                root_lp_sub_ticks: wu(131_072),
                total_search_work_sub_ticks: wu(1_048_576),
                tree_nodes_explored: 0,
                frac_snapshot_freshness: scheduler::SnapshotFreshness::Stale,
                regime: &reg,
                ledger: &hl,
                heur_policy: &base_hp,
                cost_model: &costs,
                incumbent_pool_len: 0,
            })
            .expect("base standard rule selected")
            .rule;
        let alternate = if base_pick == ledger::RuleFamily::Shift {
            ledger::RuleFamily::Rounding
        } else {
            ledger::RuleFamily::Shift
        };

        let mut boost_hp = policy::HeurPolicy::default();
        boost_hp.ledger.priority_boost_slots =
            policy::HeuristicMask::EMPTY.with_slot(alternate.slot());
        boost_hp.ledger.priority_boost_mult = policy::ScalePerMille::const_clamped(5_000);
        let boost_sched = scheduler::HeurScheduler::from_ledger_and_metrics(
            scheduler::SchedulerSeed {
                ledger: &hl,
                search_metrics: &m,
                regime: &reg,
                heur_policy: &boost_hp,
                root_sub_mip_sub_ticks: 0,
                live_dive_spent_sub_ticks: 0,
                incumbent_pool_len: 0,
                num_workers: 1,
            },
            scheduler::SchedulerConfig::from_heur_policy(&boost_hp),
        );
        let boosted_pick = boost_sched
            .select_best_tree_rule(&scheduler::TreeSelectionRequest {
                epoch_index: 0,
                class_filter: Some(heur::LnsClass::Standard),
                node_lp_sub_ticks: wu(1_048_576),
                root_lp_sub_ticks: wu(131_072),
                total_search_work_sub_ticks: wu(1_048_576),
                tree_nodes_explored: 0,
                frac_snapshot_freshness: scheduler::SnapshotFreshness::Stale,
                regime: &reg,
                ledger: &hl,
                heur_policy: &boost_hp,
                cost_model: &costs,
                incumbent_pool_len: 0,
            })
            .expect("boosted standard rule selected")
            .rule;
        assert_ne!(base_pick, alternate);
        assert_eq!(boosted_pick, alternate);
    }
}
