//! Unified deterministic heuristic portfolio ledgers, adaptive cooldown pricing, and
//! multi-armed diving strategy selection (`DiveBanditLedger`).
//!
//! Tracks smoothed Laplace success priors, consecutive miss backoffs, stall accelerations, and LP
//! pressure shifting across the thirteen managed heuristic families, metering every execution via
//! [`milp_core::clock::ClockFrame`] and selecting diving strategies via UCB1 (Auer et al., 2002).
//!
//! # References
//!
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.
//! - Peter Auer, Nicolò Cesa-Bianchi, Yoav Freund, Robert E. Schapire (2002). The nonstochastic
//!   multiarmed bandit problem. SIAM Journal on Computing 32(1):48-77.
//! - Gregor Hendel (2022). Adaptive large neighborhood search for mixed integer programming.
//!   Mathematical Programming Computation 14(2):185-221.

use milp_core::clock;

use crate::config;
use crate::metrics;
use crate::primal::dive;
use crate::schedule;

const BANDIT_SCALE: u64 = 1_000_000;
const BANDIT_EXPLORE_NUM: u64 = 250_000_000_000;
const GUIDED_INCUMBENT_BONUS: u64 = 150_000;
const EFFICIENCY_BONUS: u64 = 50_000;
const DEFAULT_LEDGER: HeuristicLedger = HeuristicLedger::with_prior(1, 2);
const STALL_BOOST_BASE: u64 = 100;
const STALL_BOOST_STEP: u64 = 25;
const STALL_MIN_COOLDOWN_DIVISOR: u64 = 4;
const AGILE_COOLDOWN_NUM: u64 = 3;
const AGILE_COOLDOWN_DEN: u64 = 4;
const ROI_MIN_EXCESS_MISSES: u32 = 2;
const ROI_STALL_SKIP_MISSES: u32 = 3;
const ROI_MAX_EXCESS_MULT: u64 = 8;
const PER_MILLE_SCALE: u128 = 1_000;
const WALK_LP_MULT: u64 = 2;
const WALK_GRAIN_MIN_MULT: u64 = 16;
const PUMP_GRAIN_ADD_MULT: u64 = 8;
const PUMP_GRAIN_MIN_MULT: u64 = 16;
const JUMP_GRAIN_MULT: u64 = 128;
const SHIFT_GRAIN_MULT: u64 = 32;
const SET_COVER_GRAIN_MULT: u64 = 32;
const DEFAULT_HEUR_GRAIN_MULT: u64 = 4;
const BUDGET_MISS_BACKOFF_CAP: u32 = 3;
const ALLOWANCE_MIN_RATE_PPM: u64 = 75_000;
const ALLOWANCE_MAX_RATE_PPM: u64 = 275_000;
const ALLOWANCE_GAP_BOOST_PPM: u64 = 100_000;
const ALLOWANCE_NODE_DECAY: u64 = 1_000;

/// Identifiers of all primal heuristics managed by [`HeuristicManager`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HeuristicId {
    /// Lock-aware LP relaxation rounding with propagation repair.
    Rounding,
    /// LP-free multi-start shift-and-propagate constructive search.
    ShiftPropagate,
    /// LP-free weighted-violation random-walk feasibility jump.
    FeasibilityJump,
    /// Objective-bounded cutoff jump polishing from an incumbent or LP point.
    CutoffJump,
    /// Weighted-violation breakout repair with set-cover opener selection.
    Breakout,
    /// Five-strategy LP-guided diving with bandit selection.
    Diving,
    /// Post-root multi-stage sprint cycling constructive, diving, RENS, and jump passes.
    RootSprint,
    /// Two-stage projection LP feasibility pump with cycle perturbation.
    FeasibilityPump,
    /// Relaxation Induced Neighborhood Search (including soft agreement floor).
    Rins,
    /// Relaxation Enforced Neighborhood Search.
    Rens,
    /// Local Branching Hamming-ball neighborhood sub-MIP.
    LocalBranching,
    /// Proximity Search Hamming-distance minimization under objective cutoff.
    Proximity,
    /// Balas-Carrera Lagrangian set-covering and set-partitioning constructive heuristic.
    SetCover,
}

impl HeuristicId {
    /// Total number of managed heuristic families.
    pub const COUNT: usize = 13;

    /// All thirteen managed heuristic families in canonical dense-array order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Rounding,
        Self::ShiftPropagate,
        Self::FeasibilityJump,
        Self::CutoffJump,
        Self::Breakout,
        Self::Diving,
        Self::RootSprint,
        Self::FeasibilityPump,
        Self::Rins,
        Self::Rens,
        Self::LocalBranching,
        Self::Proximity,
        Self::SetCover,
    ];

    /// Dense zero-based array index (`0..HeuristicId::COUNT`).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Rounding => 0,
            Self::ShiftPropagate => 1,
            Self::FeasibilityJump => 2,
            Self::CutoffJump => 3,
            Self::Breakout => 4,
            Self::Diving => 5,
            Self::RootSprint => 6,
            Self::FeasibilityPump => 7,
            Self::Rins => 8,
            Self::Rens => 9,
            Self::LocalBranching => 10,
            Self::Proximity => 11,
            Self::SetCover => 12,
        }
    }

    /// Resolves a dense index back into a [`HeuristicId`].
    #[must_use]
    pub fn from_index(index: usize) -> Option<Self> {
        Self::ALL.get(index).copied()
    }

    /// Returns `true` when this heuristic relies solely on integer propagation or local walks
    /// without solving LP relaxations inside its main loop.
    #[must_use]
    pub const fn is_lp_free(self) -> bool {
        matches!(
            self,
            Self::Rounding
                | Self::ShiftPropagate
                | Self::FeasibilityJump
                | Self::CutoffJump
                | Self::Breakout
                | Self::SetCover
        )
    }

    /// Canonical lowercase name for diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rounding => "rounding",
            Self::ShiftPropagate => "shift_propagate",
            Self::FeasibilityJump => "feasibility_jump",
            Self::CutoffJump => "cutoff_jump",
            Self::Breakout => "breakout",
            Self::Diving => "diving",
            Self::RootSprint => "root_sprint",
            Self::FeasibilityPump => "feasibility_pump",
            Self::Rins => "rins",
            Self::Rens => "rens",
            Self::LocalBranching => "local_branching",
            Self::Proximity => "proximity",
            Self::SetCover => "set_cover",
        }
    }
}

/// Whether a global incumbent solution is currently available.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IncumbentPresence {
    /// No feasible incumbent solution has been accepted yet.
    Absent,
    /// At least one verified incumbent solution is present.
    Present,
}

/// Whether a root LP relaxation primal vector is available for guided heuristics.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RootPointStatus {
    /// Root relaxation primal values are unavailable.
    Absent,
    /// Root relaxation primal values are available.
    Available,
}

/// Bandit feedback outcome for one completed diving pass.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DiveOutcomeStatus {
    /// The dive did not improve the global incumbent.
    NoIncumbent,
    /// The dive produced a verified strictly improving incumbent.
    Improved,
}

/// Outcome of a single metered heuristic invocation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HeuristicOutcome {
    /// Strictly improved the global incumbent solution.
    FoundIncumbent,
    /// Produced a feasible or near-feasible candidate without improving the incumbent.
    ProducedCandidate,
    /// Failed to produce a useful candidate within its work frame.
    NoProgress,
}

/// Search stage in which a heuristic invocation occurred, keeping heavy root exploration
/// work separated from in-tree ROI throttling.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExecutionStage {
    /// Root portfolio heuristic pass.
    Root,
    /// Search-tree heuristic or sub-MIP invocation.
    #[default]
    Tree,
}

/// Signal resetting heuristic miss backoff across the manager.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgressSignal {
    /// A strictly better primal incumbent was accepted.
    IncumbentFound,
    /// The proven global dual bound strictly improved.
    DualBoundImproved,
}

/// Call, success, and miss-streak counters inside [`HeuristicLedger`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LedgerCounts {
    /// Total metered invocations across root and tree stages.
    pub calls: u64,
    /// Total invocations that strictly improved the incumbent.
    pub successes: u64,
    /// Consecutive calls yielding [`HeuristicOutcome::NoProgress`].
    pub consecutive_misses: u32,
    /// Total in-tree invocations tracked separately for tree ROI pacing.
    pub tree_calls: u64,
    /// Consecutive in-tree calls without strict incumbent improvement.
    pub tree_consecutive_misses: u32,
}

/// Cumulative work and LP-checkpoint history inside [`HeuristicLedger`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LedgerWork {
    /// Total cumulative deterministic work units spent.
    pub total_work_raw: u64,
    /// Cumulative work units spent on zero-progress calls.
    pub failed_work_raw: u64,
    /// Node/LP work checkpoint at last execution.
    pub last_lp_raw: u64,
    /// Cumulative deterministic work units spent during in-tree invocations.
    pub tree_work_raw: u64,
    /// Cumulative in-tree work spent on failed or non-improving calls.
    pub tree_failed_work_raw: u64,
}

/// Smoothed Laplace success prior `(numerator / denominator)` inside [`HeuristicLedger`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LedgerPrior {
    /// Initial smoothed prior numerator.
    pub numerator: u64,
    /// Initial smoothed prior denominator (clamped to `>= 1`).
    pub denominator: u64,
}

impl Default for LedgerPrior {
    fn default() -> Self {
        Self {
            numerator: 0,
            denominator: 1,
        }
    }
}

/// Per-heuristic execution ledger with Laplace-smoothed prior tracking.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeuristicLedger {
    /// Invocation, incumbent-improvement, and consecutive-miss counts.
    pub counts: LedgerCounts,
    /// Total work, wasted work, and last-invocation LP checkpoint.
    pub work: LedgerWork,
    /// Laplace-smoothed prior rate.
    pub prior: LedgerPrior,
}

impl HeuristicLedger {
    /// Creates a ledger entry seeded with smoothed prior `(prior_num, prior_den)`.
    #[must_use]
    pub const fn with_prior(prior_num: u64, prior_den: u64) -> Self {
        Self {
            counts: LedgerCounts {
                calls: 0,
                successes: 0,
                consecutive_misses: 0,
                tree_calls: 0,
                tree_consecutive_misses: 0,
            },
            work: LedgerWork {
                total_work_raw: 0,
                failed_work_raw: 0,
                last_lp_raw: 0,
                tree_work_raw: 0,
                tree_failed_work_raw: 0,
            },
            prior: LedgerPrior {
                numerator: prior_num,
                denominator: if prior_den == 0 { 1 } else { prior_den },
            },
        }
    }

    /// Returns total metered invocations.
    #[must_use]
    pub const fn calls(&self) -> u64 {
        self.counts.calls
    }

    /// Returns total invocations yielding a strictly better incumbent.
    #[must_use]
    pub const fn successes(&self) -> u64 {
        self.counts.successes
    }

    /// Returns consecutive zero-progress invocations.
    #[must_use]
    pub const fn consecutive_misses(&self) -> u32 {
        self.counts.consecutive_misses
    }

    /// Returns cumulative raw deterministic work spent.
    #[must_use]
    pub const fn total_work_raw(&self) -> u64 {
        self.work.total_work_raw
    }

    /// Returns the smoothed success rate in PPM (`0..=1_000_000`) combining prior and observed
    /// calls.
    #[must_use]
    pub fn smoothed_rate_ppm(&self) -> u64 {
        let num = self.counts.successes.saturating_add(self.prior.numerator);
        let den = self
            .counts
            .calls
            .saturating_add(self.prior.denominator)
            .max(1);
        let scaled = u128::from(num)
            .saturating_mul(u128::from(metrics::PPM_SCALE))
            .checked_div(u128::from(den))
            .unwrap_or(0)
            .min(u128::from(metrics::PPM_SCALE));

        u64::try_from(scaled).unwrap_or(metrics::PPM_SCALE)
    }

    /// Records the exact [`clock::ClockFrame`]-elapsed work and outcome for one tree invocation.
    pub fn record(&mut self, elapsed_raw: u64, lp_raw_at_call: u64, outcome: HeuristicOutcome) {
        self.record_in_stage(ExecutionStage::Tree, elapsed_raw, lp_raw_at_call, outcome);
    }

    /// Records the exact [`clock::ClockFrame`]-elapsed work and outcome for `stage`.
    pub fn record_in_stage(
        &mut self,
        stage: ExecutionStage,
        elapsed_raw: u64,
        lp_raw_at_call: u64,
        outcome: HeuristicOutcome,
    ) {
        self.counts.calls = self.counts.calls.saturating_add(1);
        self.work.total_work_raw = self.work.total_work_raw.saturating_add(elapsed_raw);
        self.work.last_lp_raw = lp_raw_at_call;
        let is_tree = stage == ExecutionStage::Tree;
        if is_tree {
            self.counts.tree_calls = self.counts.tree_calls.saturating_add(1);
            self.work.tree_work_raw = self.work.tree_work_raw.saturating_add(elapsed_raw);
        }
        match outcome {
            HeuristicOutcome::FoundIncumbent => {
                self.counts.successes = self.counts.successes.saturating_add(1);
                self.counts.consecutive_misses = 0;
                if is_tree {
                    self.counts.tree_consecutive_misses = 0;
                }
            }
            HeuristicOutcome::ProducedCandidate => {
                self.counts.consecutive_misses = 0;
                if is_tree {
                    self.work.tree_failed_work_raw =
                        self.work.tree_failed_work_raw.saturating_add(elapsed_raw);
                    self.counts.tree_consecutive_misses =
                        self.counts.tree_consecutive_misses.saturating_add(1);
                }
            }
            HeuristicOutcome::NoProgress => {
                self.work.failed_work_raw = self.work.failed_work_raw.saturating_add(elapsed_raw);
                self.counts.consecutive_misses = self.counts.consecutive_misses.saturating_add(1);
                if is_tree {
                    self.work.tree_failed_work_raw =
                        self.work.tree_failed_work_raw.saturating_add(elapsed_raw);
                    self.counts.tree_consecutive_misses =
                        self.counts.tree_consecutive_misses.saturating_add(1);
                }
            }
        }
    }

    fn merge_counts_and_work(&mut self, other: &Self) {
        self.counts.calls = self.counts.calls.saturating_add(other.counts.calls);
        self.counts.successes = self.counts.successes.saturating_add(other.counts.successes);
        self.work.total_work_raw = self
            .work
            .total_work_raw
            .saturating_add(other.work.total_work_raw);
        self.work.failed_work_raw = self
            .work
            .failed_work_raw
            .saturating_add(other.work.failed_work_raw);
        self.work.last_lp_raw = self.work.last_lp_raw.max(other.work.last_lp_raw);
        self.counts.tree_calls = self
            .counts
            .tree_calls
            .saturating_add(other.counts.tree_calls);
        self.work.tree_work_raw = self
            .work
            .tree_work_raw
            .saturating_add(other.work.tree_work_raw);
        self.work.tree_failed_work_raw = self
            .work
            .tree_failed_work_raw
            .saturating_add(other.work.tree_failed_work_raw);
    }

    /// Merges another worker's ledger delta deterministically using an associative,
    /// worker-order-independent reduction over miss streaks.
    pub fn merge_from(&mut self, other: &Self) {
        self.merge_counts_and_work(other);
        if other.counts.calls > 0 {
            self.counts.consecutive_misses = self
                .counts
                .consecutive_misses
                .max(other.counts.consecutive_misses);
        }
        if other.counts.tree_calls > 0 {
            self.counts.tree_consecutive_misses = self
                .counts
                .tree_consecutive_misses
                .max(other.counts.tree_consecutive_misses);
        }
    }
}

/// Worker-local heuristic statistics delta merged deterministically at epoch barriers.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeuristicDelta {
    /// Worker producing this delta.
    pub worker: clock::WorkerId,
    /// Per-heuristic delta ledgers.
    pub ledgers: [HeuristicLedger; HeuristicId::COUNT],
}

impl HeuristicDelta {
    /// Creates an empty delta for `worker`.
    #[must_use]
    pub fn new(worker: clock::WorkerId) -> Self {
        Self {
            worker,
            ledgers: [HeuristicLedger::default(); HeuristicId::COUNT],
        }
    }
}

/// Unified heuristic scheduler, budget allocator, and [`clock::ClockFrame`] meter.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeuristicManager {
    ledgers: [HeuristicLedger; HeuristicId::COUNT],
}

impl Default for HeuristicManager {
    fn default() -> Self {
        Self::new()
    }
}

impl HeuristicManager {
    /// Creates a [`HeuristicManager`] initialized with calibrated smoothed priors per heuristic.
    #[must_use]
    pub fn new() -> Self {
        let mut ledgers = [HeuristicLedger::with_prior(1, 2); HeuristicId::COUNT];
        // Slightly higher prior for fast constructive passes, lower for expensive sub-MIPs.
        if let Some(slot) = ledgers.get_mut(HeuristicId::ShiftPropagate.index()) {
            *slot = HeuristicLedger::with_prior(2, 3);
        }
        if let Some(slot) = ledgers.get_mut(HeuristicId::SetCover.index()) {
            *slot = HeuristicLedger::with_prior(2, 3);
        }
        if let Some(slot) = ledgers.get_mut(HeuristicId::Diving.index()) {
            *slot = HeuristicLedger::with_prior(2, 3);
        }
        if let Some(slot) = ledgers.get_mut(HeuristicId::Rins.index()) {
            *slot = HeuristicLedger::with_prior(1, 3);
        }
        if let Some(slot) = ledgers.get_mut(HeuristicId::LocalBranching.index()) {
            *slot = HeuristicLedger::with_prior(1, 4);
        }

        Self { ledgers }
    }

    /// Returns the ledger entry for `id`.
    #[must_use]
    pub fn ledger(&self, id: HeuristicId) -> &HeuristicLedger {
        self.ledgers
            .get(id.index())
            .or_else(|| self.ledgers.first())
            .unwrap_or(&DEFAULT_LEDGER)
    }

    /// Computes the effective cooldown in raw LP work units for `id`, combining base cooldown,
    /// exponential miss backoff, `stall_epochs` acceleration, and `lp_pressure_ppm` shift toward
    /// LP-free heuristics.
    #[must_use]
    pub fn effective_cooldown(
        &self,
        id: HeuristicId,
        metrics_state: &metrics::SearchMetrics,
        incumbent: IncumbentPresence,
        cfg: &config::HeurConfig,
    ) -> u64 {
        let base = base_cooldown(id, cfg);
        let ledger = self.ledger(id);
        let shift = ledger
            .counts
            .consecutive_misses
            .min(cfg.pace.backoff_cap_shift.get());
        let mut cooldown = base.checked_shl(shift).unwrap_or(u64::MAX);

        // Stall boost: shrink cooldowns smoothly up to 4x as stall_epochs grows, but never
        // accelerate zero-success heuristics already failing repeatedly in the tree.
        let stall = metrics_state
            .stall_epochs()
            .min(schedule::STALL_BOOST_MAX_EPOCHS);
        if stall > 0
            && (ledger.counts.successes > 0
                || ledger.counts.tree_consecutive_misses < ROI_STALL_SKIP_MISSES)
        {
            let denom = STALL_BOOST_BASE.saturating_add(stall.saturating_mul(STALL_BOOST_STEP));
            cooldown = (cooldown.saturating_mul(STALL_BOOST_BASE) / denom)
                .max(base / STALL_MIN_COOLDOWN_DIVISOR)
                .max(1);
        }

        // LP-pressure shift: throttle LP-heavy heuristics when heuristic LP share rises,
        // while keeping LP-free heuristics agile.
        let pressure = metrics_state.lp_pressure_ppm();
        if !id.is_lp_free()
            && incumbent == IncumbentPresence::Present
            && pressure > schedule::LP_PRESSURE_THROTTLE_PPM
        {
            let num = u128::from(cooldown)
                .saturating_mul(u128::from(metrics::PPM_SCALE.saturating_add(pressure)));
            cooldown = u64::try_from(num / u128::from(metrics::PPM_SCALE)).unwrap_or(u64::MAX);
        } else if id.is_lp_free() && pressure > schedule::LP_PRESSURE_AGILE_PPM {
            cooldown = (cooldown.saturating_mul(AGILE_COOLDOWN_NUM) / AGILE_COOLDOWN_DEN).max(1);
        }

        // ROI failed-cost proportional cooldown: pace zero-success tree heuristics using
        // in-tree failures and excess failed-work share against `node_lp_raw`, without letting
        // heavy root exploration poison cheap tree invocations forever.
        if ledger.counts.tree_calls >= 2
            && ledger.counts.tree_consecutive_misses >= 2
            && ledger.counts.successes == 0
            && ledger.work.tree_failed_work_raw > 0
            && (incumbent == IncumbentPresence::Present
                || id != HeuristicId::Diving
                || metrics_state.nodes_processed() >= schedule::EARLY_DIVE_NODE_WINDOW)
        {
            let avg_fail = ledger.work.tree_failed_work_raw / ledger.counts.tree_calls;
            let mult = 1_u64
                << ledger
                    .counts
                    .tree_consecutive_misses
                    .min(cfg.roi.miss_backoff_shift.get());
            let mut roi_cd = avg_fail.saturating_mul(mult);
            if ledger.counts.tree_consecutive_misses >= ROI_MIN_EXCESS_MISSES {
                let fail_budget = roi_fail_budget(id, metrics_state, cfg);
                if ledger.work.tree_failed_work_raw > fail_budget {
                    let excess = (ledger.work.tree_failed_work_raw / fail_budget)
                        .clamp(1, ROI_MAX_EXCESS_MULT);
                    roi_cd = roi_cd
                        .max(avg_fail.saturating_mul(excess))
                        .max(cooldown.saturating_mul(excess.min(4)));
                }
            }
            cooldown = cooldown.max(roi_cd.min(cfg.roi.fail_cooldown_cap.get()));
        }

        cooldown
    }

    /// Computes cumulative earned deterministic work allowance for `id` strictly from
    /// `node_lp_raw`, `nodes_processed`, current optimality gap, and smoothed success rate.
    #[must_use]
    pub fn earned_allowance(
        &self,
        id: HeuristicId,
        metrics_state: &metrics::SearchMetrics,
        incumbent: IncumbentPresence,
        cfg: &config::HeurConfig,
    ) -> u64 {
        let lp_raw = metrics_state
            .node_lp_raw()
            .max(metrics_state.phase_raw(metrics::Phase::RootLp));
        let nodes = metrics_state.nodes_processed();
        let ledger = self.ledger(id);
        let rate_span = ALLOWANCE_MAX_RATE_PPM.saturating_sub(ALLOWANCE_MIN_RATE_PPM);
        let rate_ppm = ALLOWANCE_MIN_RATE_PPM.saturating_add(
            rate_span.saturating_mul(ledger.smoothed_rate_ppm()) / metrics::PPM_SCALE,
        );
        let startup_base = allowance_startup_base(id, cfg);
        let startup_num = u128::from(startup_base).saturating_mul(u128::from(ALLOWANCE_NODE_DECAY));
        let startup_den = u128::from(ALLOWANCE_NODE_DECAY.saturating_add(nodes));
        let startup_term = startup_num / startup_den;
        let lp_term = u128::from(lp_raw).saturating_mul(u128::from(rate_ppm))
            / u128::from(metrics::PPM_SCALE);
        let gap_boost: u128 = match incumbent {
            IncumbentPresence::Absent => 2,
            IncumbentPresence::Present => {
                if metrics_state
                    .optimality_gap_ppm()
                    .is_none_or(|gap| gap > ALLOWANCE_GAP_BOOST_PPM)
                {
                    2
                } else {
                    1
                }
            }
        };
        let earned = startup_term
            .saturating_add(lp_term)
            .saturating_mul(gap_boost);

        u64::try_from(earned).unwrap_or(u64::MAX)
    }

    /// Returns remaining cumulative allowance (`earned - spent`) in `stage` for `id`.
    #[must_use]
    pub fn available_allowance_in_stage(
        &self,
        id: HeuristicId,
        stage: ExecutionStage,
        metrics_state: &metrics::SearchMetrics,
        incumbent: IncumbentPresence,
        cfg: &config::HeurConfig,
    ) -> u64 {
        let earned = self.earned_allowance(id, metrics_state, incumbent, cfg);
        let (_, spent) = stage_usage(self.ledger(id), stage);

        earned.saturating_sub(spent)
    }

    /// Returns remaining cumulative allowance (`earned - spent_h`) across all calls for `id`.
    #[must_use]
    pub fn available_allowance(
        &self,
        id: HeuristicId,
        metrics_state: &metrics::SearchMetrics,
        incumbent: IncumbentPresence,
        cfg: &config::HeurConfig,
    ) -> u64 {
        self.available_allowance_in_stage(id, ExecutionStage::Root, metrics_state, incumbent, cfg)
    }

    /// Returns `true` when `id` in `stage` satisfies the `2x` failure amortization gate
    /// (`avail >= 2 * avg_cost` when `calls > 0`, or positive earned allowance on first call).
    #[must_use]
    pub fn has_amortized_allowance_in_stage(
        &self,
        id: HeuristicId,
        stage: ExecutionStage,
        metrics_state: &metrics::SearchMetrics,
        incumbent: IncumbentPresence,
        cfg: &config::HeurConfig,
    ) -> bool {
        let (calls, spent) = stage_usage(self.ledger(id), stage);
        let avail = self.available_allowance_in_stage(id, stage, metrics_state, incumbent, cfg);
        if calls == 0 {
            return avail > 0;
        }
        let avg_cost = spent / calls;

        avail > 0 && avail >= avg_cost.saturating_mul(2)
    }

    /// Returns `true` when `id` satisfies the `2x` failure amortization gate (`avail >= 2 * avg_cost`
    /// when `calls > 0`, or positive earned allowance on the first call).
    #[must_use]
    pub fn has_amortized_allowance(
        &self,
        id: HeuristicId,
        metrics_state: &metrics::SearchMetrics,
        incumbent: IncumbentPresence,
        cfg: &config::HeurConfig,
    ) -> bool {
        self.has_amortized_allowance_in_stage(
            id,
            ExecutionStage::Root,
            metrics_state,
            incumbent,
            cfg,
        )
    }

    /// Returns `true` when `id` is eligible to run in the tree given `metrics_state` and config.
    #[must_use]
    pub fn is_due(
        &self,
        id: HeuristicId,
        metrics_state: &metrics::SearchMetrics,
        incumbent: IncumbentPresence,
        cfg: &config::HeurConfig,
    ) -> bool {
        let base = base_cooldown(id, cfg);
        let ledger = self.ledger(id);
        let lp_raw = metrics_state.node_lp_raw();

        if id == HeuristicId::Rins && (incumbent == IncumbentPresence::Absent || lp_raw < base / 4)
        {
            return false;
        }
        if id == HeuristicId::CutoffJump && incumbent == IncumbentPresence::Absent {
            return false;
        }
        if id == HeuristicId::Rens && incumbent == IncumbentPresence::Present {
            return false;
        }
        if ledger.counts.calls == 0 {
            let avail = self.available_allowance_in_stage(
                id,
                ExecutionStage::Root,
                metrics_state,
                incumbent,
                cfg,
            );
            return avail > 0
                && (id == HeuristicId::Rens
                    || lp_raw >= base / 4
                    || metrics_state.stall_epochs() > 0);
        }
        if !self.has_amortized_allowance_in_stage(
            id,
            ExecutionStage::Root,
            metrics_state,
            incumbent,
            cfg,
        ) {
            return false;
        }

        let cooldown = self.effective_cooldown(id, metrics_state, incumbent, cfg);
        lp_raw.saturating_sub(ledger.work.last_lp_raw) >= cooldown
    }

    /// Computes unamortized per-family base cap anchored to `anchor_work_raw` and `grain_raw`,
    /// scaled by the ledger's smoothed success rate.
    #[must_use]
    pub fn anchored_role_cap(
        &self,
        id: HeuristicId,
        anchor_work_raw: u64,
        grain_raw: u64,
        cfg: &config::HeurConfig,
    ) -> u64 {
        let context = anchor_work_raw.saturating_add(cfg.pace.lp_floor.get());
        let base = family_base_budget(id, context, grain_raw, cfg);
        let rate_ppm = self.ledger(id).smoothed_rate_ppm();
        let boosted = u128::from(base)
            .saturating_mul(u128::from(metrics::PPM_SCALE.saturating_add(rate_ppm)))
            / u128::from(metrics::PPM_SCALE);

        u64::try_from(boosted).unwrap_or(u64::MAX)
    }

    /// Computes a deterministic work-unit budget cap for `id` in `stage` using its smoothed prior,
    /// cumulative LP-proportional family allowance, single-call cap, and `grain_raw`.
    #[must_use]
    pub fn budget_cap_in_stage(
        &self,
        id: HeuristicId,
        stage: ExecutionStage,
        metrics_state: &metrics::SearchMetrics,
        grain_raw: u64,
        cfg: &config::HeurConfig,
    ) -> u64 {
        let ledger = self.ledger(id);
        let rate_ppm = ledger.smoothed_rate_ppm();
        let lp_raw = metrics_state
            .node_lp_raw()
            .max(metrics_state.phase_raw(metrics::Phase::RootLp));
        let lp_context = lp_raw.saturating_add(cfg.pace.lp_floor.get());
        let base = family_base_budget(id, lp_context, grain_raw, cfg);
        let boosted = u128::from(base)
            .saturating_mul(u128::from(metrics::PPM_SCALE.saturating_add(rate_ppm)))
            / u128::from(metrics::PPM_SCALE);
        let extra_roi_shift = if ledger.counts.tree_calls >= u64::from(ROI_MIN_EXCESS_MISSES)
            && ledger.counts.successes == 0
            && ledger.work.tree_failed_work_raw > roi_fail_budget(id, metrics_state, cfg)
        {
            1_u32
        } else {
            0_u32
        };
        let shift = ledger
            .counts
            .tree_consecutive_misses
            .saturating_sub(1)
            .saturating_add(extra_roi_shift)
            .min(BUDGET_MISS_BACKOFF_CAP);
        let incumbent = if metrics_state.incumbent_bound().is_some() {
            IncumbentPresence::Present
        } else {
            IncumbentPresence::Absent
        };
        let avail = self.available_allowance_in_stage(id, stage, metrics_state, incumbent, cfg);
        let single_call_cap = (lp_raw / 2).max(grain_raw.saturating_mul(DEFAULT_HEUR_GRAIN_MULT));
        let floor = grain_raw.min(schedule::HEUR_BUDGET_FLOOR_CAP).min(avail);

        (u64::try_from(boosted).unwrap_or(u64::MAX) >> shift)
            .min(avail)
            .min(single_call_cap)
            .max(floor)
    }

    /// Computes a deterministic work-unit budget cap for `id` in tree search using its smoothed
    /// prior, cumulative LP-proportional tree allowance, single-call cap, and `grain_raw`.
    #[must_use]
    pub fn budget_cap(
        &self,
        id: HeuristicId,
        metrics_state: &metrics::SearchMetrics,
        grain_raw: u64,
        cfg: &config::HeurConfig,
    ) -> u64 {
        self.budget_cap_in_stage(id, ExecutionStage::Root, metrics_state, grain_raw, cfg)
    }

    /// Executes `run` inside an RAII [`clock::ClockFrame`] capped at `budget_cap`, recording the
    /// exact elapsed deterministic work and resulting [`HeuristicOutcome`] into `self`.
    pub fn execute_metered<R>(
        &mut self,
        id: HeuristicId,
        work_clock: &mut clock::WorkClock,
        budget_cap: u64,
        lp_raw_at_call: u64,
        run: impl FnOnce(&mut clock::ClockFrame<'_>) -> (HeuristicOutcome, R),
    ) -> (u64, HeuristicOutcome, R) {
        let mut frame = work_clock.push_frame(budget_cap);
        let (outcome, result) = run(&mut frame);
        let elapsed = frame.finish();
        if let Some(ledger) = self.ledgers.get_mut(id.index()) {
            ledger.record(elapsed, lp_raw_at_call, outcome);
        }

        (elapsed, outcome, result)
    }

    /// Resets miss backoff across eligible heuristics when global primal or dual progress occurs.
    ///
    /// Dual-bound progress does not clear consecutive miss streaks for LNS sub-MIPs (`Rins`,
    /// `Rens`, `LocalBranching`, `Proximity`), preventing empty or infeasible neighborhoods from
    /// looping on small bound updates without a new incumbent or sufficient LP work elapsed.
    pub fn record_progress(&mut self, signal: ProgressSignal) {
        match signal {
            ProgressSignal::IncumbentFound => {
                for ledger in &mut self.ledgers {
                    ledger.counts.consecutive_misses = 0;
                    ledger.counts.tree_consecutive_misses = 0;
                }
            }
            ProgressSignal::DualBoundImproved => {
                for (idx, ledger) in self.ledgers.iter_mut().enumerate() {
                    if HeuristicId::from_index(idx) == Some(HeuristicId::Rens) {
                        continue;
                    }
                    if ledger.counts.successes > 0
                        || (ledger.counts.tree_consecutive_misses < ROI_STALL_SKIP_MISSES
                            && ledger.work.tree_failed_work_raw
                                <= schedule::DUAL_RESET_FAILED_WORK_FLOOR)
                    {
                        ledger.counts.consecutive_misses = 0;
                        ledger.counts.tree_consecutive_misses = 0;
                    }
                }
            }
        }
    }

    /// Merges worker [`HeuristicDelta`] payloads in canonical [`clock::WorkerId`] order.
    pub fn merge_deltas(&mut self, deltas: impl IntoIterator<Item = HeuristicDelta>) {
        let mut sorted: Vec<HeuristicDelta> = deltas.into_iter().collect();
        sorted.sort_by_key(|d| d.worker);

        for (idx, dst) in self.ledgers.iter_mut().enumerate() {
            let mut any_root_reset = false;
            let mut root_misses_sum = 0_u32;
            let mut any_tree_reset = false;
            let mut tree_misses_sum = 0_u32;
            for delta in &sorted {
                if let Some(src) = delta.ledgers.get(idx) {
                    dst.merge_counts_and_work(src);
                    if src.counts.calls > 0 {
                        if src.counts.consecutive_misses == 0 {
                            any_root_reset = true;
                        } else {
                            root_misses_sum =
                                root_misses_sum.saturating_add(src.counts.consecutive_misses);
                        }
                    }
                    if src.counts.tree_calls > 0 {
                        if src.counts.tree_consecutive_misses == 0 {
                            any_tree_reset = true;
                        } else {
                            tree_misses_sum =
                                tree_misses_sum.saturating_add(src.counts.tree_consecutive_misses);
                        }
                    }
                }
            }
            if any_root_reset {
                dst.counts.consecutive_misses = 0;
            } else if root_misses_sum > 0 {
                dst.counts.consecutive_misses = dst
                    .counts
                    .consecutive_misses
                    .saturating_add(root_misses_sum);
            }
            if any_tree_reset {
                dst.counts.tree_consecutive_misses = 0;
            } else if tree_misses_sum > 0 {
                dst.counts.tree_consecutive_misses = dst
                    .counts
                    .tree_consecutive_misses
                    .saturating_add(tree_misses_sum);
            }
        }
    }
}

/// Per-strategy bandit statistics for [`DiveBanditLedger`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiveArmStats {
    /// Total dive invocations.
    pub calls: u64,
    /// Incumbents or feasible candidates found.
    pub found: u64,
    /// Cumulative raw work units spent.
    pub total_work: u64,
}

/// Deterministic UCB-style multi-armed bandit selector over [`dive::DiveStrategy`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiveBanditLedger {
    arms: [DiveArmStats; dive::DiveStrategy::COUNT],
}

impl DiveBanditLedger {
    /// Creates an empty [`DiveBanditLedger`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            arms: [DiveArmStats {
                calls: 0,
                found: 0,
                total_work: 0,
            }; dive::DiveStrategy::COUNT],
        }
    }

    /// Selects the next [`dive::DiveStrategy`] deterministically using empirical success rate,
    /// exploration bonus, work efficiency, and `Guided` incumbent bonus.
    #[must_use]
    pub fn select(
        &self,
        root_point: RootPointStatus,
        nodes_processed: u64,
        incumbent: IncumbentPresence,
    ) -> dive::DiveStrategy {
        let core_found: u64 = self.arms.iter().take(5).map(|a| a.found).sum();
        let core_calls: u64 = self.arms.iter().take(5).map(|a| a.calls).sum();
        let unlock_extended = nodes_processed > 0 && core_found == 0 && core_calls >= 8;
        let eligible = |s: dive::DiveStrategy| -> bool {
            !(s == dive::DiveStrategy::Linesearch
                && (root_point == RootPointStatus::Absent || nodes_processed == 0))
                && (!matches!(
                    s,
                    dive::DiveStrategy::BasisRoom
                        | dive::DiveStrategy::Conflict
                        | dive::DiveStrategy::Pseudocost
                ) || unlock_extended)
        };

        for s in dive::DiveStrategy::ALL {
            if eligible(s) && self.arms.get(s.index()).is_some_and(|a| a.calls == 0) {
                return s;
            }
        }

        let total_calls: u64 = self.arms.iter().map(|a| a.calls).sum();
        let total_work: u64 = self.arms.iter().map(|a| a.total_work).sum();
        let avg_work = total_work.checked_div(total_calls.max(1)).unwrap_or(0);
        let log2_p1 = u64::from(64_u32.saturating_sub(total_calls.leading_zeros())).max(1);

        let mut best = (dive::DiveStrategy::Fractional, 0_u64, 0_u64);
        let mut init = false;
        for s in dive::DiveStrategy::ALL {
            if !eligible(s) {
                continue;
            }
            let Some(arm) = self.arms.get(s.index()) else {
                continue;
            };
            let calls = arm.calls.max(1);
            let rate = arm.found.saturating_mul(BANDIT_SCALE) / calls;
            let explore = (log2_p1.saturating_mul(BANDIT_EXPLORE_NUM) / calls).isqrt();
            let mean_work = arm.total_work / calls;
            let eff = if avg_work > 0 && mean_work <= avg_work {
                EFFICIENCY_BONUS.saturating_mul(avg_work - mean_work) / avg_work
            } else {
                0
            };
            let bonus =
                if incumbent == IncumbentPresence::Present && s == dive::DiveStrategy::Guided {
                    GUIDED_INCUMBENT_BONUS
                } else {
                    0
                };
            let score = rate
                .saturating_add(explore)
                .saturating_add(eff)
                .saturating_add(bonus);
            let replace = !init
                || score > best.1
                || (score == best.1
                    && (arm.calls < best.2 || (arm.calls == best.2 && s.index() < best.0.index())));
            if replace {
                best = (s, score, arm.calls);
                init = true;
            }
        }

        best.0
    }

    /// Records the outcome and elapsed deterministic work for `strategy`.
    pub fn record(
        &mut self,
        strategy: dive::DiveStrategy,
        elapsed_raw: u64,
        outcome: DiveOutcomeStatus,
    ) {
        if let Some(arm) = self.arms.get_mut(strategy.index()) {
            arm.calls = arm.calls.saturating_add(1);
            arm.total_work = arm.total_work.saturating_add(elapsed_raw);
            if outcome == DiveOutcomeStatus::Improved {
                arm.found = arm.found.saturating_add(1);
            }
        }
    }

    /// Returns statistics for `strategy`.
    #[must_use]
    pub fn stats(&self, strategy: dive::DiveStrategy) -> DiveArmStats {
        self.arms.get(strategy.index()).copied().unwrap_or_default()
    }
}

fn roi_fail_budget(
    id: HeuristicId,
    metrics_state: &metrics::SearchMetrics,
    cfg: &config::HeurConfig,
) -> u64 {
    let share_pm = if id.is_lp_free() {
        cfg.roi.lp_free_fail_share_per_mille.get()
    } else {
        cfg.roi.lp_heavy_fail_share_per_mille.get()
    };
    let lp_ref = metrics_state.node_lp_raw().max(cfg.pace.lp_floor.get());

    u64::try_from(u128::from(lp_ref) * u128::from(share_pm) / PER_MILLE_SCALE)
        .unwrap_or(u64::MAX)
        .max(1)
}

const fn stage_usage(ledger: &HeuristicLedger, stage: ExecutionStage) -> (u64, u64) {
    match stage {
        ExecutionStage::Root => (ledger.counts.calls, ledger.work.total_work_raw),
        ExecutionStage::Tree => (ledger.counts.tree_calls, ledger.work.tree_work_raw),
    }
}

fn family_base_budget(
    id: HeuristicId,
    lp_context: u64,
    grain_raw: u64,
    cfg: &config::HeurConfig,
) -> u64 {
    let share_num = u64::from(cfg.submip.budget.share_per_mille.get());
    match id {
        HeuristicId::Rins
        | HeuristicId::Rens
        | HeuristicId::LocalBranching
        | HeuristicId::Proximity => {
            let scaled = u128::from(lp_context) * u128::from(share_num) / PER_MILLE_SCALE;
            u64::try_from(scaled)
                .unwrap_or(u64::MAX)
                .max(grain_raw)
                .min(grain_raw.saturating_mul(cfg.submip.budget.max_grains.get()))
        }
        HeuristicId::RootSprint | HeuristicId::Diving => {
            lp_context.saturating_mul(WALK_LP_MULT).clamp(
                grain_raw.saturating_mul(WALK_GRAIN_MIN_MULT),
                schedule::ROOT_WALK_WORK_CAP,
            )
        }
        HeuristicId::FeasibilityPump => lp_context
            .saturating_mul(WALK_LP_MULT)
            .saturating_add(grain_raw.saturating_mul(PUMP_GRAIN_ADD_MULT))
            .clamp(
                grain_raw.saturating_mul(PUMP_GRAIN_MIN_MULT),
                schedule::PUMP_WORK_CAP,
            ),
        HeuristicId::FeasibilityJump | HeuristicId::CutoffJump => grain_raw
            .saturating_mul(JUMP_GRAIN_MULT)
            .min(schedule::JUMP_BUDGET_CAP),
        HeuristicId::ShiftPropagate => grain_raw
            .saturating_mul(SHIFT_GRAIN_MULT)
            .min(schedule::SHIFT_PROP_BUDGET_CAP),
        HeuristicId::SetCover => grain_raw
            .saturating_mul(SET_COVER_GRAIN_MULT)
            .min(schedule::SET_COVER_BUDGET_CAP),
        _ => grain_raw.saturating_mul(DEFAULT_HEUR_GRAIN_MULT),
    }
}

const fn allowance_startup_base(id: HeuristicId, cfg: &config::HeurConfig) -> u64 {
    let floor = cfg.pace.lp_floor.get();
    match id {
        HeuristicId::Rounding | HeuristicId::Breakout | HeuristicId::CutoffJump => floor / 4,
        HeuristicId::Rins
        | HeuristicId::Rens
        | HeuristicId::LocalBranching
        | HeuristicId::Proximity => floor,
        _ => floor / 2,
    }
}

const fn base_cooldown(id: HeuristicId, cfg: &config::HeurConfig) -> u64 {
    match id {
        HeuristicId::Rounding | HeuristicId::Breakout => cfg.cooldowns.neighborhood.tail.get(),
        HeuristicId::ShiftPropagate | HeuristicId::RootSprint | HeuristicId::SetCover => {
            cfg.cooldowns.root_tree.rapid.get()
        }
        HeuristicId::FeasibilityJump => cfg.cooldowns.root_tree.first_point.get(),
        HeuristicId::CutoffJump => cfg.cooldowns.root_tree.lp_jump.get(),
        HeuristicId::Diving | HeuristicId::FeasibilityPump => cfg.cooldowns.root_tree.dive.get(),
        HeuristicId::Rins => cfg.cooldowns.neighborhood.rins.get(),
        HeuristicId::Rens => cfg.cooldowns.neighborhood.tree_rens.get(),
        HeuristicId::LocalBranching | HeuristicId::Proximity => {
            cfg.cooldowns.neighborhood.rins.get()
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_exact::number;

    use crate::config;
    use crate::metrics;
    use crate::primal::dive;
    use crate::schedule::heuristics;

    #[test]
    fn clock_frame_metering_records_exact_work_and_adapts_to_stall_and_lp_pressure() {
        let cfg = config::HeurConfig::default();
        let mut mgr = heuristics::HeuristicManager::new();
        let mut tel =
            metrics::SearchMetrics::new(clock::FamilyWeights::default(), cfg.pace.lp_floor.get());
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        // Metered execution records actual frame elapsed work rather than pre-run guesses.
        let (elapsed, outcome, val) = mgr.execute_metered(
            heuristics::HeuristicId::Diving,
            &mut clk,
            1_000,
            0,
            |frame| {
                frame.record(clock::CounterFamily::Polish, 42);
                (heuristics::HeuristicOutcome::NoProgress, 7_u32)
            },
        );
        assert_eq!(elapsed, 42);
        assert_eq!(outcome, heuristics::HeuristicOutcome::NoProgress);
        assert_eq!(val, 7);
        assert_eq!(
            mgr.ledger(heuristics::HeuristicId::Diving).total_work_raw(),
            42
        );
        assert_eq!(
            mgr.ledger(heuristics::HeuristicId::Diving)
                .consecutive_misses(),
            1
        );

        // Stall shrinks cooldown; high LP pressure shifts away from LP-heavy toward LP-free.
        let base_dive = mgr.effective_cooldown(
            heuristics::HeuristicId::Diving,
            &tel,
            heuristics::IncumbentPresence::Present,
            &cfg,
        );
        let mut d_press = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
        d_press.record_node_lp(20_000);
        d_press.record_heur_lp(metrics::Phase::TreeHeuristics, 80_000);
        tel.commit_barrier_epoch(
            [d_press],
            Some(number::Rational::from(5)),
            Some(number::Rational::from(10)),
        );
        // After improvement stall=0, high LP pressure increases Diving cooldown relative to base.
        let pressured_dive = mgr.effective_cooldown(
            heuristics::HeuristicId::Diving,
            &tel,
            heuristics::IncumbentPresence::Present,
            &cfg,
        );
        assert!(pressured_dive > base_dive);

        // Two stall epochs without improvement shrink cooldown.
        tel.commit_barrier_epoch([], None, None);
        tel.commit_barrier_epoch([], None, None);
        assert_eq!(tel.stall_epochs(), 2);
        let stalled_dive = mgr.effective_cooldown(
            heuristics::HeuristicId::Diving,
            &tel,
            heuristics::IncumbentPresence::Present,
            &cfg,
        );
        assert!(stalled_dive < pressured_dive);

        // Progress resets consecutive misses.
        mgr.record_progress(heuristics::ProgressSignal::IncumbentFound);
        assert_eq!(
            mgr.ledger(heuristics::HeuristicId::Diving)
                .consecutive_misses(),
            0
        );
    }

    #[test]
    fn dive_bandit_rotates_unseen_and_biases_winners() {
        let mut bandit = heuristics::DiveBanditLedger::new();
        assert_eq!(
            bandit.select(
                heuristics::RootPointStatus::Absent,
                0,
                heuristics::IncumbentPresence::Absent,
            ),
            dive::DiveStrategy::Fractional
        );
        bandit.record(
            dive::DiveStrategy::Fractional,
            500,
            heuristics::DiveOutcomeStatus::NoIncumbent,
        );
        assert_eq!(
            bandit.select(
                heuristics::RootPointStatus::Absent,
                0,
                heuristics::IncumbentPresence::Absent,
            ),
            dive::DiveStrategy::Coefficient
        );
        bandit.record(
            dive::DiveStrategy::Coefficient,
            500,
            heuristics::DiveOutcomeStatus::NoIncumbent,
        );
        assert_eq!(
            bandit.select(
                heuristics::RootPointStatus::Available,
                1,
                heuristics::IncumbentPresence::Absent,
            ),
            dive::DiveStrategy::VectorLength
        );
        bandit.record(
            dive::DiveStrategy::VectorLength,
            500,
            heuristics::DiveOutcomeStatus::NoIncumbent,
        );
        assert_eq!(
            bandit.select(
                heuristics::RootPointStatus::Available,
                1,
                heuristics::IncumbentPresence::Absent,
            ),
            dive::DiveStrategy::Linesearch
        );
        bandit.record(
            dive::DiveStrategy::Linesearch,
            500,
            heuristics::DiveOutcomeStatus::NoIncumbent,
        );
        assert_eq!(
            bandit.select(
                heuristics::RootPointStatus::Available,
                1,
                heuristics::IncumbentPresence::Absent,
            ),
            dive::DiveStrategy::Guided
        );
        bandit.record(
            dive::DiveStrategy::Guided,
            500,
            heuristics::DiveOutcomeStatus::NoIncumbent,
        );
        for _ in 0..3 {
            let core_pick = bandit.select(
                heuristics::RootPointStatus::Available,
                1,
                heuristics::IncumbentPresence::Absent,
            );
            assert!(matches!(
                core_pick,
                dive::DiveStrategy::Fractional
                    | dive::DiveStrategy::Coefficient
                    | dive::DiveStrategy::VectorLength
                    | dive::DiveStrategy::Linesearch
                    | dive::DiveStrategy::Guided
            ));
            bandit.record(core_pick, 500, heuristics::DiveOutcomeStatus::NoIncumbent);
        }
        assert_eq!(
            bandit.select(
                heuristics::RootPointStatus::Available,
                1,
                heuristics::IncumbentPresence::Absent,
            ),
            dive::DiveStrategy::BasisRoom
        );
        bandit.record(
            dive::DiveStrategy::BasisRoom,
            500,
            heuristics::DiveOutcomeStatus::NoIncumbent,
        );
        assert_eq!(
            bandit.select(
                heuristics::RootPointStatus::Available,
                1,
                heuristics::IncumbentPresence::Absent,
            ),
            dive::DiveStrategy::Conflict
        );
        bandit.record(
            dive::DiveStrategy::Conflict,
            500,
            heuristics::DiveOutcomeStatus::Improved,
        );
        assert_eq!(
            bandit.select(
                heuristics::RootPointStatus::Available,
                1,
                heuristics::IncumbentPresence::Absent,
            ),
            dive::DiveStrategy::Pseudocost
        );
        bandit.record(
            dive::DiveStrategy::Pseudocost,
            500,
            heuristics::DiveOutcomeStatus::NoIncumbent,
        );
        assert_eq!(
            bandit.select(
                heuristics::RootPointStatus::Available,
                1,
                heuristics::IncumbentPresence::Absent,
            ),
            dive::DiveStrategy::Conflict
        );
    }

    #[test]
    fn effective_cooldown_throttles_without_incumbent_under_lp_pressure_and_misses() {
        let cfg = config::HeurConfig::default();
        let mut mgr = heuristics::HeuristicManager::new();
        let mut tel =
            metrics::SearchMetrics::new(clock::FamilyWeights::default(), cfg.pace.lp_floor.get());
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        let base = mgr.effective_cooldown(
            heuristics::HeuristicId::Diving,
            &tel,
            heuristics::IncumbentPresence::Absent,
            &cfg,
        );

        let mut d_press = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
        d_press.record_node_lp(20_000);
        d_press.record_heur_lp(metrics::Phase::TreeHeuristics, 80_000);
        tel.commit_barrier_epoch([d_press], None, None);

        let pressured = mgr.effective_cooldown(
            heuristics::HeuristicId::Diving,
            &tel,
            heuristics::IncumbentPresence::Present,
            &cfg,
        );
        assert!(pressured > base);

        for _ in 0..4 {
            let _ = mgr.execute_metered(heuristics::HeuristicId::Diving, &mut clk, 1_000, 0, |f| {
                f.record(clock::CounterFamily::Engine, 5_000);
                (heuristics::HeuristicOutcome::NoProgress, ())
            });
        }
        let backed_off = mgr.effective_cooldown(
            heuristics::HeuristicId::Diving,
            &tel,
            heuristics::IncumbentPresence::Absent,
            &cfg,
        );
        assert!(backed_off > base);
    }

    #[test]
    fn root_misses_stay_isolated_from_tree_roi_and_dual_resets_respect_stage_gates() {
        let cfg = config::HeurConfig::default();
        let mut mgr = heuristics::HeuristicManager::new();
        let tel =
            metrics::SearchMetrics::new(clock::FamilyWeights::default(), cfg.pace.lp_floor.get());

        // Heavy root-stage exploration miss should not pollute in-tree ROI counters.
        let mut root_delta = heuristics::HeuristicDelta::new(clock::WorkerId::MAIN);
        if let Some(l) = root_delta
            .ledgers
            .get_mut(heuristics::HeuristicId::Diving.index())
        {
            l.record_in_stage(
                heuristics::ExecutionStage::Root,
                2_000_000,
                0,
                heuristics::HeuristicOutcome::NoProgress,
            );
        }
        mgr.merge_deltas([root_delta]);
        let diving = mgr.ledger(heuristics::HeuristicId::Diving);
        assert_eq!(diving.counts.calls, 1);
        assert_eq!(diving.counts.tree_calls, 0);
        assert_eq!(diving.counts.tree_consecutive_misses, 0);
        assert_eq!(diving.work.tree_failed_work_raw, 0);

        // With an incumbent present, the very first in-tree miss should not trigger heavy
        // ROI failed-cost escalation yet; repeating in-tree misses above fail budget should.
        let mut tree1 = heuristics::HeuristicDelta::new(clock::WorkerId::MAIN);
        if let Some(l) = tree1
            .ledgers
            .get_mut(heuristics::HeuristicId::Diving.index())
        {
            l.record_in_stage(
                heuristics::ExecutionStage::Tree,
                200_000,
                10_000,
                heuristics::HeuristicOutcome::NoProgress,
            );
        }
        mgr.merge_deltas([tree1]);
        let after_one = mgr.effective_cooldown(
            heuristics::HeuristicId::Diving,
            &tel,
            heuristics::IncumbentPresence::Present,
            &cfg,
        );
        assert!(after_one < 100_000);

        let mut tree2 = heuristics::HeuristicDelta::new(clock::WorkerId::MAIN);
        if let Some(l) = tree2
            .ledgers
            .get_mut(heuristics::HeuristicId::Diving.index())
        {
            l.record_in_stage(
                heuristics::ExecutionStage::Tree,
                200_000,
                20_000,
                heuristics::HeuristicOutcome::NoProgress,
            );
        }
        mgr.merge_deltas([tree2]);
        let after_two = mgr.effective_cooldown(
            heuristics::HeuristicId::Diving,
            &tel,
            heuristics::IncumbentPresence::Present,
            &cfg,
        );
        assert!(after_two > after_one);

        // DualBoundImproved must not reset Rens or ledgers with tree failed work > floor.
        let mut rens_delta = heuristics::HeuristicDelta::new(clock::WorkerId::MAIN);
        if let Some(l) = rens_delta
            .ledgers
            .get_mut(heuristics::HeuristicId::Rens.index())
        {
            l.record_in_stage(
                heuristics::ExecutionStage::Tree,
                10_000,
                10_000,
                heuristics::HeuristicOutcome::NoProgress,
            );
        }
        mgr.merge_deltas([rens_delta]);
        mgr.record_progress(heuristics::ProgressSignal::DualBoundImproved);
        assert_eq!(
            mgr.ledger(heuristics::HeuristicId::Rens)
                .counts
                .tree_consecutive_misses,
            1
        );
        assert_eq!(
            mgr.ledger(heuristics::HeuristicId::Diving)
                .counts
                .tree_consecutive_misses,
            2
        );
    }

    #[test]
    fn proportional_allowance_enforces_2x_failure_amortization_and_single_call_cap() {
        let cfg = config::HeurConfig::default();
        let mut mgr = heuristics::HeuristicManager::new();
        let mut tel =
            metrics::SearchMetrics::new(clock::FamilyWeights::default(), cfg.pace.lp_floor.get());
        let mut d0 = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
        d0.record_node_lp(30_000);
        tel.commit_barrier_epoch([d0], Some(number::Rational::from(100)), None);

        // Single-call cap on 30k LP with 8192 grain never exceeds max(4*8192, 30k/2) = 32_768.
        let cap0 = mgr.budget_cap(heuristics::HeuristicId::FeasibilityJump, &tel, 8_192, &cfg);
        assert!(cap0 <= 32_768);
        assert!(cap0 > 0);
        assert!(mgr.is_due(
            heuristics::HeuristicId::FeasibilityJump,
            &tel,
            heuristics::IncumbentPresence::Absent,
            &cfg,
        ));

        // After one expensive failed call (`spent = 25_000`), avail < 2 * avg_cost (50_000), so
        // failure amortization blocks immediate retry even if LP advances slightly.
        let mut d_fail = heuristics::HeuristicDelta::new(clock::WorkerId::MAIN);
        if let Some(l) = d_fail
            .ledgers
            .get_mut(heuristics::HeuristicId::FeasibilityJump.index())
        {
            l.record_in_stage(
                heuristics::ExecutionStage::Tree,
                25_000,
                30_000,
                heuristics::HeuristicOutcome::NoProgress,
            );
        }
        mgr.merge_deltas([d_fail]);
        let mut d_small_lp = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
        d_small_lp.record_node_lp(40_000);
        tel.commit_barrier_epoch([d_small_lp], None, None);
        assert!(!mgr.is_due(
            heuristics::HeuristicId::FeasibilityJump,
            &tel,
            heuristics::IncumbentPresence::Absent,
            &cfg,
        ));

        // Once substantial new LP work accrues (`+500_000` LP work), avail >= 2 * avg_cost restores eligibility.
        let mut d_big_lp = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
        d_big_lp.record_node_lp(500_000);
        tel.commit_barrier_epoch([d_big_lp], None, None);
        assert!(mgr.is_due(
            heuristics::HeuristicId::FeasibilityJump,
            &tel,
            heuristics::IncumbentPresence::Absent,
            &cfg,
        ));
    }

    #[test]
    fn merge_deltas_is_worker_order_independent_for_same_epoch_hits_and_misses() {
        let mut hit = heuristics::HeuristicDelta::new(clock::WorkerId::new(0));
        if let Some(l) = hit.ledgers.get_mut(heuristics::HeuristicId::Diving.index()) {
            l.record_in_stage(
                heuristics::ExecutionStage::Root,
                1_000,
                5_000,
                heuristics::HeuristicOutcome::ProducedCandidate,
            );
            l.record_in_stage(
                heuristics::ExecutionStage::Tree,
                1_000,
                5_000,
                heuristics::HeuristicOutcome::FoundIncumbent,
            );
        }
        let mut miss = heuristics::HeuristicDelta::new(clock::WorkerId::new(1));
        if let Some(l) = miss
            .ledgers
            .get_mut(heuristics::HeuristicId::Diving.index())
        {
            l.record_in_stage(
                heuristics::ExecutionStage::Root,
                1_000,
                5_000,
                heuristics::HeuristicOutcome::NoProgress,
            );
            l.record_in_stage(
                heuristics::ExecutionStage::Tree,
                1_000,
                5_000,
                heuristics::HeuristicOutcome::NoProgress,
            );
        }

        let mut mgr_a = heuristics::HeuristicManager::new();
        mgr_a.merge_deltas([hit, miss]);

        // Swap worker IDs so the miss arrives on worker 0 and the hit on worker 1.
        let mut hit_swapped = hit;
        hit_swapped.worker = clock::WorkerId::new(1);
        let mut miss_swapped = miss;
        miss_swapped.worker = clock::WorkerId::new(0);
        let mut mgr_b = heuristics::HeuristicManager::new();
        mgr_b.merge_deltas([miss_swapped, hit_swapped]);

        let la = mgr_a.ledger(heuristics::HeuristicId::Diving);
        let lb = mgr_b.ledger(heuristics::HeuristicId::Diving);
        assert_eq!(la.counts.consecutive_misses, 0);
        assert_eq!(lb.counts.consecutive_misses, 0);
        assert_eq!(la.counts.tree_consecutive_misses, 0);
        assert_eq!(lb.counts.tree_consecutive_misses, 0);
    }

    #[test]
    fn ledger_merge_from_is_order_independent_for_consecutive_misses() {
        let mut l1 = heuristics::HeuristicLedger::default();
        l1.counts.calls = 2;
        l1.counts.consecutive_misses = 3;
        l1.counts.tree_calls = 1;
        l1.counts.tree_consecutive_misses = 2;

        let mut l2 = heuristics::HeuristicLedger::default();
        l2.counts.calls = 1;
        l2.counts.consecutive_misses = 1;
        l2.counts.tree_calls = 3;
        l2.counts.tree_consecutive_misses = 5;

        let mut ab = heuristics::HeuristicLedger::default();
        ab.merge_from(&l1);
        ab.merge_from(&l2);

        let mut ba = heuristics::HeuristicLedger::default();
        ba.merge_from(&l2);
        ba.merge_from(&l1);

        assert_eq!(ab.counts.consecutive_misses, 3);
        assert_eq!(ba.counts.consecutive_misses, 3);
        assert_eq!(ab.counts.tree_consecutive_misses, 5);
        assert_eq!(ba.counts.tree_consecutive_misses, 5);
        assert_eq!(ab.counts.consecutive_misses, ba.counts.consecutive_misses);
        assert_eq!(
            ab.counts.tree_consecutive_misses,
            ba.counts.tree_consecutive_misses
        );
    }
}
