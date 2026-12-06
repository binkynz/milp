//! Unified deterministic heuristic portfolio manager with RAII [`clock::ClockFrame`]
//! metering, smoothed success priors, stall-epoch boosts, and LP-pressure shifting.
//!
//! Replaces split heuristic/effort controllers with a single [`HeuristicManager`] that prices
//! every heuristic execution directly from elapsed [`clock::ClockFrame`] work and adapts
//! triggers deterministically from [`telemetry::SearchTelemetry`] without ever inspecting wall
//! clocks or remaining root budgets.
//!
//! # References
//!
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use milp_core::clock;

use crate::config;
use crate::telemetry;

const PPM_SCALE: u64 = 1_000_000;
const DEFAULT_LEDGER: HeuristicLedger = HeuristicLedger::with_prior(1, 2);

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
}

impl HeuristicId {
    /// Total number of managed heuristic families.
    pub const COUNT: usize = 12;

    /// All twelve managed heuristic families in canonical dense-array order.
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
        }
    }

    /// Resolves a dense index back into a [`HeuristicId`].
    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Rounding),
            1 => Some(Self::ShiftPropagate),
            2 => Some(Self::FeasibilityJump),
            3 => Some(Self::CutoffJump),
            4 => Some(Self::Breakout),
            5 => Some(Self::Diving),
            6 => Some(Self::RootSprint),
            7 => Some(Self::FeasibilityPump),
            8 => Some(Self::Rins),
            9 => Some(Self::Rens),
            10 => Some(Self::LocalBranching),
            11 => Some(Self::Proximity),
            _ => None,
        }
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
        }
    }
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

/// Signal resetting heuristic miss backoff across the manager.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgressSignal {
    /// A strictly better primal incumbent was accepted.
    IncumbentFound,
    /// The proven global dual bound strictly improved.
    DualBoundImproved,
}

/// Per-heuristic execution ledger with Laplace-smoothed prior tracking.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeuristicLedger {
    /// Total metered invocations.
    pub calls: u64,
    /// Total invocations that improved the incumbent.
    pub successes: u64,
    /// Total cumulative deterministic work units spent.
    pub total_work_raw: u64,
    /// Cumulative work units spent on zero-progress calls.
    pub failed_work_raw: u64,
    /// Consecutive calls yielding [`HeuristicOutcome::NoProgress`].
    pub consecutive_misses: u32,
    /// Node/LP work checkpoint at last execution.
    pub last_lp_raw: u64,
    /// Initial smoothed prior numerator (`prior_num / prior_den`, Laplace `1 / 2` default).
    pub prior_num: u64,
    /// Initial smoothed prior denominator.
    pub prior_den: u64,
}

impl HeuristicLedger {
    /// Creates a ledger entry seeded with smoothed prior `(prior_num, prior_den)`.
    #[must_use]
    pub const fn with_prior(prior_num: u64, prior_den: u64) -> Self {
        Self {
            calls: 0,
            successes: 0,
            total_work_raw: 0,
            failed_work_raw: 0,
            consecutive_misses: 0,
            last_lp_raw: 0,
            prior_num,
            prior_den: if prior_den == 0 { 1 } else { prior_den },
        }
    }

    /// Returns the smoothed success rate in PPM (`0..=1_000_000`) combining prior and observed
    /// calls.
    #[must_use]
    pub fn smoothed_rate_ppm(&self) -> u64 {
        let num = self.successes.saturating_add(self.prior_num);
        let den = self.calls.saturating_add(self.prior_den).max(1);
        let scaled = u128::from(num)
            .saturating_mul(u128::from(PPM_SCALE))
            .checked_div(u128::from(den))
            .unwrap_or(0)
            .min(u128::from(PPM_SCALE));

        u64::try_from(scaled).unwrap_or(PPM_SCALE)
    }

    /// Records the exact [`clock::ClockFrame`]-elapsed work and outcome for one invocation.
    pub fn record(&mut self, elapsed_raw: u64, lp_raw_at_call: u64, outcome: HeuristicOutcome) {
        self.calls = self.calls.saturating_add(1);
        self.total_work_raw = self.total_work_raw.saturating_add(elapsed_raw);
        self.last_lp_raw = lp_raw_at_call;
        match outcome {
            HeuristicOutcome::FoundIncumbent => {
                self.successes = self.successes.saturating_add(1);
                self.consecutive_misses = 0;
            }
            HeuristicOutcome::ProducedCandidate => {
                self.consecutive_misses = 0;
            }
            HeuristicOutcome::NoProgress => {
                self.failed_work_raw = self.failed_work_raw.saturating_add(elapsed_raw);
                self.consecutive_misses = self.consecutive_misses.saturating_add(1);
            }
        }
    }

    /// Merges another worker's ledger delta deterministically.
    pub fn merge_from(&mut self, other: &Self) {
        self.calls = self.calls.saturating_add(other.calls);
        self.successes = self.successes.saturating_add(other.successes);
        self.total_work_raw = self.total_work_raw.saturating_add(other.total_work_raw);
        self.failed_work_raw = self.failed_work_raw.saturating_add(other.failed_work_raw);
        self.last_lp_raw = self.last_lp_raw.max(other.last_lp_raw);
        if other.calls > 0 {
            if other.consecutive_misses == 0 {
                self.consecutive_misses = 0;
            } else {
                self.consecutive_misses = self
                    .consecutive_misses
                    .saturating_add(other.consecutive_misses);
            }
        }
    }
}

/// Worker-local heuristic telemetry delta merged deterministically at epoch barriers.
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
        telemetry: &telemetry::SearchTelemetry,
        has_incumbent: bool,
        cfg: &config::HeurConfig,
    ) -> u64 {
        let base = base_cooldown(id, cfg);
        let ledger = self.ledger(id);
        let shift = ledger.consecutive_misses.min(cfg.backoff_cap_shift);
        let mut cooldown = base.checked_shl(shift).unwrap_or(u64::MAX);

        // Stall boost: shrink cooldowns smoothly up to 4x as stall_epochs grows.
        let stall = telemetry.stall_epochs().min(12);
        if stall > 0 {
            let denom = 100_u64.saturating_add(stall.saturating_mul(25));
            cooldown = (cooldown.saturating_mul(100) / denom).max(base / 4).max(1);
        }

        // LP-pressure shift: throttle LP-heavy heuristics when heuristic LP share rises,
        // while keeping LP-free heuristics agile.
        let pressure = telemetry.lp_pressure_ppm();
        if !id.is_lp_free() && has_incumbent && pressure > 350_000 {
            let num =
                u128::from(cooldown).saturating_mul(u128::from(PPM_SCALE.saturating_add(pressure)));
            cooldown = u64::try_from(num / u128::from(PPM_SCALE)).unwrap_or(u64::MAX);
        } else if id.is_lp_free() && pressure > 500_000 {
            cooldown = (cooldown.saturating_mul(3) / 4).max(1);
        }

        // Failed-cost proportional cooldown: never let repeated failed calls consume
        // multiple times the node LP budget since the last miss, while keeping early no-incumbent
        // tree diving active instead of locking out after root misses.
        if ledger.calls > 0
            && ledger.successes == 0
            && ledger.failed_work_raw > 0
            && (has_incumbent || id != HeuristicId::Diving || telemetry.nodes_processed() >= 256)
        {
            let avg_fail = ledger.failed_work_raw / ledger.calls;
            let mult = 1_u64 << ledger.consecutive_misses.min(4);
            cooldown = cooldown.max(avg_fail.saturating_mul(mult).min(16_000_000));
        }

        cooldown
    }

    /// Returns `true` when `id` is eligible to run given current `telemetry` and configuration.
    #[must_use]
    pub fn is_due(
        &self,
        id: HeuristicId,
        telemetry: &telemetry::SearchTelemetry,
        has_incumbent: bool,
        cfg: &config::HeurConfig,
    ) -> bool {
        let base = base_cooldown(id, cfg);
        let ledger = self.ledger(id);
        let lp_raw = telemetry.node_lp_raw();

        if id == HeuristicId::Rins && (!has_incumbent || lp_raw < base / 4) {
            return false;
        }
        if id == HeuristicId::CutoffJump && !has_incumbent {
            return false;
        }
        if id == HeuristicId::Rens && has_incumbent {
            return false;
        }
        if ledger.calls == 0 {
            return id == HeuristicId::Rens || lp_raw >= base / 4 || telemetry.stall_epochs() > 0;
        }

        let cooldown = self.effective_cooldown(id, telemetry, has_incumbent, cfg);
        lp_raw.saturating_sub(ledger.last_lp_raw) >= cooldown
    }

    /// Computes a deterministic work-unit budget cap for `id` using its smoothed prior, base
    /// allowance, and `grain`.
    #[must_use]
    pub fn budget_cap(
        &self,
        id: HeuristicId,
        telemetry: &telemetry::SearchTelemetry,
        grain_raw: u64,
        cfg: &config::HeurConfig,
    ) -> u64 {
        let ledger = self.ledger(id);
        let rate_ppm = ledger.smoothed_rate_ppm();
        let lp_context = telemetry.node_lp_raw().saturating_add(cfg.lp_floor);
        let share_num = u64::from(cfg.submip_share_per_mille.get());
        let base = match id {
            HeuristicId::Rins
            | HeuristicId::Rens
            | HeuristicId::LocalBranching
            | HeuristicId::Proximity => {
                let scaled = u128::from(lp_context) * u128::from(share_num) / 1_000_u128;
                u64::try_from(scaled)
                    .unwrap_or(u64::MAX)
                    .max(grain_raw)
                    .min(grain_raw.saturating_mul(cfg.submip_max_grains))
            }
            HeuristicId::RootSprint | HeuristicId::Diving => lp_context
                .saturating_mul(2)
                .clamp(grain_raw.saturating_mul(16), 2_097_152),
            HeuristicId::FeasibilityPump => lp_context
                .saturating_mul(2)
                .saturating_add(grain_raw.saturating_mul(8))
                .clamp(grain_raw.saturating_mul(16), 4_194_304),
            HeuristicId::FeasibilityJump | HeuristicId::CutoffJump => {
                grain_raw.saturating_mul(128).min(1_048_576)
            }
            HeuristicId::ShiftPropagate => grain_raw.saturating_mul(32).min(262_144),
            _ => grain_raw.saturating_mul(4),
        };
        let boosted = u128::from(base)
            .saturating_mul(u128::from(PPM_SCALE.saturating_add(rate_ppm)))
            / u128::from(PPM_SCALE);
        let shift = ledger.consecutive_misses.saturating_sub(1).min(3);

        (u64::try_from(boosted).unwrap_or(u64::MAX) >> shift).max(grain_raw.min(4_096))
    }

    /// Executes `run` inside an RAII [`clock::ClockFrame`] capped at `budget_cap`, recording the
    /// exact elapsed deterministic work and resulting [`HeuristicOutcome`] into `self`.
    pub fn execute_metered<R>(
        &mut self,
        id: HeuristicId,
        clock: &mut clock::WorkClock,
        budget_cap: u64,
        lp_raw_at_call: u64,
        run: impl FnOnce(&mut clock::ClockFrame<'_>) -> (HeuristicOutcome, R),
    ) -> (u64, HeuristicOutcome, R) {
        let mut frame = clock.push_frame(budget_cap);
        let (outcome, result) = run(&mut frame);
        let elapsed = frame.finish();
        if let Some(ledger) = self.ledgers.get_mut(id.index()) {
            ledger.record(elapsed, lp_raw_at_call, outcome);
        }

        (elapsed, outcome, result)
    }

    /// Resets miss backoff across all heuristics when global primal or dual progress occurs.
    pub fn record_progress(&mut self, signal: ProgressSignal) {
        match signal {
            ProgressSignal::IncumbentFound => {
                for ledger in &mut self.ledgers {
                    ledger.consecutive_misses = 0;
                }
            }
            ProgressSignal::DualBoundImproved => {
                for ledger in &mut self.ledgers {
                    if ledger.successes > 0 || ledger.failed_work_raw <= 100_000 {
                        ledger.consecutive_misses = 0;
                    }
                }
            }
        }
    }

    /// Merges worker [`HeuristicDelta`] payloads in canonical [`clock::WorkerId`] order.
    pub fn merge_deltas(&mut self, deltas: impl IntoIterator<Item = HeuristicDelta>) {
        let mut sorted: Vec<HeuristicDelta> = deltas.into_iter().collect();
        sorted.sort_by_key(|d| d.worker);

        for delta in sorted {
            for (dst, src) in self.ledgers.iter_mut().zip(delta.ledgers.iter()) {
                dst.merge_from(src);
            }
        }
    }
}

const fn base_cooldown(id: HeuristicId, cfg: &config::HeurConfig) -> u64 {
    match id {
        HeuristicId::Rounding | HeuristicId::Breakout => cfg.tail_cooldown,
        HeuristicId::ShiftPropagate | HeuristicId::RootSprint => cfg.rapid_cooldown,
        HeuristicId::FeasibilityJump => cfg.first_point_cooldown,
        HeuristicId::CutoffJump => cfg.lp_jump_cooldown,
        HeuristicId::Diving | HeuristicId::FeasibilityPump => cfg.dive_cooldown,
        HeuristicId::Rins => cfg.rins_cooldown,
        HeuristicId::Rens => cfg.tree_rens_cooldown,
        HeuristicId::LocalBranching | HeuristicId::Proximity => cfg.rins_cooldown,
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_exact::number;

    use crate::config;
    use crate::heur::manager;
    use crate::telemetry;

    #[test]
    fn clock_frame_metering_records_exact_work_and_adapts_to_stall_and_lp_pressure() {
        let cfg = config::HeurConfig::default();
        let mut mgr = manager::HeuristicManager::new();
        let mut tel =
            telemetry::SearchTelemetry::new(clock::FamilyWeights::default(), cfg.lp_floor);
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        // Metered execution records actual frame elapsed work rather than pre-run guesses.
        let (elapsed, outcome, val) =
            mgr.execute_metered(manager::HeuristicId::Diving, &mut clk, 1_000, 0, |frame| {
                frame.record(clock::CounterFamily::Polish, 42);
                (manager::HeuristicOutcome::NoProgress, 7_u32)
            });
        assert_eq!(elapsed, 42);
        assert_eq!(outcome, manager::HeuristicOutcome::NoProgress);
        assert_eq!(val, 7);
        assert_eq!(mgr.ledger(manager::HeuristicId::Diving).total_work_raw, 42);
        assert_eq!(
            mgr.ledger(manager::HeuristicId::Diving).consecutive_misses,
            1
        );

        // Stall shrinks cooldown; high LP pressure shifts away from LP-heavy toward LP-free.
        let base_dive = mgr.effective_cooldown(manager::HeuristicId::Diving, &tel, true, &cfg);
        let mut d_press = telemetry::TelemetryDelta::new(clock::WorkerId::MAIN);
        d_press.record_node_lp(20_000);
        d_press.record_heur_lp(telemetry::Phase::TreeHeuristics, 80_000);
        tel.commit_barrier_epoch(
            [d_press],
            Some(number::Rational::from(5)),
            Some(number::Rational::from(10)),
        );
        // After improvement stall=0, high LP pressure increases Diving cooldown relative to base.
        let pressured_dive = mgr.effective_cooldown(manager::HeuristicId::Diving, &tel, true, &cfg);
        assert!(pressured_dive > base_dive);

        // Two stall epochs without improvement shrink cooldown.
        tel.commit_barrier_epoch([], None, None);
        tel.commit_barrier_epoch([], None, None);
        assert_eq!(tel.stall_epochs(), 2);
        let stalled_dive = mgr.effective_cooldown(manager::HeuristicId::Diving, &tel, true, &cfg);
        assert!(stalled_dive < pressured_dive);

        // Progress resets consecutive misses.
        mgr.record_progress(manager::ProgressSignal::IncumbentFound);
        assert_eq!(
            mgr.ledger(manager::HeuristicId::Diving).consecutive_misses,
            0
        );
    }
}
