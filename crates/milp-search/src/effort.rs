//! Prefix-deterministic search effort allocation, adaptive strong branching, and work-driven
//! heuristic throttling.
//!
//! Strong-branching reliability scaling follows the hybrid pseudocost/strong-branching framework of
//! Achterberg (2007), while guaranteeing a minimum simplex pivot floor per unresolved probe side so
//! pseudocost tables observe reliable objective deltas rather than premature pivot cutoffs.
//! Heuristic intervals and exponential backoff follow work-counted cooldowns anchored purely to
//! cumulative LP ticks and search progress, ensuring strict prefix determinism under work limits.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin.

use std::num::NonZeroU32;

use milp_core::control::work;
use milp_core::model::ratio;

/// Parts-per-million scale denominator used for smooth integer throttling ratios.
const PPM_SCALE: u64 = 1_000_000;

/// Default minimum simplex pivots granted to each strong-branching probe side when active.
const DEFAULT_MIN_PROBE_PIVOTS: u32 = 32;

/// Default maximum simplex pivots granted when low observation yield triggers escalation.
const DEFAULT_MAX_PROBE_PIVOTS: u32 = 96;

/// Default minimum unresolved probe sides collected before pivot escalation triggers.
const DEFAULT_MIN_OBS_SAMPLES: u64 = 16;

/// Work units granted per scaled probe target in [`BranchDecision::node_probe_cap`].
const PROBE_WORK_QUANTUM: u64 = 1_024;

/// Maximum root LP credit included in the strong-branching share denominator so large root LPs
/// do not suppress strong-branching throttling during early tree exploration.
const MAX_ROOT_LP_CREDIT: u64 = 131_072;

/// Default depth at which smooth depth attenuation reaches `1/2`.
const DEFAULT_DEPTH_HALF_LIFE: u32 = 8;

/// Default LP tick floor in the strong-branching denominator before significant LP work occurs.
const DEFAULT_LP_FLOOR_TICKS: u64 = 16_384;

/// Default base two-sided probe count budgeted at full scale for a node.
const DEFAULT_BASE_NODE_PROBES: u32 = 16;

/// Default baseline budget for an early root primal sprint when no incumbent is held.
const DEFAULT_BASE_ROOT_SPRINT: u64 = 131_072;

/// Policy governing whether a search uses adaptive work-driven effort control or legacy thresholds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EffortMode {
    /// Legacy fixed depth/size/node-count thresholds.
    #[default]
    Legacy,
    /// Prefix-deterministic work-driven effort control (`Settings::default()`).
    Adaptive(EffortSpec),
}

/// Family of primal heuristic or search intervention managed by [`EffortController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HeuristicKind {
    /// Root relaxation rounding and repair (`FirstPoint`).
    FirstPoint,
    /// Full LP-guided tree dive.
    Dive,
    /// LP-free rapid shift-and-propagate dive.
    RapidDive,
    /// Local LP-neighborhood jump.
    LpJump,
    /// Relaxation-induced neighborhood search (RINS).
    Rins,
    /// Open-tree relaxation-enforced neighborhood search (RENS).
    TreeRens,
    /// Subtree completion pass at low remaining fractionality.
    Tail,
    /// Bounded tree restart from root.
    Restart,
}

/// Outcome reported after a strong-branching probe side completes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProbeOutcome {
    /// Probe side produced a valid LP solution or dual bound delta that feeds pseudocosts.
    Observed,
    /// Probe side ended unresolved before pseudocosts could observe a reliable delta.
    Unfinished,
    /// Probe side immediately proved infeasibility, cutoff, or fixed the domain.
    Closed,
}

/// Outcome reported after a heuristic invocation finishes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HeurOutcome {
    /// Heuristic discovered a strictly improving incumbent.
    FoundIncumbent,
    /// Heuristic tightened gap or internal target without finding a new incumbent.
    GapImproved,
    /// Heuristic produced no primal or gap progress.
    NoProgress,
}

/// Global search progress event that resets heuristic cooldown backoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgressSignal {
    /// A new incumbent improved the primal objective.
    Incumbent,
    /// Dual bound improved meaningfully.
    DualGap,
}

/// Cohesive configuration parameters for [`EffortController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct EffortSpec {
    /// Guaranteed minimum simplex pivots per strong-branching probe side when probing is enabled.
    pub min_probe_pivots: NonZeroU32,
    /// Upper simplex pivot limit used when unresolved probes fail to update pseudocosts.
    pub max_probe_pivots: NonZeroU32,
    /// Minimum unresolved probe sides required before observation-yield escalation engages.
    pub min_observation_samples: u64,
    /// Minimum acceptable ratio of observed sides to unresolved sides before raising probe pivots.
    pub observation_target: ratio::Ratio,
    /// Target ratio of strong-branching work to effective LP work before smooth throttling engages.
    pub sb_target_share: ratio::Ratio,
    /// Floor scaling factor applied when depth, strong-branching share, and reliability saturate.
    pub min_sb_scale: ratio::Ratio,
    /// Depth at which the smooth depth attenuation curve reaches one half.
    pub depth_half_life: NonZeroU32,
    /// Deterministic LP tick floor added to cumulative LP ticks for early-tree scaling.
    pub lp_floor: work::Units,
    /// Base number of two-sided strong-branching probes targeted per node at full scale.
    pub base_node_probes: NonZeroU32,
    /// Base LP-tick cooldown for [`HeuristicKind::FirstPoint`].
    pub first_point_cooldown: work::Units,
    /// Base LP-tick cooldown for [`HeuristicKind::Dive`].
    pub dive_cooldown: work::Units,
    /// Base LP-tick cooldown for [`HeuristicKind::RapidDive`].
    pub rapid_cooldown: work::Units,
    /// Base LP-tick cooldown for [`HeuristicKind::LpJump`].
    pub lp_jump_cooldown: work::Units,
    /// Base LP-tick cooldown for [`HeuristicKind::Rins`].
    pub rins_cooldown: work::Units,
    /// Base LP-tick cooldown for [`HeuristicKind::TreeRens`].
    pub tree_rens_cooldown: work::Units,
    /// Base LP-tick cooldown for [`HeuristicKind::Tail`].
    pub tail_cooldown: work::Units,
    /// Base LP-tick cooldown for [`HeuristicKind::Restart`].
    pub restart_cooldown: work::Units,
    /// Maximum base-2 exponent shift (`<= backoff_cap_shift`) for exponential miss backoff.
    pub backoff_cap_shift: u32,
    /// Floor work budget for the post-root-cut early primal sprint (`k * max(floor, root_lp)`).
    pub base_root_sprint: work::Units,
    /// Integer multiplier `k` scaling `max(base_root_sprint, root_lp_ticks)` for the root sprint.
    pub root_sprint_factor: NonZeroU32,
}

impl Default for EffortSpec {
    fn default() -> EffortSpec {
        let one = NonZeroU32::MIN;
        EffortSpec {
            min_probe_pivots: NonZeroU32::new(DEFAULT_MIN_PROBE_PIVOTS).unwrap_or(one),
            max_probe_pivots: NonZeroU32::new(DEFAULT_MAX_PROBE_PIVOTS).unwrap_or(one),
            min_observation_samples: DEFAULT_MIN_OBS_SAMPLES,
            observation_target: ratio::Ratio::new(3, 4).unwrap_or(ratio::Ratio::ZERO),
            sb_target_share: ratio::Ratio::new(1, 1).unwrap_or(ratio::Ratio::ZERO),
            min_sb_scale: ratio::Ratio::new(1, 4).unwrap_or(ratio::Ratio::ZERO),
            depth_half_life: NonZeroU32::new(DEFAULT_DEPTH_HALF_LIFE).unwrap_or(one),
            lp_floor: work::Units::new(DEFAULT_LP_FLOOR_TICKS),
            base_node_probes: NonZeroU32::new(DEFAULT_BASE_NODE_PROBES).unwrap_or(one),
            first_point_cooldown: work::Units::new(16_384),
            dive_cooldown: work::Units::new(8_192),
            rapid_cooldown: work::Units::new(32_768),
            lp_jump_cooldown: work::Units::new(32_768),
            rins_cooldown: work::Units::new(65_536),
            tree_rens_cooldown: work::Units::new(16_384),
            tail_cooldown: work::Units::new(8_192),
            restart_cooldown: work::Units::new(65_536),
            backoff_cap_shift: 5,
            base_root_sprint: work::Units::new(DEFAULT_BASE_ROOT_SPRINT),
            root_sprint_factor: NonZeroU32::new(1).unwrap_or(one),
        }
    }
}

impl EffortSpec {
    /// Returns the base LP-tick cooldown configured for `kind`.
    pub fn cooldown_for(&self, kind: HeuristicKind) -> work::Units {
        match kind {
            HeuristicKind::FirstPoint => self.first_point_cooldown,
            HeuristicKind::Dive => self.dive_cooldown,
            HeuristicKind::RapidDive => self.rapid_cooldown,
            HeuristicKind::LpJump => self.lp_jump_cooldown,
            HeuristicKind::Rins => self.rins_cooldown,
            HeuristicKind::TreeRens => self.tree_rens_cooldown,
            HeuristicKind::Tail => self.tail_cooldown,
            HeuristicKind::Restart => self.restart_cooldown,
        }
    }
}

/// Strictly cumulative work and search progress counters owned by [`EffortController`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct WorkLedger {
    /// Work units spent solving root LP relaxations.
    pub root_lp_ticks: work::Units,
    /// Work units spent solving branch-and-bound node LPs (excluding strong-branching probes).
    pub tree_lp_ticks: work::Units,
    /// Work units spent in cutting-plane separation and management.
    pub cut_ticks: work::Units,
    /// Work units spent in strong-branching probes.
    pub sb_ticks: work::Units,
    /// Work units spent inside primal heuristics.
    pub heur_ticks: work::Units,
    /// Total strong-branching probe sides executed.
    pub probed_sides: u64,
    /// Strong-branching probe sides that yielded a pseudocost observation.
    pub observed_sides: u64,
    /// Strong-branching probe sides closed immediately by infeasibility, cutoff, or fixing.
    pub instant_prunes_or_fixes: u64,
    /// Number of improving incumbents recorded during the search.
    pub incumbents_found: u64,
    /// Number of meaningful dual bound advances recorded during the search.
    pub dual_bound_updates: u64,
}

impl WorkLedger {
    /// Returns cumulative root plus tree LP ticks.
    pub fn lp_ticks(&self) -> work::Units {
        work::Units::new(
            self.root_lp_ticks
                .get()
                .saturating_add(self.tree_lp_ticks.get()),
        )
    }

    /// Returns total unresolved probe sides (`probed_sides - instant_prunes_or_fixes`).
    pub fn unresolved_sides(&self) -> u64 {
        self.probed_sides
            .saturating_sub(self.instant_prunes_or_fixes)
    }

    /// Returns observed pseudocost updates per million unresolved probe sides.
    pub fn observation_rate_ppm(&self) -> u64 {
        let unresolved = self.unresolved_sides();
        if unresolved == 0 {
            return PPM_SCALE;
        }
        let scaled = u128::from(self.observed_sides).saturating_mul(u128::from(PPM_SCALE))
            / u128::from(unresolved);

        u64::try_from(scaled).unwrap_or(PPM_SCALE).min(PPM_SCALE)
    }
}

/// Adaptive strong-branching parameters derived smoothly for a single search node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct BranchDecision {
    /// Effective reliability-branching lookahead failure threshold for this node (`0` disables SB).
    pub lookahead: u32,
    /// Smoothly throttled maximum candidates evaluated at this node (`0` disables SB).
    pub max_probes: u32,
    /// Guaranteed simplex pivot floor per probe side.
    pub min_probe_pivots: u32,
    /// Upper simplex pivot ceiling per probe side under observation-rate escalation.
    pub max_probe_pivots: u32,
    /// Simplex pivot limit assigned to each strong-branching probe side at this node.
    pub probe_pivots: u32,
    /// Smooth per-node strong-branching work cap covering whole candidate probes cleanly.
    pub node_probe_cap: work::Units,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct HeurEntry {
    last_lp_ticks: u64,
    runs: u64,
    hits: u64,
    consecutive_misses: u32,
    spent_ticks: u64,
}

/// Per-heuristic deterministic cooldown and exponential backoff ledger.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HeurLedger {
    first_point: HeurEntry,
    dive: HeurEntry,
    rapid_dive: HeurEntry,
    lp_jump: HeurEntry,
    rins: HeurEntry,
    tree_rens: HeurEntry,
    tail: HeurEntry,
    restart: HeurEntry,
}

impl HeurLedger {
    fn slot(&self, kind: HeuristicKind) -> &HeurEntry {
        match kind {
            HeuristicKind::FirstPoint => &self.first_point,
            HeuristicKind::Dive => &self.dive,
            HeuristicKind::RapidDive => &self.rapid_dive,
            HeuristicKind::LpJump => &self.lp_jump,
            HeuristicKind::Rins => &self.rins,
            HeuristicKind::TreeRens => &self.tree_rens,
            HeuristicKind::Tail => &self.tail,
            HeuristicKind::Restart => &self.restart,
        }
    }

    fn slot_mut(&mut self, kind: HeuristicKind) -> &mut HeurEntry {
        match kind {
            HeuristicKind::FirstPoint => &mut self.first_point,
            HeuristicKind::Dive => &mut self.dive,
            HeuristicKind::RapidDive => &mut self.rapid_dive,
            HeuristicKind::LpJump => &mut self.lp_jump,
            HeuristicKind::Rins => &mut self.rins,
            HeuristicKind::TreeRens => &mut self.tree_rens,
            HeuristicKind::Tail => &mut self.tail,
            HeuristicKind::Restart => &mut self.restart,
        }
    }

    /// Resets miss counters across all heuristics after meaningful primal or dual progress.
    pub fn reset_backoff(&mut self) {
        self.first_point.consecutive_misses = 0;
        self.dive.consecutive_misses = 0;
        self.rapid_dive.consecutive_misses = 0;
        self.lp_jump.consecutive_misses = 0;
        self.rins.consecutive_misses = 0;
        self.tree_rens.consecutive_misses = 0;
        self.tail.consecutive_misses = 0;
        self.restart.consecutive_misses = 0;
    }

    /// Returns recorded run count for `kind`.
    pub fn runs(&self, kind: HeuristicKind) -> u64 {
        self.slot(kind).runs
    }

    /// Returns recorded improving-incumbent hit count for `kind`.
    pub fn hits(&self, kind: HeuristicKind) -> u64 {
        self.slot(kind).hits
    }

    /// Returns cumulative work ticks spent by `kind`.
    pub fn spent(&self, kind: HeuristicKind) -> work::Units {
        work::Units::new(self.slot(kind).spent_ticks)
    }

    /// Returns consecutive misses currently lengthening `kind`'s cooldown.
    pub fn consecutive_misses(&self, kind: HeuristicKind) -> u32 {
        self.slot(kind).consecutive_misses
    }
}

/// Strictly prefix-deterministic search effort controller.
///
/// Reads only cumulative work recorded inside [`WorkLedger`] and search progress events, never
/// wall-clock time or remaining external budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct EffortController {
    mode: EffortMode,
    spec: EffortSpec,
    ledger: WorkLedger,
    heuristics: HeurLedger,
}

impl EffortController {
    /// Creates a new adaptive effort controller from `spec`.
    pub fn new(spec: EffortSpec) -> EffortController {
        EffortController {
            mode: EffortMode::Adaptive(spec),
            spec,
            ledger: WorkLedger::default(),
            heuristics: HeurLedger::default(),
        }
    }

    /// Creates an effort controller matching `mode`.
    pub fn from_mode(mode: EffortMode) -> EffortController {
        let spec = match mode {
            EffortMode::Legacy => EffortSpec::default(),
            EffortMode::Adaptive(spec) => spec,
        };

        EffortController {
            mode,
            spec,
            ledger: WorkLedger::default(),
            heuristics: HeurLedger::default(),
        }
    }

    /// Returns the active effort policy mode.
    pub fn mode(&self) -> EffortMode {
        self.mode
    }

    /// Returns the controller configuration.
    pub fn spec(&self) -> &EffortSpec {
        &self.spec
    }

    /// Returns the cumulative work and progress ledger.
    pub fn ledger(&self) -> &WorkLedger {
        &self.ledger
    }

    /// Returns the per-heuristic cooldown ledger.
    pub fn heuristics(&self) -> &HeurLedger {
        &self.heuristics
    }

    /// Records root LP simplex work.
    pub fn record_root_lp(&mut self, ticks: work::Units) {
        self.ledger.root_lp_ticks =
            work::Units::new(self.ledger.root_lp_ticks.get().saturating_add(ticks.get()));
    }

    /// Records branch-and-bound node LP simplex work.
    pub fn record_tree_lp(&mut self, ticks: work::Units) {
        self.ledger.tree_lp_ticks =
            work::Units::new(self.ledger.tree_lp_ticks.get().saturating_add(ticks.get()));
    }

    /// Records cutting-plane separation work.
    pub fn record_cuts(&mut self, ticks: work::Units) {
        self.ledger.cut_ticks =
            work::Units::new(self.ledger.cut_ticks.get().saturating_add(ticks.get()));
    }

    /// Records strong-branching simplex probe work.
    pub fn record_sb(&mut self, ticks: work::Units) {
        self.ledger.sb_ticks =
            work::Units::new(self.ledger.sb_ticks.get().saturating_add(ticks.get()));
    }

    /// Records the outcome of a single strong-branching probe side.
    pub fn record_probe_side(&mut self, outcome: ProbeOutcome) {
        self.ledger.probed_sides = self.ledger.probed_sides.saturating_add(1);
        match outcome {
            ProbeOutcome::Observed => {
                self.ledger.observed_sides = self.ledger.observed_sides.saturating_add(1);
            }
            ProbeOutcome::Unfinished => {}
            ProbeOutcome::Closed => {
                self.ledger.instant_prunes_or_fixes =
                    self.ledger.instant_prunes_or_fixes.saturating_add(1);
            }
        }
    }

    /// Records a heuristic execution, updating cumulative heuristic work and backoff state.
    pub fn record_heuristic_work(
        &mut self,
        kind: HeuristicKind,
        outcome: HeurOutcome,
        spent: work::Units,
    ) {
        let lp_now = self.ledger.lp_ticks().get();
        self.ledger.heur_ticks =
            work::Units::new(self.ledger.heur_ticks.get().saturating_add(spent.get()));
        let entry = self.heuristics.slot_mut(kind);
        entry.last_lp_ticks = lp_now;
        entry.runs = entry.runs.saturating_add(1);
        entry.spent_ticks = entry.spent_ticks.saturating_add(spent.get());

        match outcome {
            HeurOutcome::FoundIncumbent => {
                entry.hits = entry.hits.saturating_add(1);
                entry.consecutive_misses = 0;
                self.record_progress(ProgressSignal::Incumbent);
            }
            HeurOutcome::GapImproved => {
                entry.consecutive_misses = 0;
                self.record_progress(ProgressSignal::DualGap);
            }
            HeurOutcome::NoProgress => {
                entry.consecutive_misses = entry.consecutive_misses.saturating_add(1);
            }
        }
    }

    /// Records search progress and resets heuristic cooldown backoff.
    pub fn record_progress(&mut self, signal: ProgressSignal) {
        match signal {
            ProgressSignal::Incumbent => {
                self.ledger.incumbents_found = self.ledger.incumbents_found.saturating_add(1);
            }
            ProgressSignal::DualGap => {
                self.ledger.dual_bound_updates = self.ledger.dual_bound_updates.saturating_add(1);
            }
        }
        self.heuristics.reset_backoff();
    }

    /// Returns the effective LP work ticks used as the denominator for strong-branching share.
    pub fn effective_lp_ticks(&self) -> work::Units {
        let root_credit = (self.ledger.root_lp_ticks.get() / 4).min(MAX_ROOT_LP_CREDIT);
        work::Units::new(
            self.ledger
                .tree_lp_ticks
                .get()
                .saturating_add(root_credit)
                .saturating_add(self.spec.lp_floor.get()),
        )
    }

    /// Returns the current exponentially backed-off LP-tick cooldown required before rerunning
    /// `kind`.
    pub fn cooldown_for(&self, kind: HeuristicKind) -> work::Units {
        let base = self.spec.cooldown_for(kind).get();
        let entry = self.heuristics.slot(kind);
        let shift = entry.consecutive_misses.min(self.spec.backoff_cap_shift);
        let factor = 1_u64.checked_shl(shift).unwrap_or(u64::MAX);

        work::Units::new(base.saturating_mul(factor))
    }

    /// Returns elapsed LP ticks since `kind` last ran (or total LP ticks if it has not yet run).
    pub fn lp_ticks_since_last(&self, kind: HeuristicKind) -> work::Units {
        let entry = self.heuristics.slot(kind);
        let lp_now = self.ledger.lp_ticks().get();

        work::Units::new(lp_now.saturating_sub(entry.last_lp_ticks))
    }

    /// Returns whether `kind`'s work-driven cooldown has elapsed (`lp_ticks_since_last >= cooldown`).
    pub fn heuristic_due(&self, kind: HeuristicKind) -> bool {
        let base_cooldown = self.spec.cooldown_for(kind).get();
        let effective_cooldown = if kind != HeuristicKind::Restart
            && kind != HeuristicKind::TreeRens
            && self.ledger.incumbents_found > 0
            && self.ledger.heur_ticks.get().saturating_mul(2) > self.effective_lp_ticks().get()
        {
            self.cooldown_for(kind).get().saturating_mul(2)
        } else {
            self.cooldown_for(kind).get()
        };
        let entry = self.heuristics.slot(kind);
        if kind == HeuristicKind::Rins && self.ledger.tree_lp_ticks.get() < base_cooldown / 4 {
            return false;
        }
        if entry.runs == 0 && self.ledger.lp_ticks().get() >= base_cooldown / 4 {
            return true;
        }

        self.lp_ticks_since_last(kind).get() >= effective_cooldown
    }

    /// Returns the early root primal sprint work allowance `k * max(base_root_sprint, root_lp_ticks)`.
    pub fn root_sprint_budget(&self) -> work::Units {
        let base = self
            .spec
            .base_root_sprint
            .get()
            .max(self.ledger.root_lp_ticks.get());
        let scaled =
            u128::from(base).saturating_mul(u128::from(self.spec.root_sprint_factor.get()));

        work::Units::new(u64::try_from(scaled).unwrap_or(u64::MAX))
    }

    /// Computes smooth, observation-safe strong-branching controls for a node at `depth`.
    ///
    /// `reliable_fraction` measures pseudocost saturation over active integer candidates (`0/1` at
    /// start up to `1/1` when every candidate is reliable). Throttling reduces `lookahead`,
    /// `max_probes`, and `node_probe_cap` continuously while guaranteeing
    /// `probe_pivots >= min_probe_pivots` whenever probing is active.
    pub fn branch_decision(
        &self,
        depth: u32,
        reliable_fraction: ratio::Ratio,
        base_lookahead: u32,
        base_max_probes: u32,
        base_pivots: u32,
    ) -> BranchDecision {
        let min_pivots = self
            .spec
            .min_probe_pivots
            .get()
            .min(self.spec.max_probe_pivots.get());
        let max_pivots = self.spec.max_probe_pivots.get().max(min_pivots);
        if base_lookahead == 0 || base_max_probes == 0 || base_pivots == 0 {
            return BranchDecision {
                lookahead: 0,
                max_probes: 0,
                min_probe_pivots: min_pivots,
                max_probe_pivots: max_pivots,
                probe_pivots: 0,
                node_probe_cap: work::Units::new(0),
            };
        }

        let probe_pivots = self.compute_probe_pivots(base_pivots, min_pivots, max_pivots);
        let combined_ppm = self.combined_scale_ppm(depth, reliable_fraction);
        // Keep lookahead in a productive range as depth and share throttle max_probes/work caps.
        let lookahead_ppm = (combined_ppm.saturating_mul(3).saturating_add(PPM_SCALE)) / 4;
        let lookahead = scale_non_zero_u32(base_lookahead, lookahead_ppm);
        let max_probes = scale_non_zero_u32(base_max_probes, combined_ppm);
        let target_probes = u64::from(
            scale_non_zero_u32(self.spec.base_node_probes.get(), combined_ppm).min(max_probes),
        );
        let depth_bonus = if depth == 0 { 2_u64 } else { 1_u64 };
        let scaled_work = target_probes
            .max(1)
            .saturating_mul(PROBE_WORK_QUANTUM)
            .saturating_mul(depth_bonus);
        let floor_work = u64::from(probe_pivots).saturating_mul(32);
        let node_probe_cap = work::Units::new(scaled_work.max(floor_work));

        BranchDecision {
            lookahead,
            max_probes,
            min_probe_pivots: min_pivots,
            max_probe_pivots: max_pivots,
            probe_pivots,
            node_probe_cap,
        }
    }

    fn compute_probe_pivots(&self, base_pivots: u32, min_pivots: u32, max_pivots: u32) -> u32 {
        let base = base_pivots.clamp(min_pivots, max_pivots);
        let unresolved = self.ledger.unresolved_sides();
        if unresolved < self.spec.min_observation_samples {
            return base;
        }

        let target_ppm = ratio_to_ppm(self.spec.observation_target).clamp(1, PPM_SCALE);
        let obs_ppm = self.ledger.observation_rate_ppm();
        if obs_ppm >= target_ppm {
            return base;
        }

        // Smoothly escalate pivots from `base` toward `max_pivots` as observation rate drops
        // below target so unresolved probes start completing and feeding pseudocosts.
        let deficit_ppm = target_ppm.saturating_sub(obs_ppm);
        let span = u128::from(max_pivots.saturating_sub(base));
        let extra = span.saturating_mul(u128::from(deficit_ppm)) / u128::from(target_ppm);
        let raised = base.saturating_add(u32::try_from(extra).unwrap_or(u32::MAX));

        raised.clamp(min_pivots, max_pivots)
    }

    fn combined_scale_ppm(&self, depth: u32, reliable_fraction: ratio::Ratio) -> u64 {
        let floor_ppm = ratio_to_ppm(self.spec.min_sb_scale).clamp(1, PPM_SCALE);
        let half = u64::from(self.spec.depth_half_life.get());
        let depth_denom = half.saturating_add(u64::from(depth));
        let depth_ppm = PPM_SCALE.saturating_mul(half) / depth_denom.max(1);

        let effective_lp = self.effective_lp_ticks().get().max(1);
        let target_sb_ppm = ratio_to_ppm(self.spec.sb_target_share).clamp(1, PPM_SCALE);
        let actual_sb_ppm = u128::from(self.ledger.sb_ticks.get())
            .saturating_mul(u128::from(PPM_SCALE))
            / u128::from(effective_lp);
        let actual_sb_ppm = u64::try_from(actual_sb_ppm).unwrap_or(u64::MAX);
        let share_ppm = if actual_sb_ppm <= target_sb_ppm {
            PPM_SCALE
        } else {
            (PPM_SCALE.saturating_mul(target_sb_ppm) / actual_sb_ppm).max(floor_ppm)
        };

        let rel_ppm = ratio_to_ppm(reliable_fraction).min(PPM_SCALE);
        // Retain at least 25% of baseline factor even at full pseudocost saturation so novel
        // integer candidates created deep in search can still calibrate smoothly.
        let rel_factor_ppm = PPM_SCALE.saturating_sub(rel_ppm.saturating_mul(3) / 4);

        let product = u128::from(depth_ppm)
            .saturating_mul(u128::from(share_ppm))
            .saturating_mul(u128::from(rel_factor_ppm))
            / (u128::from(PPM_SCALE) * u128::from(PPM_SCALE));
        let scaled = u64::try_from(product).unwrap_or(PPM_SCALE);

        scaled.clamp(floor_ppm, PPM_SCALE)
    }
}

fn ratio_to_ppm(r: ratio::Ratio) -> u64 {
    let scaled = u128::from(r.numerator()).saturating_mul(u128::from(PPM_SCALE))
        / u128::from(r.denominator().get());

    u64::try_from(scaled).unwrap_or(u64::MAX)
}

fn scale_non_zero_u32(base: u32, factor_ppm: u64) -> u32 {
    if base == 0 {
        return 0;
    }
    let scaled = (u128::from(base)
        .saturating_mul(u128::from(factor_ppm))
        .saturating_add(u128::from(PPM_SCALE / 2)))
        / u128::from(PPM_SCALE);

    u32::try_from(scaled).unwrap_or(u32::MAX).max(1)
}

#[cfg(test)]
mod tests {
    use milp_core::control::work;
    use milp_core::model::ratio;

    use crate::effort::{
        EffortController, EffortSpec, HeurOutcome, HeuristicKind, ProbeOutcome, ProgressSignal,
    };

    #[test]
    fn observation_rate_drop_escalates_probe_pivots_above_floor() {
        let mut ctrl = EffortController::new(EffortSpec::default());
        let zero = ratio::Ratio::ZERO;
        let baseline = ctrl.branch_decision(0, zero, 4, 256, 48);
        assert!(baseline.probe_pivots >= baseline.min_probe_pivots);
        assert_eq!(baseline.probe_pivots, 48);

        // Enough unresolved unfinished probe sides drop observation rate to 0%.
        for _ in 0..20 {
            ctrl.record_probe_side(ProbeOutcome::Unfinished);
        }
        let escalated = ctrl.branch_decision(0, zero, 4, 256, 48);
        assert!(escalated.probe_pivots > baseline.probe_pivots);
        assert!(escalated.probe_pivots <= escalated.max_probe_pivots);
        assert!(escalated.probe_pivots >= escalated.min_probe_pivots);
    }

    #[test]
    fn throttling_is_monotonically_smooth_and_never_starves_pivots() {
        let mut ctrl = EffortController::new(EffortSpec::default());
        ctrl.record_root_lp(work::Units::new(100_000));
        let half_rel = ratio::Ratio::new(1, 2).unwrap();

        let low_sb = ctrl.branch_decision(2, half_rel, 8, 512, 64);
        ctrl.record_sb(work::Units::new(80_000));
        let high_sb = ctrl.branch_decision(2, half_rel, 8, 512, 64);
        ctrl.record_sb(work::Units::new(200_000));
        let very_high_sb = ctrl.branch_decision(2, half_rel, 8, 512, 64);

        assert!(low_sb.max_probes >= high_sb.max_probes);
        assert!(high_sb.max_probes >= very_high_sb.max_probes);
        assert!(low_sb.lookahead >= high_sb.lookahead);
        assert!(high_sb.lookahead >= very_high_sb.lookahead);
        assert!(very_high_sb.lookahead >= 1);
        assert!(very_high_sb.max_probes >= 1);
        assert_eq!(low_sb.probe_pivots, 64);
        assert_eq!(very_high_sb.probe_pivots, 64);
    }

    #[test]
    fn zero_base_lookahead_or_probes_disables_strong_branching() {
        let ctrl = EffortController::new(EffortSpec::default());
        let off = ctrl.branch_decision(0, ratio::Ratio::ZERO, 0, 256, 64);
        assert_eq!(off.lookahead, 0);
        assert_eq!(off.max_probes, 0);
        assert_eq!(off.probe_pivots, 0);
        assert_eq!(off.node_probe_cap, work::Units::new(0));
    }

    #[test]
    fn heuristic_cooldown_backs_off_exponentially_and_resets_on_progress() {
        let mut ctrl = EffortController::new(EffortSpec::default());
        let base = ctrl.spec().dive_cooldown.get();

        // Advance LP ticks to initial due threshold.
        ctrl.record_tree_lp(work::Units::new(base));
        assert!(ctrl.heuristic_due(HeuristicKind::Dive));

        ctrl.record_heuristic_work(
            HeuristicKind::Dive,
            HeurOutcome::NoProgress,
            work::Units::new(100),
        );
        assert_eq!(ctrl.cooldown_for(HeuristicKind::Dive).get(), base * 2);
        assert!(!ctrl.heuristic_due(HeuristicKind::Dive));

        ctrl.record_tree_lp(work::Units::new(base * 2));
        assert!(ctrl.heuristic_due(HeuristicKind::Dive));
        ctrl.record_heuristic_work(
            HeuristicKind::Dive,
            HeurOutcome::NoProgress,
            work::Units::new(100),
        );
        assert_eq!(ctrl.cooldown_for(HeuristicKind::Dive).get(), base * 4);

        // An incumbent progress signal resets backoff immediately to base cooldown.
        ctrl.record_progress(ProgressSignal::Incumbent);
        assert_eq!(ctrl.heuristics().consecutive_misses(HeuristicKind::Dive), 0);
        assert_eq!(ctrl.cooldown_for(HeuristicKind::Dive).get(), base);
    }

    #[test]
    fn root_sprint_budget_tracks_max_of_floor_and_root_lp() {
        let mut ctrl = EffortController::new(EffortSpec::default());
        let factor = u64::from(ctrl.spec().root_sprint_factor.get());
        let small = ctrl.root_sprint_budget();
        assert_eq!(small.get(), ctrl.spec().base_root_sprint.get() * factor);

        ctrl.record_root_lp(work::Units::new(1_000_000));
        let large = ctrl.root_sprint_budget();
        assert_eq!(large.get(), 1_000_000 * factor);
    }
}
