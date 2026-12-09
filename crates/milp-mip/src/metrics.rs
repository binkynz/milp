//! Deterministic per-phase and per-worker search metrics, exact bound gaps, and canonical
//! epoch-barrier delta merging.
//!
//! Splits LP relaxation effort between node search (`node_raw`) and primal heuristics
//! (`heur_raw`), attributes deterministic [`clock::WorkClock`] work across eleven solver
//! [`Phase`] buckets, tracks exact rational dual/primal bounds alongside parts-per-million
//! optimality gap and root-gap closure metrics, and merges worker [`MetricsDelta`] payloads in
//! canonical [`clock::WorkerId`] order so multi-worker barriers remain strictly prefix-deterministic.
//!
//! # References
//!
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _};

use milp_core::clock;
use milp_exact::number;

/// Parts-per-million scale factor (`1_000_000` = `100%`).
pub const PPM_SCALE: u64 = 1_000_000;

/// Eleven deterministic solver execution phases tracked by [`SearchMetrics`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Phase {
    /// Initial presolve reductions, probing, and structural analysis.
    Presolve,
    /// Root relaxation LP solving and held-row switching.
    RootLp,
    /// Root cutting-plane separation, selection, and bound fixing.
    RootCuts,
    /// Root-stage primal heuristics, root sprint, and feasibility pump.
    RootHeuristics,
    /// Search-tree node LP relaxation solves and basis restoration.
    NodeLp,
    /// Strong-branching probe solves and pseudocost scoring.
    StrongBranching,
    /// Tree-node cutting-plane separation and pool maintenance.
    TreeCuts,
    /// Domain propagation, 1-UIP conflict analysis, and watched-literal sweeps.
    PropagationConflict,
    /// Tree-stage LP-free and LP-guided diving / repair heuristics.
    TreeHeuristics,
    /// Bounded inline large-neighborhood search sub-MIP solves.
    SubMip,
    /// Search-tree restarts and lexicographic objective level transitions.
    RestartLexHandoff,
}

impl Phase {
    /// Total number of execution phases.
    pub const COUNT: usize = 11;

    /// All eleven phases in canonical dense-array order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Presolve,
        Self::RootLp,
        Self::RootCuts,
        Self::RootHeuristics,
        Self::NodeLp,
        Self::StrongBranching,
        Self::TreeCuts,
        Self::PropagationConflict,
        Self::TreeHeuristics,
        Self::SubMip,
        Self::RestartLexHandoff,
    ];

    /// Returns the dense zero-based array index (`0..Phase::COUNT`).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Presolve => 0,
            Self::RootLp => 1,
            Self::RootCuts => 2,
            Self::RootHeuristics => 3,
            Self::NodeLp => 4,
            Self::StrongBranching => 5,
            Self::TreeCuts => 6,
            Self::PropagationConflict => 7,
            Self::TreeHeuristics => 8,
            Self::SubMip => 9,
            Self::RestartLexHandoff => 10,
        }
    }

    /// Resolves a dense index back into a [`Phase`], or `None` if out of range.
    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Presolve),
            1 => Some(Self::RootLp),
            2 => Some(Self::RootCuts),
            3 => Some(Self::RootHeuristics),
            4 => Some(Self::NodeLp),
            5 => Some(Self::StrongBranching),
            6 => Some(Self::TreeCuts),
            7 => Some(Self::PropagationConflict),
            8 => Some(Self::TreeHeuristics),
            9 => Some(Self::SubMip),
            10 => Some(Self::RestartLexHandoff),
            _ => None,
        }
    }

    /// Returns the canonical lowercase label for this phase.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Presolve => "presolve",
            Self::RootLp => "root_lp",
            Self::RootCuts => "root_cuts",
            Self::RootHeuristics => "root_heuristics",
            Self::NodeLp => "node_lp",
            Self::StrongBranching => "strong_branching",
            Self::TreeCuts => "tree_cuts",
            Self::PropagationConflict => "propagation_conflict",
            Self::TreeHeuristics => "tree_heuristics",
            Self::SubMip => "sub_mip",
            Self::RestartLexHandoff => "restart_lex_handoff",
        }
    }
}

/// Worker-local LP and phase work delta accumulated during an epoch.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkDelta {
    /// Incremental priced raw work units per [`Phase`].
    pub phase_raw: [u64; Phase::COUNT],
    /// Incremental priced raw LP work attributed to node/root LP solves.
    pub node_lp_raw: u64,
    /// Incremental priced raw LP work attributed to primal heuristics.
    pub heur_lp_raw: u64,
    /// Optional [`clock::ClockDelta`] emitted by this worker's [`clock::WorkClock`].
    pub clock_delta: Option<clock::ClockDelta>,
}

impl WorkDelta {
    /// Creates a zeroed [`WorkDelta`].
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            phase_raw: [0; Phase::COUNT],
            node_lp_raw: 0,
            heur_lp_raw: 0,
            clock_delta: None,
        }
    }
}

/// Worker-local strong-branching, incumbent, and fractionality samples collected during an epoch.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeEventDelta {
    /// Strong-branching child probes executed in this delta.
    pub strong_probes: u64,
    /// Improving primal incumbents found in this delta.
    pub incumbents_found: u64,
    /// Sum of node fractionality PPM readings (`0..=1_000_000` per sampled node).
    pub fractionality_ppm_sum: u128,
    /// Number of node fractionality samples recorded in this delta.
    pub fractionality_samples: u64,
}

/// Worker-local node-count and probing delta collected during an epoch.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeDelta {
    /// Search nodes processed in this delta.
    pub processed: u64,
    /// Search nodes fathomed or pruned in this delta.
    pub pruned: u64,
    /// Search nodes branched in this delta.
    pub branched: u64,
    /// Probing, incumbent, and fractionality event counters.
    pub events: TreeEventDelta,
}

/// Cumulative or incremental cut and conflict counters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CutMetrics {
    /// Cutting planes generated.
    pub generated: u64,
    /// Cutting planes applied into LP relaxations.
    pub applied: u64,
    /// Conflict clauses or rows learned.
    pub conflicts_learned: u64,
}

/// Worker-local incremental metrics delta collected during an epoch and merged deterministically at
/// the barrier.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetricsDelta {
    /// Logical worker that produced this delta.
    pub worker: clock::WorkerId,
    /// Incremental LP, phase, and clock delta.
    pub work: WorkDelta,
    /// Incremental search-tree node and probe counters.
    pub tree: TreeDelta,
    /// Incremental cut-generation, application, and conflict counters.
    pub cuts: CutMetrics,
}

impl MetricsDelta {
    /// Creates a zeroed delta attributed to `worker`.
    #[must_use]
    pub const fn new(worker: clock::WorkerId) -> Self {
        Self {
            worker,
            work: WorkDelta::zero(),
            tree: TreeDelta {
                processed: 0,
                pruned: 0,
                branched: 0,
                events: TreeEventDelta {
                    strong_probes: 0,
                    incumbents_found: 0,
                    fractionality_ppm_sum: 0,
                    fractionality_samples: 0,
                },
            },
            cuts: CutMetrics {
                generated: 0,
                applied: 0,
                conflicts_learned: 0,
            },
        }
    }

    /// Returns the worker that produced this delta.
    #[must_use]
    pub const fn worker(&self) -> clock::WorkerId {
        self.worker
    }

    /// Accumulates `raw_units` into `phase`.
    pub fn record_phase(&mut self, phase: Phase, raw_units: u64) {
        if let Some(slot) = self.work.phase_raw.get_mut(phase.index()) {
            *slot = slot.saturating_add(raw_units);
        }
    }

    /// Accumulates `raw_units` into node LP work and [`Phase::NodeLp`].
    pub fn record_node_lp(&mut self, raw_units: u64) {
        self.work.node_lp_raw = self.work.node_lp_raw.saturating_add(raw_units);
        self.record_phase(Phase::NodeLp, raw_units);
    }

    /// Accumulates `raw_units` into heuristic LP work and the specified heuristic [`Phase`].
    pub fn record_heur_lp(&mut self, phase: Phase, raw_units: u64) {
        self.work.heur_lp_raw = self.work.heur_lp_raw.saturating_add(raw_units);
        self.record_phase(phase, raw_units);
    }

    /// Accumulates `total_raw` into `phase` while attributing only `lp_raw` (clamped to
    /// `total_raw`) into heuristic LP work (`heur_lp_raw`).
    pub fn record_heur_split(&mut self, phase: Phase, total_raw: u64, lp_raw: u64) {
        self.work.heur_lp_raw = self.work.heur_lp_raw.saturating_add(lp_raw.min(total_raw));
        self.record_phase(phase, total_raw);
    }

    /// Records one node's fractionality ratio (`0..=1_000_000` PPM).
    pub fn record_fractionality_ppm(&mut self, ppm: u64) {
        let clamped = ppm.min(PPM_SCALE);
        self.tree.events.fractionality_ppm_sum = self
            .tree
            .events
            .fractionality_ppm_sum
            .saturating_add(u128::from(clamped));
        self.tree.events.fractionality_samples =
            self.tree.events.fractionality_samples.saturating_add(1);
    }
}

/// LP work breakdown between node solves and heuristic solves plus LP pressure in PPM.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LpWorkMetrics {
    /// Priced raw work attributed to node and root LP relaxations.
    pub node_raw: u64,
    /// Priced raw work attributed to heuristic LP solves.
    pub heur_raw: u64,
    /// Denominator floor stabilizing early LP-pressure readings.
    pub floor_raw: u64,
    /// Rolling heuristic-vs-node LP pressure in PPM (`0..=1_000_000`).
    pub pressure_ppm: u64,
}

/// Barrier epoch progress counters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EpochCounters {
    /// Total completed barrier epochs.
    pub completed: u64,
    /// Consecutive barrier epochs without dual-bound or incumbent improvement.
    pub stalled: u64,
}

/// Global work-clock and phase-attribution metrics.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct WorkMetrics {
    /// Cumulative priced raw work units partitioned by solver [`Phase`].
    pub phase_raw: [u64; Phase::COUNT],
    /// Node vs heuristic LP effort and LP pressure ratio.
    pub lp: LpWorkMetrics,
    /// Barrier epoch progression and stall counters.
    pub epochs: EpochCounters,
    /// Canonical deterministic global work clock.
    pub global_clock: clock::GlobalClock,
}

/// Cumulative search-tree node counters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NodeCounters {
    /// Cumulative processed nodes.
    pub processed: u64,
    /// Cumulative fathomed/pruned nodes.
    pub pruned: u64,
    /// Cumulative branched nodes.
    pub branched: u64,
}

/// Aggregate strong-branching and incumbent-discovery counters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BranchActivityCounters {
    /// Cumulative strong-branching child probes executed.
    pub strong_probes: u64,
    /// Cumulative improving incumbents discovered.
    pub incumbents_found: u64,
}

/// Aggregate node fractionality accumulator for computing mean fractionality.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FractionalityStats {
    /// Sum of node fractionality samples in PPM.
    pub ppm_sum: u128,
    /// Total sampled fractional nodes.
    pub samples: u64,
}

/// Aggregated search-tree progression, strong-branching, and fractionality metrics.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeMetrics {
    /// Processed, pruned, and branched node counts.
    pub nodes: NodeCounters,
    /// Strong-branching probe and incumbent counters.
    pub activity: BranchActivityCounters,
    /// Fractionality sample accumulators.
    pub fractionality: FractionalityStats,
}

/// Exact rational dual and primal bounds tracked at each epoch barrier.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BoundMetrics {
    /// Initial root relaxation dual lower bound, if recorded.
    pub root_dual: Option<number::Rational>,
    /// Current exact dual lower bound, if known.
    pub dual: Option<number::Rational>,
    /// Current exact incumbent upper bound, if known.
    pub incumbent: Option<number::Rational>,
}

/// Global deterministic search metrics aggregated across workers and epoch barriers.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SearchMetrics {
    /// Work-clock, phase-attribution, LP-pressure, and epoch counters.
    pub work: WorkMetrics,
    /// Node traversal, probing, incumbent, and fractionality metrics.
    pub tree: TreeMetrics,
    /// Cut generation, application, and conflict-learning counters.
    pub cuts: CutMetrics,
    /// Exact rational dual and incumbent bounds.
    pub bounds: BoundMetrics,
}

impl Default for SearchMetrics {
    fn default() -> Self {
        Self::new(clock::FamilyWeights::default(), 16_384)
    }
}

impl SearchMetrics {
    /// Creates an empty [`SearchMetrics`] accumulator priced by `weights` and `lp_floor_raw`.
    #[must_use]
    pub fn new(weights: clock::FamilyWeights, lp_floor_raw: u64) -> Self {
        Self {
            work: WorkMetrics {
                phase_raw: [0; Phase::COUNT],
                lp: LpWorkMetrics {
                    node_raw: 0,
                    heur_raw: 0,
                    floor_raw: lp_floor_raw.max(1),
                    pressure_ppm: 0,
                },
                epochs: EpochCounters::default(),
                global_clock: clock::GlobalClock::new(weights),
            },
            tree: TreeMetrics::default(),
            cuts: CutMetrics::default(),
            bounds: BoundMetrics::default(),
        }
    }

    /// Returns cumulative raw deterministic work units recorded for `phase`.
    #[must_use]
    pub fn phase_raw(&self, phase: Phase) -> u64 {
        self.work.phase_raw.get(phase.index()).copied().unwrap_or(0)
    }

    /// Returns cumulative coarse [`clock::WorkTicks`] recorded for `phase`.
    #[must_use]
    pub fn phase_ticks(&self, phase: Phase) -> clock::WorkTicks {
        clock::WorkTicks::from_raw(self.phase_raw(phase))
    }

    /// Returns the deterministic work percentage share (`0.0..=100.0`) attributed to `phase`.
    #[must_use]
    pub fn phase_share_pct(&self, phase: Phase) -> f64 {
        let total = self.total_raw();
        if total == 0 {
            return 0.0;
        }

        (100.0 * (self.phase_raw(phase) as f64) / (total as f64)).clamp(0.0, 100.0)
    }

    /// Returns cumulative raw deterministic work across all [`Phase::ALL`] entries in canonical
    /// index order.
    #[must_use]
    pub const fn all_phase_raw(&self) -> [u64; Phase::COUNT] {
        self.work.phase_raw
    }

    /// Returns deterministic work percentage shares (`0.0..=100.0`) across all [`Phase::ALL`]
    /// entries in canonical index order.
    #[must_use]
    pub fn all_phase_shares_pct(&self) -> [f64; Phase::COUNT] {
        let total = self.total_raw();
        if total == 0 {
            return [0.0; Phase::COUNT];
        }
        let denom = total as f64;
        let mut shares = [0.0; Phase::COUNT];
        for (dst, &raw) in shares.iter_mut().zip(self.work.phase_raw.iter()) {
            *dst = (100.0 * (raw as f64) / denom).clamp(0.0, 100.0);
        }

        shares
    }

    /// Returns raw work attributed to node/root LP relaxations.
    #[must_use]
    pub const fn node_lp_raw(&self) -> u64 {
        self.work.lp.node_raw
    }

    /// Returns raw work attributed to primal heuristic LP solves.
    #[must_use]
    pub const fn heur_lp_raw(&self) -> u64 {
        self.work.lp.heur_raw
    }

    /// Returns total merged priced raw work units from the canonical [`clock::GlobalClock`].
    #[must_use]
    pub const fn total_raw(&self) -> u64 {
        self.work.global_clock.total_raw()
    }

    /// Returns total merged coarse [`clock::WorkTicks`] (`floor(total_raw / 1024)`).
    #[must_use]
    pub const fn total_ticks(&self) -> clock::WorkTicks {
        self.work.global_clock.total_ticks()
    }

    /// Returns a read-only reference to the canonical [`clock::GlobalClock`].
    #[must_use]
    pub const fn global_clock(&self) -> &clock::GlobalClock {
        &self.work.global_clock
    }

    /// Returns cumulative processed search nodes.
    #[must_use]
    pub const fn nodes_processed(&self) -> u64 {
        self.tree.nodes.processed
    }

    /// Returns cumulative pruned/fathomed nodes.
    #[must_use]
    pub const fn nodes_pruned(&self) -> u64 {
        self.tree.nodes.pruned
    }

    /// Returns cumulative branched nodes.
    #[must_use]
    pub const fn nodes_branched(&self) -> u64 {
        self.tree.nodes.branched
    }

    /// Returns cumulative strong-branching child probes executed.
    #[must_use]
    pub const fn strong_probes(&self) -> u64 {
        self.tree.activity.strong_probes
    }

    /// Returns cumulative generated cuts.
    #[must_use]
    pub const fn cuts_generated(&self) -> u64 {
        self.cuts.generated
    }

    /// Returns cumulative applied cuts.
    #[must_use]
    pub const fn cuts_applied(&self) -> u64 {
        self.cuts.applied
    }

    /// Returns cumulative learned conflict clauses or conflict rows.
    #[must_use]
    pub const fn conflicts_learned(&self) -> u64 {
        self.cuts.conflicts_learned
    }

    /// Returns cumulative improving incumbents discovered.
    #[must_use]
    pub const fn incumbents_found(&self) -> u64 {
        self.tree.activity.incumbents_found
    }

    /// Returns the initial root dual lower bound, if recorded.
    #[must_use]
    pub const fn root_dual_bound(&self) -> Option<&number::Rational> {
        self.bounds.root_dual.as_ref()
    }

    /// Returns the current exact dual lower bound, if known.
    #[must_use]
    pub const fn dual_bound(&self) -> Option<&number::Rational> {
        self.bounds.dual.as_ref()
    }

    /// Returns the current exact incumbent upper bound, if known.
    #[must_use]
    pub const fn incumbent_bound(&self) -> Option<&number::Rational> {
        self.bounds.incumbent.as_ref()
    }

    /// Returns total completed barrier epochs.
    #[must_use]
    pub const fn epochs(&self) -> u64 {
        self.work.epochs.completed
    }

    /// Returns consecutive barrier epochs without dual-bound or incumbent improvement.
    #[must_use]
    pub const fn stall_epochs(&self) -> u64 {
        self.work.epochs.stalled
    }

    /// Returns rolling heuristic-vs-node LP pressure in PPM (`0..=1_000_000`).
    #[must_use]
    pub const fn lp_pressure_ppm(&self) -> u64 {
        self.work.lp.pressure_ppm
    }

    /// Returns mean fractionality across sampled nodes in PPM (`0..=1_000_000`).
    #[must_use]
    pub fn avg_fractionality_ppm(&self) -> u64 {
        if self.tree.fractionality.samples == 0 {
            return 0;
        }
        let avg = self.tree.fractionality.ppm_sum / u128::from(self.tree.fractionality.samples);

        u64::try_from(avg.min(u128::from(PPM_SCALE))).unwrap_or(PPM_SCALE)
    }

    /// Records the initial root relaxation dual lower bound if not yet set.
    pub fn set_root_dual_bound(&mut self, bound: number::Rational) {
        if self.bounds.root_dual.is_none() {
            self.bounds.root_dual = Some(bound.clone());
        }
        self.update_bounds(Some(bound), None);
    }

    /// Updates exact dual and/or incumbent bounds monotonically without advancing the epoch counter.
    ///
    /// Returns `true` if either bound strictly improved.
    pub fn update_bounds(
        &mut self,
        dual: Option<number::Rational>,
        incumbent: Option<number::Rational>,
    ) -> bool {
        let mut improved = false;
        if let Some(next_dual) = dual {
            let tighter = self.bounds.dual.as_ref().is_none_or(|cur| next_dual > *cur);
            if tighter {
                self.bounds.dual = Some(next_dual);
                improved = true;
            }
        }
        if let Some(next_inc) = incumbent {
            let better = self
                .bounds
                .incumbent
                .as_ref()
                .is_none_or(|cur| next_inc < *cur);
            if better {
                self.bounds.incumbent = Some(next_inc);
                improved = true;
            }
        }

        improved
    }

    /// Computes exact relative optimality gap in PPM (`(ub - lb) / max(|ub|, |lb|, 1) * 1_000_000`),
    /// returning `None` if either bound is missing.
    #[must_use]
    pub fn optimality_gap_ppm(&self) -> Option<u64> {
        let lb = self.bounds.dual.as_ref()?;
        let ub = self.bounds.incumbent.as_ref()?;
        if ub <= lb {
            return Some(0);
        }
        let gap = ub.clone() - lb.clone();
        let abs_lb = abs_rational(lb);
        let abs_ub = abs_rational(ub);
        let scale = abs_lb.max(abs_ub).max(number::Rational::one());

        rational_ratio_ppm(&gap, &scale)
    }

    /// Computes exact root-gap closure in PPM (`(dual_lb - root_lb) / (ub - root_lb) * 1_000_000`),
    /// returning `None` if root dual bound or incumbent is missing.
    #[must_use]
    pub fn root_gap_closure_ppm(&self) -> Option<u64> {
        let root_lb = self.bounds.root_dual.as_ref()?;
        let cur_lb = self.bounds.dual.as_ref()?;
        let ub = self.bounds.incumbent.as_ref()?;
        if ub <= root_lb {
            return Some(PPM_SCALE);
        }
        if cur_lb <= root_lb {
            return Some(0);
        }
        if cur_lb >= ub {
            return Some(PPM_SCALE);
        }
        let closed = cur_lb.clone() - root_lb.clone();
        let total = ub.clone() - root_lb.clone();

        rational_ratio_ppm(&closed, &total).map(|ppm| ppm.min(PPM_SCALE))
    }

    /// Merges a single worker [`MetricsDelta`] deterministically into `self`.
    pub fn merge_delta(&mut self, delta: MetricsDelta) {
        self.merge_deltas(std::iter::once(delta));
    }

    /// Merges worker [`MetricsDelta`] payloads deterministically in canonical [`clock::WorkerId`]
    /// order, updating [`LpWorkMetrics::pressure_ppm`] and [`clock::GlobalClock`].
    pub fn merge_deltas(&mut self, deltas: impl IntoIterator<Item = MetricsDelta>) {
        let mut sorted: Vec<MetricsDelta> = deltas.into_iter().collect();
        sorted.sort_by_key(MetricsDelta::worker);

        let mut clock_deltas = Vec::new();
        for delta in sorted {
            for (dst, src) in self
                .work
                .phase_raw
                .iter_mut()
                .zip(delta.work.phase_raw.iter())
            {
                *dst = dst.saturating_add(*src);
            }
            self.work.lp.node_raw = self.work.lp.node_raw.saturating_add(delta.work.node_lp_raw);
            self.work.lp.heur_raw = self.work.lp.heur_raw.saturating_add(delta.work.heur_lp_raw);
            self.tree.nodes.processed = self
                .tree
                .nodes
                .processed
                .saturating_add(delta.tree.processed);
            self.tree.nodes.pruned = self.tree.nodes.pruned.saturating_add(delta.tree.pruned);
            self.tree.nodes.branched = self.tree.nodes.branched.saturating_add(delta.tree.branched);
            self.tree.activity.strong_probes = self
                .tree
                .activity
                .strong_probes
                .saturating_add(delta.tree.events.strong_probes);
            self.tree.activity.incumbents_found = self
                .tree
                .activity
                .incumbents_found
                .saturating_add(delta.tree.events.incumbents_found);
            self.cuts.generated = self.cuts.generated.saturating_add(delta.cuts.generated);
            self.cuts.applied = self.cuts.applied.saturating_add(delta.cuts.applied);
            self.cuts.conflicts_learned = self
                .cuts
                .conflicts_learned
                .saturating_add(delta.cuts.conflicts_learned);
            self.tree.fractionality.ppm_sum = self
                .tree
                .fractionality
                .ppm_sum
                .saturating_add(delta.tree.events.fractionality_ppm_sum);
            self.tree.fractionality.samples = self
                .tree
                .fractionality
                .samples
                .saturating_add(delta.tree.events.fractionality_samples);
            if let Some(cd) = delta.work.clock_delta {
                clock_deltas.push(cd);
            }
        }

        if !clock_deltas.is_empty() {
            self.work.global_clock.merge_deltas(clock_deltas);
        }
        self.recompute_lp_pressure();
    }

    /// Finalizes one barrier epoch by merging `deltas`, applying canonical `dual`/`incumbent`
    /// updates, and advancing `completed` and `stalled` epoch counters.
    pub fn commit_barrier_epoch(
        &mut self,
        deltas: impl IntoIterator<Item = MetricsDelta>,
        dual: Option<number::Rational>,
        incumbent: Option<number::Rational>,
    ) {
        self.merge_deltas(deltas);
        let improved = self.update_bounds(dual, incumbent);
        self.work.epochs.completed = self.work.epochs.completed.saturating_add(1);
        if improved {
            self.work.epochs.stalled = 0;
        } else {
            self.work.epochs.stalled = self.work.epochs.stalled.saturating_add(1);
        }
    }

    fn recompute_lp_pressure(&mut self) {
        let denom = u128::from(self.work.lp.node_raw.saturating_add(self.work.lp.floor_raw));
        let num = u128::from(self.work.lp.heur_raw).saturating_mul(u128::from(PPM_SCALE));
        let pressure = num
            .checked_div(denom)
            .unwrap_or(0)
            .min(u128::from(PPM_SCALE));
        self.work.lp.pressure_ppm = u64::try_from(pressure).unwrap_or(PPM_SCALE);
    }
}

/// Snapshot of cumulative and LP-family work counters used to split LP vs LP-free heuristic work.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeurClockMark {
    spent_raw: u64,
    stats: clock::UnweightedStats,
}

impl HeurClockMark {
    pub(crate) fn start(work_clock: &clock::WorkClock) -> Self {
        Self {
            spent_raw: work_clock.spent_raw(),
            stats: work_clock.stats(),
        }
    }

    pub(crate) fn finish(self, work_clock: &clock::WorkClock) -> (u64, u64) {
        let total = work_clock.spent_raw().saturating_sub(self.spent_raw);
        let diff = work_clock.stats().diff(&self.stats);
        let mut lp_counts = [0_u64; clock::CounterFamily::COUNT];
        for fam in [
            clock::CounterFamily::Engine,
            clock::CounterFamily::Factorisation,
            clock::CounterFamily::Update,
        ] {
            if let Some(dst) = lp_counts.get_mut(fam.index()) {
                *dst = diff.get(fam);
            }
        }
        let lp_raw = work_clock.weights().price(&lp_counts).min(total);

        (total, lp_raw)
    }
}

fn abs_rational(val: &number::Rational) -> number::Rational {
    if *val < number::Rational::zero() {
        -val.clone()
    } else {
        val.clone()
    }
}

fn rational_ratio_ppm(num: &number::Rational, den: &number::Rational) -> Option<u64> {
    if den.is_zero() {
        return None;
    }
    let ratio = num.checked_div(den)?;
    let big = ratio.to_big_rational();
    let scaled = (big.numer() * BigInt::from(PPM_SCALE)) / big.denom();
    if scaled.is_negative() {
        return Some(0);
    }

    Some(scaled.to_u64().unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use milp_core::clock;
    use milp_exact::number;

    use crate::metrics;

    #[test]
    fn phase_indices_and_names_are_bijective() {
        let mut names = BTreeSet::new();
        for (idx, &phase) in metrics::Phase::ALL.iter().enumerate() {
            assert_eq!(phase.index(), idx);
            assert_eq!(metrics::Phase::from_index(idx), Some(phase));
            assert!(names.insert(phase.name()));
        }
        assert_eq!(metrics::Phase::from_index(metrics::Phase::COUNT), None);
    }

    #[test]
    fn barrier_merge_is_order_independent_and_tracks_gaps_and_stall() {
        let weights = clock::FamilyWeights::default();
        let mut c0 = clock::WorkClock::new(clock::WorkerId::new(0), weights);
        let mut c1 = clock::WorkClock::new(clock::WorkerId::new(1), weights);
        c0.record(clock::CounterFamily::Engine, 128);
        c1.record(clock::CounterFamily::Polish, 64);

        let mut d0 = metrics::MetricsDelta::new(clock::WorkerId::new(0));
        d0.record_node_lp(2_000);
        d0.tree.processed = 5;
        d0.record_fractionality_ppm(400_000);
        d0.work.clock_delta = Some(c0.take_delta());

        let mut d1 = metrics::MetricsDelta::new(clock::WorkerId::new(1));
        d1.record_heur_lp(metrics::Phase::TreeHeuristics, 1_000);
        d1.tree.pruned = 2;
        d1.record_fractionality_ppm(600_000);
        d1.work.clock_delta = Some(c1.take_delta());

        let mut t_fwd = metrics::SearchMetrics::new(weights, 1_000);
        t_fwd.set_root_dual_bound(number::Rational::from(10));
        t_fwd.commit_barrier_epoch(
            [d0, d1],
            Some(number::Rational::from(15)),
            Some(number::Rational::from(20)),
        );

        let mut t_rev = metrics::SearchMetrics::new(weights, 1_000);
        t_rev.set_root_dual_bound(number::Rational::from(10));
        t_rev.commit_barrier_epoch(
            [d1, d0],
            Some(number::Rational::from(15)),
            Some(number::Rational::from(20)),
        );

        assert_eq!(t_fwd.total_raw(), t_rev.total_raw());
        assert_eq!(t_fwd.node_lp_raw(), t_rev.node_lp_raw());
        assert_eq!(t_fwd.heur_lp_raw(), t_rev.heur_lp_raw());
        assert_eq!(t_fwd.lp_pressure_ppm(), t_rev.lp_pressure_ppm());
        assert_eq!(t_fwd.node_lp_raw(), 2_000);
        assert_eq!(t_fwd.heur_lp_raw(), 1_000);
        assert_eq!(t_fwd.avg_fractionality_ppm(), 500_000);
        assert_eq!(t_fwd.optimality_gap_ppm(), Some(250_000));
        assert_eq!(t_fwd.root_gap_closure_ppm(), Some(500_000));
        assert_eq!(t_fwd.stall_epochs(), 0);
        assert!(t_fwd.lp_pressure_ppm() > 0);

        t_fwd.commit_barrier_epoch([], None, None);
        assert_eq!(t_fwd.stall_epochs(), 1);
    }

    #[test]
    fn record_heur_split_credits_only_lp_portion_to_heur_lp_raw() {
        let weights = clock::FamilyWeights::default();
        let mut tel = metrics::SearchMetrics::new(weights, 1_000);
        let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
        d.record_node_lp(20_000);
        d.record_heur_split(metrics::Phase::TreeHeuristics, 10_000, 2_500);
        // Defensive clamp when lp_raw exceeds total_raw.
        d.record_heur_split(metrics::Phase::SubMip, 4_000, 9_000);
        tel.commit_barrier_epoch([d], None, None);

        assert_eq!(tel.phase_raw(metrics::Phase::TreeHeuristics), 10_000);
        assert_eq!(tel.phase_raw(metrics::Phase::SubMip), 4_000);
        assert_eq!(tel.heur_lp_raw(), 6_500);
    }

    #[test]
    fn all_phase_shares_pct_reports_zero_when_empty_and_canonical_shares_when_populated() {
        let weights = clock::FamilyWeights::default();
        let empty = metrics::SearchMetrics::new(weights, 1_000);
        assert_eq!(empty.all_phase_raw(), [0; metrics::Phase::COUNT]);
        assert_eq!(empty.all_phase_shares_pct(), [0.0; metrics::Phase::COUNT]);
        assert!((empty.phase_share_pct(metrics::Phase::Presolve) - 0.0).abs() <= f64::EPSILON);

        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, weights);
        clk.record(clock::CounterFamily::Engine, 100);
        let expected_total = clk.spent_raw();

        let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
        d.record_phase(metrics::Phase::Presolve, expected_total / 4);
        d.record_phase(metrics::Phase::RootLp, expected_total / 2);
        d.work.clock_delta = Some(clk.take_delta());

        let mut m = metrics::SearchMetrics::new(weights, 1_000);
        m.merge_delta(d);
        let raw = m.all_phase_raw();
        let shares = m.all_phase_shares_pct();
        assert_eq!(
            raw.get(metrics::Phase::Presolve.index()).copied(),
            Some(expected_total / 4)
        );
        assert_eq!(
            raw.get(metrics::Phase::RootLp.index()).copied(),
            Some(expected_total / 2)
        );
        assert!(
            (m.phase_share_pct(metrics::Phase::RootLp)
                - shares
                    .get(metrics::Phase::RootLp.index())
                    .copied()
                    .unwrap_or(0.0))
            .abs()
                <= 1e-12
        );
        assert!((m.phase_share_pct(metrics::Phase::RootLp) - 50.0).abs() <= 0.1);
    }
}
