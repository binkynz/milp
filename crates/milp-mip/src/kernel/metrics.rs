//! Deterministic per-phase telemetry and search metrics backed by unified
//! [`clock::DetClock`] and [`clock::GlobalClock`] sub-tick accounting.

use milp_core::clock;

use crate::kernel::{estimate, lp_cost};

/// Canonical 12-phase search work attribution categories.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Phase {
    /// Initial presolve reductions, probing, and structural graph extraction.
    Presolve,
    /// Root relaxation LP solving and held-row switching.
    RootLp,
    /// Root cutting-plane separation, selection, and bound fixing.
    RootCuts,
    /// Root-stage primal heuristics, pre-LP race, and feasibility pump.
    RootHeuristics,
    /// Search-tree node LP relaxations and settlement solves.
    NodeLp,
    /// Strong-branching probes, pseudocost scoring, and candidate selection.
    StrongBranching,
    /// Tree-node cutting-plane separation and pool maintenance.
    TreeCuts,
    /// Domain propagation, symmetry propagation, and 1-UIP conflict learning.
    PropagationConflict,
    /// Tree-stage LP-free and LP-guided diving / repair heuristics.
    TreeHeuristics,
    /// Bounded inline large-neighborhood search and polishing sub-MIP solves.
    SubMip,
    /// Search-tree restarts, barrier delta sync, and lexicographic level handoffs.
    RestartLexHandoff,
    /// Worker clock work outside every other phase window (path rewinds, basis captures,
    /// epoch clause merges), so the phases sum to the clock.
    NodeOverhead,
}

impl Phase {
    /// Total number of tracked execution phases.
    pub const COUNT: usize = 12;

    /// All phases in canonical deterministic index order.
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
        Self::NodeOverhead,
    ];

    /// Dense array index `0..12`.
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
            Self::NodeOverhead => 11,
        }
    }

    /// Stable human-readable phase identifier for logs and diagnostics.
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
            Self::NodeOverhead => "node_overhead",
        }
    }
}

/// Incremental deterministic search counters merged across worker epochs.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MetricsDelta {
    /// Sub-ticks attributed per phase.
    pub phase_sub_ticks: [u64; Phase::COUNT],
    /// Sub-ticks spent inside primal heuristic LP solves (pump, diving, LNS sub-MIPs).
    pub heur_lp_sub_ticks: u64,
    /// Sub-ticks spent inside node and root relaxation LP solves.
    pub node_lp_sub_ticks: u64,
    /// Processed branch-and-bound nodes.
    pub nodes_processed: u64,
    /// Dual simplex LP relaxations invoked.
    pub lp_solves: u64,
    /// Dual simplex pivots executed.
    pub simplex_pivots: u64,
    /// Valid inequalities applied to active node relaxations.
    pub cuts_applied: u64,
    /// Conflict clauses learned (unit + multi-literal).
    pub clauses_learned: u64,
    /// Domain bound tightenings applied outside branching decisions.
    pub tightenings: u64,
    /// Global search restarts performed.
    pub restarts: u64,
}

impl MetricsDelta {
    /// Creates an empty zero delta.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records sub-ticks elapsed on [`clock::DetClock`] since `start_sub_ticks`.
    pub fn record_phase_elapsed(
        &mut self,
        phase: Phase,
        start_sub_ticks: u64,
        clock: &clock::DetClock,
    ) {
        let delta = clock.spent_sub_ticks().saturating_sub(start_sub_ticks);
        self.add_phase_sub_ticks(phase, delta);
    }

    /// Adds raw sub-ticks directly into `phase`.
    pub fn add_phase_sub_ticks(&mut self, phase: Phase, sub_ticks: u64) {
        if let Some(cell) = self.phase_sub_ticks.get_mut(phase.index()) {
            *cell = cell.saturating_add(sub_ticks);
        }
    }

    /// Sum of sub-ticks recorded across all phases.
    #[must_use]
    pub fn total_phase_sub_ticks(&self) -> u64 {
        self.phase_sub_ticks
            .iter()
            .copied()
            .fold(0_u64, u64::saturating_add)
    }
}

/// Cumulative deterministic search metrics synchronized with [`clock::DetClock`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Metrics {
    phase_sub_ticks: [u64; Phase::COUNT],
    heur_lp_sub_ticks: u64,
    node_lp_sub_ticks: u64,
    nodes_processed: u64,
    lp_solves: u64,
    simplex_pivots: u64,
    cuts_applied: u64,
    clauses_learned: u64,
    tightenings: u64,
    restarts: u64,
    lp_cost: lp_cost::LpCostRecord,
    tree_progress: estimate::TreeProgress,
}

impl Metrics {
    /// Creates zeroed search metrics.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Merges a deterministic worker delta cleanly with saturating arithmetic.
    pub fn merge_delta(&mut self, delta: &MetricsDelta) {
        for (dst, &src) in self
            .phase_sub_ticks
            .iter_mut()
            .zip(delta.phase_sub_ticks.iter())
        {
            *dst = dst.saturating_add(src);
        }
        self.heur_lp_sub_ticks = self
            .heur_lp_sub_ticks
            .saturating_add(delta.heur_lp_sub_ticks);
        self.node_lp_sub_ticks = self
            .node_lp_sub_ticks
            .saturating_add(delta.node_lp_sub_ticks);
        self.nodes_processed = self.nodes_processed.saturating_add(delta.nodes_processed);
        self.lp_solves = self.lp_solves.saturating_add(delta.lp_solves);
        self.simplex_pivots = self.simplex_pivots.saturating_add(delta.simplex_pivots);
        self.cuts_applied = self.cuts_applied.saturating_add(delta.cuts_applied);
        self.clauses_learned = self.clauses_learned.saturating_add(delta.clauses_learned);
        self.tightenings = self.tightenings.saturating_add(delta.tightenings);
        self.restarts = self.restarts.saturating_add(delta.restarts);
    }

    /// Directly accumulates `sub_ticks` onto `phase`.
    pub fn record_phase(&mut self, phase: Phase, sub_ticks: u64) {
        if let Some(cell) = self.phase_sub_ticks.get_mut(phase.index()) {
            *cell = cell.saturating_add(sub_ticks);
        }
    }

    /// The measured cold root LP cost record.
    pub(crate) const fn lp_cost(&self) -> lp_cost::LpCostRecord {
        self.lp_cost
    }

    /// Folds `record` (a measurement or a carried record) into the cold root LP cost.
    pub(crate) fn merge_lp_cost(&mut self, record: lp_cost::LpCostRecord) {
        self.lp_cost.merge(record);
    }

    /// Progress of the latest tree search, as of its last committed barrier.
    #[must_use]
    pub const fn tree_progress(&self) -> estimate::TreeProgress {
        self.tree_progress
    }

    /// Replaces the tree progress snapshot with `progress` when it comes from a started tree.
    pub(crate) const fn record_tree_progress(&mut self, progress: estimate::TreeProgress) {
        if progress.is_started() {
            self.tree_progress = progress;
        }
    }

    /// Directly accumulates `sub_ticks` onto heuristic LP work.
    pub fn record_heur_lp(&mut self, sub_ticks: u64) {
        self.heur_lp_sub_ticks = self.heur_lp_sub_ticks.saturating_add(sub_ticks);
    }

    /// Directly accumulates `sub_ticks` onto node/root relaxation LP work.
    pub fn record_node_lp(&mut self, sub_ticks: u64) {
        self.node_lp_sub_ticks = self.node_lp_sub_ticks.saturating_add(sub_ticks);
    }

    /// Raw sub-ticks attributed to `phase`.
    #[must_use]
    pub fn phase_sub_ticks(&self, phase: Phase) -> u64 {
        self.phase_sub_ticks
            .get(phase.index())
            .copied()
            .unwrap_or(0)
    }

    /// Sub-ticks attributed to heuristic LP solves.
    #[must_use]
    pub const fn heur_lp_sub_ticks(&self) -> u64 {
        self.heur_lp_sub_ticks
    }

    /// Sub-ticks attributed to node/root relaxation LP solves.
    #[must_use]
    pub const fn node_lp_sub_ticks(&self) -> u64 {
        self.node_lp_sub_ticks
    }

    /// All 12 raw per-phase sub-tick totals.
    #[must_use]
    pub const fn all_phase_sub_ticks(&self) -> &[u64; Phase::COUNT] {
        &self.phase_sub_ticks
    }

    /// Sum of sub-ticks recorded across all phases.
    #[must_use]
    pub fn total_phase_sub_ticks(&self) -> u64 {
        self.phase_sub_ticks
            .iter()
            .copied()
            .fold(0_u64, u64::saturating_add)
    }

    /// Sum of sub-ticks across every phase but [`Phase::NodeOverhead`]: the search work that
    /// heuristic budget shares scale with.
    #[must_use]
    pub fn search_phase_sub_ticks(&self) -> u64 {
        self.total_phase_sub_ticks()
            .saturating_sub(self.phase_sub_ticks(Phase::NodeOverhead))
    }

    /// Quantized [`clock::WorkTicks`] summed across all recorded phases.
    #[must_use]
    pub fn total_work_ticks(&self) -> clock::WorkTicks {
        clock::WorkTicks::from_sub_ticks(self.total_phase_sub_ticks())
    }

    /// Percentage share `0.0..=100.0` attributed to `phase`.
    #[must_use]
    pub fn phase_share_pct(&self, phase: Phase) -> f64 {
        let total = self.total_phase_sub_ticks();
        if total == 0 {
            return 0.0;
        }
        let raw = self.phase_sub_ticks(phase);

        (100.0 * (raw as f64) / (total as f64)).clamp(0.0, 100.0)
    }

    /// Percentage shares across all 12 canonical phases.
    #[must_use]
    pub fn all_phase_shares_pct(&self) -> [f64; Phase::COUNT] {
        let mut shares = [0.0_f64; Phase::COUNT];
        let total = self.total_phase_sub_ticks();
        if total == 0 {
            return shares;
        }
        let denom = total as f64;
        for (dst, &raw) in shares.iter_mut().zip(self.phase_sub_ticks.iter()) {
            *dst = (100.0 * (raw as f64) / denom).clamp(0.0, 100.0);
        }

        shares
    }

    /// Total processed search nodes.
    #[must_use]
    pub const fn nodes_processed(&self) -> u64 {
        self.nodes_processed
    }

    /// Total LP relaxations solved.
    #[must_use]
    pub const fn lp_solves(&self) -> u64 {
        self.lp_solves
    }

    /// Total dual simplex pivots performed.
    #[must_use]
    pub const fn simplex_pivots(&self) -> u64 {
        self.simplex_pivots
    }

    /// Total cuts applied.
    #[must_use]
    pub const fn cuts_applied(&self) -> u64 {
        self.cuts_applied
    }

    /// Total conflict clauses learned.
    #[must_use]
    pub const fn clauses_learned(&self) -> u64 {
        self.clauses_learned
    }

    /// Total non-branching domain tightenings.
    #[must_use]
    pub const fn tightenings(&self) -> u64 {
        self.tightenings
    }

    /// Total global restarts executed.
    #[must_use]
    pub const fn restarts(&self) -> u64 {
        self.restarts
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;

    use crate::kernel::metrics;

    #[test]
    fn metrics_delta_aggregates_all_12_phases_deterministically() {
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut delta = metrics::MetricsDelta::new();
        let t0 = clk.spent_sub_ticks();
        clk.record(clock::CounterFamily::Detection, 100);
        delta.record_phase_elapsed(metrics::Phase::Presolve, t0, &clk);

        let t1 = clk.spent_sub_ticks();
        clk.record(clock::CounterFamily::Engine, 300);
        delta.record_phase_elapsed(metrics::Phase::RootLp, t1, &clk);
        delta.nodes_processed = 5;
        delta.lp_solves = 2;

        let mut agg = metrics::Metrics::new();
        agg.merge_delta(&delta);
        assert_eq!(agg.nodes_processed(), 5);
        assert_eq!(agg.lp_solves(), 2);
        assert_eq!(
            agg.total_phase_sub_ticks(),
            agg.phase_sub_ticks(metrics::Phase::Presolve)
                + agg.phase_sub_ticks(metrics::Phase::RootLp)
        );
        let shares = agg.all_phase_shares_pct();
        let sum: f64 = shares.iter().sum();
        assert!((sum - 100.0).abs() <= (1.0 / 65_536.0) || agg.total_phase_sub_ticks() == 0);
        assert_eq!(metrics::Phase::ALL.len(), 12);
    }
}
