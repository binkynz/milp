//! Deterministic per-phase and per-worker search telemetry, exact bound gaps, and canonical
//! epoch-barrier delta merging.
//!
//! Splits LP relaxation effort between node search (`node_lp_ticks`) and primal heuristics
//! (`heur_lp_ticks`), attributes deterministic [`clock::WorkClock`] work across eleven solver
//! [`Phase`] buckets, tracks exact rational dual/primal bounds alongside parts-per-million
//! optimality gap and root-gap closure metrics, and merges worker [`TelemetryDelta`] payloads in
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

/// Eleven deterministic solver execution phases tracked by [`SearchTelemetry`].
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

/// Worker-local incremental telemetry delta collected during an epoch and merged deterministically
/// at the barrier.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TelemetryDelta {
    /// Logical worker that produced this delta.
    pub worker: clock::WorkerId,
    /// Incremental priced raw work units per [`Phase`].
    pub phase_raw: [u64; Phase::COUNT],
    /// Incremental priced raw LP work attributed to node/root LP solves.
    pub node_lp_raw: u64,
    /// Incremental priced raw LP work attributed to primal heuristics (diving/pump/sub-MIP).
    pub heur_lp_raw: u64,
    /// Search nodes processed in this delta.
    pub nodes_processed: u64,
    /// Search nodes fathomed/pruned in this delta.
    pub nodes_pruned: u64,
    /// Search nodes branched in this delta.
    pub nodes_branched: u64,
    /// Strong-branching child probes executed in this delta.
    pub strong_probes: u64,
    /// Cutting planes generated in this delta.
    pub cuts_generated: u64,
    /// Cutting planes applied into LP relaxations in this delta.
    pub cuts_applied: u64,
    /// Conflict clauses or rows learned in this delta.
    pub conflicts_learned: u64,
    /// Improving primal incumbents found in this delta.
    pub incumbents_found: u64,
    /// Sum of node fractionality PPM readings (`0..=1_000_000` per sampled node).
    pub fractionality_ppm_sum: u128,
    /// Number of node fractionality samples recorded in this delta.
    pub fractionality_samples: u64,
    /// Optional [`clock::ClockDelta`] emitted by this worker's [`clock::WorkClock`].
    pub clock_delta: Option<clock::ClockDelta>,
}

impl TelemetryDelta {
    /// Creates a zeroed delta attributed to `worker`.
    #[must_use]
    pub const fn new(worker: clock::WorkerId) -> Self {
        Self {
            worker,
            phase_raw: [0; Phase::COUNT],
            node_lp_raw: 0,
            heur_lp_raw: 0,
            nodes_processed: 0,
            nodes_pruned: 0,
            nodes_branched: 0,
            strong_probes: 0,
            cuts_generated: 0,
            cuts_applied: 0,
            conflicts_learned: 0,
            incumbents_found: 0,
            fractionality_ppm_sum: 0,
            fractionality_samples: 0,
            clock_delta: None,
        }
    }

    /// Returns the worker that produced this delta.
    #[must_use]
    pub const fn worker(&self) -> clock::WorkerId {
        self.worker
    }

    /// Accumulates `raw_units` into `phase`.
    pub fn record_phase(&mut self, phase: Phase, raw_units: u64) {
        if let Some(slot) = self.phase_raw.get_mut(phase.index()) {
            *slot = slot.saturating_add(raw_units);
        }
    }

    /// Accumulates `raw_units` into node LP work and [`Phase::NodeLp`].
    pub fn record_node_lp(&mut self, raw_units: u64) {
        self.node_lp_raw = self.node_lp_raw.saturating_add(raw_units);
        self.record_phase(Phase::NodeLp, raw_units);
    }

    /// Accumulates `raw_units` into heuristic LP work and the specified heuristic [`Phase`].
    pub fn record_heur_lp(&mut self, phase: Phase, raw_units: u64) {
        self.heur_lp_raw = self.heur_lp_raw.saturating_add(raw_units);
        self.record_phase(phase, raw_units);
    }

    /// Records one node's fractionality ratio (`0..=1_000_000` PPM).
    pub fn record_fractionality_ppm(&mut self, ppm: u64) {
        let clamped = ppm.min(PPM_SCALE);
        self.fractionality_ppm_sum = self
            .fractionality_ppm_sum
            .saturating_add(u128::from(clamped));
        self.fractionality_samples = self.fractionality_samples.saturating_add(1);
    }
}

/// Global deterministic search telemetry aggregated across workers and epoch barriers.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SearchTelemetry {
    phase_raw: [u64; Phase::COUNT],
    node_lp_raw: u64,
    heur_lp_raw: u64,
    nodes_processed: u64,
    nodes_pruned: u64,
    nodes_branched: u64,
    strong_probes: u64,
    cuts_generated: u64,
    cuts_applied: u64,
    conflicts_learned: u64,
    incumbents_found: u64,
    root_dual_bound: Option<number::Rational>,
    dual_bound: Option<number::Rational>,
    incumbent_bound: Option<number::Rational>,
    epochs: u64,
    stall_epochs: u64,
    lp_pressure_ppm: u64,
    lp_floor_raw: u64,
    fractionality_ppm_sum: u128,
    fractionality_samples: u64,
    global_clock: clock::GlobalClock,
}

impl Default for SearchTelemetry {
    fn default() -> Self {
        Self::new(clock::FamilyWeights::default(), 16_384)
    }
}

impl SearchTelemetry {
    /// Creates an empty [`SearchTelemetry`] accumulator priced by `weights` and `lp_floor_raw`.
    #[must_use]
    pub fn new(weights: clock::FamilyWeights, lp_floor_raw: u64) -> Self {
        Self {
            phase_raw: [0; Phase::COUNT],
            node_lp_raw: 0,
            heur_lp_raw: 0,
            nodes_processed: 0,
            nodes_pruned: 0,
            nodes_branched: 0,
            strong_probes: 0,
            cuts_generated: 0,
            cuts_applied: 0,
            conflicts_learned: 0,
            incumbents_found: 0,
            root_dual_bound: None,
            dual_bound: None,
            incumbent_bound: None,
            epochs: 0,
            stall_epochs: 0,
            lp_pressure_ppm: 0,
            lp_floor_raw: lp_floor_raw.max(1),
            fractionality_ppm_sum: 0,
            fractionality_samples: 0,
            global_clock: clock::GlobalClock::new(weights),
        }
    }

    /// Returns cumulative raw deterministic work units recorded for `phase`.
    #[must_use]
    pub fn phase_raw(&self, phase: Phase) -> u64 {
        self.phase_raw.get(phase.index()).copied().unwrap_or(0)
    }

    /// Returns cumulative coarse [`clock::WorkTicks`] recorded for `phase`.
    #[must_use]
    pub fn phase_ticks(&self, phase: Phase) -> clock::WorkTicks {
        clock::WorkTicks::from_raw(self.phase_raw(phase))
    }

    /// Returns raw work attributed to node/root LP relaxations.
    #[must_use]
    pub const fn node_lp_raw(&self) -> u64 {
        self.node_lp_raw
    }

    /// Returns coarse ticks attributed to node/root LP relaxations.
    #[must_use]
    pub const fn node_lp_ticks(&self) -> clock::WorkTicks {
        clock::WorkTicks::from_raw(self.node_lp_raw)
    }

    /// Returns raw work attributed to heuristic LP solves (diving, pump, sub-MIP).
    #[must_use]
    pub const fn heur_lp_raw(&self) -> u64 {
        self.heur_lp_raw
    }

    /// Returns coarse ticks attributed to heuristic LP solves.
    #[must_use]
    pub const fn heur_lp_ticks(&self) -> clock::WorkTicks {
        clock::WorkTicks::from_raw(self.heur_lp_raw)
    }

    /// Returns cumulative merged raw work across all workers and phases.
    #[must_use]
    pub const fn total_raw(&self) -> u64 {
        self.global_clock.total_raw()
    }

    /// Returns cumulative merged coarse ticks across all workers.
    #[must_use]
    pub const fn total_ticks(&self) -> clock::WorkTicks {
        self.global_clock.total_ticks()
    }

    /// Returns the underlying deterministic [`clock::GlobalClock`].
    #[must_use]
    pub const fn global_clock(&self) -> &clock::GlobalClock {
        &self.global_clock
    }

    /// Returns cumulative processed search nodes.
    #[must_use]
    pub const fn nodes_processed(&self) -> u64 {
        self.nodes_processed
    }

    /// Returns cumulative fathomed/pruned nodes.
    #[must_use]
    pub const fn nodes_pruned(&self) -> u64 {
        self.nodes_pruned
    }

    /// Returns cumulative branched nodes.
    #[must_use]
    pub const fn nodes_branched(&self) -> u64 {
        self.nodes_branched
    }

    /// Returns cumulative strong-branching child probes executed.
    #[must_use]
    pub const fn strong_probes(&self) -> u64 {
        self.strong_probes
    }

    /// Returns cumulative generated cuts.
    #[must_use]
    pub const fn cuts_generated(&self) -> u64 {
        self.cuts_generated
    }

    /// Returns cumulative applied cuts.
    #[must_use]
    pub const fn cuts_applied(&self) -> u64 {
        self.cuts_applied
    }

    /// Returns cumulative learned conflict clauses or conflict rows.
    #[must_use]
    pub const fn conflicts_learned(&self) -> u64 {
        self.conflicts_learned
    }

    /// Returns cumulative improving incumbents discovered.
    #[must_use]
    pub const fn incumbents_found(&self) -> u64 {
        self.incumbents_found
    }

    /// Returns the initial root dual lower bound, if recorded.
    #[must_use]
    pub const fn root_dual_bound(&self) -> Option<&number::Rational> {
        self.root_dual_bound.as_ref()
    }

    /// Returns the current exact dual lower bound, if known.
    #[must_use]
    pub const fn dual_bound(&self) -> Option<&number::Rational> {
        self.dual_bound.as_ref()
    }

    /// Returns the current exact incumbent upper bound, if known.
    #[must_use]
    pub const fn incumbent_bound(&self) -> Option<&number::Rational> {
        self.incumbent_bound.as_ref()
    }

    /// Returns total completed barrier epochs.
    #[must_use]
    pub const fn epochs(&self) -> u64 {
        self.epochs
    }

    /// Returns consecutive barrier epochs without dual-bound or incumbent improvement.
    #[must_use]
    pub const fn stall_epochs(&self) -> u64 {
        self.stall_epochs
    }

    /// Returns rolling heuristic-vs-node LP pressure in PPM (`0..=1_000_000`).
    #[must_use]
    pub const fn lp_pressure_ppm(&self) -> u64 {
        self.lp_pressure_ppm
    }

    /// Returns mean fractionality across sampled nodes in PPM (`0..=1_000_000`).
    #[must_use]
    pub fn avg_fractionality_ppm(&self) -> u64 {
        if self.fractionality_samples == 0 {
            return 0;
        }
        let avg = self.fractionality_ppm_sum / u128::from(self.fractionality_samples);

        u64::try_from(avg.min(u128::from(PPM_SCALE))).unwrap_or(PPM_SCALE)
    }

    /// Records the initial root relaxation dual lower bound if not yet set.
    pub fn set_root_dual_bound(&mut self, bound: number::Rational) {
        if self.root_dual_bound.is_none() {
            self.root_dual_bound = Some(bound.clone());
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
            let tighter = self.dual_bound.as_ref().is_none_or(|cur| next_dual > *cur);
            if tighter {
                self.dual_bound = Some(next_dual);
                improved = true;
            }
        }
        if let Some(next_inc) = incumbent {
            let better = self
                .incumbent_bound
                .as_ref()
                .is_none_or(|cur| next_inc < *cur);
            if better {
                self.incumbent_bound = Some(next_inc);
                improved = true;
            }
        }

        improved
    }

    /// Computes exact relative optimality gap in PPM (`(ub - lb) / max(|ub|, |lb|, 1) * 1_000_000`),
    /// returning `None` if either bound is missing.
    #[must_use]
    pub fn optimality_gap_ppm(&self) -> Option<u64> {
        let lb = self.dual_bound.as_ref()?;
        let ub = self.incumbent_bound.as_ref()?;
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
        let root_lb = self.root_dual_bound.as_ref()?;
        let cur_lb = self.dual_bound.as_ref()?;
        let ub = self.incumbent_bound.as_ref()?;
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

    /// Merges a single worker [`TelemetryDelta`] deterministically into `self`.
    pub fn merge_delta(&mut self, delta: TelemetryDelta) {
        self.merge_deltas(std::iter::once(delta));
    }

    /// Merges worker [`TelemetryDelta`] payloads deterministically in canonical [`clock::WorkerId`]
    /// order, updating [`Self::lp_pressure_ppm`] and [`clock::GlobalClock`].
    pub fn merge_deltas(&mut self, deltas: impl IntoIterator<Item = TelemetryDelta>) {
        let mut sorted: Vec<TelemetryDelta> = deltas.into_iter().collect();
        sorted.sort_by_key(TelemetryDelta::worker);

        let mut clock_deltas = Vec::new();
        for delta in sorted {
            for (dst, src) in self.phase_raw.iter_mut().zip(delta.phase_raw.iter()) {
                *dst = dst.saturating_add(*src);
            }
            self.node_lp_raw = self.node_lp_raw.saturating_add(delta.node_lp_raw);
            self.heur_lp_raw = self.heur_lp_raw.saturating_add(delta.heur_lp_raw);
            self.nodes_processed = self.nodes_processed.saturating_add(delta.nodes_processed);
            self.nodes_pruned = self.nodes_pruned.saturating_add(delta.nodes_pruned);
            self.nodes_branched = self.nodes_branched.saturating_add(delta.nodes_branched);
            self.strong_probes = self.strong_probes.saturating_add(delta.strong_probes);
            self.cuts_generated = self.cuts_generated.saturating_add(delta.cuts_generated);
            self.cuts_applied = self.cuts_applied.saturating_add(delta.cuts_applied);
            self.conflicts_learned = self
                .conflicts_learned
                .saturating_add(delta.conflicts_learned);
            self.incumbents_found = self.incumbents_found.saturating_add(delta.incumbents_found);
            self.fractionality_ppm_sum = self
                .fractionality_ppm_sum
                .saturating_add(delta.fractionality_ppm_sum);
            self.fractionality_samples = self
                .fractionality_samples
                .saturating_add(delta.fractionality_samples);
            if let Some(cd) = delta.clock_delta {
                clock_deltas.push(cd);
            }
        }

        if !clock_deltas.is_empty() {
            self.global_clock.merge_deltas(clock_deltas);
        }
        self.recompute_lp_pressure();
    }

    /// Finalizes one barrier epoch by merging `deltas`, applying canonical `dual`/`incumbent`
    /// updates, and advancing `epochs` and `stall_epochs`.
    pub fn commit_barrier_epoch(
        &mut self,
        deltas: impl IntoIterator<Item = TelemetryDelta>,
        dual: Option<number::Rational>,
        incumbent: Option<number::Rational>,
    ) {
        self.merge_deltas(deltas);
        let improved = self.update_bounds(dual, incumbent);
        self.epochs = self.epochs.saturating_add(1);
        if improved {
            self.stall_epochs = 0;
        } else {
            self.stall_epochs = self.stall_epochs.saturating_add(1);
        }
    }

    fn recompute_lp_pressure(&mut self) {
        let denom = u128::from(self.node_lp_raw.saturating_add(self.lp_floor_raw));
        let num = u128::from(self.heur_lp_raw).saturating_mul(u128::from(PPM_SCALE));
        let pressure = num
            .checked_div(denom)
            .unwrap_or(0)
            .min(u128::from(PPM_SCALE));
        self.lp_pressure_ppm = u64::try_from(pressure).unwrap_or(PPM_SCALE);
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

    use crate::telemetry;

    #[test]
    fn phase_indices_and_names_are_bijective() {
        let mut names = BTreeSet::new();
        for (idx, &phase) in telemetry::Phase::ALL.iter().enumerate() {
            assert_eq!(phase.index(), idx);
            assert_eq!(telemetry::Phase::from_index(idx), Some(phase));
            assert!(names.insert(phase.name()));
        }
        assert_eq!(telemetry::Phase::from_index(telemetry::Phase::COUNT), None);
    }

    #[test]
    fn barrier_merge_is_order_independent_and_tracks_gaps_and_stall() {
        let weights = clock::FamilyWeights::default();
        let mut c0 = clock::WorkClock::new(clock::WorkerId::new(0), weights);
        let mut c1 = clock::WorkClock::new(clock::WorkerId::new(1), weights);
        c0.record(clock::CounterFamily::Engine, 128);
        c1.record(clock::CounterFamily::Polish, 64);

        let mut d0 = telemetry::TelemetryDelta::new(clock::WorkerId::new(0));
        d0.record_node_lp(2_000);
        d0.nodes_processed = 5;
        d0.record_fractionality_ppm(400_000);
        d0.clock_delta = Some(c0.take_delta());

        let mut d1 = telemetry::TelemetryDelta::new(clock::WorkerId::new(1));
        d1.record_heur_lp(telemetry::Phase::TreeHeuristics, 1_000);
        d1.nodes_pruned = 2;
        d1.record_fractionality_ppm(600_000);
        d1.clock_delta = Some(c1.take_delta());

        let mut t_fwd = telemetry::SearchTelemetry::new(weights, 1_000);
        t_fwd.set_root_dual_bound(number::Rational::from(10));
        t_fwd.commit_barrier_epoch(
            [d0, d1],
            Some(number::Rational::from(15)),
            Some(number::Rational::from(20)),
        );

        let mut t_rev = telemetry::SearchTelemetry::new(weights, 1_000);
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
}
