//! Search-tree node execution, variable branching, pseudocost learning, conflict resolution,
//! exact candidate verification, lazy separation callbacks, and open-node storage.
//!
//! Coordinates both single-worker and multi-worker epoch-barrier branch-and-bound execution
//! through [`worker::run_node_step`], routing every relaxation operation strictly through
//! [`milp_model::lp_bridge`] without direct simplex crate coupling.
//!
//! # References
//!
//! - Tobias Achterberg (2007). *Constraint Integer Programming*. PhD thesis,
//!   Technische Universität Berlin.
//! - Tobias Achterberg, Thorsten Koch, Alexander Martin (2005). Branching rules revisited.
//!   *Operations Research Letters*, 33(1):42–54.
//! - George L. Nemhauser, Laurence A. Wolsey (1988). *Integer and Combinatorial Optimization*.
//!   Wiley-Interscience.

pub mod candidate;
pub mod candidate_lazy;
pub mod dive_runner;
pub mod eval;
pub mod explain;
pub mod learn;
pub mod probe;
pub mod pseudocost;
pub mod reduced_costs;
pub mod select;
pub mod spawn;
pub mod state;
pub mod store;
pub mod strong_cache;
pub mod trail;
mod tree_cuts;
mod validity_guard;
pub mod worker;

#[cfg(test)]
mod tree_cuts_tests;

use thiserror::Error;

use milp_core::clock;
use milp_core::domain;
use milp_core::invariant;
use milp_core::problem::{column, metadata};
use milp_core::space::node as space_node;
use milp_exact::number;
use milp_model::kernel::model;
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;

/// Shared floating-point integrality tolerance used strictly for branching and rounding steering
/// (all exact acceptance and pruning bounds rest on integer or rational arithmetic).
pub const INTEGRALITY_EPS: f64 = 1e-6;

/// Errors raised when selecting branches, managing node bounds, or executing worker node steps.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum BranchError {
    /// Branch selection was invoked with no fractional candidate variables.
    #[error("branch selection received empty candidate list")]
    EmptyCandidateSet,
    /// Invalid integer domain bound update `[lower, upper]` on column `col`.
    #[error("invalid bound update on column {}: [{lower}, {upper}]", col.get())]
    InvalidDomainBound {
        /// Target column identifier.
        col: column::Id,
        /// Lower bound requested.
        lower: i64,
        /// Upper bound requested.
        upper: i64,
    },
    /// Invalid policy configuration supplied to branching context.
    #[error("invalid branching policy parameter: {0}")]
    InvalidPolicy(#[from] policy::PolicyError),
    /// Canonical kernel model rejected candidate or domain structure.
    #[error("canonical kernel model error during branching: {0}")]
    Model(#[from] model::ModelError),
    /// LP bridge relaxation solve, basis load, or trail rewind failed.
    #[error("LP bridge session error during node execution: {0}")]
    Session(#[from] session::SessionError),
    /// Simplex basis snapshot validation or restoration failed.
    #[error("simplex basis restore failed during node execution: {0}")]
    Basis(#[from] basis::BridgeBasisError),
    /// Cooperative cancellation or deterministic budget stop requested.
    #[error("branching stopped early: {reason:?}")]
    Stopped {
        /// Deterministic stop reason.
        reason: clock::StopReason,
    },
    /// Internal branching invariant violated.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

/// Single integer domain tightening applied to a variable bound on a search child.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DomainBoundChange {
    /// Column whose bound is tightened.
    pub col: column::Id,
    /// Tightened domain side (`Lower` or `Upper`).
    pub side: domain::Side,
    /// New integer bound endpoint (`col >= bound` or `col <= bound`).
    pub bound: i64,
}

impl DomainBoundChange {
    /// Constructs a domain bound delta.
    #[must_use]
    pub const fn new(col: column::Id, side: domain::Side, bound: i64) -> Self {
        Self { col, side, bound }
    }
}

/// Branching arm direction relative to the current relaxation value.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BranchDirection {
    /// Left / down child tightening `x_j <= floor(x*)`.
    Down,
    /// Right / up child tightening `x_j >= ceil(x*)`.
    Up,
}

/// How the winning candidate score was computed during branching selection.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BranchScoreOrigin {
    /// Pure smoothed pseudocost product score using observed unit gains.
    PseudocostEstimate,
    /// Reliability weighted hybrid combining pseudocost, conflict, and inference scores.
    ConflictInferenceHybrid,
    /// Direct two-arm strong-branching probe observation.
    StrongBranchProbe,
}

/// Strong-branching probe round outcome feeding exponential zero-gain cooldown backoff.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SbRoundOutcome {
    /// At least one probe tightened bounds, proved infeasibility, or improved cutoff estimate.
    ImprovedBoundOrCutoff,
    /// All probes yielded zero bound gain; triggers exponential backoff cooldown.
    ZeroGain,
}

/// Fathoming diagnosis closing a branch-and-bound subtree without further branching.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PruneReason {
    /// Node domain or relaxation proved primal infeasible.
    Infeasible,
    /// Exact dual bound exceeded active incumbent cutoff.
    ObjectiveCutoff,
    /// Relaxation point proved integral and incumbent feasibility checks finished.
    #[expect(dead_code, reason = "reserved branching contract variant")]
    IntegralIncumbent,
    /// Global bound fixings closed the active node domain.
    #[expect(dead_code, reason = "reserved branching contract variant")]
    GlobalFixing,
}

/// Complete domain delta and estimated dual bound attached to one spawned child node.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChildBranchSpec {
    /// Branch arm direction (`Down` or `Up`).
    pub direction: BranchDirection,
    /// Primary branching variable bound delta.
    pub branching_change: DomainBoundChange,
    /// Additional reduced-cost or binary-implication domain fixings valid along this child.
    pub extra_fixings: Vec<DomainBoundChange>,
    /// Conservative or probed dual bound estimate assigned at creation.
    pub dual_bound_estimate: number::Rational,
    /// Assigned child [`space_node::NodeId`] once admitted to node queue.
    pub child_node_id: Option<space_node::NodeId>,
}

/// Fractional branching variable candidate passed into [`BranchSelector::select_branch`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct BranchCandidate {
    /// Fractional structural integer variable identifier.
    pub col: column::Id,
    /// Current floating-point relaxation value (steering only).
    pub lp_value: f64,
    /// Active column domain `[lower, upper]`.
    pub current_bounds: domain::Bounds,
    /// Normalized conflict VSIDS score scaled in parts-per-million.
    pub conflict_score_ppm: u64,
    /// Normalized domain propagation inference gain scaled in parts-per-million.
    pub inference_gain_ppm: u64,
    /// Structural branching priority class (lower rank branches first).
    pub priority_class: metadata::PriorityClass,
}

/// Winning branching decision partitioning the current node into `(down, up)` children.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchStep {
    /// Selected branching column identifier.
    pub selected_col: column::Id,
    /// Final composite selection score in parts-per-million.
    pub score_ppm: u64,
    /// Provenance category of the winning score.
    pub score_origin: BranchScoreOrigin,
    /// Down-branch child specification (`x <= floor`).
    pub down: ChildBranchSpec,
    /// Up-branch child specification (`x >= ceil`).
    pub up: ChildBranchSpec,
}

/// Outcome returned by [`BranchSelector::select_branch`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "test compatibility entry point")
)]
pub enum BranchDecision {
    /// Split node into two disjoint child branches.
    Branch(Box<BranchStep>),
    /// Fathom current node immediately due to infeasibility or dominance.
    #[cfg_attr(
        test,
        expect(dead_code, reason = "reserved branching contract variant")
    )]
    PruneNode {
        /// Exact pruning diagnosis.
        reason: PruneReason,
    },
    /// Current relaxation candidate contains no remaining fractional integer variables.
    #[cfg_attr(
        test,
        expect(dead_code, reason = "reserved branching contract variant")
    )]
    IntegralRelaxation,
}

/// Per-variable branching pseudocost arithmetic means, accumulators, and observation counts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PseudocostEntry {
    /// Arithmetic mean downward unit bound gain (parts-per-million).
    pub down_ema_ppm: u64,
    /// Arithmetic mean upward unit bound gain (parts-per-million).
    pub up_ema_ppm: u64,
    /// Cumulative observed downward unit bound gain sum (parts-per-million).
    pub down_sum_ppm: u128,
    /// Cumulative observed upward unit bound gain sum (parts-per-million).
    pub up_sum_ppm: u128,
    /// Total observed down branches or probes.
    pub down_obs: u32,
    /// Total observed up branches or probes.
    pub up_obs: u32,
    /// Cumulative sub-ticks spent probing this variable.
    pub total_probe_work_sub_ticks: u64,
}

impl PseudocostEntry {
    /// Builds a [`PseudocostEntry`] directly from directional means and observation counts.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    #[must_use]
    pub const fn from_means(
        down_mean_ppm: u64,
        up_mean_ppm: u64,
        down_obs: u32,
        up_obs: u32,
    ) -> Self {
        Self {
            down_ema_ppm: down_mean_ppm,
            up_ema_ppm: up_mean_ppm,
            down_sum_ppm: (down_mean_ppm as u128).saturating_mul(down_obs as u128),
            up_sum_ppm: (up_mean_ppm as u128).saturating_mul(up_obs as u128),
            down_obs,
            up_obs,
            total_probe_work_sub_ticks: 0,
        }
    }

    /// Returns `true` when both branching directions satisfy `min_observations`.
    #[must_use]
    pub const fn is_reliable(self, min_observations: u32) -> bool {
        self.down_obs >= min_observations && self.up_obs >= min_observations
    }

    /// Updates exponentially forgetting mean estimate from a bounded unit bound gain observation.
    pub fn record_observation(
        &mut self,
        dir: BranchDirection,
        unit_gain_ppm: u64,
        probe_work_sub_ticks: u64,
        _scoring: policy::BranchScoringPolicy,
    ) {
        let (mean, sum, obs) = match dir {
            BranchDirection::Down => (
                &mut self.down_ema_ppm,
                &mut self.down_sum_ppm,
                &mut self.down_obs,
            ),
            BranchDirection::Up => (&mut self.up_ema_ppm, &mut self.up_sum_ppm, &mut self.up_obs),
        };
        pseudocost::update_capped_ppm_side(mean, sum, obs, unit_gain_ppm);
        self.total_probe_work_sub_ticks = self
            .total_probe_work_sub_ticks
            .saturating_add(probe_work_sub_ticks);
    }

    /// Deterministically merges a peer worker's observation stats within the forgetting cap.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    pub fn merge_peer(&mut self, peer: Self) {
        pseudocost::merge_capped_ppm_side(
            &mut self.down_ema_ppm,
            &mut self.down_sum_ppm,
            &mut self.down_obs,
            peer.down_sum_ppm,
            peer.down_obs,
        );
        pseudocost::merge_capped_ppm_side(
            &mut self.up_ema_ppm,
            &mut self.up_sum_ppm,
            &mut self.up_obs,
            peer.up_sum_ppm,
            peer.up_obs,
        );
        self.total_probe_work_sub_ticks = self
            .total_probe_work_sub_ticks
            .saturating_add(peer.total_probe_work_sub_ticks);
    }
}

/// Deterministic ordered pseudocost table supporting smooth zero-gain SB backoff,
/// global directional mean priors, and order-independent peer state merging across barrier epochs.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PseudocostTable {
    seed: u64,
    entries: Vec<Option<PseudocostEntry>>,
    global_down_sum_ppm: u128,
    global_up_sum_ppm: u128,
    global_down_obs: u64,
    global_up_obs: u64,
    consecutive_sb_zero_gain: u32,
    sb_cooldown_remaining_nodes: u32,
}

fn ensure_pseudocost_slot(
    entries: &mut Vec<Option<PseudocostEntry>>,
    col: column::Id,
) -> Option<&mut PseudocostEntry> {
    let idx = col.slot();
    if idx >= entries.len() {
        entries.resize(idx.checked_add(1)?, None);
    }

    Some(
        entries
            .get_mut(idx)?
            .get_or_insert_with(PseudocostEntry::default),
    )
}

impl PseudocostTable {
    /// Creates an empty pseudocost table anchored to deterministic seed `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            entries: Vec::new(),
            global_down_sum_ppm: 0,
            global_up_sum_ppm: 0,
            global_down_obs: 0,
            global_up_obs: 0,
            consecutive_sb_zero_gain: 0,
            sb_cooldown_remaining_nodes: 0,
        }
    }

    /// Returns the deterministic perturbation/tie-break seed.
    #[expect(dead_code, reason = "retained branching contract accessor")]
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Carries the table onto a re-presolved column space: entries follow `remap`, those it drops
    /// are discarded, and the global directional priors are kept.
    #[must_use]
    pub(crate) fn remapped(&self, mut remap: impl FnMut(column::Id) -> Option<column::Id>) -> Self {
        let mut entries = Vec::new();
        for (slot, entry_opt) in self.entries.iter().enumerate() {
            let Some(entry) = entry_opt else {
                continue;
            };
            let Ok(raw_col) = u32::try_from(slot) else {
                continue;
            };
            let Some(new_col) = remap(column::Id::new(raw_col)) else {
                continue;
            };
            let new_idx = new_col.slot();
            if new_idx >= entries.len()
                && let Some(new_len) = new_idx.checked_add(1)
            {
                entries.resize(new_len, None);
            }
            if let Some(dst) = entries.get_mut(new_idx) {
                *dst = Some(*entry);
            }
        }
        Self {
            seed: self.seed,
            entries,
            global_down_sum_ppm: self.global_down_sum_ppm,
            global_up_sum_ppm: self.global_up_sum_ppm,
            global_down_obs: self.global_down_obs,
            global_up_obs: self.global_up_obs,
            consecutive_sb_zero_gain: self.consecutive_sb_zero_gain,
            sb_cooldown_remaining_nodes: self.sb_cooldown_remaining_nodes,
        }
    }

    /// Looks up pseudocost entry for `col`, if observed.
    #[must_use]
    pub fn entry(&self, col: column::Id) -> Option<&PseudocostEntry> {
        self.entries.get(col.slot()).and_then(Option::as_ref)
    }

    /// Global arithmetic mean downward unit bound gain across all observed columns (PPM),
    /// or `None` when no downward observation has been recorded.
    #[must_use]
    pub fn global_down_mean_ppm(&self) -> Option<u64> {
        (self.global_down_obs > 0).then(|| {
            u64::try_from(self.global_down_sum_ppm / u128::from(self.global_down_obs))
                .unwrap_or(u64::MAX)
        })
    }

    /// Global arithmetic mean upward unit bound gain across all observed columns (PPM),
    /// or `None` when no upward observation has been recorded.
    #[must_use]
    pub fn global_up_mean_ppm(&self) -> Option<u64> {
        (self.global_up_obs > 0).then(|| {
            u64::try_from(self.global_up_sum_ppm / u128::from(self.global_up_obs))
                .unwrap_or(u64::MAX)
        })
    }

    /// Global directional `(down_mean_ppm, up_mean_ppm)` priors across all observed columns.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    #[must_use]
    pub fn global_directional_means_ppm(&self) -> (Option<u64>, Option<u64>) {
        (self.global_down_mean_ppm(), self.global_up_mean_ppm())
    }

    /// Records a directional unit bound gain sample for `col` with asymptotic forgetting.
    pub fn record_observation(
        &mut self,
        col: column::Id,
        dir: BranchDirection,
        unit_gain_ppm: u64,
        probe_work_sub_ticks: u64,
        scoring: policy::BranchScoringPolicy,
    ) {
        let Some(entry) = ensure_pseudocost_slot(&mut self.entries, col) else {
            return;
        };
        let (old_sum, old_obs) = match dir {
            BranchDirection::Down => (entry.down_sum_ppm, entry.down_obs),
            BranchDirection::Up => (entry.up_sum_ppm, entry.up_obs),
        };
        entry.record_observation(dir, unit_gain_ppm, probe_work_sub_ticks, scoring);
        match dir {
            BranchDirection::Down => {
                self.global_down_sum_ppm = self
                    .global_down_sum_ppm
                    .saturating_sub(old_sum)
                    .saturating_add(entry.down_sum_ppm);
                self.global_down_obs = self
                    .global_down_obs
                    .saturating_sub(u64::from(old_obs))
                    .saturating_add(u64::from(entry.down_obs));
            }
            BranchDirection::Up => {
                self.global_up_sum_ppm = self
                    .global_up_sum_ppm
                    .saturating_sub(old_sum)
                    .saturating_add(entry.up_sum_ppm);
                self.global_up_obs = self
                    .global_up_obs
                    .saturating_sub(u64::from(old_obs))
                    .saturating_add(u64::from(entry.up_obs));
            }
        }
    }

    /// Updates exponential strong-branching cooldown backoff on SB round outcome.
    pub fn note_sb_round_outcome(
        &mut self,
        outcome: SbRoundOutcome,
        backoff: policy::SbBackoffPolicy,
    ) {
        if backoff.enabled.is_off() {
            self.consecutive_sb_zero_gain = 0;
            self.sb_cooldown_remaining_nodes = 0;
            return;
        }
        match outcome {
            SbRoundOutcome::ImprovedBoundOrCutoff => {
                self.consecutive_sb_zero_gain = 0;
                self.sb_cooldown_remaining_nodes = 0;
            }
            SbRoundOutcome::ZeroGain => {
                self.consecutive_sb_zero_gain = self.consecutive_sb_zero_gain.saturating_add(1);
                let trigger = backoff.zero_gain_trigger_rounds.get();
                if self.consecutive_sb_zero_gain >= trigger {
                    let excess = self
                        .consecutive_sb_zero_gain
                        .saturating_sub(trigger)
                        .min(u32::from(backoff.max_shift.get()))
                        .min(20);
                    let scaled = backoff
                        .base_cooldown_nodes
                        .get()
                        .saturating_mul(1_u32 << excess);
                    self.sb_cooldown_remaining_nodes = scaled;
                }
            }
        }
    }

    /// Returns `true` when exponential zero-gain cooldown suppresses strong branching on this node.
    #[must_use]
    pub const fn in_cooldown(&self) -> bool {
        self.sb_cooldown_remaining_nodes > 0
    }

    /// Consumes one node step of active strong-branching cooldown if active.
    pub fn step_node(&mut self) {
        self.sb_cooldown_remaining_nodes = self.sb_cooldown_remaining_nodes.saturating_sub(1);
    }

    /// Merges a peer worker's pseudocost table cleanly without hash nondeterminism.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    pub fn merge_peer(&mut self, peer: &Self) {
        if peer.entries.len() > self.entries.len() {
            self.entries.resize(peer.entries.len(), None);
        }
        for (dst_opt, src_opt) in self.entries.iter_mut().zip(peer.entries.iter()) {
            let Some(&peer_entry) = src_opt.as_ref() else {
                continue;
            };
            let entry = dst_opt.get_or_insert_with(PseudocostEntry::default);
            let old_d_sum = entry.down_sum_ppm;
            let old_d_obs = entry.down_obs;
            let old_u_sum = entry.up_sum_ppm;
            let old_u_obs = entry.up_obs;
            entry.merge_peer(peer_entry);
            self.global_down_sum_ppm = self
                .global_down_sum_ppm
                .saturating_sub(old_d_sum)
                .saturating_add(entry.down_sum_ppm);
            self.global_down_obs = self
                .global_down_obs
                .saturating_sub(u64::from(old_d_obs))
                .saturating_add(u64::from(entry.down_obs));
            self.global_up_sum_ppm = self
                .global_up_sum_ppm
                .saturating_sub(old_u_sum)
                .saturating_add(entry.up_sum_ppm);
            self.global_up_obs = self
                .global_up_obs
                .saturating_sub(u64::from(old_u_obs))
                .saturating_add(u64::from(entry.up_obs));
        }
        self.consecutive_sb_zero_gain = self
            .consecutive_sb_zero_gain
            .max(peer.consecutive_sb_zero_gain);
        self.sb_cooldown_remaining_nodes = self
            .sb_cooldown_remaining_nodes
            .max(peer.sb_cooldown_remaining_nodes);
    }
}

impl milp_model::kernel::pseudocost::PseudocostView for PseudocostTable {
    fn entry_snapshot(
        &self,
        col: column::Id,
    ) -> Option<milp_model::kernel::pseudocost::PseudocostSnapshot> {
        self.entry(col).map(|e| {
            milp_model::kernel::pseudocost::PseudocostSnapshot::new(
                e.down_ema_ppm,
                e.up_ema_ppm,
                e.down_obs,
                e.up_obs,
            )
        })
    }
}

/// Queued branch-and-bound node record holding exact domain deltas and dual bounds.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "test compatibility entry point")
)]
pub struct NodeRecord {
    /// Deterministic tree node identifier.
    pub id: space_node::NodeId,
    /// Ancestry lineage anchoring subtree-local validity.
    pub lineage: space_node::Lineage,
    /// Depth below root (`0` at root).
    pub depth: u32,
    /// Exact proved dual lower bound inherited from parent relaxation.
    pub dual_bound: number::Rational,
    /// Heuristic plunge objective estimate (used strictly for selection ordering).
    pub estimate_bound: number::Rational,
    /// Ordered domain tightenings accrued from parent to this node.
    pub pending_bound_changes: Vec<DomainBoundChange>,
}

/// Read-only branching selection context passed into [`BranchSelector::select_branch`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct BranchInput<'a> {
    /// Current search node identifier.
    pub node_id: space_node::NodeId,
    /// Search depth (`0` at root).
    pub depth: u32,
    /// Active branching and scoring policy.
    pub policy: &'a policy::BranchPolicy,
    /// Fractional integer candidates eligible for branching.
    pub candidates: &'a [BranchCandidate],
    /// Cumulative search metrics used strictly for deterministic scaling/reliability.
    pub metrics: &'a milp_model::kernel::metrics::Metrics,
}

/// Interface for deterministic variable branching selection.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "test compatibility entry point")
)]
pub trait BranchSelector: Send {
    /// Selects a branching step or fathoming decision deterministically while billing [`clock::DetClock`].
    fn select_branch(
        &mut self,
        input: BranchInput<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<BranchDecision, BranchError>;
}

/// Interface for deterministic node selection queues tracking dual lower bound guarantees.
#[expect(dead_code, reason = "retained internal node-queue contract trait")]
pub trait NodeQueue: Send {
    /// Enqueues an open node record.
    fn push(&mut self, node: NodeRecord);

    /// Pops the next node to explore according to [`policy::NodeSelectionPolicy`].
    fn pop(&mut self) -> Option<NodeRecord>;

    /// Best (minimum) exact dual lower bound remaining across all queued open nodes.
    fn best_dual_bound(&self) -> Option<number::Rational>;

    /// Number of open nodes waiting in queue.
    fn len(&self) -> usize;

    /// Returns `true` when queue contains zero open nodes.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::space::node as space_node;
    use milp_core::{clock, domain};
    use milp_cuts::pool;
    use milp_exact::number;
    use milp_model::kernel::{conflict, structure, trail as kernel_trail};
    use milp_model::policy;

    use crate::branch::{self, learn, reduced_costs, state, store, worker};

    #[test]
    fn pseudocost_ema_backoff_and_deterministic_merge_behave_smoothly() {
        let scoring = policy::BranchScoringPolicy::default();
        let backoff = policy::SbBackoffPolicy::default();
        let mut t1 = branch::PseudocostTable::new(42);
        let mut t2 = branch::PseudocostTable::new(42);
        let col = column::Id::new(3);
        let col2 = column::Id::new(4);

        t1.record_observation(col, branch::BranchDirection::Down, 500_000, 120, scoring);
        t1.record_observation(col, branch::BranchDirection::Up, 1_500_000, 120, scoring);
        t2.record_observation(col, branch::BranchDirection::Down, 900_000, 80, scoring);
        t2.record_observation(col2, branch::BranchDirection::Down, 100_000, 40, scoring);

        t1.merge_peer(&t2);
        let entry = t1.entry(col).unwrap();
        assert_eq!(entry.down_obs, 2);
        assert_eq!(entry.up_obs, 1);
        assert_eq!(entry.down_ema_ppm, 700_000);
        assert_eq!(entry.total_probe_work_sub_ticks, 320);
        assert_eq!(t1.global_down_mean_ppm(), Some(500_000));
        assert_eq!(t1.global_up_mean_ppm(), Some(1_500_000));

        // Sequential observations converge by exact arithmetic mean instead of forgetting 75% per sample.
        t1.record_observation(col, branch::BranchDirection::Down, 100_000, 0, scoring);
        let after_third = t1.entry(col).unwrap();
        assert_eq!(after_third.down_obs, 3);
        assert_eq!(after_third.down_ema_ppm, 500_000);

        for _ in 0..backoff.zero_gain_trigger_rounds.get() {
            t1.note_sb_round_outcome(branch::SbRoundOutcome::ZeroGain, backoff);
        }
        assert!(t1.in_cooldown());
        t1.note_sb_round_outcome(branch::SbRoundOutcome::ImprovedBoundOrCutoff, backoff);
        assert!(!t1.in_cooldown());
    }

    fn build_branching_problem() -> Arc<milp_core::problem::Problem> {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        // 2 x0 + 2 x1 + 2 x2 >= 3, min x0 + 2 x1 + 3 x2 -> LP optimum has x0=1, x1=0.5, x2=0
        // and both down/up arms on x1 stay feasible, yielding a clean 2-child branch!
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2), (x2, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2), (x2, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        Arc::new(mb.build().unwrap())
    }

    #[test]
    fn worker_pipeline_exports_1uip_clauses_and_enforces_prefix_determinism() {
        let prob = build_branching_problem();
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();

        let run_once = || {
            let mut w =
                worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 99, 0).unwrap();
            let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
            let mut cpool = pool::CutPool::with_capacity(128);
            let root_id = space_node::NodeId::new(0, 0);
            let mut root = store::StoredNode::new(
                root_id,
                store::NodeTreeMeta {
                    depth: 0,
                    generation: 0,
                    lineage: space_node::Lineage::root(root_id),
                    parent: None,
                    last_branch_col: None,
                },
                store::NodeBoundMeta {
                    lower: None,
                    estimate: number::Rational::zero(),
                    parent_lp_obj: None,
                },
                Vec::new(),
            );
            let spec = worker::NodeRunSpec {
                ctx: &ctx,
                global_fixings: &[],
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: &[],
                topology: worker::ExecutionTopology::SingleWorker,
                tree_cuts_enabled: policy::Switch::Off,
                metrics: None,
            };
            let res1 = {
                let mut tables = worker::NodeStepTables {
                    clauses: Some(&mut clauses),
                    cut_pool: Some(&mut cpool),
                    cancel: None,
                };
                worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap()
            };

            let x0 = column::Id::new(0);
            let x1 = column::Id::new(1);
            let global = structure::global_validity();
            let level0 = objective::LevelId::new(0);
            let _ = clauses.insert_with_lbd(
                &[
                    kernel_trail::Literal::upper(x0, 0),
                    kernel_trail::Literal::upper(x1, 0),
                ],
                global,
                1,
                level0,
                None,
                &mut w.runtime.clock,
            );
            let fix_both = [
                reduced_costs::GlobalFixing::new(x0, domain::Side::Lower, 1, global),
                reduced_costs::GlobalFixing::new(x1, domain::Side::Lower, 1, global),
            ];
            let conf_id = space_node::NodeId::new(0, 5);
            let mut conf_node = store::StoredNode::new(
                conf_id,
                store::NodeTreeMeta {
                    depth: 1,
                    generation: 0,
                    lineage: space_node::Lineage::root(conf_id),
                    parent: Some(root_id),
                    last_branch_col: Some(x0),
                },
                store::NodeBoundMeta {
                    lower: None,
                    estimate: number::Rational::zero(),
                    parent_lp_obj: None,
                },
                Vec::new(),
            );
            let conf_spec = worker::NodeRunSpec {
                global_fixings: &fix_both,
                ..spec
            };
            let mut tables = worker::NodeStepTables {
                clauses: Some(&mut clauses),
                cut_pool: Some(&mut cpool),
                cancel: None,
            };
            let conf_res =
                worker::run_node_step(&conf_spec, &mut conf_node, &mut w, &mut tables).unwrap();
            assert!(matches!(conf_res.kind, worker::NodeStepKind::Narrowed));

            let delta = w.flush_epoch_output();
            (res1, delta, w.runtime.clock.spent_sub_ticks())
        };

        let (r_a, d_a, ticks_a) = run_once();
        let (r_b, d_b, ticks_b) = run_once();

        assert_eq!(ticks_a, ticks_b);
        assert_eq!(d_a.learned_clauses, d_b.learned_clauses);
        assert!(!d_a.learned_clauses.is_empty());
        assert!(
            matches!(
                (&r_a.kind, &r_b.kind),
                (
                    worker::NodeStepKind::Branched { step: sa, children: ca },
                    worker::NodeStepKind::Branched { step: sb, children: cb },
                ) if ca.len() == 2
                    && sa == sb
                    && ca.iter().map(store::StoredNode::to_node_record).collect::<Vec<_>>()
                        == cb.iter().map(store::StoredNode::to_node_record).collect::<Vec<_>>()
            ),
            "expected identical branch decisions and child records across replays"
        );

        let mut peer_clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut replay_clk =
            clock::DetClock::new(clock::WorkerId::new(1), clock::FamilyWeights::uniform());
        let imported = learn::ConflictAnalyzer::apply_epoch_clauses(
            &mut peer_clauses,
            &d_a.learned_clauses,
            objective::LevelId::new(0),
            None,
            &mut replay_clk,
        );
        assert!(imported >= 1);
    }
}
