//! Candidate ranking and reliability strong-branching selection for LP-assisted probing.

use milp_core::clock;
use milp_core::problem::column;
use milp_core::space::node as space_node;
use milp_exact::number;
use milp_model::kernel::{metrics, regime};
use milp_model::lp_bridge::session;
use milp_model::policy;

use crate::branch::{self, probe, pseudocost, state, strong_cache, trail};

pub(crate) mod budget;
mod lp_select;
mod probe_eval;
mod scoring;

pub(super) const DEFAULT_SB_WORK_CAP_SUB_TICKS: u64 =
    clock::DetClock::work_units_to_sub_ticks(4_096);
pub(super) const MIN_SB_WORK_CAP_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(2_048);
pub(super) const SB_WARMUP_FLOOR_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(16_384);
pub(super) const DEFAULT_PROBE_MIN_PIVOTS: u32 = 32;
pub(super) const SB_PROBE_LOOKAHEAD_MULT: usize = 4;
pub(super) const SB_HARD_WORK_MULT: u64 = 3;
pub(super) const DEPTH_HALF_LIFE: u64 = 8;
pub(super) const WORKER_HEADROOM_MIN_DEPTH: u32 = 2;
pub(super) const PPM_SCALE: u64 = 1_000_000;
pub(super) const MIN_SHARE_PPM: u64 = 100_000;
pub(super) const MIN_SB_SCALE_PPM: u64 = 100_000;
pub(super) const RAMP_RATIO_LO_PPM: u64 = 150_000;
pub(super) const RAMP_RATIO_HI_PPM: u64 = 600_000;
pub(super) const RAMP_SOFT_FLOOR_OBS: u32 = 1;
pub(super) const RAMP_WARMUP_CAP_MULT: u32 = 1;
pub(super) const NEAR_BEST_ALPHA: f64 = 0.98;
pub(super) const NEAR_BEST_REL_EPS: f64 = 1e-6;
pub(super) const TIE_WEIGHT_INFER: f64 = 0.40;
pub(super) const TIE_WEIGHT_CONFLICT: f64 = 0.35;
pub(super) const TIE_WEIGHT_LOCK: f64 = 0.25;
pub(super) const PSEUDO_CUTOFF_MULT: f64 = 100.0;
pub(super) const PRE_INCUMBENT_FRAC_NUDGE: f64 = 0.05;
pub(super) const PRE_INCUMBENT_ABS_NUDGE: f64 = 1e-13;

/// Whether a verified primal incumbent cutoff is available during branch selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum IncumbentPresence {
    /// No incumbent cutoff exists yet (`cutoff == None`).
    #[default]
    Absent,
    /// An active incumbent cutoff bounds strong-branching probes.
    Present,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CandidateReliability {
    Reliable,
    PartiallyObserved,
    Uninitialized,
}

impl CandidateReliability {
    const fn is_unreliable(self) -> bool {
        !matches!(self, Self::Reliable)
    }

    const fn is_uninitialized(self) -> bool {
        matches!(self, Self::Uninitialized)
    }
}

#[derive(Clone, Copy, Debug)]
struct RankedEntry {
    cand_idx: usize,
    col: column::Id,
    score: f64,
    origin: branch::BranchScoreOrigin,
    reliability: CandidateReliability,
}

/// Reusable per-selector scratch buffers eliminating per-node heap allocations.
#[derive(Clone, Debug, Default)]
struct SelectScratch {
    eligible: Vec<usize>,
    ranked: Vec<RankedEntry>,
    probed: Vec<probe_eval::EvaluatedProbe>,
    probe_order: Vec<(column::Id, usize)>,
    eval_buf: Vec<scoring::EvalCandidateEntry>,
}

/// Whether exact incumbent ties may prune strong-branching arms or nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TiePruning {
    /// Strict equality `bound >= incumbent` prunes (`Position::Last` with empty tie objective).
    Allowed,
    /// Only strict inequality `bound > incumbent` prunes (equal objectives must still explore ties).
    Forbidden,
}

/// Verified incumbent dominance target governing strong-branching arm and node pruning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DominanceTarget<'a> {
    pub(crate) incumbent: &'a number::Rational,
    pub(crate) tie_pruning: TiePruning,
}

impl DominanceTarget<'_> {
    #[must_use]
    fn dominates(self, bound: &number::Rational) -> bool {
        match self.tie_pruning {
            TiePruning::Allowed => bound >= self.incumbent,
            TiePruning::Forbidden => bound > self.incumbent,
        }
    }
}

/// Verified rational dual bounds proved during strong-branching probes on the current node.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StrongBranchProofBounds {
    pub(crate) lifted_node_lb: Option<number::Rational>,
    pub(crate) down_proved_lb: Option<number::Rational>,
    pub(crate) up_proved_lb: Option<number::Rational>,
}

pub(crate) struct LpSelectRuntime<'a> {
    pub(crate) lp: &'a mut session::LpSession,
    pub(crate) trail: &'a mut trail::BranchTrail,
    pub(crate) learn_ctx: Option<probe::ProbeLearnContext<'a>>,
    pub(crate) dominance: Option<DominanceTarget<'a>>,
    pub(crate) proof_bounds: StrongBranchProofBounds,
}

/// Outcome returned by [`ReliabilitySelector::select_with_lp_with_learning`], capturing forced strong-branching
/// fixings that require re-solving the node relaxation before choosing a branching variable.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LpSelectOutcome {
    /// Selected two-child branching partition.
    Branch(Box<branch::BranchStep>),
    /// Proved node infeasibility or dominance during strong-branching probes.
    PruneNode {
        /// Exact pruning diagnosis.
        reason: branch::PruneReason,
    },
    /// At least one probe arm proved infeasible/cutoff, tightening all active candidates and
    /// requiring parent relaxation re-optimization after applying `fixings`.
    TightenedResolve(Vec<branch::DomainBoundChange>),
}

/// Additional LP relaxation state bundled cleanly for strong-branching candidate selection.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct LpSelectContext {
    /// Approximate relaxation objective at the current node.
    pub parent_obj: f64,
    /// Optional verified exact dual lower bound of the parent LP.
    pub cutoff: Option<i64>,
    /// Constant objective offset added when lifting simplex dual bounds to model space.
    pub obj_offset: i128,
    /// Forced-fixing resolve pass index (`0` on initial node solve, `>= 1` on re-solves).
    pub resolve_pass: usize,
    /// Optional parent hot-start hold captured before strong-branching probes run.
    pub lp_hold: Option<session::LpHold>,
    /// Optional active objective metadata for lattice-snapped strong-branch estimates.
    pub objective: Option<state::ObjectiveState>,
}

impl LpSelectContext {
    /// Creates an [`LpSelectContext`] for initial node candidate selection (`resolve_pass = 0`).
    #[must_use]
    pub const fn new(parent_obj: f64, cutoff: Option<i64>, obj_offset: i128) -> Self {
        Self {
            parent_obj,
            cutoff,
            obj_offset,
            resolve_pass: 0,
            lp_hold: None,
            objective: None,
        }
    }

    /// Sets the forced-fixing resolve pass index (`0` initial, `>= 1` after forced fixings).
    #[must_use]
    pub const fn with_resolve_pass(mut self, resolve_pass: usize) -> Self {
        self.resolve_pass = resolve_pass;
        self
    }

    /// Attaches active objective metadata so strong-branch probe estimates snap to the objective lattice.
    #[must_use]
    pub const fn with_objective(mut self, objective: state::ObjectiveState) -> Self {
        self.objective = Some(objective);
        self
    }

    #[must_use]
    pub(crate) const fn incumbent_presence(&self) -> IncumbentPresence {
        match self.cutoff {
            Some(_) => IncumbentPresence::Present,
            None => IncumbentPresence::Absent,
        }
    }
}

/// Deterministic reliability / strong / hybrid branching selector pairing
/// [`branch::PseudocostTable`] with [`branch::probe::probe_candidate_with_learning`].
#[derive(Clone, Debug)]
pub struct ReliabilitySelector {
    table: branch::PseudocostTable,
    pending: pseudocost::PendingPseudocostUpdates,
    steering: pseudocost::SteeringTable,
    steering_delta: pseudocost::SteeringDelta,
    probe_cache: strong_cache::NodeProbeCache,
    search_regime: regime::SearchRegime,
    fallback_restart_epoch: u64,
    last_fallback_node_epoch: Option<u32>,
    zero_gain_streak: u32,
    active_workers: usize,
    total_integer_cols: Option<usize>,
    scratch: SelectScratch,
}

impl ReliabilitySelector {
    /// Creates a [`ReliabilitySelector`] initialized with deterministic seed `seed`.
    #[must_use]
    pub fn new(_seed: u64) -> Self {
        Self {
            table: branch::PseudocostTable::new(),
            pending: pseudocost::PendingPseudocostUpdates::new(),
            steering: pseudocost::SteeringTable::new(),
            steering_delta: pseudocost::SteeringDelta::new(),
            probe_cache: strong_cache::NodeProbeCache::with_defaults(),
            search_regime: regime::SearchRegime::default(),
            fallback_restart_epoch: 0,
            last_fallback_node_epoch: None,
            zero_gain_streak: 0,
            active_workers: 1,
            total_integer_cols: None,
            scratch: SelectScratch::default(),
        }
    }

    /// Computes the continuous `S / L` reliability threshold in observations per direction.
    #[must_use]
    pub(crate) fn effective_reliability_threshold(
        &self,
        metrics: &metrics::Metrics,
        policy_threshold: u32,
    ) -> u32 {
        probe_eval::compute_effective_reliability_threshold(metrics, policy_threshold)
    }

    /// Derives the bounded scale-aware pre-incumbent pseudo-cutoff scale when `cutoff == None`.
    #[must_use]
    pub(crate) fn pseudo_cutoff_cap(&self, parent_obj: f64, cutoff: Option<i64>) -> Option<f64> {
        if cutoff.is_some() {
            return None;
        }
        let scale = if parent_obj.is_finite() {
            parent_obj.abs().max(1.0)
        } else {
            1.0
        };
        Some(PSEUDO_CUTOFF_MULT * scale)
    }

    fn resolve_fallback_generation(
        &mut self,
        node_id: space_node::NodeId,
        depth: u32,
        resolve_pass: usize,
    ) -> u64 {
        let ep = node_id.epoch();
        if depth == 0
            && resolve_pass == 0
            && self.last_fallback_node_epoch.is_some_and(|prev| ep <= prev)
        {
            self.fallback_restart_epoch = self.fallback_restart_epoch.saturating_add(1);
        }
        self.last_fallback_node_epoch = Some(ep);
        (self.fallback_restart_epoch << 32) | u64::from(ep)
    }

    /// Configures active worker concurrency so multi-worker epochs scale remaining SB headroom.
    pub(crate) fn set_active_workers(&mut self, workers: usize) {
        self.active_workers = workers.max(1);
    }

    /// Caches total integer column count of the active problem for reliability scaling.
    pub(crate) fn set_total_integer_cols(&mut self, count: usize) {
        self.total_integer_cols = Some(count);
    }

    /// Evicts any cached strong-branching probes recorded for `(node_gen, node_id)`.
    pub(crate) fn evict_node_probe_cache(&mut self, node_gen: u64, node_id: space_node::NodeId) {
        self.probe_cache
            .evict_node(strong_cache::NodeKey::new(node_gen, node_id));
    }

    /// Borrows the internal [`branch::PseudocostTable`].
    #[must_use]
    pub const fn table(&self) -> &branch::PseudocostTable {
        &self.table
    }

    /// Mutably borrows the internal [`branch::PseudocostTable`].
    #[must_use]
    pub fn table_mut(&mut self) -> &mut branch::PseudocostTable {
        &mut self.table
    }

    /// Borrows the worker-local full-precision [`pseudocost::SteeringTable`].
    #[must_use]
    pub(crate) const fn steering(&self) -> &pseudocost::SteeringTable {
        &self.steering
    }

    /// Replaces the synchronized steering table from coordinator barrier state.
    pub(crate) fn sync_steering(&mut self, steering: &pseudocost::SteeringTable) {
        self.steering = steering.clone();
    }

    /// Replaces the synchronized deterministic search regime snapshot from coordinator barriers.
    pub(crate) const fn sync_regime(&mut self, search_regime: regime::SearchRegime) {
        self.search_regime = search_regime;
    }

    /// Drains epoch-local steering updates accumulated since the last barrier sync.
    pub(crate) fn take_steering_delta(&mut self) -> pseudocost::SteeringDelta {
        std::mem::take(&mut self.steering_delta)
    }

    /// Records a full-precision per-unit pseudocost gain into local steering and barrier delta.
    pub(crate) fn record_observation_f64(
        &mut self,
        col: column::Id,
        dir: branch::BranchDirection,
        per_unit: f64,
    ) {
        self.steering.observe_per_unit(col, dir, per_unit);
        self.steering_delta.observations.push((col, dir, per_unit));
    }

    /// Applies a batch of VSIDS conflict bumps into local steering and barrier delta.
    pub(crate) fn record_conflict_bumps(&mut self, bumps: &[(column::Id, f64)]) {
        if bumps.is_empty() {
            return;
        }
        self.steering.step_conflict_decay();
        for &(col, w) in bumps {
            self.steering.bump_conflict(col, w);
            self.steering_delta.conflict_bumps.push((col, w));
        }
    }

    /// Records an inference count increment into local steering and barrier delta.
    pub(crate) fn record_inference_bump(&mut self, col: column::Id, count: f64) {
        if count > 0.0 && count.is_finite() {
            self.steering.record_inference(col, count);
            self.steering_delta.inference_bumps.push((col, count));
        }
    }

    /// Records the fixings propagated right after one branching decision.
    pub(crate) fn record_branch_inferences(
        &mut self,
        col: column::Id,
        dir: branch::BranchDirection,
        count: f64,
    ) {
        self.steering.observe_branch_inferences(col, dir, count);
        self.steering_delta
            .branch_inferences
            .push((col, dir, count));
    }

    /// Drains any accumulated pending pseudocost updates after epoch completion.
    pub fn take_pending(&mut self) -> pseudocost::PendingPseudocostUpdates {
        std::mem::take(&mut self.pending)
    }
}

impl ReliabilitySelector {
    fn record_sb_closure(&mut self, col: column::Id, sb_backoff: policy::SbBackoffPolicy) {
        self.steering.record_closure(col);
        self.steering_delta.closures.push(col);
        self.note_sb_round(branch::SbRoundOutcome::ImprovedBoundOrCutoff, sb_backoff);
    }

    /// Records a finished strong-branching round, extending or resetting the zero-gain streak.
    fn note_sb_round(
        &mut self,
        outcome: branch::SbRoundOutcome,
        sb_backoff: policy::SbBackoffPolicy,
    ) {
        self.zero_gain_streak = match outcome {
            branch::SbRoundOutcome::ImprovedBoundOrCutoff => 0,
            branch::SbRoundOutcome::ZeroGain => self.zero_gain_streak.saturating_add(1),
        };
        self.table.note_sb_round_outcome(outcome, sb_backoff);
        self.pending.sb_rounds.push(outcome);
    }

    fn record_probe_observations(
        &mut self,
        cand: &branch::BranchCandidate,
        parent_obj: f64,
        probe: &probe::StrongProbeOutcome,
    ) {
        let half_work = probe.work_sub_ticks / 2;
        if let probe::ProbeArmOutcome::Optimal {
            objective_approx, ..
        } = probe.down
        {
            let per_unit = pseudocost::compute_unit_gain_f64(
                cand.lp_value,
                parent_obj,
                objective_approx,
                branch::BranchDirection::Down,
            );
            let ppm = pseudocost::scoring::float_to_clamped_ppm(per_unit);
            self.table
                .record_observation(cand.col, branch::BranchDirection::Down, ppm, half_work);
            self.record_observation_f64(cand.col, branch::BranchDirection::Down, per_unit);
            self.pending
                .observations
                .push(pseudocost::PseudocostObservation {
                    col: cand.col,
                    dir: branch::BranchDirection::Down,
                    unit_gain_ppm: ppm,
                    probe_work_sub_ticks: half_work,
                });
        }
        if let probe::ProbeArmOutcome::Optimal {
            objective_approx, ..
        } = probe.up
        {
            let up_work = probe.work_sub_ticks.saturating_sub(half_work);
            let per_unit = pseudocost::compute_unit_gain_f64(
                cand.lp_value,
                parent_obj,
                objective_approx,
                branch::BranchDirection::Up,
            );
            let ppm = pseudocost::scoring::float_to_clamped_ppm(per_unit);
            self.table
                .record_observation(cand.col, branch::BranchDirection::Up, ppm, up_work);
            self.record_observation_f64(cand.col, branch::BranchDirection::Up, per_unit);
            self.pending
                .observations
                .push(pseudocost::PseudocostObservation {
                    col: cand.col,
                    dir: branch::BranchDirection::Up,
                    unit_gain_ppm: ppm,
                    probe_work_sub_ticks: up_work,
                });
        }
    }
}

#[cfg(test)]
mod tests;
