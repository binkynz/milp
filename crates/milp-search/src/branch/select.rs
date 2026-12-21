//! Candidate ranking and reliability strong-branching selection implementing both standalone
//! [`branch::BranchSelector`] and LP-assisted probing selection.

use std::sync::atomic::AtomicBool;

use milp_core::clock;
use milp_core::problem::column;
use milp_core::space::node as space_node;
use milp_exact::number;
use milp_model::kernel::{metrics, pseudocost as kpc, regime};
use milp_model::lp_bridge::session;
use milp_model::policy;

use crate::branch::{self, probe, pseudocost, state, strong_cache, trail};

mod budget;
mod lp_select;
mod probe_eval;
mod scoring;

use self::probe_eval::{
    CandidateSelectionEnv, build_branch_step, collect_eligible_candidates,
    compute_effective_reliability_threshold, regime_adjusted_scoring,
};
use self::scoring::select_near_best_candidate;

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

struct RankedCandidate<'a> {
    cand: &'a branch::BranchCandidate,
    score: f64,
    origin: branch::BranchScoreOrigin,
    reliability: CandidateReliability,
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

/// Outcome returned by [`ReliabilitySelector::select_with_lp`], capturing forced strong-branching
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

    /// Attaches a parent hot-start hold captured before strong-branching probes run.
    #[expect(dead_code, reason = "retained select context builder")]
    #[must_use]
    pub const fn with_lp_hold(mut self, lp_hold: Option<session::LpHold>) -> Self {
        self.lp_hold = lp_hold;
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
/// [`branch::PseudocostTable`] with [`probe::probe_candidate`].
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
}

impl ReliabilitySelector {
    /// Creates a [`ReliabilitySelector`] initialized with deterministic seed `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            table: branch::PseudocostTable::new(seed),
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
        }
    }

    /// Borrows the per-node strong-branching [`strong_cache::NodeProbeCache`].
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    #[must_use]
    pub const fn probe_cache(&self) -> &strong_cache::NodeProbeCache {
        &self.probe_cache
    }

    /// Computes the continuous `S / L` reliability threshold in observations per direction.
    #[must_use]
    pub(crate) fn effective_reliability_threshold(
        &self,
        metrics: &metrics::Metrics,
        policy_threshold: u32,
    ) -> u32 {
        compute_effective_reliability_threshold(metrics, policy_threshold)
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

    /// Advances node counter by one step (updating strong-branching zero-gain cooldown).
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    pub fn step_node(&mut self) {
        self.table.step_node();
    }

    /// Selects the highest-scoring candidate using reliability strong-branching probes on `lp` and `trail`,
    /// applying forced bound deductions directly onto `trail` and `lp`.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    pub fn select_with_lp(
        &mut self,
        input: branch::BranchInput<'_>,
        lp_ctx: LpSelectContext,
        lp: &mut session::LpSession,
        trail: &mut trail::BranchTrail,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<LpSelectOutcome, branch::BranchError> {
        let mut rt = LpSelectRuntime {
            lp,
            trail,
            learn_ctx: None,
            dominance: None,
            proof_bounds: StrongBranchProofBounds::default(),
        };

        self.select_with_lp_with_learning(input, lp_ctx, &mut rt, cancel, clock)
    }
}

impl branch::BranchSelector for ReliabilitySelector {
    fn select_branch(
        &mut self,
        input: branch::BranchInput<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<branch::BranchDecision, branch::BranchError> {
        if input.candidates.is_empty() {
            return Err(branch::BranchError::EmptyCandidateSet);
        }
        clock.record(
            clock::CounterFamily::Node,
            u64::try_from(input.candidates.len()).unwrap_or(u64::MAX),
        );

        let eligible = collect_eligible_candidates(&input);
        let eff_scoring = regime_adjusted_scoring(&input.policy.scoring, &self.search_regime);
        let inc_presence = if self.search_regime.incumbent_state().is_present() {
            IncumbentPresence::Present
        } else {
            IncumbentPresence::Absent
        };
        let Some(winner) = select_near_best_candidate(
            &eligible,
            &[],
            CandidateSelectionEnv {
                table: &self.table,
                steering: &self.steering,
                scoring: &eff_scoring,
                inc_presence,
                primal_urgency: self.search_regime.steering().primal_urgency,
                pseudo_cap: None,
                lock_table: None,
            },
        ) else {
            return Err(branch::BranchError::EmptyCandidateSet);
        };
        let score_ppm = pseudocost::float_to_clamped_ppm(winner.raw_score);

        let bounds = kpc::split_bounds_around_lp(
            winner.cand.lp_value,
            winner.cand.current_bounds.lower(),
            winner.cand.current_bounds.upper(),
        );
        let step = build_branch_step(
            winner.cand,
            score_ppm,
            winner.origin,
            bounds,
            (number::Rational::zero(), number::Rational::zero()),
            Vec::new(),
        );

        Ok(branch::BranchDecision::Branch(Box::new(step)))
    }
}

impl ReliabilitySelector {
    fn record_sb_closure(&mut self, col: column::Id, sb_backoff: policy::SbBackoffPolicy) {
        self.steering.record_closure(col);
        self.steering_delta.closures.push(col);
        self.zero_gain_streak = 0;
        self.table
            .note_sb_round_outcome(branch::SbRoundOutcome::ImprovedBoundOrCutoff, sb_backoff);
        self.pending
            .sb_rounds
            .push(branch::SbRoundOutcome::ImprovedBoundOrCutoff);
    }

    fn record_probe_observations(
        &mut self,
        cand: &branch::BranchCandidate,
        parent_obj: f64,
        probe: &probe::StrongProbeOutcome,
        scoring: &policy::BranchScoringPolicy,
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
            let ppm = pseudocost::float_to_clamped_ppm(per_unit);
            self.table.record_observation(
                cand.col,
                branch::BranchDirection::Down,
                ppm,
                half_work,
                *scoring,
            );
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
            let ppm = pseudocost::float_to_clamped_ppm(per_unit);
            self.table.record_observation(
                cand.col,
                branch::BranchDirection::Up,
                ppm,
                up_work,
                *scoring,
            );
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
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{column, metadata};
    use milp_core::space::node as space_node;
    use milp_exact::number;
    use milp_model::kernel::structure;
    use milp_model::policy;

    use super::budget::{
        FirstIndexCursor, SbBudget, SbBudgetContext, adaptive_probe_policy,
        cached_arm_is_productive, compute_sb_budget_with_context, decay_probe_policy,
    };
    use super::probe_eval::{
        CandidateSelectionEnv, EvaluatedProbe, ProbeEvalContext, UnprobedScoreEnv,
        apply_arm_dominance_and_lift, evaluate_probe_arms,
    };
    use super::scoring::{
        conditioned_cached_arm_gain, score_unprobed_conditioned, select_near_best_candidate,
        select_near_best_from_ranked,
    };
    use crate::branch::{
        self, BranchSelector as _, probe, pseudocost, select, state, strong_cache,
    };

    fn probe_arm_estimate(
        arm: &probe::ProbeArmOutcome,
        objective: Option<&state::ObjectiveState>,
        obj_offset: i128,
    ) -> number::Rational {
        strong_cache::CachedArmOutcome::from_probe_arm(arm)
            .model_bound_estimate(objective, obj_offset)
    }

    fn compute_sb_budget(
        input: &branch::BranchInput<'_>,
        resolve_pass: usize,
        was_in_cooldown: bool,
        total_eligible: usize,
        unreliable_count: usize,
    ) -> SbBudget {
        compute_sb_budget_with_streak(
            input,
            resolve_pass,
            was_in_cooldown,
            total_eligible,
            unreliable_count,
            0,
        )
    }

    fn compute_sb_budget_with_streak(
        input: &branch::BranchInput<'_>,
        resolve_pass: usize,
        was_in_cooldown: bool,
        total_eligible: usize,
        unreliable_count: usize,
        zero_gain_streak: u32,
    ) -> SbBudget {
        let top_unreliable_frac_ppm = if unreliable_count == 0 {
            0
        } else {
            (u64::try_from(unreliable_count)
                .unwrap_or(1)
                .saturating_mul(super::PPM_SCALE)
                / u64::try_from(total_eligible.max(1)).unwrap_or(1))
            .min(super::PPM_SCALE)
        };
        compute_sb_budget_with_context(
            input,
            SbBudgetContext {
                resolve_pass,
                was_in_cooldown,
                total_eligible,
                unreliable_count,
                total_integer_cols: total_eligible,
                zero_gain_streak,
                active_workers: 1,
                top_unreliable_frac_ppm,
            },
        )
    }

    fn arm_is_productive(arm: &probe::ProbeArmOutcome, parent_obj: f64) -> bool {
        cached_arm_is_productive(
            &strong_cache::CachedArmOutcome::from_probe_arm(arm),
            parent_obj,
        )
    }

    #[test]
    fn first_index_cursor_matches_linear_find_across_ladder() {
        for k in 1..=3_u32 {
            // Insertion-ordered keys with duplicates and gaps, queried by a sorted superset.
            let keys: Vec<u32> = (0..4 * k).map(|i| (i * 7 + k) % (3 * k)).collect();
            let mut queries: Vec<u32> = (0..4 * k).collect();
            queries.extend(keys.iter().copied());
            queries.sort_unstable();
            let mut cursor = FirstIndexCursor::new(keys.iter().copied());
            for q in queries {
                let naive = keys.iter().position(|&key| key == q);
                assert_eq!(cursor.seek(q), naive, "k={k} q={q}");
            }
        }
    }

    #[test]
    fn reliability_selector_respects_priority_and_deterministic_tiebreak() {
        let mut sel = select::ReliabilitySelector::new(7);
        let pol = policy::BranchPolicy::default();
        let metrics = milp_model::kernel::metrics::Metrics::new();
        let candidates = vec![
            branch::BranchCandidate {
                col: column::Id::new(2),
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 100,
                inference_gain_ppm: 100,
                priority_class: metadata::PriorityClass::new(2),
            },
            branch::BranchCandidate {
                col: column::Id::new(1),
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 0,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
            branch::BranchCandidate {
                col: column::Id::new(0),
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 0,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
        ];
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let decision = sel
            .select_branch(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 0,
                    policy: &pol,
                    candidates: &candidates,
                    metrics: &metrics,
                },
                &mut clk,
            )
            .unwrap();

        let branch::BranchDecision::Branch(step) = decision else {
            panic!("expected branch step");
        };
        // Priority 0 beats priority 2, and column 0 beats column 1 on equal scores.
        assert_eq!(step.selected_col, column::Id::new(0));
    }

    #[test]
    fn select_with_lp_probes_and_applies_forced_fixing_when_one_arm_fathoms() {
        use milp_model::lp_bridge::session;

        use crate::branch::trail;

        let mut mb = milp_core::problem::builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        // 2 x0 + 2 x1 >= 3, 2 x2 + 2 x3 >= 1, min x0 + 2 x1 + x2 + 2 x3 -> LP optimal
        // (x0=1, x1=0.5, x2=0.5, x3=0); probing x1<=0 fathoms -> fixes x1>=1!
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(0),
            ),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x2, 2), (x3, 2)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(1),
            ),
        )
        .unwrap();
        mb.add_level(
            milp_core::problem::objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2), (x2, 1), (x3, 2)],
            0_i64,
            milp_core::problem::objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let parent_obj = match lp
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
            .unwrap()
        {
            session::LpOutcome::Optimal {
                objective_approx, ..
            } => objective_approx,
            other => panic!("unexpected LP outcome {other:?}"),
        };

        let mut tr = trail::BranchTrail::from_problem(&prob).unwrap();
        let mut sel = select::ReliabilitySelector::new(5);
        let pol = policy::BranchPolicy::default();
        let metrics = milp_model::kernel::metrics::Metrics::new();
        let cands = vec![
            branch::BranchCandidate {
                col: x1,
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 100,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
            branch::BranchCandidate {
                col: x2,
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 10,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
        ];
        let before_ticks = clk.spent_sub_ticks();
        let out = sel
            .select_with_lp(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 0,
                    policy: &pol,
                    candidates: &cands,
                    metrics: &metrics,
                },
                select::LpSelectContext {
                    parent_obj,
                    cutoff: None,
                    obj_offset: 0,
                    resolve_pass: 0,
                    lp_hold: None,
                    objective: None,
                },
                &mut lp,
                &mut tr,
                None,
                &mut clk,
            )
            .unwrap();

        assert!(clk.spent_sub_ticks() > before_ticks);
        assert_eq!(
            out,
            select::LpSelectOutcome::TightenedResolve(vec![branch::DomainBoundChange::new(
                x1,
                domain::Side::Lower,
                1,
            )])
        );
        assert_eq!(tr.bounds(x1), Some(domain::Bounds::new(1, 1).unwrap()));
        assert_eq!(
            lp.column_bounds(x1),
            Some(domain::Bounds::new(1, 1).unwrap())
        );
    }

    #[test]
    fn honor_priority_orders_off_allows_higher_scored_lower_priority_candidate() {
        let c0 = column::Id::new(0);
        let c1 = column::Id::new(1);
        let mut pol = policy::BranchPolicy::default();
        pol.scoring.honor_priority_orders = policy::Switch::Off;

        let mut selector = select::ReliabilitySelector::new(7);
        let metrics = milp_model::kernel::metrics::Metrics::new();
        let candidates = vec![
            branch::BranchCandidate {
                col: c0,
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 100,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
            branch::BranchCandidate {
                col: c1,
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 50_000,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(5),
            },
        ];
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let decision = selector
            .select_branch(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 1,
                    policy: &pol,
                    candidates: &candidates,
                    metrics: &metrics,
                },
                &mut clk,
            )
            .unwrap();
        let branch::BranchDecision::Branch(step) = decision else {
            panic!("expected branch step");
        };
        assert_eq!(step.selected_col, c1);
    }

    #[test]
    fn lookahead_cap_limits_strong_branching_probes() {
        use milp_model::lp_bridge::session;

        use crate::branch::trail;

        let mut mb = milp_core::problem::builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2), (x2, 2)],
            domain::Range::AtLeast(3),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(0),
            ),
        )
        .unwrap();
        mb.add_level(
            milp_core::problem::objective::Sense::Minimize,
            vec![(x0, 10), (x1, 10), (x2, 10)],
            0_i64,
            milp_core::problem::objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp1 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut lp2 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk1 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut clk2 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let session::LpOutcome::Optimal {
            objective_approx: obj1,
            ..
        } = lp1
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk1)
            .unwrap()
        else {
            panic!("expected Optimal");
        };
        let _ = lp2
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk2)
            .unwrap();

        let mut tr1 = trail::BranchTrail::from_problem(&prob).unwrap();
        let mut tr2 = trail::BranchTrail::from_problem(&prob).unwrap();
        let mut sel1 = select::ReliabilitySelector::new(1);
        let mut sel2 = select::ReliabilitySelector::new(1);
        let metrics = milp_model::kernel::metrics::Metrics::new();
        let cands = vec![
            branch::BranchCandidate {
                col: x0,
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 300,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
            branch::BranchCandidate {
                col: x1,
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 200,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
            branch::BranchCandidate {
                col: x2,
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 100,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
        ];

        let mut pol1 = policy::BranchPolicy::default();
        pol1.probe.max_pivots = policy::PositiveCount::const_new(4_096);
        pol1.probe.lookahead_cap = policy::PositiveCount::const_new(1);
        let mut pol3 = policy::BranchPolicy::default();
        pol3.probe.max_pivots = policy::PositiveCount::const_new(4_096);
        pol3.probe.lookahead_cap = policy::PositiveCount::const_new(3);

        let t1_before = clk1.spent_sub_ticks();
        let t2_before = clk2.spent_sub_ticks();
        let _ = sel1
            .select_with_lp(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 0,
                    policy: &pol1,
                    candidates: &cands,
                    metrics: &metrics,
                },
                select::LpSelectContext {
                    parent_obj: obj1,
                    cutoff: None,
                    obj_offset: 0,
                    resolve_pass: 0,
                    lp_hold: None,
                    objective: None,
                },
                &mut lp1,
                &mut tr1,
                None,
                &mut clk1,
            )
            .unwrap();
        let _ = sel2
            .select_with_lp(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 0,
                    policy: &pol3,
                    candidates: &cands,
                    metrics: &metrics,
                },
                select::LpSelectContext {
                    parent_obj: obj1,
                    cutoff: None,
                    obj_offset: 0,
                    resolve_pass: 0,
                    lp_hold: None,
                    objective: None,
                },
                &mut lp2,
                &mut tr2,
                None,
                &mut clk2,
            )
            .unwrap();
        let d1 = clk1.spent_sub_ticks() - t1_before;
        let d2 = clk2.spent_sub_ticks() - t2_before;
        assert!(
            d1 < d2,
            "expected lookahead_cap=1 ({d1}) < lookahead_cap=3 ({d2})"
        );
    }

    #[test]
    fn sb_share_scaling_is_continuous_without_abort_cliff() {
        let pol = policy::BranchPolicy::default();
        let cand = branch::BranchCandidate {
            col: column::Id::new(0),
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        let cands = [cand];
        // Node LP ladder x SB/LP ratio ladder crossing the 1/4 target and the former 1/3 cliff:
        // SB stays enabled and work cap / probe limits are non-increasing in the SB share.
        for node_lp_wu in [1_000_u64, 64_000, 4_000_000] {
            for depth in [2_u32, 8, 32] {
                let mut prev: Option<(u64, usize)> = None;
                for sb_per_mille in [0_u64, 200, 250, 300, 333, 334, 400, 1_000, 4_000, 64_000] {
                    let mut m = milp_model::kernel::metrics::Metrics::new();
                    m.record_phase(
                        milp_model::kernel::metrics::Phase::NodeLp,
                        clock::DetClock::work_units_to_sub_ticks(node_lp_wu),
                    );
                    m.record_phase(
                        milp_model::kernel::metrics::Phase::StrongBranching,
                        clock::DetClock::work_units_to_sub_ticks(node_lp_wu * sb_per_mille / 1_000),
                    );
                    let input = branch::BranchInput {
                        node_id: space_node::NodeId::new(0, 0),
                        depth,
                        policy: &pol,
                        candidates: &cands,
                        metrics: &m,
                    };
                    let b = compute_sb_budget(&input, 0, false, 4, 4);
                    assert!(
                        b.allow_sb,
                        "lp={node_lp_wu} depth={depth} sb={sb_per_mille}"
                    );
                    assert!(b.work_cap >= select::MIN_SB_WORK_CAP_SUB_TICKS);
                    assert!(b.max_probes >= 1);
                    if let Some((w, p)) = prev {
                        assert!(b.work_cap <= w && b.max_probes <= p);
                    }
                    prev = Some((b.work_cap, b.max_probes));
                }
            }
        }
    }

    #[test]
    fn sb_share_gate_caps_root_lp_by_node_lp_and_scales_smoothly() {
        let mut sel = select::ReliabilitySelector::new(7);
        let pol = policy::BranchPolicy::default();
        let col = column::Id::new(0);
        let cand = branch::BranchCandidate {
            col,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        let cands = [cand];

        // RootLp contribution is capped by NodeLp: with NodeLp = 0 and RootLp = 300,000 WU,
        // effective_lp = 16,384 WU, so SB = 110,000 WU is far above its share; SB stays active at
        // every depth with work_cap bounded at <= 4,096 WU.
        let mut m = milp_model::kernel::metrics::Metrics::new();
        m.record_phase(
            milp_model::kernel::metrics::Phase::RootLp,
            clock::DetClock::work_units_to_sub_ticks(300_000),
        );
        m.record_phase(
            milp_model::kernel::metrics::Phase::StrongBranching,
            clock::DetClock::work_units_to_sub_ticks(110_000),
        );

        let depth0_input = branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 0,
            policy: &pol,
            candidates: &cands,
            metrics: &m,
        };
        let b0 = compute_sb_budget(&depth0_input, 0, false, 4, 4);
        assert!(b0.allow_sb);
        assert!(b0.work_cap >= select::MIN_SB_WORK_CAP_SUB_TICKS);
        assert!(b0.work_cap <= select::DEFAULT_SB_WORK_CAP_SUB_TICKS);

        // Single-candidate non-root nodes skip SB (root allows 1-candidate probing for forced fixings).
        let depth1_input = branch::BranchInput {
            depth: 1,
            ..depth0_input
        };
        let b_single = compute_sb_budget(&depth1_input, 0, false, 1, 1);
        assert!(!b_single.allow_sb);
        let b_single_root = compute_sb_budget(&depth0_input, 0, false, 1, 1);
        assert!(b_single_root.allow_sb);
        let b1_multi = compute_sb_budget(&depth1_input, 0, false, 4, 4);
        assert!(b1_multi.allow_sb);

        let depth2_input = branch::BranchInput {
            depth: 2,
            ..depth0_input
        };
        let b2 = compute_sb_budget(&depth2_input, 0, false, 4, 4);
        assert!(b2.allow_sb);
        assert_eq!(b2.work_cap, select::MIN_SB_WORK_CAP_SUB_TICKS);

        // Once NodeLp grows to 400,000 WU (effective_lp = 400k + min(300k, 400k) + 16,384 = 716,384),
        // SB is within its share again, and reliability scaling reduces probes.
        let mut m_with_node = m.clone();
        m_with_node.record_phase(
            milp_model::kernel::metrics::Phase::NodeLp,
            clock::DetClock::work_units_to_sub_ticks(400_000),
        );
        let depth3_input = branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 3,
            policy: &pol,
            candidates: &cands,
            metrics: &m_with_node,
        };
        let depth3_unrel = compute_sb_budget(&depth3_input, 0, false, 4, 4);
        let depth3_half_rel = compute_sb_budget(&depth3_input, 0, false, 4, 2);
        assert!(depth3_unrel.allow_sb);
        assert!(depth3_half_rel.max_probes < depth3_unrel.max_probes);
        assert!(depth3_unrel.work_cap <= select::DEFAULT_SB_WORK_CAP_SUB_TICKS);

        let depth8_input = branch::BranchInput {
            depth: 8,
            ..depth3_input
        };

        // Resolve pass 1 halves max_probes cleanly while resolve_pass >= 2 disables SB.
        let pass0 = compute_sb_budget(&depth8_input, 0, false, 4, 4);
        let pass1_within = compute_sb_budget(&depth8_input, 1, false, 4, 4);
        let pass2_within = compute_sb_budget(&depth8_input, 2, false, 4, 4);
        let pass2_depth0 = compute_sb_budget(&depth0_input, 2, false, 4, 4);
        assert!(pass1_within.allow_sb);
        assert!(pass1_within.max_probes < pass0.max_probes);
        assert!(!pass2_within.allow_sb);
        assert!(!pass2_depth0.allow_sb);

        // Huge RootLp alone (400,000 WU, NodeLp = 0) must NOT subsidize SB at depth >= 2: the
        // work cap stays at its throttled minimum.
        let mut m_root_rich = milp_model::kernel::metrics::Metrics::new();
        m_root_rich.record_phase(
            milp_model::kernel::metrics::Phase::RootLp,
            clock::DetClock::work_units_to_sub_ticks(400_000),
        );
        m_root_rich.record_phase(
            milp_model::kernel::metrics::Phase::StrongBranching,
            clock::DetClock::work_units_to_sub_ticks(110_000),
        );
        let b_root_rich = compute_sb_budget(
            &branch::BranchInput {
                metrics: &m_root_rich,
                ..depth2_input
            },
            0,
            false,
            4,
            4,
        );
        assert!(b_root_rich.allow_sb);
        assert_eq!(b_root_rich.work_cap, select::MIN_SB_WORK_CAP_SUB_TICKS);

        // Large RootLp (64,000 vs 640,000 WU) with NodeLp = 0 must NOT inflate work_cap above 4,096 WU.
        let mut m_small = milp_model::kernel::metrics::Metrics::new();
        m_small.record_phase(
            milp_model::kernel::metrics::Phase::RootLp,
            clock::DetClock::work_units_to_sub_ticks(64_000),
        );
        let mut m_large = milp_model::kernel::metrics::Metrics::new();
        m_large.record_phase(
            milp_model::kernel::metrics::Phase::RootLp,
            clock::DetClock::work_units_to_sub_ticks(640_000),
        );
        let b_small = compute_sb_budget(
            &branch::BranchInput {
                metrics: &m_small,
                ..depth0_input
            },
            0,
            false,
            4,
            4,
        );
        let b_large = compute_sb_budget(
            &branch::BranchInput {
                metrics: &m_large,
                ..depth0_input
            },
            0,
            false,
            4,
            4,
        );
        assert_eq!(b_small.work_cap, select::DEFAULT_SB_WORK_CAP_SUB_TICKS);
        assert_eq!(b_large.work_cap, select::DEFAULT_SB_WORK_CAP_SUB_TICKS);
        let _ = &mut sel;
    }

    #[test]
    fn zero_gain_probes_trigger_sb_cooldown_and_batch_multiple_forced_fixings() {
        use milp_model::lp_bridge::session;

        use crate::branch::trail;

        let mut mb = milp_core::problem::builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        // Constraint forces x0=1 when x0<=0 fails, while x1 and x2 remain fractional.
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 1), (x2, 1)],
            domain::Range::AtLeast(3),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(0),
            ),
        )
        .unwrap();
        mb.add_level(
            milp_core::problem::objective::Sense::Minimize,
            vec![(x0, 1), (x1, 0), (x2, 0)],
            0_i64,
            milp_core::problem::objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let parent_obj = match lp
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
            .unwrap()
        {
            session::LpOutcome::Optimal {
                objective_approx, ..
            } => objective_approx,
            other => panic!("unexpected LP outcome {other:?}"),
        };

        let mut tr = trail::BranchTrail::from_problem(&prob).unwrap();
        let mut sel = select::ReliabilitySelector::new(3);
        let pol = policy::BranchPolicy::default();
        let metrics = milp_model::kernel::metrics::Metrics::new();
        let cands = vec![
            branch::BranchCandidate {
                col: x0,
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 1_000,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
            branch::BranchCandidate {
                col: x1,
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 100,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
            branch::BranchCandidate {
                col: x2,
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 10,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
        ];

        // Probing x0 triggers TightenedResolve and suppresses stale `parent_obj` pseudocost
        // recording for x1.
        let out = sel
            .select_with_lp(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 0,
                    policy: &pol,
                    candidates: &cands,
                    metrics: &metrics,
                },
                select::LpSelectContext::new(parent_obj, None, 0),
                &mut lp,
                &mut tr,
                None,
                &mut clk,
            )
            .unwrap();
        assert_eq!(
            out,
            select::LpSelectOutcome::TightenedResolve(vec![branch::DomainBoundChange::new(
                x0,
                domain::Side::Lower,
                1,
            )])
        );
        assert!(sel.table().entry(x0).is_some());
        assert!(sel.table().entry(x1).is_none());

        // Zero-gain arms must classify as ZeroGain and activate cooldown after trigger rounds.
        let zero_arm = crate::branch::probe::ProbeArmOutcome::Optimal {
            objective_approx: 10.0,
            safe_bound: None,
            gain: 0.0,
        };
        assert!(!arm_is_productive(&zero_arm, 10.0));
        for _ in 0..pol.sb_backoff.zero_gain_trigger_rounds.get() {
            sel.table_mut()
                .note_sb_round_outcome(branch::SbRoundOutcome::ZeroGain, pol.sb_backoff);
        }
        assert!(sel.table().in_cooldown());

        // Root (depth 0) keeps full lookahead, while deeper nodes decay smoothly by depth and
        // `combined_scale_ppm`.
        let root_budget = compute_sb_budget(
            &branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 0,
                policy: &pol,
                candidates: &cands,
                metrics: &metrics,
            },
            0,
            false,
            cands.len(),
            cands.len(),
        );
        assert_eq!(root_budget.eff_lookahead, 8);
        assert_eq!(root_budget.max_probes, 32);

        let shallow_budget = compute_sb_budget(
            &branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 2,
                policy: &pol,
                candidates: &cands,
                metrics: &metrics,
            },
            0,
            false,
            cands.len(),
            cands.len(),
        );
        assert!(shallow_budget.eff_lookahead < root_budget.eff_lookahead);
        assert!(shallow_budget.max_probes < root_budget.max_probes);

        let mid_budget = compute_sb_budget(
            &branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 6,
                policy: &pol,
                candidates: &cands,
                metrics: &metrics,
            },
            0,
            false,
            cands.len(),
            cands.len(),
        );
        assert!(mid_budget.eff_lookahead <= shallow_budget.eff_lookahead);
        assert!(mid_budget.max_probes < shallow_budget.max_probes);

        let deep_budget = compute_sb_budget(
            &branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 7,
                policy: &pol,
                candidates: &cands,
                metrics: &metrics,
            },
            0,
            false,
            cands.len(),
            cands.len(),
        );
        assert!(deep_budget.eff_lookahead <= mid_budget.eff_lookahead);
        assert!(deep_budget.max_probes <= mid_budget.max_probes);

        let shallow_reliable = compute_sb_budget(
            &branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 2,
                policy: &pol,
                candidates: &cands,
                metrics: &metrics,
            },
            0,
            false,
            cands.len(),
            0,
        );
        assert!(shallow_reliable.eff_lookahead < shallow_budget.eff_lookahead);
        assert!(shallow_reliable.max_probes < shallow_budget.max_probes);

        // At depth >= 9, lookahead and probe counts remain >= 1 so SB stays active when unreliable
        // candidates remain.
        let very_deep_budget = compute_sb_budget(
            &branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 9,
                policy: &pol,
                candidates: &cands,
                metrics: &metrics,
            },
            0,
            false,
            cands.len(),
            cands.len(),
        );
        assert!(very_deep_budget.eff_lookahead >= 1);
        assert!(very_deep_budget.max_probes >= 1);
        assert!(very_deep_budget.allow_sb);

        // Zero-gain streak halves `work_cap` cleanly while honoring the 2,048 WU floor.
        let mut rich_metrics = milp_model::kernel::metrics::Metrics::new();
        rich_metrics.record_phase(
            milp_model::kernel::metrics::Phase::NodeLp,
            clock::DetClock::work_units_to_sub_ticks(32_768),
        );
        let streak0 = compute_sb_budget_with_streak(
            &branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 0,
                policy: &pol,
                candidates: &cands,
                metrics: &rich_metrics,
            },
            0,
            false,
            cands.len(),
            cands.len(),
            0,
        );
        let streak2 = compute_sb_budget_with_streak(
            &branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 0,
                policy: &pol,
                candidates: &cands,
                metrics: &rich_metrics,
            },
            0,
            false,
            cands.len(),
            cands.len(),
            2,
        );
        let streak8 = compute_sb_budget_with_streak(
            &branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 0,
                policy: &pol,
                candidates: &cands,
                metrics: &rich_metrics,
            },
            0,
            false,
            cands.len(),
            cands.len(),
            8,
        );
        assert!(streak2.work_cap < streak0.work_cap);
        assert_eq!(streak8.work_cap, select::MIN_SB_WORK_CAP_SUB_TICKS);

        // Reset trail and LP back to initial optimal state before cooldown/backoff checks.
        let mut tr_cd = trail::BranchTrail::from_problem(&prob).unwrap();
        let mut lp_cd = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let _ = lp_cd
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
            .unwrap();

        // Depth 1 preserves active cooldown and zero_gain_streak without resetting them; depth 0
        // bypasses cooldown without clearing zero_gain_streak on a zero-gain round.
        let mut sel_shallow = select::ReliabilitySelector::new(3);
        for _ in 0..pol.sb_backoff.zero_gain_trigger_rounds.get() {
            sel_shallow
                .table_mut()
                .note_sb_round_outcome(branch::SbRoundOutcome::ZeroGain, pol.sb_backoff);
        }
        sel_shallow.zero_gain_streak = 3;
        assert!(sel_shallow.table().in_cooldown());
        let two_cands = [
            branch::BranchCandidate {
                col: x1,
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 100,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
            branch::BranchCandidate {
                col: x2,
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 50,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
        ];
        let _ = sel_shallow
            .select_with_lp(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 1,
                    policy: &pol,
                    candidates: &two_cands,
                    metrics: &metrics,
                },
                select::LpSelectContext::new(1.0, None, 0),
                &mut lp_cd,
                &mut tr_cd,
                None,
                &mut clk,
            )
            .unwrap();
        assert!(sel_shallow.table().in_cooldown());
        assert_eq!(sel_shallow.zero_gain_streak, 3);

        // Depth 0 bypasses cooldown to probe, and zero-gain candidates emit ZeroGain.
        let _ = sel_shallow
            .select_with_lp(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 0,
                    policy: &pol,
                    candidates: &two_cands,
                    metrics: &metrics,
                },
                select::LpSelectContext::new(1.0, None, 0),
                &mut lp_cd,
                &mut tr_cd,
                None,
                &mut clk,
            )
            .unwrap();
        assert_eq!(sel_shallow.zero_gain_streak, 4);
        let pending = sel_shallow.take_pending();
        assert!(
            pending
                .sb_rounds
                .contains(&branch::SbRoundOutcome::ZeroGain)
        );

        // Probing zero-gain candidates at depth >= 3 triggers cooldown up to policy.sb_backoff.max_shift
        // (default 5 -> 4 << 5 = 128 nodes max).
        let mut sel_cd = select::ReliabilitySelector::new(5);
        for _ in 0..pol.sb_backoff.zero_gain_trigger_rounds.get() {
            let _ = sel_cd
                .select_with_lp(
                    branch::BranchInput {
                        node_id: space_node::NodeId::new(0, 0),
                        depth: 3,
                        policy: &pol,
                        candidates: &two_cands,
                        metrics: &metrics,
                    },
                    select::LpSelectContext::new(1.0, None, 0),
                    &mut lp_cd,
                    &mut tr_cd,
                    None,
                    &mut clk,
                )
                .unwrap();
        }
        assert!(sel_cd.table().in_cooldown());

        let mut pol_cooldown = pol;
        pol_cooldown.scoring.reliability_threshold = policy::PositiveCount::const_new(32);
        for _ in 0..pol_cooldown
            .sb_backoff
            .zero_gain_trigger_rounds
            .get()
            .saturating_add(6)
        {
            if sel_cd.table().in_cooldown() {
                for _ in 0..128 {
                    sel_cd.step_node();
                }
                assert!(!sel_cd.table().in_cooldown());
            }
            let _ = sel_cd
                .select_with_lp(
                    branch::BranchInput {
                        node_id: space_node::NodeId::new(0, 0),
                        depth: 3,
                        policy: &pol_cooldown,
                        candidates: &two_cands,
                        metrics: &metrics,
                    },
                    select::LpSelectContext::new(1.0, None, 0),
                    &mut lp_cd,
                    &mut tr_cd,
                    None,
                    &mut clk,
                )
                .unwrap();
        }
        assert!(sel_cd.table().in_cooldown());
        for _ in 0..64 {
            sel_cd.step_node();
        }
        assert!(sel_cd.table().in_cooldown());
        for _ in 0..64 {
            sel_cd.step_node();
        }
        assert!(!sel_cd.table().in_cooldown());
    }

    #[test]
    fn forced_fixing_stops_probing_immediately_without_stale_probes() {
        use milp_model::lp_bridge::session;

        use crate::branch::trail;

        let mut mb = milp_core::problem::builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        // Two independent implications: 2 x0 + 2 x1 >= 3 and 2 x2 + 2 x3 >= 3.
        // Probing x1 and x3 fixes BOTH x1>=1 and x3>=1 in one batch while suppressing stale
        // `parent_obj` pseudocost recording on x3.
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(0),
            ),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x2, 2), (x3, 2)],
            domain::Range::AtLeast(3),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(1),
            ),
        )
        .unwrap();
        mb.add_level(
            milp_core::problem::objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2), (x2, 1), (x3, 2)],
            0_i64,
            milp_core::problem::objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let session::LpOutcome::Optimal {
            objective_approx: parent_obj,
            ..
        } = lp
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
            .unwrap()
        else {
            panic!("expected Optimal");
        };

        let mut tr = trail::BranchTrail::from_problem(&prob).unwrap();
        let mut sel = select::ReliabilitySelector::new(11);
        let pol = policy::BranchPolicy::default();
        let metrics = milp_model::kernel::metrics::Metrics::new();
        let cands = vec![
            branch::BranchCandidate {
                col: x1,
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 100,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
            branch::BranchCandidate {
                col: x3,
                lp_value: 0.5,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 50,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            },
        ];

        let out = sel
            .select_with_lp(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 0,
                    policy: &pol,
                    candidates: &cands,
                    metrics: &metrics,
                },
                select::LpSelectContext::new(parent_obj, None, 0),
                &mut lp,
                &mut tr,
                None,
                &mut clk,
            )
            .unwrap();
        assert_eq!(
            out,
            select::LpSelectOutcome::TightenedResolve(vec![branch::DomainBoundChange::new(
                x1,
                domain::Side::Lower,
                1,
            )])
        );
        assert!(sel.table().entry(x1).is_some());
        assert!(sel.table().entry(x3).is_none());
    }

    #[test]
    fn adaptive_probe_policy_uses_max_pivots_at_shallow_depths() {
        let def = policy::BranchProbePolicy::default();
        let root = adaptive_probe_policy(def, 0, 0);
        let mid = adaptive_probe_policy(def, 8, 0);
        let deep = adaptive_probe_policy(def, 64, 0);
        assert_eq!(root.base_pivots, def.max_pivots);
        assert!(mid.base_pivots.get() < root.base_pivots.get());
        assert!(deep.base_pivots.get() < mid.base_pivots.get());
        assert!(deep.base_pivots.get() >= def.base_pivots.get());
    }

    #[test]
    fn decayed_probe_policy_never_drops_below_min_pivots_or_collapses_max_pivots() {
        let def = policy::BranchProbePolicy::default();
        for streak in [0, 1, 2, 5, 8, 16] {
            let decayed = decay_probe_policy(def, streak);
            assert!(
                decayed.base_pivots.get() >= select::DEFAULT_PROBE_MIN_PIVOTS,
                "streak {streak} decayed base_pivots to {}",
                decayed.base_pivots.get()
            );
            assert!(
                decayed.max_pivots.get() > decayed.base_pivots.get(),
                "streak {streak} collapsed max_pivots ({}) vs base_pivots ({})",
                decayed.max_pivots.get(),
                decayed.base_pivots.get()
            );
        }
    }

    #[test]
    fn probe_arm_estimate_snaps_integer_and_grid_objectives() {
        use milp_core::problem::{builder, objective};
        use milp_exact::number;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let obj_id = mb.objective(vec![(x0, 6)]).unwrap();
        mb.level(objective::Level::new(
            obj_id,
            3_i128,
            Some(3_i128),
            objective::HoldRule::exact(),
            None,
            objective::Position::Last,
        ))
        .unwrap();
        let prob = mb.build().unwrap();
        let obj_state = state::ObjectiveState::from_problem(&prob, 0);

        let arm = probe::ProbeArmOutcome::Optimal {
            objective_approx: 1.5,
            safe_bound: Some(number::Rational::new(7, 2).unwrap()),
            gain: 1.0,
        };
        // 7/2 + 3 = 13/2 = 6.5 -> snapped to grid=3 => 9.
        let est = probe_arm_estimate(&arm, Some(&obj_state), obj_state.offset);
        assert_eq!(est, number::Rational::from(9_i128));

        // Partial safe bound on Unsolved also snaps cleanly.
        let partial = probe::ProbeArmOutcome::Unsolved {
            partial_bound: Some(number::Rational::new(7, 2).unwrap()),
        };
        assert_eq!(
            probe_arm_estimate(&partial, Some(&obj_state), obj_state.offset),
            number::Rational::from(9_i128)
        );
    }

    #[test]
    fn reliability_scaling_uses_total_integer_cols_and_worker_headroom() {
        let mut sel = select::ReliabilitySelector::new(7);
        sel.set_active_workers(4);
        assert_eq!(sel.active_workers, 4);
        sel.set_total_integer_cols(100);
        assert_eq!(sel.total_integer_cols, Some(100));

        let pol = policy::BranchPolicy::default();
        let cand = branch::BranchCandidate {
            col: column::Id::new(0),
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        let cands = [cand];
        let mut m = milp_model::kernel::metrics::Metrics::new();
        m.record_phase(
            milp_model::kernel::metrics::Phase::NodeLp,
            clock::DetClock::work_units_to_sub_ticks(90_000),
        );
        m.record_phase(
            milp_model::kernel::metrics::Phase::StrongBranching,
            clock::DetClock::work_units_to_sub_ticks(26_000),
        );
        let input = branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 2,
            policy: &pol,
            candidates: &cands,
            metrics: &m,
        };

        // Only 2 of 4 fractional candidates unreliable: scaling over 100 total integer columns keeps
        // full probe budget compared to scaling over 4 fractional columns.
        let small_denom = compute_sb_budget_with_context(
            &input,
            SbBudgetContext {
                resolve_pass: 0,
                was_in_cooldown: false,
                total_eligible: 4,
                unreliable_count: 0,
                total_integer_cols: 4,
                zero_gain_streak: 0,
                active_workers: 1,
                top_unreliable_frac_ppm: 0,
            },
        );
        let wide_denom = compute_sb_budget_with_context(
            &input,
            SbBudgetContext {
                resolve_pass: 0,
                was_in_cooldown: false,
                total_eligible: 4,
                unreliable_count: 0,
                total_integer_cols: 100,
                zero_gain_streak: 0,
                active_workers: 1,
                top_unreliable_frac_ppm: 0,
            },
        );
        assert!(wide_denom.max_probes > small_denom.max_probes);

        let multi_worker = compute_sb_budget_with_context(
            &input,
            SbBudgetContext {
                resolve_pass: 0,
                was_in_cooldown: false,
                total_eligible: 4,
                unreliable_count: 4,
                total_integer_cols: 100,
                zero_gain_streak: 0,
                active_workers: 4,
                top_unreliable_frac_ppm: 1_000_000,
            },
        );
        assert!(multi_worker.work_cap < wide_denom.work_cap);
        assert!(multi_worker.work_cap >= select::MIN_SB_WORK_CAP_SUB_TICKS);
    }

    #[test]
    fn multi_worker_sb_scales_continuously_across_the_share_and_worker_ladder() {
        let pol = policy::BranchPolicy::default();
        let cand = branch::BranchCandidate {
            col: column::Id::new(0),
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        let cands = [cand];
        let budget = |node_lp_wu: u64, sb_per_mille: u64, workers: usize| {
            let mut m = milp_model::kernel::metrics::Metrics::new();
            m.record_phase(
                milp_model::kernel::metrics::Phase::NodeLp,
                clock::DetClock::work_units_to_sub_ticks(node_lp_wu),
            );
            m.record_phase(
                milp_model::kernel::metrics::Phase::StrongBranching,
                clock::DetClock::work_units_to_sub_ticks(node_lp_wu * sb_per_mille / 1_000),
            );
            let input = branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 4,
                policy: &pol,
                candidates: &cands,
                metrics: &m,
            };
            compute_sb_budget_with_context(
                &input,
                SbBudgetContext {
                    resolve_pass: 0,
                    was_in_cooldown: false,
                    total_eligible: 4,
                    unreliable_count: 4,
                    total_integer_cols: 4,
                    zero_gain_streak: 0,
                    active_workers: workers,
                    top_unreliable_frac_ppm: 1_000_000,
                },
            )
        };
        for node_lp_wu in [64_000_u64, 256_000, 1_024_000] {
            for workers in [1_usize, 2, 4, 8] {
                let mut prev: Option<u64> = None;
                for sb_per_mille in [0_u64, 200, 250, 300, 333, 334, 400, 1_000] {
                    let b = budget(node_lp_wu, sb_per_mille, workers);
                    assert!(b.allow_sb, "lp={node_lp_wu} w={workers} sb={sb_per_mille}");
                    if let Some(p) = prev {
                        // Non-increasing in the share, and no step across the former 1/3 cliff
                        // beyond what the share itself moves (334/333 < 1.01).
                        assert!(b.work_cap <= p);
                        if sb_per_mille == 334 {
                            assert!(b.work_cap.saturating_mul(101) >= p.saturating_mul(100));
                        }
                    }
                    if workers > 1 {
                        assert!(
                            b.work_cap <= budget(node_lp_wu, sb_per_mille, workers / 2).work_cap
                        );
                    }
                    prev = Some(b.work_cap);
                }
            }
        }
    }

    fn make_test_cand(
        col: column::Id,
        lp_value: f64,
        conflict_score_ppm: u64,
        inference_gain_ppm: u64,
    ) -> branch::BranchCandidate {
        branch::BranchCandidate {
            col,
            lp_value,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm,
            inference_gain_ppm,
            priority_class: metadata::PriorityClass::new(0),
        }
    }

    #[test]
    fn continuous_sl_reliability_ramp_has_zero_cliff_across_low_and_high_lp_ladders() {
        let sel = select::ReliabilitySelector::new(17);

        // Verify zero step cliff around `SB_WARMUP_FLOOR_SUB_TICKS` (16_384 WU) across low/high LP.
        let lo_wu = 16_384_u64;
        for node_lp_wu in [0_u64, 1_000, 16_384, 64_000, 256_000] {
            let mut prev_thr: Option<u32> = None;
            let mut sb_wu = 0_u64;
            let max_sb_wu = node_lp_wu.saturating_mul(2).max(lo_wu * 4);
            while sb_wu <= max_sb_wu {
                let mut m = milp_model::kernel::metrics::Metrics::new();
                m.record_phase(
                    milp_model::kernel::metrics::Phase::NodeLp,
                    clock::DetClock::work_units_to_sub_ticks(node_lp_wu),
                );
                m.record_phase(
                    milp_model::kernel::metrics::Phase::StrongBranching,
                    clock::DetClock::work_units_to_sub_ticks(sb_wu),
                );
                let thr = sel.effective_reliability_threshold(&m, 4);
                assert!((1..=4).contains(&thr));
                if let Some(prev) = prev_thr {
                    assert!(
                        thr <= prev && prev - thr <= 1,
                        "node_lp={node_lp_wu} sb={sb_wu}: prev={prev} -> thr={thr}"
                    );
                }
                prev_thr = Some(thr);
                sb_wu = sb_wu.saturating_add(1_024);
            }
            let mut m_at = milp_model::kernel::metrics::Metrics::new();
            m_at.record_phase(
                milp_model::kernel::metrics::Phase::NodeLp,
                clock::DetClock::work_units_to_sub_ticks(node_lp_wu),
            );
            m_at.record_phase(
                milp_model::kernel::metrics::Phase::StrongBranching,
                clock::DetClock::work_units_to_sub_ticks(lo_wu),
            );
            let mut m_plus1 = m_at.clone();
            m_plus1.record_phase(milp_model::kernel::metrics::Phase::StrongBranching, 1);
            assert_eq!(
                sel.effective_reliability_threshold(&m_at, 4),
                sel.effective_reliability_threshold(&m_plus1, 4),
                "cliff at lo_wu + 1 sub-tick for node_lp={node_lp_wu}"
            );
        }

        let empty = milp_model::kernel::metrics::Metrics::new();
        assert_eq!(sel.effective_reliability_threshold(&empty, 1), 1);
        assert_eq!(
            sel.effective_reliability_threshold(&empty, 32),
            pseudocost::EFFECTIVE_SAMPLE_CAP
        );
    }

    #[test]
    fn adaptive_lookahead_patience_scales_with_uninitialized_top_fraction() {
        let pol = policy::BranchPolicy::default();
        let cands = [make_test_cand(column::Id::new(0), 0.5, 0, 0)];
        let mut metrics = milp_model::kernel::metrics::Metrics::new();
        metrics.record_phase(
            milp_model::kernel::metrics::Phase::NodeLp,
            clock::DetClock::work_units_to_sub_ticks(256_000),
        );
        let input = branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 1,
            policy: &pol,
            candidates: &cands,
            metrics: &metrics,
        };
        let mk_ctx = |frac| SbBudgetContext {
            resolve_pass: 0,
            was_in_cooldown: false,
            total_eligible: 16,
            unreliable_count: 8,
            total_integer_cols: 16,
            zero_gain_streak: 0,
            active_workers: 1,
            top_unreliable_frac_ppm: frac,
        };
        let sparse = compute_sb_budget_with_context(&input, mk_ctx(1_000_000));
        let seasoned = compute_sb_budget_with_context(&input, mk_ctx(0));
        assert!(sparse.eff_lookahead > seasoned.eff_lookahead);
        assert!(seasoned.eff_lookahead >= 1);
    }

    #[test]
    fn probe_cache_hits_same_stamp_misses_after_fixing_and_avoids_phantom_cooldown() {
        use milp_core::problem::{builder, constraint, objective};
        use milp_model::lp_bridge::session;

        use crate::branch::trail;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x2, 2), (x3, 2)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2), (x2, 1), (x3, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let session::LpOutcome::Optimal {
            objective_approx: parent_obj,
            ..
        } = lp
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
            .unwrap()
        else {
            panic!("expected Optimal");
        };

        let mut tr = trail::BranchTrail::from_problem(&prob).unwrap();
        let mut sel = select::ReliabilitySelector::new(9);
        let pol = policy::BranchPolicy::default();
        let metrics = milp_model::kernel::metrics::Metrics::new();
        let node_id = space_node::NodeId::new(1, 7);

        // Pre-seed cache for (epoch=1, seq=7) at resolve_pass=0 so pass 1 with identical cuts/trail
        // hits cleanly with zero LP pivots and zero phantom ZeroGain cooldown increments.
        let cands_branch = vec![
            make_test_cand(x2, 0.5, 500_000, 0),
            make_test_cand(x3, 0.5, 100_000, 0),
        ];
        sel.probe_cache.insert(
            strong_cache::NodeKey::new(1, node_id),
            x2,
            strong_cache::CachedProbeEntry {
                floor_val: 0,
                ceil_val: 1,
                parent_obj,
                down_gain: 1.0,
                up_gain: 2.0,
                down: strong_cache::CachedArmOutcome::Optimal {
                    objective_approx: parent_obj + 1.0,
                    safe_bound: None,
                    gain: 1.0,
                },
                up: strong_cache::CachedArmOutcome::Optimal {
                    objective_approx: parent_obj + 2.0,
                    safe_bound: None,
                    gain: 2.0,
                },
                probe_stamp: strong_cache::LpChangeStamp::new(0, 0, None, 0),
                last_access_seq: 0,
            },
        );
        // Set x3 above warm-up reliability threshold (`hi_obs = 8`) so only x2 is probed (hitting cache -> probes_done == 0).
        for _ in 0..8 {
            sel.table_mut().record_observation(
                x3,
                branch::BranchDirection::Down,
                0,
                0,
                pol.scoring,
            );
            sel.table_mut()
                .record_observation(x3, branch::BranchDirection::Up, 0, 0, pol.scoring);
        }
        let pivots_before = lp.counters().pivots;
        let _ = sel.take_pending();
        let out_cached = sel
            .select_with_lp(
                branch::BranchInput {
                    node_id,
                    depth: 1,
                    policy: &pol,
                    candidates: &cands_branch,
                    metrics: &metrics,
                },
                select::LpSelectContext::new(parent_obj, None, 0).with_resolve_pass(1),
                &mut lp,
                &mut tr,
                None,
                &mut clk,
            )
            .unwrap();
        assert!(matches!(out_cached, select::LpSelectOutcome::Branch(_)));
        assert_eq!(lp.counters().pivots, pivots_before);
        assert_eq!(sel.probe_cache().stats().hits_refined, 1);
        assert!(sel.take_pending().sb_rounds.is_empty());
        assert!(sel.probe_cache().is_empty());

        // When TightenedResolve mutates trail_len (`0 -> 1`), pass 1 MUST miss cleanly so stale
        // Optimal probes from before the fixing are re-probed rather than served blindly.
        let mut sel2 = select::ReliabilitySelector::new(10);
        let cands_tighten = vec![
            make_test_cand(x2, 0.5, 500_000, 0),
            make_test_cand(x1, 0.5, 100_000, 0),
        ];
        let out_tight = sel2
            .select_with_lp(
                branch::BranchInput {
                    node_id,
                    depth: 1,
                    policy: &pol,
                    candidates: &cands_tighten,
                    metrics: &metrics,
                },
                select::LpSelectContext::new(parent_obj, None, 0),
                &mut lp,
                &mut tr,
                None,
                &mut clk,
            )
            .unwrap();
        assert!(matches!(
            out_tight,
            select::LpSelectOutcome::TightenedResolve(_)
        ));
        assert_eq!(sel2.probe_cache().len(), 2);
        let out_after_fix = sel2
            .select_with_lp(
                branch::BranchInput {
                    node_id,
                    depth: 1,
                    policy: &pol,
                    candidates: &cands_tighten,
                    metrics: &metrics,
                },
                select::LpSelectContext::new(parent_obj, None, 0).with_resolve_pass(1),
                &mut lp,
                &mut tr,
                None,
                &mut clk,
            )
            .unwrap();
        assert!(matches!(out_after_fix, select::LpSelectOutcome::Branch(_)));
        assert_eq!(sel2.probe_cache().stats().hits_refined, 0);
        assert!(sel2.probe_cache().stats().misses >= 1);
        assert!(sel2.probe_cache().is_empty());

        // CleanFrontier restart resetting epoch back to 1 clears prior epoch's stale cache.
        sel2.probe_cache.insert(
            strong_cache::NodeKey::new(0, space_node::NodeId::new(1, 7)),
            x2,
            strong_cache::CachedProbeEntry {
                floor_val: 0,
                ceil_val: 1,
                parent_obj,
                down_gain: 1.0,
                up_gain: 2.0,
                down: strong_cache::CachedArmOutcome::Optimal {
                    objective_approx: parent_obj + 1.0,
                    safe_bound: None,
                    gain: 1.0,
                },
                up: strong_cache::CachedArmOutcome::Optimal {
                    objective_approx: parent_obj + 2.0,
                    safe_bound: None,
                    gain: 2.0,
                },
                probe_stamp: strong_cache::LpChangeStamp::new(0, 0, None, 0),
                last_access_seq: 0,
            },
        );
        let mut tr_fresh = trail::BranchTrail::from_problem(&prob).unwrap();
        let _ = sel2
            .select_with_lp(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(1, 0),
                    depth: 0,
                    policy: &pol,
                    candidates: &[make_test_cand(x2, 0.5, 100, 0)],
                    metrics: &metrics,
                },
                select::LpSelectContext::new(parent_obj, None, 0),
                &mut lp,
                &mut tr_fresh,
                None,
                &mut clk,
            )
            .unwrap();
        assert!(sel2.probe_cache().is_empty());
    }

    #[test]
    fn near_best_tie_break_pre_incumbent_conditioning_and_mode_purity_hold() {
        let mut sel = select::ReliabilitySelector::new(5);
        let pol = policy::BranchPolicy::default();
        let metrics = milp_model::kernel::metrics::Metrics::new();

        // Near-best tie-breaking (default alpha = 0.98) breaks `(1000^2 >= 0.98 * 1005^2)` via LockTable + scores.
        let mut lock_mb = milp_core::problem::builder::Builder::new();
        let _l0 = lock_mb.add_binary().unwrap();
        let l1 = lock_mb.add_binary().unwrap();
        let l2 = lock_mb.add_binary().unwrap();
        lock_mb
            .add_linear_domain(
                vec![(l1, 1), (l2, 1)],
                domain::Range::Equal(1),
                milp_core::problem::constraint::Origin::Model(
                    milp_core::problem::constraint::Tag::new(0),
                ),
            )
            .unwrap();
        let lock_prob = lock_mb.build().unwrap();
        let lock_km = milp_model::kernel::model::Model::from_problem(&lock_prob).unwrap();
        let mut lock_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let extracted_struct = structure::Structure::extract_from_model(&lock_km, &mut lock_clk);
        let candidates = [
            make_test_cand(column::Id::new(0), 0.5, 0, 0),
            make_test_cand(column::Id::new(1), 0.5, 800_000, 800_000),
            make_test_cand(column::Id::new(2), 0.5, 1_000_000, 1_000_000),
        ];
        for (idx, mean) in [(0_u32, 1_005_000_u64), (1, 1_000_000), (2, 400_000)] {
            let col = column::Id::new(idx);
            sel.table_mut().record_observation(
                col,
                branch::BranchDirection::Down,
                mean,
                0,
                pol.scoring,
            );
            sel.table_mut().record_observation(
                col,
                branch::BranchDirection::Up,
                mean,
                0,
                pol.scoring,
            );
        }
        let cand_refs: Vec<&branch::BranchCandidate> = candidates.iter().collect();
        let lock_win = select_near_best_candidate(
            &cand_refs,
            &[],
            CandidateSelectionEnv {
                table: sel.table(),
                steering: sel.steering(),
                scoring: &pol.scoring,
                inc_presence: select::IncumbentPresence::Present,
                primal_urgency: 1.0,
                pseudo_cap: None,
                lock_table: Some(&extracted_struct.locks),
            },
        )
        .unwrap();
        assert_eq!(lock_win.cand.col, column::Id::new(1));

        // Large-scale gains via `BranchSelector::select_branch` must NOT compress against cap=100 (Finding 3).
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut big_sel = select::ReliabilitySelector::new(6);
        big_sel.record_observation_f64(column::Id::new(0), branch::BranchDirection::Down, 10_000.0);
        big_sel.record_observation_f64(column::Id::new(0), branch::BranchDirection::Up, 10_000.0);
        big_sel.record_observation_f64(
            column::Id::new(1),
            branch::BranchDirection::Down,
            100_000.0,
        );
        big_sel.record_observation_f64(column::Id::new(1), branch::BranchDirection::Up, 100_000.0);
        let big_cands = [
            make_test_cand(column::Id::new(0), 0.5, 1_000_000, 1_000_000),
            make_test_cand(column::Id::new(1), 0.5, 0, 0),
        ];
        let branch::BranchDecision::Branch(big_step) = big_sel
            .select_branch(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 1,
                    policy: &pol,
                    candidates: &big_cands,
                    metrics: &metrics,
                },
                &mut clk,
            )
            .unwrap()
        else {
            panic!("expected Branch");
        };
        assert_eq!(big_step.selected_col, column::Id::new(1));

        // Pre-incumbent `Fathomed` arm must strictly beat high finite `Optimal` gain (> 2*cap) (Finding 3).
        let cap = sel.pseudo_cutoff_cap(1.0, None);
        assert_eq!(sel.pseudo_cutoff_cap(10.0, Some(20)), None);
        let mk_probe = |col, down, up| probe::StrongProbeOutcome {
            col,
            floor_val: 0,
            ceil_val: 1,
            down,
            up,
            combined_score: 0.0,
            combined_score_ppm: 1,
            work_sub_ticks: 100,
        };
        let mk_opt = |g| probe::ProbeArmOutcome::Optimal {
            objective_approx: 1.0 + g,
            safe_bound: None,
            gain: g,
        };
        let ctx_absent = ProbeEvalContext {
            parent_obj: 1.0,
            pseudo_cap: cap,
            inc_presence: select::IncumbentPresence::Absent,
            primal_urgency: 1.0,
            scoring: &pol.scoring,
        };
        let tables = (sel.table(), sel.steering());
        let fathomed_arm = probe::ProbeArmOutcome::Infeasible {
            exact_bounds_only: true,
        };
        let f_down = strong_cache::CachedArmOutcome::from_probe_arm(&fathomed_arm);
        let opt_400 = strong_cache::CachedArmOutcome::from_probe_arm(&mk_opt(400.0));
        let opt_200 = strong_cache::CachedArmOutcome::from_probe_arm(&mk_opt(200.0));
        let ev_fathomed = evaluate_probe_arms(
            candidates.first().unwrap(),
            (0, 1),
            (&f_down, &opt_200),
            (None, None),
            tables,
            ctx_absent,
        );
        let ev_400 = evaluate_probe_arms(
            candidates.get(1).unwrap(),
            (0, 1),
            (&opt_400, &opt_200),
            (None, None),
            tables,
            ctx_absent,
        );
        assert!(ev_fathomed.conditioned_score > ev_400.conditioned_score);

        // Symmetric smooth pseudo-cutoff: (1000, 1000) > (500, 500) unprobed, big-M (1e9, 0.01) < balanced (5, 5).
        let p_big_m = mk_probe(column::Id::new(0), mk_opt(1e9), mk_opt(0.01));
        let p_bal = mk_probe(column::Id::new(1), mk_opt(5.0), mk_opt(5.0));
        let ev_big_m = evaluate_probe_arms(
            candidates.first().unwrap(),
            (0, 1),
            (
                &strong_cache::CachedArmOutcome::from_probe_arm(&p_big_m.down),
                &strong_cache::CachedArmOutcome::from_probe_arm(&p_big_m.up),
            ),
            (None, None),
            tables,
            ctx_absent,
        );
        let ev_bal = evaluate_probe_arms(
            candidates.get(1).unwrap(),
            (0, 1),
            (
                &strong_cache::CachedArmOutcome::from_probe_arm(&p_bal.down),
                &strong_cache::CachedArmOutcome::from_probe_arm(&p_bal.up),
            ),
            (None, None),
            tables,
            ctx_absent,
        );
        assert!(ev_bal.conditioned_score > ev_big_m.conditioned_score);

        let mut sym_sel = select::ReliabilitySelector::new(7);
        let c_probed = make_test_cand(column::Id::new(0), 0.5, 0, 0);
        let c_unprobed = make_test_cand(column::Id::new(1), 0.5, 0, 0);
        sym_sel.table_mut().record_observation(
            c_unprobed.col,
            branch::BranchDirection::Down,
            1_000_000_000,
            0,
            pol.scoring,
        );
        sym_sel.table_mut().record_observation(
            c_unprobed.col,
            branch::BranchDirection::Up,
            1_000_000_000,
            0,
            pol.scoring,
        );
        let opt_1000 = strong_cache::CachedArmOutcome::from_probe_arm(&mk_opt(1000.0));
        let probed_eval = evaluate_probe_arms(
            &c_probed,
            (0, 1),
            (&opt_1000, &opt_1000),
            (None, None),
            (sym_sel.table(), sym_sel.steering()),
            ctx_absent,
        );
        let winner = select_near_best_candidate(
            &[&c_probed, &c_unprobed],
            &[probed_eval],
            CandidateSelectionEnv {
                table: sym_sel.table(),
                steering: sym_sel.steering(),
                scoring: &pol.scoring,
                inc_presence: select::IncumbentPresence::Absent,
                primal_urgency: 1.0,
                pseudo_cap: cap,
                lock_table: None,
            },
        )
        .unwrap();
        assert_eq!(winner.cand.col, c_probed.col);

        // Small-scale scores (`5e-10` vs `1e-12`) must not collapse to tie_score via unscaled eps.
        let mut small_sel = select::ReliabilitySelector::new(13);
        let c_hi = make_test_cand(column::Id::new(0), 0.5, 0, 0);
        let c_lo = make_test_cand(column::Id::new(1), 0.5, 1_000_000, 1_000_000);
        small_sel.record_observation_f64(c_hi.col, branch::BranchDirection::Down, 4.5e-5);
        small_sel.record_observation_f64(c_hi.col, branch::BranchDirection::Up, 4.5e-5);
        small_sel.record_observation_f64(c_lo.col, branch::BranchDirection::Down, 1e-6);
        small_sel.record_observation_f64(c_lo.col, branch::BranchDirection::Up, 1e-6);
        let branch::BranchDecision::Branch(small_step) = small_sel
            .select_branch(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 1,
                    policy: &pol,
                    candidates: &[c_hi, c_lo],
                    metrics: &metrics,
                },
                &mut clk,
            )
            .unwrap()
        else {
            panic!("expected Branch");
        };
        assert_eq!(small_step.selected_col, column::Id::new(0));

        // HybridBranchMode::Pseudocost stays pure: ignores fractionality and inference nudges.
        let mut pure_pol = pol;
        pure_pol.scoring.mode = policy::HybridBranchMode::Pseudocost;
        let pure_hi = make_test_cand(column::Id::new(0), 0.1, 0, 0);
        let pure_lo = make_test_cand(column::Id::new(1), 0.5, 1_000_000, 1_000_000);
        let mut pure_sel = select::ReliabilitySelector::new(19);
        pure_sel.record_observation_f64(pure_hi.col, branch::BranchDirection::Down, 10.0);
        pure_sel.record_observation_f64(pure_hi.col, branch::BranchDirection::Up, 1.0);
        pure_sel.record_observation_f64(pure_lo.col, branch::BranchDirection::Down, 1.0);
        pure_sel.record_observation_f64(pure_lo.col, branch::BranchDirection::Up, 1.0);
        let branch::BranchDecision::Branch(pure_step) = pure_sel
            .select_branch(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 1,
                    policy: &pure_pol,
                    candidates: &[pure_hi, pure_lo],
                    metrics: &metrics,
                },
                &mut clk,
            )
            .unwrap()
        else {
            panic!("expected Branch");
        };
        assert_eq!(pure_step.selected_col, column::Id::new(0));
    }

    #[test]
    fn select_with_lp_preserves_l_vs_2l_prefix_determinism() {
        use milp_core::problem::{builder, constraint, objective};
        use milp_model::lp_bridge::session;

        use crate::branch::trail;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2), (x2, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 2), (x1, 3), (x2, 4)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let pol = policy::BranchPolicy::default();
        let metrics = milp_model::kernel::metrics::Metrics::new();

        let run_seq = |extra_step: bool| {
            let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let session::LpOutcome::Optimal {
                objective_approx: parent_obj,
                ..
            } = lp
                .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
                .unwrap()
            else {
                panic!("expected Optimal");
            };
            let mut tr = trail::BranchTrail::from_problem(&prob).unwrap();
            let mut sel = select::ReliabilitySelector::new(42);
            let cands = vec![
                make_test_cand(x0, 0.5, 100, 200),
                make_test_cand(x1, 0.5, 100, 200),
            ];
            let first = sel
                .select_with_lp(
                    branch::BranchInput {
                        node_id: space_node::NodeId::new(0, 1),
                        depth: 0,
                        policy: &pol,
                        candidates: &cands,
                        metrics: &metrics,
                    },
                    select::LpSelectContext::new(parent_obj, None, 0),
                    &mut lp,
                    &mut tr,
                    None,
                    &mut clk,
                )
                .unwrap();
            let prefix_ticks = clk.spent_sub_ticks();
            let prefix_table = sel.table().clone();
            if extra_step {
                let _ = sel
                    .select_with_lp(
                        branch::BranchInput {
                            node_id: space_node::NodeId::new(0, 2),
                            depth: 1,
                            policy: &pol,
                            candidates: &cands,
                            metrics: &metrics,
                        },
                        select::LpSelectContext::new(parent_obj, None, 0),
                        &mut lp,
                        &mut tr,
                        None,
                        &mut clk,
                    )
                    .unwrap();
            }
            (first, prefix_ticks, prefix_table)
        };

        let (r_l, t_l, tab_l) = run_seq(false);
        let (r_2l, t_2l, tab_2l) = run_seq(true);
        assert_eq!(r_l, r_2l);
        assert_eq!(t_l, t_2l);
        assert_eq!(tab_l, tab_2l);
    }

    #[test]
    fn cached_unsolved_arm_does_not_inflate_zero_pseudocost_or_override_steering_global_mean() {
        let pol = policy::BranchPolicy::default();
        let cand = make_test_cand(column::Id::new(0), 0.5, 0, 0);
        let other = column::Id::new(1);

        // Case 1: observed 0.0 pseudocost on `cand.col` while `other` gives large global mean (200.0).
        // `CachedArmOutcome::Unsolved` must return `0.0` (the direct `pseudocost::estimate`),
        // never inflated to `global_fallback_mean * step`.
        let mut table_obs = branch::PseudocostTable::new(1);
        table_obs.record_observation(cand.col, branch::BranchDirection::Down, 0, 1, pol.scoring);
        table_obs.record_observation(
            other,
            branch::BranchDirection::Down,
            200_000_000,
            1,
            pol.scoring,
        );
        let mut steering_obs = pseudocost::SteeringTable::new();
        steering_obs.observe_per_unit(cand.col, branch::BranchDirection::Down, 0.0);
        steering_obs.observe_per_unit(other, branch::BranchDirection::Down, 200.0);

        let unsolved = strong_cache::CachedArmOutcome::Unsolved {
            partial_bound: None,
        };
        let ctx_present = ProbeEvalContext {
            parent_obj: 10.0,
            pseudo_cap: None,
            inc_presence: select::IncumbentPresence::Present,
            primal_urgency: 0.5,
            scoring: &pol.scoring,
        };
        let gain_zero = conditioned_cached_arm_gain(
            &unsolved,
            None,
            &cand,
            branch::BranchDirection::Down,
            (&table_obs, &steering_obs),
            ctx_present,
        );
        assert!(
            gain_zero.abs() < 1e-12,
            "observed 0.0 pseudocost must not be inflated to global mean, got {gain_zero}"
        );

        // Case 2: empty `PseudocostTable` while `SteeringTable::global_mean` is smaller (`0.25`)
        // than `PseudocostTable::global_fallback_mean` (`1.0`). Must respect `SteeringTable::global_mean`.
        let empty_table = branch::PseudocostTable::new(2);
        let mut small_steering = pseudocost::SteeringTable::new();
        small_steering.observe_per_unit(other, branch::BranchDirection::Down, 0.25);

        let gain_steering = conditioned_cached_arm_gain(
            &unsolved,
            None,
            &cand,
            branch::BranchDirection::Down,
            (&empty_table, &small_steering),
            ctx_present,
        );
        let expected = 0.25 * 0.5;
        assert!(
            (gain_steering - expected).abs() < 1e-12,
            "empty table must respect SteeringTable::global_mean * step ({expected}), got {gain_steering}"
        );
    }

    #[test]
    fn sync_regime_steers_branch_scoring_between_absent_and_tight_gap() {
        let pol = policy::BranchPolicy::default();
        let metrics = milp_model::kernel::metrics::Metrics::new();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        // Candidate 0 has high conflict score; Candidate 1 has high inference gain.
        let c_conf = make_test_cand(column::Id::new(0), 0.5, 900_000, 100_000);
        let c_infer = make_test_cand(column::Id::new(1), 0.5, 100_000, 900_000);

        let mut sel = select::ReliabilitySelector::new(7);
        // Equal observed pseudocosts so hybrid conflict vs inference weights decide the winner.
        for col in [c_conf.col, c_infer.col] {
            for dir in [branch::BranchDirection::Down, branch::BranchDirection::Up] {
                sel.record_observation_f64(col, dir, 1.0);
                sel.table_mut()
                    .record_observation(col, dir, 1_000_000, 1, pol.scoring);
            }
        }

        // Tight gap -> higher dual_weight -> favors conflict-heavy candidate 0.
        let r_tight = milp_model::kernel::regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(101.0),
            Some(0),
            Some(100.0),
            &metrics,
            0,
            milp_model::kernel::regime::RegimeConfig::default(),
        );
        sel.sync_regime(r_tight);
        let branch::BranchDecision::Branch(step_tight) = sel
            .select_branch(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 1),
                    depth: 1,
                    policy: &pol,
                    candidates: &[c_conf.clone(), c_infer.clone()],
                    metrics: &metrics,
                },
                &mut clk,
            )
            .unwrap()
        else {
            panic!("expected Branch");
        };
        assert_eq!(step_tight.selected_col, c_conf.col);

        // Wide gap with equal conflict vs inference policy weights -> higher primal_weight -> favors inference-heavy candidate 1.
        let mut equal_pol = pol;
        equal_pol.scoring.conflict_weight_per_mille = policy::PerMille::const_clamped(200);
        equal_pol.scoring.inference_weight_per_mille = policy::PerMille::const_clamped(200);
        let r_wide = milp_model::kernel::regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(10_000.0),
            Some(0),
            Some(100.0),
            &metrics,
            0,
            milp_model::kernel::regime::RegimeConfig::default(),
        );
        sel.sync_regime(r_wide);
        let branch::BranchDecision::Branch(step_wide) = sel
            .select_branch(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 2),
                    depth: 1,
                    policy: &equal_pol,
                    candidates: &[c_conf, c_infer.clone()],
                    metrics: &metrics,
                },
                &mut clk,
            )
            .unwrap()
        else {
            panic!("expected Branch");
        };
        assert_eq!(step_wide.selected_col, c_infer.col);
    }

    #[test]
    fn exact_sb_dominance_tie_pruning_and_disjunctive_lifting_across_ladder() {
        use milp_core::problem::objective;
        use milp_model::lp_bridge::session;

        use crate::branch::trail;

        // Helper proving fractional/lattice dominance and TiePruning without LP noise.
        let mut mb_grid = milp_core::problem::builder::Builder::new();
        let gx0 = mb_grid.add_binary().unwrap();
        let gx1 = mb_grid.add_binary().unwrap();
        let obj_id = mb_grid.objective(vec![(gx0, 2), (gx1, 2)]).unwrap();
        mb_grid
            .level(objective::Level::new(
                obj_id,
                0_i128,
                Some(2_i128),
                objective::HoldRule::exact(),
                None,
                objective::Position::Last,
            ))
            .unwrap();
        let grid_prob = mb_grid.build().unwrap();
        let obj_grid = state::ObjectiveState::from_problem(&grid_prob, 0);
        assert_eq!(obj_grid.objective_grid, Some(2));
        let lp_ctx = select::LpSelectContext::new(0.0, None, 0).with_objective(obj_grid);
        let mut proof_bounds = select::StrongBranchProofBounds::default();
        let cand = make_test_cand(column::Id::new(0), 0.5, 0, 0);
        // Raw rational 5/2 snaps to 4 on even integer grid.
        let arm_5_2 = strong_cache::CachedArmOutcome::Optimal {
            objective_approx: 2.5,
            safe_bound: Some(number::Rational::new(5, 2).unwrap()),
            gain: 2.5,
        };
        let arm_4 = strong_cache::CachedArmOutcome::Optimal {
            objective_approx: 4.0,
            safe_bound: Some(number::Rational::from(4_i64)),
            gain: 4.0,
        };
        let mut ev_allowed = EvaluatedProbe {
            col: cand.col,
            floor_val: 0,
            ceil_val: 1,
            down: arm_5_2.clone(),
            up: arm_4.clone(),
            conditioned_score: 1.0,
        };
        let inc_4 = number::Rational::from(4_i64);
        apply_arm_dominance_and_lift(
            &mut ev_allowed,
            &lp_ctx,
            Some(select::DominanceTarget {
                incumbent: &inc_4,
                tie_pruning: select::TiePruning::Allowed,
            }),
            &mut proof_bounds,
        );
        assert!(ev_allowed.down.is_fathomed());
        assert!(ev_allowed.up.is_fathomed());
        assert_eq!(proof_bounds.lifted_node_lb, Some(inc_4.clone()));

        let mut ev_forbidden = EvaluatedProbe {
            col: cand.col,
            floor_val: 0,
            ceil_val: 1,
            down: arm_5_2,
            up: arm_4,
            conditioned_score: 1.0,
        };
        let mut pb_forbid = select::StrongBranchProofBounds::default();
        apply_arm_dominance_and_lift(
            &mut ev_forbidden,
            &lp_ctx,
            Some(select::DominanceTarget {
                incumbent: &inc_4,
                tie_pruning: select::TiePruning::Forbidden,
            }),
            &mut pb_forbid,
        );
        assert!(!ev_forbidden.down.is_fathomed());
        assert!(!ev_forbidden.up.is_fathomed());
        assert_eq!(pb_forbid.lifted_node_lb, Some(inc_4));

        // Single-arm fractional cutoff promotes `TightenedResolve`, two-arm cutoff promotes `PruneNode`.
        let mut mb = milp_core::problem::builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let c_cont = mb.add_continuous(0_i64, 10_i64).unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (c_cont, 2)],
            domain::Range::AtLeast(3),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(0),
            ),
        )
        .unwrap();
        let p_obj_id = mb.objective(vec![(x0, 2), (c_cont, 2)]).unwrap();
        mb.level(objective::Level::new(
            p_obj_id,
            0_i128,
            None,
            objective::HoldRule::exact(),
            None,
            objective::Position::Last,
        ))
        .unwrap();
        let prob = mb.build().unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let session::LpOutcome::Optimal {
            objective_approx: obj_p,
            ..
        } = lp
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
            .unwrap()
        else {
            panic!("expected Optimal");
        };
        let mut tr = trail::BranchTrail::from_problem(&prob).unwrap();
        let mut sel_sb = select::ReliabilitySelector::new(7);
        let pol = policy::BranchPolicy::default();
        let metrics = milp_model::kernel::metrics::Metrics::new();
        // LP minimum is 3; down arm x0=0 gives 3, up arm x0=1 gives 3 (equal at obj=3).
        // With incumbent = 5/2 (< 3) and NO integer lp_cutoff, both arms are cutoff by rational DominanceTarget.
        let inc_frac = number::Rational::new(5, 2).unwrap();
        let cand0 = make_test_cand(x0, 0.5, 0, 0);
        let mut rt_prune = select::LpSelectRuntime {
            lp: &mut lp,
            trail: &mut tr,
            learn_ctx: None,
            dominance: Some(select::DominanceTarget {
                incumbent: &inc_frac,
                tie_pruning: select::TiePruning::Allowed,
            }),
            proof_bounds: select::StrongBranchProofBounds::default(),
        };
        let prune_out = sel_sb
            .select_with_lp_with_learning(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 10),
                    depth: 0,
                    policy: &pol,
                    candidates: &[cand0],
                    metrics: &metrics,
                },
                select::LpSelectContext::new(obj_p, None, 0),
                &mut rt_prune,
                None,
                &mut clk,
            )
            .unwrap();
        assert_eq!(
            prune_out,
            select::LpSelectOutcome::PruneNode {
                reason: branch::PruneReason::ObjectiveCutoff
            }
        );

        // Single-arm fractional cutoff promotes `TightenedResolve` when down=2 < 7/2 and up=5 >= 7/2.
        let mut mb_single = milp_core::problem::builder::Builder::new();
        let sx0 = mb_single.add_binary().unwrap();
        let sc = mb_single.add_continuous(0_i64, 10_i64).unwrap();
        mb_single
            .add_linear_domain(
                vec![(sc, 1)],
                domain::Range::AtLeast(2),
                milp_core::problem::constraint::Origin::Model(
                    milp_core::problem::constraint::Tag::new(0),
                ),
            )
            .unwrap();
        mb_single
            .add_level(
                objective::Sense::Minimize,
                vec![(sx0, 3), (sc, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let p_single = mb_single.build().unwrap();
        let mut lp_single = session::LpSession::from_problem(&p_single, lp_pol).unwrap();
        let mut tr_single = trail::BranchTrail::from_problem(&p_single).unwrap();
        let mut sel_single = select::ReliabilitySelector::new(7);
        let inc_single = number::Rational::new(7, 2).unwrap();
        let mut rt_single = select::LpSelectRuntime {
            lp: &mut lp_single,
            trail: &mut tr_single,
            learn_ctx: None,
            dominance: Some(select::DominanceTarget {
                incumbent: &inc_single,
                tie_pruning: select::TiePruning::Allowed,
            }),
            proof_bounds: select::StrongBranchProofBounds::default(),
        };
        let single_out = sel_single
            .select_with_lp_with_learning(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 11),
                    depth: 0,
                    policy: &pol,
                    candidates: &[make_test_cand(sx0, 0.5, 0, 0)],
                    metrics: &metrics,
                },
                select::LpSelectContext::new(2.0, None, 0),
                &mut rt_single,
                None,
                &mut clk,
            )
            .unwrap();
        assert_eq!(
            single_out,
            select::LpSelectOutcome::TightenedResolve(vec![branch::DomainBoundChange::new(
                sx0,
                domain::Side::Upper,
                0
            )])
        );
        assert_eq!(
            rt_single.proof_bounds.lifted_node_lb,
            Some(number::Rational::from(2_i64))
        );

        // Disjunctive lifting across candidate count ladder (n = 2, 4, 8): probing candidate 0 yields
        // lifted_node_lb even when another unprobed candidate with huge prior wins selection.
        for n_cands in [2_usize, 4, 8] {
            let mut mb_l = milp_core::problem::builder::Builder::new();
            let mut xs = Vec::with_capacity(n_cands);
            for _ in 0..n_cands {
                xs.push(mb_l.add_binary().unwrap());
            }
            let x_first = *xs.first().unwrap();
            let x_last = *xs.last().unwrap();
            let c_var = mb_l.add_continuous(0_i64, 10_i64).unwrap();
            // Root LP has sum(x_i) >= 1 and 2*x_first + 2*c_var >= 3 -> LP min on x_first alone is 3 > 0!
            mb_l.add_linear_domain(
                vec![(x_first, 2), (c_var, 2)],
                domain::Range::AtLeast(3),
                milp_core::problem::constraint::Origin::Model(
                    milp_core::problem::constraint::Tag::new(0),
                ),
            )
            .unwrap();
            let half_sum: Vec<(column::Id, i64)> = xs.iter().map(|&c| (c, 2)).collect();
            mb_l.add_linear_domain(
                half_sum,
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(
                    milp_core::problem::constraint::Tag::new(1),
                ),
            )
            .unwrap();
            let l_obj_id = mb_l.objective(vec![(x_first, 2), (c_var, 2)]).unwrap();
            mb_l.level(objective::Level::new(
                l_obj_id,
                0_i128,
                None,
                objective::HoldRule::exact(),
                None,
                objective::Position::Last,
            ))
            .unwrap();
            let p_l = mb_l.build().unwrap();
            let mut lp_l = session::LpSession::from_problem(&p_l, lp_pol).unwrap();
            let session::LpOutcome::Optimal {
                objective_approx: obj_l,
                ..
            } = lp_l
                .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
                .unwrap()
            else {
                panic!("expected Optimal");
            };
            let mut tr_l = trail::BranchTrail::from_problem(&p_l).unwrap();
            let mut sel_l = select::ReliabilitySelector::new(7);
            let mut pol_l = policy::BranchPolicy::default();
            pol_l.probe.lookahead_cap = policy::PositiveCount::const_new(1);
            // Make x_last reliable with giant pseudocost so x_first is probed once (lifted LB = 3)
            // while x_last (unprobed) wins selection.
            for _ in 0..pol_l.scoring.reliability_threshold.get() {
                sel_l.table_mut().record_observation(
                    x_last,
                    branch::BranchDirection::Down,
                    500_000_000,
                    1,
                    pol_l.scoring,
                );
                sel_l.table_mut().record_observation(
                    x_last,
                    branch::BranchDirection::Up,
                    500_000_000,
                    1,
                    pol_l.scoring,
                );
            }
            let cands_l: Vec<branch::BranchCandidate> = xs
                .iter()
                .map(|&col| make_test_cand(col, 0.5, 0, 0))
                .collect();
            let mut rt_l = select::LpSelectRuntime {
                lp: &mut lp_l,
                trail: &mut tr_l,
                learn_ctx: None,
                dominance: None,
                proof_bounds: select::StrongBranchProofBounds::default(),
            };
            let out_l = sel_l
                .select_with_lp_with_learning(
                    branch::BranchInput {
                        node_id: space_node::NodeId::new(0, 20),
                        depth: 0,
                        policy: &pol_l,
                        candidates: &cands_l,
                        metrics: &metrics,
                    },
                    select::LpSelectContext::new(obj_l, None, 0),
                    &mut rt_l,
                    None,
                    &mut clk,
                )
                .unwrap();
            assert!(matches!(out_l, select::LpSelectOutcome::Branch(_)));
            assert_eq!(
                rt_l.proof_bounds.lifted_node_lb,
                Some(number::Rational::from(3_i64))
            );
        }
    }

    #[test]
    fn select_near_best_from_ranked_matches_full_candidate_selection_across_modes() {
        for num_extra in [0_usize, 3, 12] {
            let n_cols = 5 + num_extra;
            let mut mb = milp_core::problem::builder::Builder::new();
            let mut cols = Vec::with_capacity(n_cols);
            for _ in 0..n_cols {
                cols.push(mb.add_binary().unwrap());
            }
            // Give col[4] (low pseudocost, below band) the highest lock count so `max_lock`
            // depends on candidates outside the near-best band, and fix col[0] on the trail.
            for r in 0..4 {
                mb.add_linear_domain(
                    vec![
                        (*cols.get(4).unwrap(), 1),
                        (*cols.get(1 + (r % 2)).unwrap(), 1),
                    ],
                    domain::Range::Equal(1),
                    milp_core::problem::constraint::Origin::Model(
                        milp_core::problem::constraint::Tag::new(r as u32),
                    ),
                )
                .unwrap();
            }
            let prob = mb.build().unwrap();
            let km = milp_model::kernel::model::Model::from_problem(&prob).unwrap();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let extracted_struct = structure::Structure::extract_from_model(&km, &mut clk);

            let mut trail = crate::branch::trail::BranchTrail::from_problem(&prob).unwrap();
            let _ = trail
                .tighten(
                    *cols.first().unwrap(),
                    domain::Side::Lower,
                    1,
                    milp_model::kernel::trail::TrailReason::Decision,
                    crate::branch::trail::BoxOrigin::Exact,
                    false,
                )
                .unwrap();

            let mut sel = select::ReliabilitySelector::new(7);
            let mut pol = policy::BranchPolicy::default();
            let gains = [20.0_f64, 10.05, 10.00, 9.95, 1.0];
            for (idx, &col) in cols.iter().enumerate() {
                let g = gains.get(idx).copied().unwrap_or(0.25);
                sel.record_observation_f64(col, branch::BranchDirection::Down, g);
                sel.record_observation_f64(col, branch::BranchDirection::Up, g);
                if idx % 2 == 1 {
                    sel.record_conflict_bumps(&[(col, (idx + 1) as f64)]);
                }
                if idx % 3 == 2 {
                    sel.record_inference_bump(col, (idx + 2) as f64);
                }
            }

            let candidates: Vec<branch::BranchCandidate> = cols
                .iter()
                .enumerate()
                .map(|(idx, &col)| {
                    make_test_cand(
                        col,
                        0.5,
                        ((idx * 173_000) % 900_000) as u64,
                        ((idx * 251_000) % 900_000) as u64,
                    )
                })
                .collect();

            let opt_arm = |gain| {
                strong_cache::CachedArmOutcome::from_probe_arm(&probe::ProbeArmOutcome::Optimal {
                    objective_approx: 1.0 + gain,
                    safe_bound: None,
                    gain,
                })
            };

            for mode in [
                policy::HybridBranchMode::ReliabilityConflictInference,
                policy::HybridBranchMode::Pseudocost,
            ] {
                pol.scoring.mode = mode;
                for inc_presence in [
                    select::IncumbentPresence::Absent,
                    select::IncumbentPresence::Present,
                ] {
                    for pseudo_cap in [None, Some(10.0)] {
                        let global_priors =
                            pseudocost::resolved_global_priors(sel.table(), Some(sel.steering()));
                        let mut ranked_all: Vec<select::RankedCandidate<'_>> = candidates
                            .iter()
                            .map(|c| {
                                let entry = sel.table().entry(c.col);
                                let st_col = sel.steering().column(c.col);
                                let (score, origin) = score_unprobed_conditioned(
                                    c,
                                    entry,
                                    st_col,
                                    UnprobedScoreEnv {
                                        global_priors,
                                        steering: sel.steering(),
                                        scoring: &pol.scoring,
                                        inc_presence,
                                        primal_urgency: 0.8,
                                        pseudo_cap,
                                    },
                                );
                                select::RankedCandidate {
                                    cand: c,
                                    score,
                                    origin,
                                    reliability: select::CandidateReliability::Reliable,
                                }
                            })
                            .collect();
                        ranked_all.sort_by(|a, b| {
                            b.score
                                .total_cmp(&a.score)
                                .then_with(|| a.cand.col.cmp(&b.cand.col))
                        });
                        let open_eligible: Vec<&branch::BranchCandidate> = candidates
                            .iter()
                            .filter(|c| trail.bounds(c.col).is_some_and(|b| !b.is_fixed()))
                            .collect();

                        // Case A: no cached probes (`probed_scores` empty).
                        let env_a = CandidateSelectionEnv {
                            table: sel.table(),
                            steering: sel.steering(),
                            scoring: &pol.scoring,
                            inc_presence,
                            primal_urgency: 0.8,
                            pseudo_cap,
                            lock_table: Some(&extracted_struct.locks),
                        };
                        let env_b = CandidateSelectionEnv {
                            table: sel.table(),
                            steering: sel.steering(),
                            scoring: &pol.scoring,
                            inc_presence,
                            primal_urgency: 0.8,
                            pseudo_cap,
                            lock_table: Some(&extracted_struct.locks),
                        };
                        let fast_empty =
                            select_near_best_from_ranked(&ranked_all, &[], &trail, env_a).unwrap();
                        let ref_empty =
                            select_near_best_candidate(&open_eligible, &[], env_b).unwrap();
                        assert_eq!(fast_empty.cand.col, ref_empty.cand.col);
                        assert_eq!(
                            fast_empty.raw_score.to_bits(),
                            ref_empty.raw_score.to_bits()
                        );
                        assert_eq!(
                            fast_empty.tie_score.to_bits(),
                            ref_empty.tie_score.to_bits()
                        );
                        assert_eq!(fast_empty.origin, ref_empty.origin);
                        assert_eq!(fast_empty.probe_idx, ref_empty.probe_idx);

                        // Case B: cached probes lift col[4] and drop col[1].
                        let eval_ctx = ProbeEvalContext {
                            parent_obj: 1.0,
                            pseudo_cap,
                            inc_presence,
                            primal_urgency: 0.8,
                            scoring: &pol.scoring,
                        };
                        let cached_probes = vec![
                            evaluate_probe_arms(
                                candidates.get(4).unwrap(),
                                (0, 1),
                                (&opt_arm(15.0), &opt_arm(15.0)),
                                (None, None),
                                (sel.table(), sel.steering()),
                                eval_ctx,
                            ),
                            evaluate_probe_arms(
                                candidates.get(1).unwrap(),
                                (0, 1),
                                (&opt_arm(0.1), &opt_arm(0.1)),
                                (None, None),
                                (sel.table(), sel.steering()),
                                eval_ctx,
                            ),
                        ];
                        let env_ca = CandidateSelectionEnv {
                            table: sel.table(),
                            steering: sel.steering(),
                            scoring: &pol.scoring,
                            inc_presence,
                            primal_urgency: 0.8,
                            pseudo_cap,
                            lock_table: Some(&extracted_struct.locks),
                        };
                        let env_cb = CandidateSelectionEnv {
                            table: sel.table(),
                            steering: sel.steering(),
                            scoring: &pol.scoring,
                            inc_presence,
                            primal_urgency: 0.8,
                            pseudo_cap,
                            lock_table: Some(&extracted_struct.locks),
                        };
                        let fast_cached = select_near_best_from_ranked(
                            &ranked_all,
                            &cached_probes,
                            &trail,
                            env_ca,
                        )
                        .unwrap();
                        let ref_cached =
                            select_near_best_candidate(&open_eligible, &cached_probes, env_cb)
                                .unwrap();
                        assert_eq!(fast_cached.cand.col, ref_cached.cand.col);
                        assert_eq!(
                            fast_cached.raw_score.to_bits(),
                            ref_cached.raw_score.to_bits()
                        );
                        assert_eq!(
                            fast_cached.tie_score.to_bits(),
                            ref_cached.tie_score.to_bits()
                        );
                        assert_eq!(fast_cached.origin, ref_cached.origin);
                        assert_eq!(fast_cached.probe_idx, ref_cached.probe_idx);
                    }
                }
            }
        }
    }
}
