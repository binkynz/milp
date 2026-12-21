//! Candidate ranking and reliability strong-branching selection implementing both standalone
//! [`branch::BranchSelector`] and LP-assisted probing selection.

use std::sync::atomic::{AtomicBool, Ordering};

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, metadata};
use milp_core::space::node as space_node;
use milp_exact::number;
use milp_model::kernel::{metrics, pseudocost as kpc, regime, structure};
use milp_model::lp_bridge::session;
use milp_model::policy;

use crate::branch::{self, probe, pseudocost, state, strong_cache, trail};

const DEFAULT_SB_WORK_CAP_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(4_096);
const MIN_SB_WORK_CAP_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(2_048);
const SB_WARMUP_FLOOR_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(16_384);
const DEFAULT_PROBE_MIN_PIVOTS: u32 = 32;
const SB_PROBE_LOOKAHEAD_MULT: usize = 4;
const SB_HARD_WORK_MULT: u64 = 3;
const DEPTH_HALF_LIFE: u64 = 8;
const WORKER_HEADROOM_MIN_DEPTH: u32 = 2;
const PPM_SCALE: u64 = 1_000_000;
const MIN_SHARE_PPM: u64 = 100_000;
const MIN_SB_SCALE_PPM: u64 = 100_000;
const RAMP_RATIO_LO_PPM: u64 = 150_000;
const RAMP_RATIO_HI_PPM: u64 = 600_000;
const RAMP_SOFT_FLOOR_OBS: u32 = 1;
const RAMP_WARMUP_CAP_MULT: u32 = 1;
const NEAR_BEST_ALPHA: f64 = 0.98;
const NEAR_BEST_REL_EPS: f64 = 1e-6;
const TIE_WEIGHT_INFER: f64 = 0.40;
const TIE_WEIGHT_CONFLICT: f64 = 0.35;
const TIE_WEIGHT_LOCK: f64 = 0.25;
const PSEUDO_CUTOFF_MULT: f64 = 100.0;
const PRE_INCUMBENT_FRAC_NUDGE: f64 = 0.05;
const PRE_INCUMBENT_ABS_NUDGE: f64 = 1e-13;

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
    pub fn step_node(&mut self) {
        self.table.step_node();
    }

    /// Selects the highest-scoring candidate using reliability strong-branching probes on `lp` and `trail`,
    /// applying forced bound deductions directly onto `trail` and `lp`.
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

    pub(crate) fn select_with_lp_with_learning(
        &mut self,
        input: branch::BranchInput<'_>,
        lp_ctx: LpSelectContext,
        rt: &mut LpSelectRuntime<'_>,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<LpSelectOutcome, branch::BranchError> {
        let lp = &mut *rt.lp;
        let trail = &mut *rt.trail;
        if input.candidates.is_empty() {
            return Err(branch::BranchError::EmptyCandidateSet);
        }

        let eligible = collect_eligible_candidates(&input);
        let in_cooldown = self.table.in_cooldown();
        if in_cooldown {
            self.table.step_node();
            self.pending.cooldown_steps = self.pending.cooldown_steps.saturating_add(1);
        }
        let suppress_sb_for_cooldown = in_cooldown && input.depth > 0;
        let min_obs = self.effective_reliability_threshold(
            input.metrics,
            input.policy.scoring.reliability_threshold.get(),
        );
        let inc_presence =
            if lp_ctx.cutoff.is_some() || self.search_regime.incumbent_state().is_present() {
                IncumbentPresence::Present
            } else {
                lp_ctx.incumbent_presence()
            };
        let eff_scoring = regime_adjusted_scoring(&input.policy.scoring, &self.search_regime);
        let primal_urgency = self.search_regime.steering().primal_urgency;
        let pseudo_cap = self.pseudo_cutoff_cap(lp_ctx.parent_obj, lp_ctx.cutoff);

        let global_priors = pseudocost::resolved_global_priors(&self.table, Some(&self.steering));
        let mut ranked_all: Vec<RankedCandidate<'_>> = eligible
            .iter()
            .copied()
            .map(|c| {
                let entry = self.table.entry(c.col);
                let st_col = self.steering.column(c.col);
                let reliability = match entry {
                    Some(e) if e.is_reliable(min_obs) => CandidateReliability::Reliable,
                    Some(e) if e.down_obs > 0 && e.up_obs > 0 => {
                        CandidateReliability::PartiallyObserved
                    }
                    _ => CandidateReliability::Uninitialized,
                };
                let (s, origin) = score_unprobed_conditioned(
                    c,
                    entry,
                    st_col,
                    UnprobedScoreEnv {
                        global_priors,
                        steering: &self.steering,
                        scoring: &eff_scoring,
                        inc_presence,
                        primal_urgency,
                        pseudo_cap,
                    },
                );
                RankedCandidate {
                    cand: c,
                    score: s,
                    origin,
                    reliability,
                }
            })
            .collect();
        ranked_all.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.cand.col.cmp(&b.cand.col))
        });
        let lookahead_window = usize::try_from(input.policy.probe.lookahead_cap.get())
            .unwrap_or(8)
            .saturating_mul(2)
            .clamp(1, ranked_all.len().max(1));
        let top_unreliable_frac_ppm =
            compute_top_unreliable_frac_ppm(&ranked_all, lookahead_window);
        let ranked_unreliable: Vec<&branch::BranchCandidate> = ranked_all
            .iter()
            .filter(|r| r.reliability.is_unreliable())
            .map(|r| r.cand)
            .collect();

        // Eligibility sweep (priority filter, collect, col sort) touches every input candidate;
        // the reliability pass looks up and scores every eligible candidate, mirroring the
        // per-candidate node charge of `select_branch`.
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(input.candidates.len()).unwrap_or(u64::MAX),
        );
        clock.record(
            clock::CounterFamily::Node,
            u64::try_from(eligible.len()).unwrap_or(u64::MAX),
        );

        let total_integer_cols = match self.total_integer_cols {
            Some(count) => count,
            None => {
                let integrality = &lp.lowered().col_integrality;
                clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(integrality.len()).unwrap_or(u64::MAX),
                );
                integrality
                    .iter()
                    .filter(|&&k| k == column::Integrality::Integer)
                    .count()
            }
        };
        let budget = compute_sb_budget_with_context(
            &input,
            SbBudgetContext {
                resolve_pass: lp_ctx.resolve_pass,
                was_in_cooldown: suppress_sb_for_cooldown,
                total_eligible: eligible.len(),
                unreliable_count: ranked_unreliable.len(),
                total_integer_cols,
                zero_gain_streak: self.zero_gain_streak,
                active_workers: self.active_workers,
                top_unreliable_frac_ppm,
            },
        );

        let node_gen = if let Some(lc) = rt.learn_ctx.as_ref() {
            lc.spec.1.tree.generation
        } else {
            self.resolve_fallback_generation(input.node_id, input.depth, lp_ctx.resolve_pass)
        };
        self.probe_cache.evict_generations_before(node_gen);
        let node_key = strong_cache::NodeKey::new(node_gen, input.node_id);
        let lp_stamp = strong_cache::LpChangeStamp::new(
            lp.dynamic_cut_count(),
            trail.kernel().len(),
            lp_ctx.cutoff,
            lp_ctx.resolve_pass,
        );

        let mut extra_fixings: Vec<branch::DomainBoundChange> = Vec::new();
        let mut probed_scores: Vec<EvaluatedProbe> = Vec::new();
        let mut live_sb_improved = false;
        let mut fails = 0_usize;
        let mut probes_done = 0_usize;
        let mut best_probe_score: Option<f64> = None;

        let mut active_hold = lp_ctx.lp_hold;
        let effective_probe_policy =
            adaptive_probe_policy(input.policy.probe, input.depth, self.zero_gain_streak);

        if budget.allow_sb {
            let hard_cap = budget.work_cap.saturating_mul(SB_HARD_WORK_MULT);
            let mut sb_frame = clock.push_frame_sub_ticks(hard_cap);
            for cand in ranked_unreliable {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err(branch::BranchError::Stopped {
                        reason: clock::StopReason::Cancelled,
                    });
                }
                let Some(cur_b) = trail.bounds(cand.col) else {
                    continue;
                };
                if cur_b.is_fixed() {
                    continue;
                }
                let elapsed = sb_frame.elapsed_sub_ticks();
                if elapsed >= budget.work_cap
                    || sb_frame.is_expired()
                    || probes_done >= budget.max_probes
                    || fails >= budget.eff_lookahead
                {
                    break;
                }

                let (floor_val, ceil_val) =
                    kpc::split_bounds_around_lp(cand.lp_value, cur_b.lower(), cur_b.upper());
                sb_frame.clock_mut().record(clock::CounterFamily::Scan, 1);
                let eval_ctx = ProbeEvalContext {
                    parent_obj: lp_ctx.parent_obj,
                    pseudo_cap,
                    inc_presence,
                    primal_urgency,
                    scoring: &eff_scoring,
                };
                let (mut evaluated, from_cache) = if let Some(hit) =
                    self.probe_cache
                        .lookup(strong_cache::CacheLookupRequest::new(
                            node_key,
                            cand.col,
                            floor_val,
                            ceil_val,
                            lp_ctx.parent_obj,
                            lp_stamp,
                        )) {
                    (
                        evaluate_probe_arms(
                            cand,
                            (hit.floor_val, hit.ceil_val),
                            (&hit.down, &hit.up),
                            (Some(hit.down_gain), Some(hit.up_gain)),
                            (&self.table, &self.steering),
                            eval_ctx,
                        ),
                        true,
                    )
                } else {
                    let hold = *active_hold.get_or_insert_with(|| lp.hold());
                    let probe_out = probe::probe_candidate_with_learning(
                        lp,
                        trail,
                        probe::ProbeRequest {
                            candidate: cand,
                            parent_obj: lp_ctx.parent_obj,
                            cutoff: lp_ctx.cutoff,
                            probe_policy: &effective_probe_policy,
                            scoring_policy: &input.policy.scoring,
                            cancel,
                            arm_work_cap_sub_ticks: None,
                            lp_hold: Some(hold),
                        },
                        rt.learn_ctx.as_mut(),
                        Some((&self.table, &self.steering)),
                        sb_frame.clock_mut(),
                    )?;
                    probes_done = probes_done.saturating_add(1);
                    let cache_entry = strong_cache::CachedProbeEntry::from_outcome(
                        &probe_out,
                        lp_ctx.parent_obj,
                        lp_stamp,
                    );
                    self.probe_cache.insert(node_key, cand.col, cache_entry);
                    self.record_probe_observations(
                        cand,
                        lp_ctx.parent_obj,
                        &probe_out,
                        &input.policy.scoring,
                    );
                    let down = strong_cache::CachedArmOutcome::from_probe_arm(&probe_out.down);
                    let up = strong_cache::CachedArmOutcome::from_probe_arm(&probe_out.up);
                    (
                        evaluate_probe_arms(
                            cand,
                            (probe_out.floor_val, probe_out.ceil_val),
                            (&down, &up),
                            (None, None),
                            (&self.table, &self.steering),
                            eval_ctx,
                        ),
                        false,
                    )
                };

                apply_arm_dominance_and_lift(
                    &mut evaluated,
                    &lp_ctx,
                    rt.dominance,
                    &mut rt.proof_bounds,
                );

                if evaluated.down.is_fathomed() && evaluated.up.is_fathomed() {
                    let reason = if matches!(
                        evaluated.down,
                        strong_cache::CachedArmOutcome::Fathomed {
                            safe_bound: Some(_)
                        }
                    ) || matches!(
                        evaluated.up,
                        strong_cache::CachedArmOutcome::Fathomed {
                            safe_bound: Some(_)
                        }
                    ) {
                        branch::PruneReason::ObjectiveCutoff
                    } else {
                        branch::PruneReason::Infeasible
                    };
                    self.record_sb_closure(cand.col, input.policy.sb_backoff);
                    self.probe_cache.evict_node(node_key);
                    return Ok(LpSelectOutcome::PruneNode { reason });
                }

                if let Some(dom) = rt.dominance
                    && rt
                        .proof_bounds
                        .lifted_node_lb
                        .as_ref()
                        .is_some_and(|lb| dom.dominates(lb))
                {
                    self.record_sb_closure(cand.col, input.policy.sb_backoff);
                    self.probe_cache.evict_node(node_key);
                    return Ok(LpSelectOutcome::PruneNode {
                        reason: branch::PruneReason::ObjectiveCutoff,
                    });
                }

                if let Some((forced_side, forced_val)) = evaluated.single_forced_fixing() {
                    live_sb_improved = true;
                    self.steering.record_closure(cand.col);
                    self.steering_delta.closures.push(cand.col);
                    self.record_inference_bump(cand.col, 1.0);
                    let res = trail.tighten(
                        cand.col,
                        forced_side,
                        forced_val,
                        milp_model::kernel::trail::TrailReason::Decision,
                        trail::BoxOrigin::Exact,
                        false,
                    );
                    let conflict_or_cross =
                        matches!(res, Ok(milp_model::kernel::trail::TightenOutcome::Conflict))
                            || lp
                                .column_bounds(cand.col)
                                .is_some_and(|lp_b| match forced_side {
                                    domain::Side::Lower => forced_val > lp_b.upper(),
                                    domain::Side::Upper => forced_val < lp_b.lower(),
                                });
                    if conflict_or_cross {
                        self.zero_gain_streak = 0;
                        self.table.note_sb_round_outcome(
                            branch::SbRoundOutcome::ImprovedBoundOrCutoff,
                            input.policy.sb_backoff,
                        );
                        self.pending
                            .sb_rounds
                            .push(branch::SbRoundOutcome::ImprovedBoundOrCutoff);
                        self.probe_cache.evict_node(node_key);
                        return Ok(LpSelectOutcome::PruneNode {
                            reason: branch::PruneReason::Infeasible,
                        });
                    }
                    if let Some(hold) = active_hold {
                        lp.resume(&hold).map_err(branch::BranchError::Session)?;
                    }
                    let _ = lp
                        .tighten_column(cand.col, forced_side, forced_val)
                        .map_err(branch::BranchError::Session)?;
                    extra_fixings.push(branch::DomainBoundChange::new(
                        cand.col,
                        forced_side,
                        forced_val,
                    ));
                    probed_scores.push(evaluated);
                    break;
                }

                if !from_cache
                    && (cached_arm_is_productive(&evaluated.down, lp_ctx.parent_obj)
                        || cached_arm_is_productive(&evaluated.up, lp_ctx.parent_obj))
                {
                    live_sb_improved = true;
                }
                let both_unsolved = matches!(
                    evaluated.down,
                    strong_cache::CachedArmOutcome::Unsolved { .. }
                ) && matches!(
                    evaluated.up,
                    strong_cache::CachedArmOutcome::Unsolved { .. }
                );
                if both_unsolved {
                    fails = fails.saturating_add(1);
                } else {
                    let sc = evaluated.conditioned_score;
                    let improved = match best_probe_score {
                        None => true,
                        Some(prev) => {
                            if prev == 0.0 {
                                sc > prev + 1e-15
                            } else {
                                sc > prev * (1.0 + 1e-6)
                            }
                        }
                    };
                    if improved {
                        best_probe_score = Some(sc);
                        fails = 0;
                    } else {
                        fails = fails.saturating_add(1);
                    }
                }
                probed_scores.push(evaluated);
            }
            let _ = sb_frame.finish();

            // Cache-only re-entries (`probes_done == 0` and no forced fixing) solved no LP probe
            // and must not emit phantom ZeroGain cooldown rounds.
            if probes_done > 0 || !extra_fixings.is_empty() {
                let any_productive = live_sb_improved || !extra_fixings.is_empty();
                let outcome = if any_productive {
                    self.zero_gain_streak = 0;
                    branch::SbRoundOutcome::ImprovedBoundOrCutoff
                } else {
                    self.zero_gain_streak = self.zero_gain_streak.saturating_add(1);
                    branch::SbRoundOutcome::ZeroGain
                };
                self.table
                    .note_sb_round_outcome(outcome, input.policy.sb_backoff);
                self.pending.sb_rounds.push(outcome);
            }
        }

        if !extra_fixings.is_empty() {
            return Ok(LpSelectOutcome::TightenedResolve(extra_fixings));
        }

        if lp_ctx.lp_hold.is_none()
            && probes_done > 0
            && let Some(hold) = active_hold
        {
            lp.resume(&hold).map_err(branch::BranchError::Session)?;
        }

        let lock_table = rt
            .learn_ctx
            .as_ref()
            .map(|lc| &lc.spec.0.problems.structure.locks);
        // Final selection pass: one open-bound check plus a probe lookup or pseudocost score
        // per eligible candidate.
        clock.record(
            clock::CounterFamily::Node,
            u64::try_from(eligible.len()).unwrap_or(u64::MAX),
        );

        let sel_env = CandidateSelectionEnv {
            table: &self.table,
            steering: &self.steering,
            scoring: &eff_scoring,
            inc_presence,
            primal_urgency,
            pseudo_cap,
            lock_table,
        };
        let winner = if probes_done == 0 {
            select_near_best_from_ranked(&ranked_all, &probed_scores, trail, sel_env)
        } else {
            let open_eligible: Vec<&branch::BranchCandidate> = eligible
                .iter()
                .copied()
                .filter(|c| trail.bounds(c.col).is_some_and(|b| !b.is_fixed()))
                .collect();
            select_near_best_candidate(&open_eligible, &probed_scores, sel_env)
        };
        let Some(winner) = winner else {
            return Ok(LpSelectOutcome::TightenedResolve(extra_fixings));
        };
        let score_ppm = pseudocost::float_to_clamped_ppm(winner.raw_score);

        let cur_bounds = trail
            .bounds(winner.cand.col)
            .unwrap_or(winner.cand.current_bounds);
        let (floor_val, ceil_val) = kpc::split_bounds_around_lp(
            winner.cand.lp_value,
            cur_bounds.lower(),
            cur_bounds.upper(),
        );

        let (down_opt, up_opt) =
            if let Some(ep) = winner.probe_idx.and_then(|i| probed_scores.get(i)) {
                (
                    ep.down
                        .model_bound_opt(lp_ctx.objective.as_ref(), lp_ctx.obj_offset),
                    ep.up
                        .model_bound_opt(lp_ctx.objective.as_ref(), lp_ctx.obj_offset),
                )
            } else if let Some((cached_d, cached_u)) = self.probe_cache.peek_child_bounds_opt(
                node_key,
                winner.cand.col,
                floor_val,
                ceil_val,
                lp_ctx.objective.as_ref(),
                lp_ctx.obj_offset,
            ) {
                (cached_d, cached_u)
            } else {
                (None, None)
            };
        rt.proof_bounds.down_proved_lb = down_opt.clone();
        rt.proof_bounds.up_proved_lb = up_opt.clone();
        let (down_est, up_est) = (
            down_opt.unwrap_or_else(number::Rational::zero),
            up_opt.unwrap_or_else(number::Rational::zero),
        );

        self.probe_cache.evict_node(node_key);
        let step = build_branch_step(
            winner.cand,
            score_ppm,
            winner.origin,
            (floor_val, ceil_val),
            (down_est, up_est),
            extra_fixings,
        );

        Ok(LpSelectOutcome::Branch(Box::new(step)))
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

struct EvaluatedProbe {
    col: column::Id,
    floor_val: i64,
    ceil_val: i64,
    down: strong_cache::CachedArmOutcome,
    up: strong_cache::CachedArmOutcome,
    conditioned_score: f64,
}

fn promote_dominated_arm(
    arm: &mut strong_cache::CachedArmOutcome,
    bound: Option<&number::Rational>,
    dominance: Option<DominanceTarget<'_>>,
) {
    if !arm.is_fathomed()
        && let Some(dom) = dominance
        && let Some(lb) = bound
        && dom.dominates(lb)
    {
        *arm = strong_cache::CachedArmOutcome::Fathomed {
            safe_bound: arm.raw_safe_bound().cloned(),
        };
    }
}

fn disjunctive_node_bound(
    down: &strong_cache::CachedArmOutcome,
    up: &strong_cache::CachedArmOutcome,
    down_lb: Option<&number::Rational>,
    up_lb: Option<&number::Rational>,
) -> Option<number::Rational> {
    match (
        down.is_exact_infeasible(),
        up.is_exact_infeasible(),
        down_lb,
        up_lb,
    ) {
        (true, false, _, Some(u)) => Some(u.clone()),
        (false, true, Some(d), _) => Some(d.clone()),
        (false, false, Some(d), Some(u)) => Some(d.min(u).clone()),
        _ => None,
    }
}

fn update_max_bound(slot: &mut Option<number::Rational>, candidate: number::Rational) {
    match slot {
        Some(existing) if *existing >= candidate => {}
        _ => *slot = Some(candidate),
    }
}

fn apply_arm_dominance_and_lift(
    evaluated: &mut EvaluatedProbe,
    lp_ctx: &LpSelectContext,
    dominance: Option<DominanceTarget<'_>>,
    proof_bounds: &mut StrongBranchProofBounds,
) {
    let down_lb = evaluated
        .down
        .model_bound_opt(lp_ctx.objective.as_ref(), lp_ctx.obj_offset);
    let up_lb = evaluated
        .up
        .model_bound_opt(lp_ctx.objective.as_ref(), lp_ctx.obj_offset);
    promote_dominated_arm(&mut evaluated.down, down_lb.as_ref(), dominance);
    promote_dominated_arm(&mut evaluated.up, up_lb.as_ref(), dominance);
    if let Some(disj_lb) = disjunctive_node_bound(
        &evaluated.down,
        &evaluated.up,
        down_lb.as_ref(),
        up_lb.as_ref(),
    ) {
        update_max_bound(&mut proof_bounds.lifted_node_lb, disj_lb);
    }
}

impl EvaluatedProbe {
    const fn single_forced_fixing(&self) -> Option<(domain::Side, i64)> {
        match (self.down.is_fathomed(), self.up.is_fathomed()) {
            (true, false) => Some((domain::Side::Lower, self.ceil_val)),
            (false, true) => Some((domain::Side::Upper, self.floor_val)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct ProbeEvalContext<'a> {
    parent_obj: f64,
    pseudo_cap: Option<f64>,
    inc_presence: IncumbentPresence,
    primal_urgency: f64,
    scoring: &'a policy::BranchScoringPolicy,
}

struct CandidateSelectionEnv<'a> {
    table: &'a branch::PseudocostTable,
    steering: &'a pseudocost::SteeringTable,
    scoring: &'a policy::BranchScoringPolicy,
    inc_presence: IncumbentPresence,
    primal_urgency: f64,
    pseudo_cap: Option<f64>,
    lock_table: Option<&'a structure::LockTable>,
}

#[derive(Clone, Copy)]
struct UnprobedScoreEnv<'a> {
    global_priors: (f64, f64),
    steering: &'a pseudocost::SteeringTable,
    scoring: &'a policy::BranchScoringPolicy,
    inc_presence: IncumbentPresence,
    primal_urgency: f64,
    pseudo_cap: Option<f64>,
}

fn regime_adjusted_scoring(
    base: &policy::BranchScoringPolicy,
    search_regime: &regime::SearchRegime,
) -> policy::BranchScoringPolicy {
    if matches!(base.mode, policy::HybridBranchMode::Pseudocost)
        || search_regime.incumbent_state().is_absent()
    {
        return *base;
    }
    let w = search_regime.steering();
    let scale_pm = |pm: policy::PerMille, factor: f64| -> policy::PerMille {
        let scaled = (f64::from(pm.get()) * factor)
            .round()
            .clamp(0.0, f64::from(policy::PerMille::MAX));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "scaled is explicitly clamped to [0, PerMille::MAX]"
        )]
        let raw = scaled as u32;
        policy::PerMille::const_clamped(raw)
    };
    let mut adj = *base;
    adj.conflict_weight_per_mille =
        scale_pm(base.conflict_weight_per_mille, 0.75 + 0.50 * w.dual_weight);
    adj.inference_weight_per_mille = scale_pm(
        base.inference_weight_per_mille,
        0.75 + 0.50 * w.primal_weight,
    );
    adj
}

struct SelectedCandidate<'a> {
    cand: &'a branch::BranchCandidate,
    raw_score: f64,
    tie_score: f64,
    origin: branch::BranchScoreOrigin,
    probe_idx: Option<usize>,
}

fn collect_eligible_candidates<'a>(
    input: &'a branch::BranchInput<'a>,
) -> Vec<&'a branch::BranchCandidate> {
    let mut eligible: Vec<&branch::BranchCandidate> =
        if input.policy.scoring.honor_priority_orders.is_on() {
            let top_priority = input
                .candidates
                .iter()
                .map(|c| c.priority_class)
                .min()
                .unwrap_or_else(|| metadata::PriorityClass::new(0));
            input
                .candidates
                .iter()
                .filter(|c| c.priority_class == top_priority)
                .collect()
        } else {
            input.candidates.iter().collect()
        };
    eligible.sort_by_key(|c| c.col);
    eligible
}

fn build_branch_step(
    selected: &branch::BranchCandidate,
    score_ppm: u64,
    score_origin: branch::BranchScoreOrigin,
    bounds: (i64, i64),
    estimates: (number::Rational, number::Rational),
    extra_fixings: Vec<branch::DomainBoundChange>,
) -> branch::BranchStep {
    branch::BranchStep {
        selected_col: selected.col,
        score_ppm,
        score_origin,
        down: branch::ChildBranchSpec {
            direction: branch::BranchDirection::Down,
            branching_change: branch::DomainBoundChange::new(
                selected.col,
                domain::Side::Upper,
                bounds.0,
            ),
            extra_fixings: extra_fixings.clone(),
            dual_bound_estimate: estimates.0,
            child_node_id: None,
        },
        up: branch::ChildBranchSpec {
            direction: branch::BranchDirection::Up,
            branching_change: branch::DomainBoundChange::new(
                selected.col,
                domain::Side::Lower,
                bounds.1,
            ),
            extra_fixings,
            dual_bound_estimate: estimates.1,
            child_node_id: None,
        },
    }
}

fn compute_top_unreliable_frac_ppm(ranked_all: &[RankedCandidate<'_>], window: usize) -> u64 {
    let slice_len = window.min(ranked_all.len());
    if slice_len == 0 {
        return 0;
    }
    let mut score_sum = 0_u64;
    for r in ranked_all.iter().take(slice_len) {
        if r.reliability.is_unreliable() {
            score_sum = score_sum.saturating_add(1);
        }
        if r.reliability.is_uninitialized() {
            score_sum = score_sum.saturating_add(1);
        }
    }
    let denom = u64::try_from(slice_len.saturating_mul(2)).unwrap_or(1);

    (score_sum.saturating_mul(PPM_SCALE) / denom).min(PPM_SCALE)
}

fn compute_effective_reliability_threshold(
    metrics: &metrics::Metrics,
    policy_threshold: u32,
) -> u32 {
    let hi_obs = policy_threshold
        .max(1)
        .saturating_mul(RAMP_WARMUP_CAP_MULT)
        .min(pseudocost::EFFECTIVE_SAMPLE_CAP);
    let lo_obs = RAMP_SOFT_FLOOR_OBS.clamp(1, hi_obs);
    if hi_obs == lo_obs {
        return lo_obs;
    }

    let sb_sub = metrics.phase_sub_ticks(metrics::Phase::StrongBranching);
    let lo_work = SB_WARMUP_FLOOR_SUB_TICKS;
    // Subtract `lo_work` before dividing so the threshold never suffers a step cliff at `sb_sub == lo_work`.
    let excess_sb = sb_sub.saturating_sub(lo_work);
    let root_lp_sub = metrics.phase_sub_ticks(metrics::Phase::RootLp);
    let node_lp_sub = metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let eff_lp = node_lp_sub
        .saturating_add(root_lp_sub.min(node_lp_sub))
        .saturating_add(lo_work)
        .max(1);
    let ratio_ppm = u64::try_from(
        (u128::from(excess_sb).saturating_mul(u128::from(PPM_SCALE))) / u128::from(eff_lp),
    )
    .unwrap_or(u64::MAX);

    if ratio_ppm <= RAMP_RATIO_LO_PPM {
        return hi_obs;
    }
    if ratio_ppm >= RAMP_RATIO_HI_PPM {
        return lo_obs;
    }

    let span_ratio = RAMP_RATIO_HI_PPM.saturating_sub(RAMP_RATIO_LO_PPM);
    let excess_ratio = ratio_ppm.saturating_sub(RAMP_RATIO_LO_PPM);
    let span_obs = u64::from(hi_obs.saturating_sub(lo_obs));
    let reduction = (span_obs
        .saturating_mul(excess_ratio)
        .saturating_add(span_ratio / 2))
        / span_ratio;

    hi_obs
        .saturating_sub(u32::try_from(reduction).unwrap_or(hi_obs))
        .max(lo_obs)
}

fn evaluate_probe_arms(
    cand: &branch::BranchCandidate,
    split: (i64, i64),
    arms: (
        &strong_cache::CachedArmOutcome,
        &strong_cache::CachedArmOutcome,
    ),
    overrides: (Option<f64>, Option<f64>),
    tables: (&branch::PseudocostTable, &pseudocost::SteeringTable),
    ctx: ProbeEvalContext<'_>,
) -> EvaluatedProbe {
    let d_gain = conditioned_cached_arm_gain(
        arms.0,
        overrides.0,
        cand,
        branch::BranchDirection::Down,
        tables,
        ctx,
    );
    let u_gain = conditioned_cached_arm_gain(
        arms.1,
        overrides.1,
        cand,
        branch::BranchDirection::Up,
        tables,
        ctx,
    );
    let st_col = tables.1.column(cand.col);
    let base_score = pseudocost::score_from_gains_with_col(
        cand,
        d_gain,
        u_gain,
        Some((tables.1, st_col)),
        ctx.scoring,
    );
    let conditioned_score = apply_pre_incumbent_nudge(
        base_score,
        cand,
        Some((tables.1, st_col)),
        ctx.scoring.mode,
        ctx.inc_presence,
        ctx.primal_urgency,
    );

    EvaluatedProbe {
        col: cand.col,
        floor_val: split.0,
        ceil_val: split.1,
        down: arms.0.clone(),
        up: arms.1.clone(),
        conditioned_score,
    }
}

/// Smoothly saturates gains above `cap` onto `[cap, 2 * cap)` while keeping `[0, cap]` exact and
/// preserving strict monotonicity for all finite gains (`C^1`-continuous at `gain == cap`).
fn condition_pre_incumbent_gain(gain: f64, pseudo_cap: Option<f64>) -> f64 {
    let finite = if gain.is_finite() && gain >= 0.0 {
        gain
    } else {
        0.0
    };
    match pseudo_cap {
        Some(cap) if cap.is_finite() && cap > 0.0 && finite > cap => cap * (2.0 - cap / finite),
        _ => finite,
    }
}

fn conditioned_cached_arm_gain(
    arm: &strong_cache::CachedArmOutcome,
    override_gain: Option<f64>,
    cand: &branch::BranchCandidate,
    dir: branch::BranchDirection,
    tables: (&branch::PseudocostTable, &pseudocost::SteeringTable),
    ctx: ProbeEvalContext<'_>,
) -> f64 {
    let step = pseudocost::fractional_step(cand.lp_value, dir);
    match arm {
        strong_cache::CachedArmOutcome::Optimal {
            objective_approx, ..
        } => {
            let raw = if let Some(g) = override_gain
                && g.is_finite()
                && g >= 0.0
            {
                g
            } else if objective_approx.is_finite() && ctx.parent_obj.is_finite() {
                (*objective_approx - ctx.parent_obj).max(0.0)
            } else {
                0.0
            };
            condition_pre_incumbent_gain(raw, ctx.pseudo_cap)
        }
        // Fathomed arms prove cutoff/infeasibility directly; assign the strict supremum `2 * cap`
        // above any finite `Optimal` arm (`cap * (2 - cap / gain) < 2 * cap`).
        strong_cache::CachedArmOutcome::Fathomed { .. } => {
            ctx.pseudo_cap.map_or(1_000.0 * step, |cap| 2.0 * cap)
        }
        strong_cache::CachedArmOutcome::Unsolved { .. } => {
            let est = pseudocost::estimate(tables.0, Some(tables.1), cand.col, dir, step);
            condition_pre_incumbent_gain(est, ctx.pseudo_cap)
        }
    }
}

fn score_unprobed_conditioned(
    cand: &branch::BranchCandidate,
    entry: Option<&branch::PseudocostEntry>,
    st_col: Option<&pseudocost::SteeringColumn>,
    env: UnprobedScoreEnv<'_>,
) -> (f64, branch::BranchScoreOrigin) {
    let has_own = entry.is_some_and(|e| e.down_obs > 0 || e.up_obs > 0)
        || pseudocost::SteeringTable::side_mean_of(st_col, branch::BranchDirection::Down).is_some()
        || pseudocost::SteeringTable::side_mean_of(st_col, branch::BranchDirection::Up).is_some();
    let origin = if has_own {
        branch::BranchScoreOrigin::PseudocostEstimate
    } else {
        branch::BranchScoreOrigin::ConflictInferenceHybrid
    };
    let d_step = pseudocost::fractional_step(cand.lp_value, branch::BranchDirection::Down);
    let u_step = pseudocost::fractional_step(cand.lp_value, branch::BranchDirection::Up);
    let d_raw = pseudocost::estimate_with_entries(
        entry,
        st_col,
        env.global_priors.0,
        branch::BranchDirection::Down,
        d_step,
    );
    let u_raw = pseudocost::estimate_with_entries(
        entry,
        st_col,
        env.global_priors.1,
        branch::BranchDirection::Up,
        u_step,
    );
    if env.pseudo_cap.is_none() {
        let s = pseudocost::score_from_gains_with_col(
            cand,
            d_raw,
            u_raw,
            Some((env.steering, st_col)),
            env.scoring,
        );
        return (s, origin);
    }
    let d_cond = condition_pre_incumbent_gain(d_raw, env.pseudo_cap);
    let u_cond = condition_pre_incumbent_gain(u_raw, env.pseudo_cap);
    let base = pseudocost::score_from_gains_with_col(
        cand,
        d_cond,
        u_cond,
        Some((env.steering, st_col)),
        env.scoring,
    );
    let score = apply_pre_incumbent_nudge(
        base,
        cand,
        Some((env.steering, st_col)),
        env.scoring.mode,
        env.inc_presence,
        env.primal_urgency,
    );

    (score, origin)
}

fn apply_pre_incumbent_nudge(
    base_score: f64,
    cand: &branch::BranchCandidate,
    steering: Option<(
        &pseudocost::SteeringTable,
        Option<&pseudocost::SteeringColumn>,
    )>,
    scoring_mode: policy::HybridBranchMode,
    inc_presence: IncumbentPresence,
    primal_urgency: f64,
) -> f64 {
    if !base_score.is_finite() || base_score < 0.0 {
        return 0.0;
    }
    if matches!(scoring_mode, policy::HybridBranchMode::Pseudocost) {
        return base_score;
    }
    match inc_presence {
        IncumbentPresence::Present => base_score,
        IncumbentPresence::Absent => {
            let d_frac = pseudocost::fractional_step(cand.lp_value, branch::BranchDirection::Down);
            let u_frac = pseudocost::fractional_step(cand.lp_value, branch::BranchDirection::Up);
            let frac_bal = (d_frac.min(u_frac) / 0.5).clamp(0.0, 1.0);
            let cand_infer = (cand.inference_gain_ppm as f64 / PPM_SCALE as f64).clamp(0.0, 1.0);
            let infer_norm = match steering {
                Some((st, st_col)) if st.has_inferences() => {
                    st.inference_norm_of(st_col).max(cand_infer)
                }
                _ => cand_infer,
            };
            let urgency = if primal_urgency.is_finite() {
                primal_urgency.clamp(0.1, 1.0)
            } else {
                1.0
            };
            let rel_nudge = PRE_INCUMBENT_FRAC_NUDGE * urgency * frac_bal;
            let abs_nudge = PRE_INCUMBENT_ABS_NUDGE * urgency * (frac_bal + 0.5 * infer_norm);
            base_score * (1.0 + rel_nudge) + abs_nudge
        }
    }
}

fn lock_impact_raw(col: column::Id, lock_table: Option<&structure::LockTable>) -> u64 {
    let (d, u) = lock_table
        .map(|t| t.get(col))
        .map_or((0, 0), |lc| (lc.down, lc.up));

    u64::from(d)
        .saturating_add(u64::from(u))
        .saturating_add(u64::from(d.min(u)).saturating_mul(2))
}

fn near_best_band_threshold(best_raw: f64, mode: policy::HybridBranchMode) -> f64 {
    match mode {
        policy::HybridBranchMode::ReliabilityConflictInference => {
            (NEAR_BEST_ALPHA * best_raw * (1.0 - NEAR_BEST_REL_EPS)).max(0.0)
        }
        policy::HybridBranchMode::Pseudocost => best_raw,
        _ => best_raw,
    }
}

fn is_preferred_candidate(cand: &SelectedCandidate<'_>, current: &SelectedCandidate<'_>) -> bool {
    cand.tie_score
        .total_cmp(&current.tie_score)
        .then_with(|| cand.raw_score.total_cmp(&current.raw_score))
        .then_with(|| current.cand.col.cmp(&cand.cand.col))
        != std::cmp::Ordering::Less
}

fn lookup_first_probe(probe_order: &[(column::Id, usize)], col: column::Id) -> Option<usize> {
    let pos = probe_order.partition_point(|&(k, _)| k < col);
    probe_order
        .get(pos)
        .and_then(|&(k, idx)| (k == col).then_some(idx))
}

fn compute_max_lock_over_open(
    ranked_all: &[RankedCandidate<'_>],
    trail: &trail::BranchTrail,
    env: &CandidateSelectionEnv<'_>,
) -> u64 {
    let mut max_lock = 0_u64;
    if let Some(lt) = env.lock_table
        && !matches!(env.scoring.mode, policy::HybridBranchMode::Pseudocost)
    {
        for r in ranked_all {
            let lock_raw = lock_impact_raw(r.cand.col, Some(lt));
            if lock_raw > max_lock && trail.bounds(r.cand.col).is_some_and(|b| !b.is_fixed()) {
                max_lock = lock_raw;
            }
        }
    }
    max_lock
}

fn select_from_ranked_unprobed<'a>(
    ranked_all: &[RankedCandidate<'a>],
    trail: &trail::BranchTrail,
    env: &CandidateSelectionEnv<'_>,
) -> Option<SelectedCandidate<'a>> {
    let max_lock = compute_max_lock_over_open(ranked_all, trail, env);
    let mut band_threshold: Option<f64> = None;
    let mut best: Option<SelectedCandidate<'a>> = None;

    for r in ranked_all {
        if let Some(thresh) = band_threshold
            && r.score.total_cmp(&thresh) == std::cmp::Ordering::Less
        {
            break;
        }
        if !trail.bounds(r.cand.col).is_some_and(|b| !b.is_fixed()) {
            continue;
        }
        let thresh = *band_threshold
            .get_or_insert_with(|| near_best_band_threshold(r.score, env.scoring.mode));
        if r.score.total_cmp(&thresh) == std::cmp::Ordering::Less {
            break;
        }
        let st_col = env.steering.column(r.cand.col);
        let tie_score = compute_near_best_tie_score(r.cand, st_col, env, max_lock);
        let cand = SelectedCandidate {
            cand: r.cand,
            raw_score: r.score,
            tie_score,
            origin: r.origin,
            probe_idx: None,
        };
        if best
            .as_ref()
            .is_none_or(|cur| is_preferred_candidate(&cand, cur))
        {
            best = Some(cand);
        }
    }

    best
}

fn select_from_ranked_with_cached_probes<'a>(
    ranked_all: &[RankedCandidate<'a>],
    probed_scores: &[EvaluatedProbe],
    trail: &trail::BranchTrail,
    env: &CandidateSelectionEnv<'_>,
) -> Option<SelectedCandidate<'a>> {
    let mut probe_order: Vec<(column::Id, usize)> = probed_scores
        .iter()
        .enumerate()
        .map(|(idx, ep)| (ep.col, idx))
        .collect();
    probe_order.sort_by_key(|&(col, _)| col);

    let max_lock = compute_max_lock_over_open(ranked_all, trail, env);
    let mut best_raw: Option<f64> = None;
    for r in ranked_all {
        let probe_idx = lookup_first_probe(&probe_order, r.cand.col);
        let raw_score = probe_idx
            .and_then(|i| probed_scores.get(i))
            .map_or(r.score, |ep| ep.conditioned_score);
        if best_raw.is_none_or(|cur| raw_score.total_cmp(&cur) == std::cmp::Ordering::Greater)
            && trail.bounds(r.cand.col).is_some_and(|b| !b.is_fixed())
        {
            best_raw = Some(raw_score);
        }
    }
    let thresh = near_best_band_threshold(best_raw?, env.scoring.mode);

    let mut best: Option<SelectedCandidate<'a>> = None;
    for r in ranked_all {
        let probe_idx = lookup_first_probe(&probe_order, r.cand.col);
        let (raw_score, origin) = if let Some(ep) = probe_idx.and_then(|i| probed_scores.get(i)) {
            (
                ep.conditioned_score,
                branch::BranchScoreOrigin::StrongBranchProbe,
            )
        } else {
            (r.score, r.origin)
        };
        if raw_score.total_cmp(&thresh) == std::cmp::Ordering::Less {
            continue;
        }
        if !trail.bounds(r.cand.col).is_some_and(|b| !b.is_fixed()) {
            continue;
        }
        let st_col = env.steering.column(r.cand.col);
        let tie_score = compute_near_best_tie_score(r.cand, st_col, env, max_lock);
        let cand = SelectedCandidate {
            cand: r.cand,
            raw_score,
            tie_score,
            origin,
            probe_idx,
        };
        if best
            .as_ref()
            .is_none_or(|cur| is_preferred_candidate(&cand, cur))
        {
            best = Some(cand);
        }
    }

    best
}

/// Selects the near-best open candidate directly from `ranked_all` when no live SB probes mutated
/// `table` or `steering`, avoiding `open_eligible`/`evaluated` allocations and duplicate scoring.
fn select_near_best_from_ranked<'a>(
    ranked_all: &[RankedCandidate<'a>],
    probed_scores: &[EvaluatedProbe],
    trail: &trail::BranchTrail,
    env: CandidateSelectionEnv<'_>,
) -> Option<SelectedCandidate<'a>> {
    if ranked_all.is_empty() {
        return None;
    }
    if probed_scores.is_empty() {
        select_from_ranked_unprobed(ranked_all, trail, &env)
    } else {
        select_from_ranked_with_cached_probes(ranked_all, probed_scores, trail, &env)
    }
}

fn select_near_best_candidate<'a>(
    candidates: &[&'a branch::BranchCandidate],
    probed_scores: &[EvaluatedProbe],
    env: CandidateSelectionEnv<'_>,
) -> Option<SelectedCandidate<'a>> {
    if candidates.is_empty() {
        return None;
    }
    let global_priors = pseudocost::resolved_global_priors(env.table, Some(env.steering));
    let mut probe_cursor = FirstIndexCursor::new(probed_scores.iter().map(|ep| ep.col));
    let mut max_lock = 0_u64;
    for &c in candidates {
        max_lock = max_lock.max(lock_impact_raw(c.col, env.lock_table));
    }

    let mut evaluated: Vec<SelectedCandidate<'a>> = Vec::with_capacity(candidates.len());
    for &c in candidates {
        let probe_idx = probe_cursor.seek(c.col);
        let st_col = env.steering.column(c.col);
        let (raw_score, origin) = if let Some(ep) = probe_idx.and_then(|i| probed_scores.get(i)) {
            (
                ep.conditioned_score,
                branch::BranchScoreOrigin::StrongBranchProbe,
            )
        } else {
            score_unprobed_conditioned(
                c,
                env.table.entry(c.col),
                st_col,
                UnprobedScoreEnv {
                    global_priors,
                    steering: env.steering,
                    scoring: env.scoring,
                    inc_presence: env.inc_presence,
                    primal_urgency: env.primal_urgency,
                    pseudo_cap: env.pseudo_cap,
                },
            )
        };

        let tie_score = compute_near_best_tie_score(c, st_col, &env, max_lock);
        evaluated.push(SelectedCandidate {
            cand: c,
            raw_score,
            tie_score,
            origin,
            probe_idx,
        });
    }

    let best_raw = evaluated
        .iter()
        .map(|s| s.raw_score)
        .max_by(f64::total_cmp)?;

    let band_threshold = near_best_band_threshold(best_raw, env.scoring.mode);

    evaluated
        .into_iter()
        .filter(|s| s.raw_score.total_cmp(&band_threshold) != std::cmp::Ordering::Less)
        .max_by(|a, b| {
            a.tie_score
                .total_cmp(&b.tie_score)
                .then_with(|| a.raw_score.total_cmp(&b.raw_score))
                .then_with(|| b.cand.col.cmp(&a.cand.col))
        })
}

fn compute_near_best_tie_score(
    cand: &branch::BranchCandidate,
    st_col: Option<&pseudocost::SteeringColumn>,
    env: &CandidateSelectionEnv<'_>,
    max_lock: u64,
) -> f64 {
    if matches!(env.scoring.mode, policy::HybridBranchMode::Pseudocost) {
        return 0.0;
    }
    let cand_infer = (cand.inference_gain_ppm as f64 / PPM_SCALE as f64).clamp(0.0, 1.0);
    let infer_norm = if env.steering.has_inferences() {
        env.steering.inference_norm_of(st_col).max(cand_infer)
    } else {
        cand_infer
    };
    let cand_conflict = (cand.conflict_score_ppm as f64 / PPM_SCALE as f64).clamp(0.0, 1.0);
    let conflict_norm = if env.steering.has_conflicts() {
        env.steering.conflict_norm_of(st_col).max(cand_conflict)
    } else {
        cand_conflict
    };
    let lock_raw = lock_impact_raw(cand.col, env.lock_table);
    let lock_norm = if max_lock > 0 {
        (lock_raw as f64 / max_lock as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let (tie_infer, tie_conflict) = match env.inc_presence {
        IncumbentPresence::Absent => (TIE_WEIGHT_INFER, TIE_WEIGHT_CONFLICT),
        IncumbentPresence::Present => {
            let w_inf = f64::from(env.scoring.inference_weight_per_mille.get());
            let w_conf = f64::from(env.scoring.conflict_weight_per_mille.get());
            let w_sum = w_inf + w_conf;
            if w_sum > 0.0 {
                let share = TIE_WEIGHT_INFER + TIE_WEIGHT_CONFLICT;
                (share * (w_inf / w_sum), share * (w_conf / w_sum))
            } else {
                (TIE_WEIGHT_INFER, TIE_WEIGHT_CONFLICT)
            }
        }
    };

    tie_infer * infer_norm + tie_conflict * conflict_norm + TIE_WEIGHT_LOCK * lock_norm
}

#[derive(Clone, Copy, Debug)]
struct SbBudget {
    allow_sb: bool,
    eff_lookahead: usize,
    max_probes: usize,
    work_cap: u64,
}

/// Merge cursor answering "first position of `key` in an insertion-ordered key list" for a
/// sequence of non-decreasing query keys, in `O(P log P)` setup plus `O(P + Q)` total queries
/// instead of `O(P)` per query from a linear `find`.
///
/// Positions are stably sorted by key, so among equal keys the earliest inserted position is
/// returned, which is exactly the element a front-to-back `find` would yield.
struct FirstIndexCursor<K> {
    order: Vec<(K, usize)>,
    pos: usize,
}

impl<K: Ord + Copy> FirstIndexCursor<K> {
    fn new(keys: impl Iterator<Item = K>) -> Self {
        let mut order: Vec<(K, usize)> = keys.enumerate().map(|(idx, key)| (key, idx)).collect();
        order.sort_by_key(|&(key, _)| key);
        Self { order, pos: 0 }
    }

    /// Returns the first inserted position whose key equals `key`; successive calls must pass
    /// non-decreasing keys.
    fn seek(&mut self, key: K) -> Option<usize> {
        while let Some(&(k, _)) = self.order.get(self.pos) {
            if k >= key {
                break;
            }
            self.pos = self.pos.saturating_add(1);
        }
        self.order
            .get(self.pos)
            .and_then(|&(k, idx)| (k == key).then_some(idx))
    }
}

#[derive(Clone, Copy, Debug)]
struct SbBudgetContext {
    resolve_pass: usize,
    was_in_cooldown: bool,
    total_eligible: usize,
    unreliable_count: usize,
    total_integer_cols: usize,
    zero_gain_streak: u32,
    active_workers: usize,
    top_unreliable_frac_ppm: u64,
}

fn compute_sb_budget_with_context(
    input: &branch::BranchInput<'_>,
    ctx: SbBudgetContext,
) -> SbBudget {
    let sb_sub = input
        .metrics
        .phase_sub_ticks(metrics::Phase::StrongBranching);
    let root_lp_sub = input.metrics.phase_sub_ticks(metrics::Phase::RootLp);
    let node_lp_sub = input.metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let effective_lp_sub = node_lp_sub
        .saturating_add(root_lp_sub.min(node_lp_sub))
        .saturating_add(SB_WARMUP_FLOOR_SUB_TICKS);
    // No share cliff: an SB share above target shrinks probes and work smoothly via `share_ppm`.
    let mut allow_sb = (ctx.total_eligible > 1 || (input.depth == 0 && ctx.total_eligible == 1))
        && ctx.resolve_pass < 2
        && input.policy.probe.max_pivots.get() > 0
        && !ctx.was_in_cooldown;

    let depth_ppm = PPM_SCALE.saturating_mul(DEPTH_HALF_LIFE)
        / DEPTH_HALF_LIFE.saturating_add(u64::from(input.depth));
    let reliable_count = ctx.total_eligible.saturating_sub(ctx.unreliable_count);
    let rel_denom = ctx.total_integer_cols.max(ctx.total_eligible).max(1);
    let rel_scale_ppm = PPM_SCALE.saturating_sub(
        750_000_u64.saturating_mul(u64::try_from(reliable_count).unwrap_or(u64::MAX))
            / u64::try_from(rel_denom).unwrap_or(1),
    );
    let target_sb_sub = (effective_lp_sub / 4).max(1);
    // Below the root, the other workers' in-flight probes (each within the base cap) count
    // toward the share, so concurrent SB throttles on the same continuous scale.
    let workers = u64::try_from(ctx.active_workers.max(1)).unwrap_or(1);
    let in_flight_sub = if input.depth >= WORKER_HEADROOM_MIN_DEPTH {
        DEFAULT_SB_WORK_CAP_SUB_TICKS.saturating_mul(workers.saturating_sub(1))
    } else {
        0
    };
    let projected_sb_sub = sb_sub.saturating_add(in_flight_sub);
    let share_ppm = if projected_sb_sub <= target_sb_sub {
        PPM_SCALE
    } else {
        (target_sb_sub.saturating_mul(PPM_SCALE) / projected_sb_sub).clamp(MIN_SHARE_PPM, PPM_SCALE)
    };
    let combined_scale_ppm =
        ((u128::from(depth_ppm) * u128::from(rel_scale_ppm) * u128::from(share_ppm))
            / (u128::from(PPM_SCALE) * u128::from(PPM_SCALE)))
        .clamp(u128::from(MIN_SB_SCALE_PPM), u128::from(PPM_SCALE));
    let combined_u64 = u64::try_from(combined_scale_ppm).unwrap_or(PPM_SCALE);

    let base_work = DEFAULT_SB_WORK_CAP_SUB_TICKS;
    let min_work = MIN_SB_WORK_CAP_SUB_TICKS;
    let scaled_work =
        u64::try_from((u128::from(base_work) * u128::from(share_ppm)) / u128::from(PPM_SCALE))
            .unwrap_or(base_work)
            .clamp(min_work, base_work);
    let streak_shift = ctx.zero_gain_streak.min(8);
    let work_cap = if input.policy.sb_backoff.enabled.is_on() && streak_shift > 0 {
        let backoff_work = (base_work >> streak_shift).clamp(min_work, base_work);
        scaled_work.min(backoff_work)
    } else {
        scaled_work
    };

    let lookahead_cap = usize::try_from(input.policy.probe.lookahead_cap.get()).unwrap_or(8);
    // Patience scales smoothly in [0.5, 1.0] with the top-ranked unreliable/uninitialized fraction.
    let patience_ppm = 500_000_u64.saturating_add(ctx.top_unreliable_frac_ppm.min(PPM_SCALE) / 2);
    let lookahead_scale_ppm = ((u128::from(combined_u64) * u128::from(patience_ppm))
        / u128::from(PPM_SCALE))
    .clamp(u128::from(MIN_SB_SCALE_PPM), u128::from(PPM_SCALE));
    let eff_lookahead = scale_nonzero(
        lookahead_cap,
        u64::try_from(lookahead_scale_ppm).unwrap_or(PPM_SCALE),
    )
    .min(lookahead_cap);
    let scaled_probes = scale_nonzero(
        lookahead_cap.saturating_mul(SB_PROBE_LOOKAHEAD_MULT),
        combined_u64,
    );
    let max_probes = if ctx.resolve_pass >= 1 {
        (scaled_probes / 2).max(1)
    } else {
        scaled_probes
    };
    if eff_lookahead == 0 || max_probes == 0 {
        allow_sb = false;
    }

    SbBudget {
        allow_sb,
        eff_lookahead,
        max_probes,
        work_cap,
    }
}

fn adaptive_probe_policy(
    probe_policy: policy::BranchProbePolicy,
    depth: u32,
    zero_gain_streak: u32,
) -> policy::BranchProbePolicy {
    let mut decayed = decay_probe_policy(probe_policy, zero_gain_streak);
    let base = decayed.base_pivots.get();
    let max = decayed.max_pivots.get().max(base);
    let depth_ppm = PPM_SCALE.saturating_mul(DEPTH_HALF_LIFE)
        / DEPTH_HALF_LIFE.saturating_add(u64::from(depth));
    let span = u64::from(max.saturating_sub(base));
    let bonus = u32::try_from(span.saturating_mul(depth_ppm) / PPM_SCALE).unwrap_or(0);
    let adaptive = base.saturating_add(bonus).min(max);
    decayed.base_pivots = policy::PositiveCount::const_new(adaptive.max(1));

    decayed
}

fn decay_probe_policy(
    mut probe_policy: policy::BranchProbePolicy,
    zero_gain_streak: u32,
) -> policy::BranchProbePolicy {
    let streak_shift = zero_gain_streak.min(8);
    if streak_shift > 0 {
        let base_floor = DEFAULT_PROBE_MIN_PIVOTS
            .min(probe_policy.base_pivots.get())
            .min(probe_policy.max_pivots.get());
        let decayed_base = (probe_policy.base_pivots.get() >> streak_shift).max(base_floor);
        let max_floor = decayed_base
            .saturating_mul(2)
            .min(probe_policy.max_pivots.get())
            .max(decayed_base.min(probe_policy.max_pivots.get()));
        let decayed_max = (probe_policy.max_pivots.get() >> streak_shift).max(max_floor);
        probe_policy.base_pivots = policy::PositiveCount::const_new(decayed_base);
        probe_policy.max_pivots = policy::PositiveCount::const_new(decayed_max);
    }

    probe_policy
}

fn scale_nonzero(base: usize, scale_ppm: u64) -> usize {
    if base == 0 {
        return 0;
    }
    let scaled = (u128::from(u64::try_from(base).unwrap_or(u64::MAX))
        .saturating_mul(u128::from(scale_ppm))
        .saturating_add(u128::from(PPM_SCALE / 2)))
        / u128::from(PPM_SCALE);

    usize::try_from(scaled).unwrap_or(usize::MAX).max(1)
}

fn cached_arm_is_productive(arm: &strong_cache::CachedArmOutcome, parent_obj: f64) -> bool {
    let gain_eps = 1.0e-9_f64.max(parent_obj.abs() * 1.0e-6);
    match arm {
        strong_cache::CachedArmOutcome::Fathomed { .. } => true,
        strong_cache::CachedArmOutcome::Optimal { gain, .. } => *gain > gain_eps,
        strong_cache::CachedArmOutcome::Unsolved { .. } => false,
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
    ) -> super::SbBudget {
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
    ) -> super::SbBudget {
        let top_unreliable_frac_ppm = if unreliable_count == 0 {
            0
        } else {
            (u64::try_from(unreliable_count)
                .unwrap_or(1)
                .saturating_mul(super::PPM_SCALE)
                / u64::try_from(total_eligible.max(1)).unwrap_or(1))
            .min(super::PPM_SCALE)
        };
        super::compute_sb_budget_with_context(
            input,
            super::SbBudgetContext {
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
        super::cached_arm_is_productive(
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
            let mut cursor = select::FirstIndexCursor::new(keys.iter().copied());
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
        let root = select::adaptive_probe_policy(def, 0, 0);
        let mid = select::adaptive_probe_policy(def, 8, 0);
        let deep = select::adaptive_probe_policy(def, 64, 0);
        assert_eq!(root.base_pivots, def.max_pivots);
        assert!(mid.base_pivots.get() < root.base_pivots.get());
        assert!(deep.base_pivots.get() < mid.base_pivots.get());
        assert!(deep.base_pivots.get() >= def.base_pivots.get());
    }

    #[test]
    fn decayed_probe_policy_never_drops_below_min_pivots_or_collapses_max_pivots() {
        let def = policy::BranchProbePolicy::default();
        for streak in [0, 1, 2, 5, 8, 16] {
            let decayed = select::decay_probe_policy(def, streak);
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
        let small_denom = select::compute_sb_budget_with_context(
            &input,
            select::SbBudgetContext {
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
        let wide_denom = select::compute_sb_budget_with_context(
            &input,
            select::SbBudgetContext {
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

        let multi_worker = select::compute_sb_budget_with_context(
            &input,
            select::SbBudgetContext {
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
            select::compute_sb_budget_with_context(
                &input,
                select::SbBudgetContext {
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
        let mk_ctx = |frac| select::SbBudgetContext {
            resolve_pass: 0,
            was_in_cooldown: false,
            total_eligible: 16,
            unreliable_count: 8,
            total_integer_cols: 16,
            zero_gain_streak: 0,
            active_workers: 1,
            top_unreliable_frac_ppm: frac,
        };
        let sparse = select::compute_sb_budget_with_context(&input, mk_ctx(1_000_000));
        let seasoned = select::compute_sb_budget_with_context(&input, mk_ctx(0));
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
        let lock_win = select::select_near_best_candidate(
            &cand_refs,
            &[],
            select::CandidateSelectionEnv {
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
        let ctx_absent = select::ProbeEvalContext {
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
        let ev_fathomed = select::evaluate_probe_arms(
            candidates.first().unwrap(),
            (0, 1),
            (&f_down, &opt_200),
            (None, None),
            tables,
            ctx_absent,
        );
        let ev_400 = select::evaluate_probe_arms(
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
        let ev_big_m = select::evaluate_probe_arms(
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
        let ev_bal = select::evaluate_probe_arms(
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
        let probed_eval = select::evaluate_probe_arms(
            &c_probed,
            (0, 1),
            (&opt_1000, &opt_1000),
            (None, None),
            (sym_sel.table(), sym_sel.steering()),
            ctx_absent,
        );
        let winner = select::select_near_best_candidate(
            &[&c_probed, &c_unprobed],
            &[probed_eval],
            select::CandidateSelectionEnv {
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
        let ctx_present = select::ProbeEvalContext {
            parent_obj: 10.0,
            pseudo_cap: None,
            inc_presence: select::IncumbentPresence::Present,
            primal_urgency: 0.5,
            scoring: &pol.scoring,
        };
        let gain_zero = select::conditioned_cached_arm_gain(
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

        let gain_steering = select::conditioned_cached_arm_gain(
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
        let mut ev_allowed = select::EvaluatedProbe {
            col: cand.col,
            floor_val: 0,
            ceil_val: 1,
            down: arm_5_2.clone(),
            up: arm_4.clone(),
            conditioned_score: 1.0,
        };
        let inc_4 = number::Rational::from(4_i64);
        select::apply_arm_dominance_and_lift(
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

        let mut ev_forbidden = select::EvaluatedProbe {
            col: cand.col,
            floor_val: 0,
            ceil_val: 1,
            down: arm_5_2,
            up: arm_4,
            conditioned_score: 1.0,
        };
        let mut pb_forbid = select::StrongBranchProofBounds::default();
        select::apply_arm_dominance_and_lift(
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
                                let (score, origin) = select::score_unprobed_conditioned(
                                    c,
                                    entry,
                                    st_col,
                                    select::UnprobedScoreEnv {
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
                        let env_a = select::CandidateSelectionEnv {
                            table: sel.table(),
                            steering: sel.steering(),
                            scoring: &pol.scoring,
                            inc_presence,
                            primal_urgency: 0.8,
                            pseudo_cap,
                            lock_table: Some(&extracted_struct.locks),
                        };
                        let env_b = select::CandidateSelectionEnv {
                            table: sel.table(),
                            steering: sel.steering(),
                            scoring: &pol.scoring,
                            inc_presence,
                            primal_urgency: 0.8,
                            pseudo_cap,
                            lock_table: Some(&extracted_struct.locks),
                        };
                        let fast_empty =
                            select::select_near_best_from_ranked(&ranked_all, &[], &trail, env_a)
                                .unwrap();
                        let ref_empty =
                            select::select_near_best_candidate(&open_eligible, &[], env_b).unwrap();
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
                        let eval_ctx = select::ProbeEvalContext {
                            parent_obj: 1.0,
                            pseudo_cap,
                            inc_presence,
                            primal_urgency: 0.8,
                            scoring: &pol.scoring,
                        };
                        let cached_probes = vec![
                            select::evaluate_probe_arms(
                                candidates.get(4).unwrap(),
                                (0, 1),
                                (&opt_arm(15.0), &opt_arm(15.0)),
                                (None, None),
                                (sel.table(), sel.steering()),
                                eval_ctx,
                            ),
                            select::evaluate_probe_arms(
                                candidates.get(1).unwrap(),
                                (0, 1),
                                (&opt_arm(0.1), &opt_arm(0.1)),
                                (None, None),
                                (sel.table(), sel.steering()),
                                eval_ctx,
                            ),
                        ];
                        let env_ca = select::CandidateSelectionEnv {
                            table: sel.table(),
                            steering: sel.steering(),
                            scoring: &pol.scoring,
                            inc_presence,
                            primal_urgency: 0.8,
                            pseudo_cap,
                            lock_table: Some(&extracted_struct.locks),
                        };
                        let env_cb = select::CandidateSelectionEnv {
                            table: sel.table(),
                            steering: sel.steering(),
                            scoring: &pol.scoring,
                            inc_presence,
                            primal_urgency: 0.8,
                            pseudo_cap,
                            lock_table: Some(&extracted_struct.locks),
                        };
                        let fast_cached = select::select_near_best_from_ranked(
                            &ranked_all,
                            &cached_probes,
                            &trail,
                            env_ca,
                        )
                        .unwrap();
                        let ref_cached = select::select_near_best_candidate(
                            &open_eligible,
                            &cached_probes,
                            env_cb,
                        )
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
