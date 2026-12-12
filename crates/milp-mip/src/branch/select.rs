//! Candidate ranking and reliability strong-branching selection implementing both standalone
//! [`branch::BranchSelector`] and LP-assisted probing selection.

use std::sync::atomic::{AtomicBool, Ordering};

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, metadata};
use milp_exact::number;

use crate::branch::{self, probe, pseudocost, state, trail};
use crate::kernel::metrics;
use crate::lp_bridge::session;
use crate::policy;

const DEFAULT_SB_WORK_CAP_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(4_096);
const MIN_SB_WORK_CAP_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(2_048);
const SB_WARMUP_FLOOR_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(16_384);
const DEFAULT_PROBE_MIN_PIVOTS: u32 = 32;
const SB_PROBE_LOOKAHEAD_MULT: usize = 4;
const SB_HARD_WORK_MULT: u64 = 3;
const DEPTH_HALF_LIFE: u64 = 8;
const WORKER_HEADROOM_MIN_DEPTH: u32 = 2;
const PPM_SCALE: u64 = 1_000_000;
const MIN_SHARE_PPM: u64 = 250_000;
const MIN_SB_SCALE_PPM: u64 = 250_000;

pub(crate) struct LpSelectRuntime<'a> {
    pub(crate) lp: &'a mut session::LpSession,
    pub(crate) trail: &'a mut trail::BranchTrail,
    pub(crate) learn_ctx: Option<probe::ProbeLearnContext<'a>>,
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
}

/// Deterministic reliability / strong / hybrid branching selector pairing
/// [`branch::PseudocostTable`] with [`probe::probe_candidate`].
#[derive(Clone, Debug)]
pub struct ReliabilitySelector {
    table: branch::PseudocostTable,
    pending: pseudocost::PendingPseudocostUpdates,
    steering: pseudocost::SteeringTable,
    steering_delta: pseudocost::SteeringDelta,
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
            zero_gain_streak: 0,
            active_workers: 1,
            total_integer_cols: None,
        }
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

        let in_cooldown = self.table.in_cooldown();
        if in_cooldown {
            self.table.step_node();
            self.pending.cooldown_steps = self.pending.cooldown_steps.saturating_add(1);
        }
        let suppress_sb_for_cooldown = in_cooldown && input.depth > 0;
        let min_obs = input.policy.scoring.reliability_threshold.get();

        let global_priors = self.table.global_directional_means_ppm();
        let mut ranked_unreliable: Vec<(&branch::BranchCandidate, f64)> = eligible
            .iter()
            .copied()
            .filter(|c| {
                self.table
                    .entry(c.col)
                    .is_none_or(|e| !e.is_reliable(min_obs))
            })
            .map(|c| {
                let (s, _) = pseudocost::score_candidate(
                    c,
                    self.table.entry(c.col),
                    global_priors,
                    Some(&self.steering),
                    &input.policy.scoring,
                );
                (c, s)
            })
            .collect();
        ranked_unreliable.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.col.cmp(&b.0.col)));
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
            },
        );

        let mut extra_fixings: Vec<branch::DomainBoundChange> = Vec::new();
        let mut probed_scores: Vec<(&branch::BranchCandidate, probe::StrongProbeOutcome)> =
            Vec::new();
        let mut sb_improved = false;
        let mut fails = 0_usize;
        let mut probes_done = 0_usize;
        let mut best_probe_score: Option<f64> = None;

        let mut active_hold = lp_ctx.lp_hold;
        let effective_probe_policy =
            adaptive_probe_policy(input.policy.probe, input.depth, self.zero_gain_streak);

        if budget.allow_sb {
            let hard_cap = budget.work_cap.saturating_mul(SB_HARD_WORK_MULT);
            let mut sb_frame = clock.push_frame_sub_ticks(hard_cap);
            for (cand, _) in ranked_unreliable {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err(branch::BranchError::Stopped {
                        reason: clock::StopReason::Cancelled,
                    });
                }
                if trail.bounds(cand.col).is_some_and(|b| b.is_fixed()) {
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

                if probe_out.both_fathomed() {
                    let reason = if matches!(probe_out.down, probe::ProbeArmOutcome::Cutoff { .. })
                        && matches!(probe_out.up, probe::ProbeArmOutcome::Cutoff { .. })
                    {
                        branch::PruneReason::ObjectiveCutoff
                    } else {
                        branch::PruneReason::Infeasible
                    };
                    self.steering.record_closure(cand.col);
                    self.steering_delta.closures.push(cand.col);
                    self.zero_gain_streak = 0;
                    self.table.note_sb_round_outcome(
                        branch::SbRoundOutcome::ImprovedBoundOrCutoff,
                        input.policy.sb_backoff,
                    );
                    self.pending
                        .sb_rounds
                        .push(branch::SbRoundOutcome::ImprovedBoundOrCutoff);

                    return Ok(LpSelectOutcome::PruneNode { reason });
                }

                if let Some((forced_side, forced_val)) = probe_out.single_forced_fixing() {
                    sb_improved = true;
                    self.steering.record_closure(cand.col);
                    self.steering_delta.closures.push(cand.col);
                    self.record_inference_bump(cand.col, 1.0);
                    let res = trail.tighten(
                        cand.col,
                        forced_side,
                        forced_val,
                        crate::kernel::trail::TrailReason::Decision,
                        trail::BoxOrigin::Exact,
                        false,
                    );
                    if matches!(res, Ok(crate::kernel::trail::TightenOutcome::Conflict)) {
                        self.zero_gain_streak = 0;
                        self.table.note_sb_round_outcome(
                            branch::SbRoundOutcome::ImprovedBoundOrCutoff,
                            input.policy.sb_backoff,
                        );
                        self.pending
                            .sb_rounds
                            .push(branch::SbRoundOutcome::ImprovedBoundOrCutoff);
                        return Ok(LpSelectOutcome::PruneNode {
                            reason: branch::PruneReason::Infeasible,
                        });
                    }
                    if let Some(lp_b) = lp.column_bounds(cand.col) {
                        let crosses = match forced_side {
                            domain::Side::Lower => forced_val > lp_b.upper(),
                            domain::Side::Upper => forced_val < lp_b.lower(),
                        };
                        if crosses {
                            self.zero_gain_streak = 0;
                            self.table.note_sb_round_outcome(
                                branch::SbRoundOutcome::ImprovedBoundOrCutoff,
                                input.policy.sb_backoff,
                            );
                            self.pending
                                .sb_rounds
                                .push(branch::SbRoundOutcome::ImprovedBoundOrCutoff);
                            return Ok(LpSelectOutcome::PruneNode {
                                reason: branch::PruneReason::Infeasible,
                            });
                        }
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
                    self.record_probe_observations(
                        cand,
                        lp_ctx.parent_obj,
                        &probe_out,
                        &input.policy.scoring,
                    );
                    probed_scores.push((cand, probe_out));
                    break;
                }

                self.record_probe_observations(
                    cand,
                    lp_ctx.parent_obj,
                    &probe_out,
                    &input.policy.scoring,
                );
                if arm_is_productive(&probe_out.down, lp_ctx.parent_obj)
                    || arm_is_productive(&probe_out.up, lp_ctx.parent_obj)
                {
                    sb_improved = true;
                }
                let both_unsolved =
                    matches!(probe_out.down, probe::ProbeArmOutcome::Unsolved { .. })
                        && matches!(probe_out.up, probe::ProbeArmOutcome::Unsolved { .. });
                if both_unsolved {
                    fails = fails.saturating_add(1);
                } else {
                    let sc = probe_out.combined_score;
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
                probed_scores.push((cand, probe_out));
            }
            let _ = sb_frame.finish();

            if !probed_scores.is_empty() {
                let any_fathomed = probed_scores
                    .iter()
                    .any(|(_, po)| po.down.is_fathomed() || po.up.is_fathomed());
                let any_productive = sb_improved || any_fathomed || !extra_fixings.is_empty();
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

        let still_open = |col| trail.bounds(col).is_some_and(|b| !b.is_fixed());
        let global_priors = self.table.global_directional_means_ppm();
        let mut probe_cursor = FirstIndexCursor::new(probed_scores.iter().map(|(pc, _)| pc.col));
        let best = eligible
            .iter()
            .copied()
            .filter(|c| still_open(c.col))
            .map(|c| {
                let probe_idx = probe_cursor.seek(c.col);
                if let Some((_, po)) = probe_idx.and_then(|i| probed_scores.get(i)) {
                    (
                        c,
                        po.combined_score,
                        branch::BranchScoreOrigin::StrongBranchProbe,
                        probe_idx,
                    )
                } else {
                    let (score, origin) = pseudocost::score_candidate(
                        c,
                        self.table.entry(c.col),
                        global_priors,
                        Some(&self.steering),
                        &input.policy.scoring,
                    );
                    (c, score, origin, None)
                }
            })
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.col.cmp(&a.0.col)));
        // Final selection pass: one open-bound check plus a probe lookup or pseudocost score
        // per eligible candidate.
        clock.record(
            clock::CounterFamily::Node,
            u64::try_from(eligible.len()).unwrap_or(u64::MAX),
        );

        let Some((selected, score_f64, score_origin, selected_probe)) = best else {
            return Ok(LpSelectOutcome::TightenedResolve(extra_fixings));
        };
        let score_ppm = pseudocost::float_to_clamped_ppm(score_f64);

        let cur_bounds = trail
            .bounds(selected.col)
            .unwrap_or(selected.current_bounds);
        let (floor_val, ceil_val) = probe::split_bounds_around_lp(
            selected.lp_value,
            cur_bounds.lower(),
            cur_bounds.upper(),
        );

        let (down_est, up_est) =
            if let Some((_, po)) = selected_probe.and_then(|i| probed_scores.get(i)) {
                (
                    probe_arm_estimate(&po.down, lp_ctx.objective.as_ref(), lp_ctx.obj_offset),
                    probe_arm_estimate(&po.up, lp_ctx.objective.as_ref(), lp_ctx.obj_offset),
                )
            } else {
                (number::Rational::zero(), number::Rational::zero())
            };

        let step = branch::BranchStep {
            selected_col: selected.col,
            score_ppm,
            score_origin,
            down: branch::ChildBranchSpec {
                direction: branch::BranchDirection::Down,
                branching_change: branch::DomainBoundChange::new(
                    selected.col,
                    domain::Side::Upper,
                    floor_val,
                ),
                extra_fixings: extra_fixings.clone(),
                dual_bound_estimate: down_est,
                child_node_id: None,
            },
            up: branch::ChildBranchSpec {
                direction: branch::BranchDirection::Up,
                branching_change: branch::DomainBoundChange::new(
                    selected.col,
                    domain::Side::Lower,
                    ceil_val,
                ),
                extra_fixings,
                dual_bound_estimate: up_est,
                child_node_id: None,
            },
        };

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

        let honor_priorities = input.policy.scoring.honor_priority_orders.is_on();
        let top_priority = input
            .candidates
            .iter()
            .map(|c| c.priority_class)
            .min()
            .unwrap_or_else(|| metadata::PriorityClass::new(0));

        let global_priors = self.table.global_directional_means_ppm();
        let best = input
            .candidates
            .iter()
            .filter(|c| !honor_priorities || c.priority_class == top_priority)
            .map(|c| {
                let (score, origin) = pseudocost::score_candidate(
                    c,
                    self.table.entry(c.col),
                    global_priors,
                    Some(&self.steering),
                    &input.policy.scoring,
                );
                (c, score, origin)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.col.cmp(&a.0.col)));

        let Some((selected, score_f64, score_origin)) = best else {
            return Err(branch::BranchError::EmptyCandidateSet);
        };
        let score_ppm = pseudocost::float_to_clamped_ppm(score_f64);

        let (floor_val, ceil_val) = probe::split_bounds_around_lp(
            selected.lp_value,
            selected.current_bounds.lower(),
            selected.current_bounds.upper(),
        );
        let step = branch::BranchStep {
            selected_col: selected.col,
            score_ppm,
            score_origin,
            down: branch::ChildBranchSpec {
                direction: branch::BranchDirection::Down,
                branching_change: branch::DomainBoundChange::new(
                    selected.col,
                    domain::Side::Upper,
                    floor_val,
                ),
                extra_fixings: Vec::new(),
                dual_bound_estimate: number::Rational::zero(),
                child_node_id: None,
            },
            up: branch::ChildBranchSpec {
                direction: branch::BranchDirection::Up,
                branching_change: branch::DomainBoundChange::new(
                    selected.col,
                    domain::Side::Lower,
                    ceil_val,
                ),
                extra_fixings: Vec::new(),
                dual_bound_estimate: number::Rational::zero(),
                child_node_id: None,
            },
        };

        Ok(branch::BranchDecision::Branch(Box::new(step)))
    }
}

impl ReliabilitySelector {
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
                probe.work_sub_ticks.saturating_sub(half_work),
                *scoring,
            );
            self.record_observation_f64(cand.col, branch::BranchDirection::Up, per_unit);
            self.pending
                .observations
                .push(pseudocost::PseudocostObservation {
                    col: cand.col,
                    dir: branch::BranchDirection::Up,
                    unit_gain_ppm: ppm,
                    probe_work_sub_ticks: probe.work_sub_ticks.saturating_sub(half_work),
                });
        }
    }
}

fn probe_arm_estimate(
    arm: &probe::ProbeArmOutcome,
    objective: Option<&state::ObjectiveState>,
    obj_offset: i128,
) -> number::Rational {
    let raw_sb = match arm {
        probe::ProbeArmOutcome::Optimal {
            safe_bound: Some(sb),
            ..
        }
        | probe::ProbeArmOutcome::Cutoff { safe_bound: sb }
        | probe::ProbeArmOutcome::Unsolved {
            partial_bound: Some(sb),
        } => sb,
        _ => return number::Rational::zero(),
    };
    match objective {
        Some(obj) => obj.snap_rational_to_lattice(raw_sb),
        None => raw_sb.clone() + number::Rational::from(obj_offset),
    }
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
}

#[cfg(test)]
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

#[cfg(test)]
fn compute_sb_budget_with_streak(
    input: &branch::BranchInput<'_>,
    resolve_pass: usize,
    was_in_cooldown: bool,
    total_eligible: usize,
    unreliable_count: usize,
    zero_gain_streak: u32,
) -> SbBudget {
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
        },
    )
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
    let eff_lookahead = scale_nonzero(lookahead_cap, combined_u64).min(lookahead_cap);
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

fn arm_is_productive(arm: &probe::ProbeArmOutcome, parent_obj: f64) -> bool {
    let gain_eps = 1.0e-9_f64.max(parent_obj.abs() * 1.0e-6);
    match arm {
        probe::ProbeArmOutcome::Infeasible { .. } | probe::ProbeArmOutcome::Cutoff { .. } => true,
        probe::ProbeArmOutcome::Optimal { gain, .. } => *gain > gain_eps,
        probe::ProbeArmOutcome::Unsolved { .. } => false,
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{column, metadata};
    use milp_core::space::node as space_node;

    use crate::branch::{self, BranchSelector as _, probe, select, state};
    use crate::policy;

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
        let metrics = crate::kernel::metrics::Metrics::new();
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
        use crate::branch::trail;
        use crate::lp_bridge::session;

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
        let metrics = crate::kernel::metrics::Metrics::new();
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
        let pol = policy::BranchPolicy {
            scoring: policy::BranchScoringPolicy {
                honor_priority_orders: policy::Switch::Off,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut selector = select::ReliabilitySelector::new(7);
        let metrics = crate::kernel::metrics::Metrics::new();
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
        use crate::branch::trail;
        use crate::lp_bridge::session;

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
        let metrics = crate::kernel::metrics::Metrics::new();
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

        let pol1 = policy::BranchPolicy {
            probe: policy::BranchProbePolicy {
                max_pivots: policy::PositiveCount::const_new(4_096),
                lookahead_cap: policy::PositiveCount::const_new(1),
                ..Default::default()
            },
            ..Default::default()
        };
        let pol3 = policy::BranchPolicy {
            probe: policy::BranchProbePolicy {
                max_pivots: policy::PositiveCount::const_new(4_096),
                lookahead_cap: policy::PositiveCount::const_new(3),
                ..Default::default()
            },
            ..Default::default()
        };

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
                    let mut m = crate::kernel::metrics::Metrics::new();
                    m.record_phase(
                        crate::kernel::metrics::Phase::NodeLp,
                        clock::DetClock::work_units_to_sub_ticks(node_lp_wu),
                    );
                    m.record_phase(
                        crate::kernel::metrics::Phase::StrongBranching,
                        clock::DetClock::work_units_to_sub_ticks(node_lp_wu * sb_per_mille / 1_000),
                    );
                    let input = branch::BranchInput {
                        node_id: space_node::NodeId::new(0, 0),
                        depth,
                        policy: &pol,
                        candidates: &cands,
                        metrics: &m,
                    };
                    let b = select::compute_sb_budget(&input, 0, false, 4, 4);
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
        let mut m = crate::kernel::metrics::Metrics::new();
        m.record_phase(
            crate::kernel::metrics::Phase::RootLp,
            clock::DetClock::work_units_to_sub_ticks(300_000),
        );
        m.record_phase(
            crate::kernel::metrics::Phase::StrongBranching,
            clock::DetClock::work_units_to_sub_ticks(110_000),
        );

        let depth0_input = branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 0,
            policy: &pol,
            candidates: &cands,
            metrics: &m,
        };
        let b0 = select::compute_sb_budget(&depth0_input, 0, false, 4, 4);
        assert!(b0.allow_sb);
        assert!(b0.work_cap >= select::MIN_SB_WORK_CAP_SUB_TICKS);
        assert!(b0.work_cap <= select::DEFAULT_SB_WORK_CAP_SUB_TICKS);

        // Single-candidate non-root nodes skip SB (root allows 1-candidate probing for forced fixings).
        let depth1_input = branch::BranchInput {
            depth: 1,
            ..depth0_input
        };
        let b_single = select::compute_sb_budget(&depth1_input, 0, false, 1, 1);
        assert!(!b_single.allow_sb);
        let b_single_root = select::compute_sb_budget(&depth0_input, 0, false, 1, 1);
        assert!(b_single_root.allow_sb);
        let b1_multi = select::compute_sb_budget(&depth1_input, 0, false, 4, 4);
        assert!(b1_multi.allow_sb);

        let depth2_input = branch::BranchInput {
            depth: 2,
            ..depth0_input
        };
        let b2 = select::compute_sb_budget(&depth2_input, 0, false, 4, 4);
        assert!(b2.allow_sb);
        assert_eq!(b2.work_cap, select::MIN_SB_WORK_CAP_SUB_TICKS);

        // Once NodeLp grows to 400,000 WU (effective_lp = 400k + min(300k, 400k) + 16,384 = 716,384),
        // SB is within its share again, and reliability scaling reduces probes.
        let mut m_with_node = m.clone();
        m_with_node.record_phase(
            crate::kernel::metrics::Phase::NodeLp,
            clock::DetClock::work_units_to_sub_ticks(400_000),
        );
        let depth3_input = branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 3,
            policy: &pol,
            candidates: &cands,
            metrics: &m_with_node,
        };
        let depth3_unrel = select::compute_sb_budget(&depth3_input, 0, false, 4, 4);
        let depth3_half_rel = select::compute_sb_budget(&depth3_input, 0, false, 4, 2);
        assert!(depth3_unrel.allow_sb);
        assert!(depth3_half_rel.max_probes < depth3_unrel.max_probes);
        assert!(depth3_unrel.work_cap <= select::DEFAULT_SB_WORK_CAP_SUB_TICKS);

        let depth8_input = branch::BranchInput {
            depth: 8,
            ..depth3_input
        };

        // Resolve pass 1 halves max_probes cleanly while resolve_pass >= 2 disables SB.
        let pass0 = select::compute_sb_budget(&depth8_input, 0, false, 4, 4);
        let pass1_within = select::compute_sb_budget(&depth8_input, 1, false, 4, 4);
        let pass2_within = select::compute_sb_budget(&depth8_input, 2, false, 4, 4);
        let pass2_depth0 = select::compute_sb_budget(&depth0_input, 2, false, 4, 4);
        assert!(pass1_within.allow_sb);
        assert!(pass1_within.max_probes < pass0.max_probes);
        assert!(!pass2_within.allow_sb);
        assert!(!pass2_depth0.allow_sb);

        // Huge RootLp alone (400,000 WU, NodeLp = 0) must NOT subsidize SB at depth >= 2: the
        // work cap stays at its throttled minimum.
        let mut m_root_rich = crate::kernel::metrics::Metrics::new();
        m_root_rich.record_phase(
            crate::kernel::metrics::Phase::RootLp,
            clock::DetClock::work_units_to_sub_ticks(400_000),
        );
        m_root_rich.record_phase(
            crate::kernel::metrics::Phase::StrongBranching,
            clock::DetClock::work_units_to_sub_ticks(110_000),
        );
        let b_root_rich = select::compute_sb_budget(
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
        let mut m_small = crate::kernel::metrics::Metrics::new();
        m_small.record_phase(
            crate::kernel::metrics::Phase::RootLp,
            clock::DetClock::work_units_to_sub_ticks(64_000),
        );
        let mut m_large = crate::kernel::metrics::Metrics::new();
        m_large.record_phase(
            crate::kernel::metrics::Phase::RootLp,
            clock::DetClock::work_units_to_sub_ticks(640_000),
        );
        let b_small = select::compute_sb_budget(
            &branch::BranchInput {
                metrics: &m_small,
                ..depth0_input
            },
            0,
            false,
            4,
            4,
        );
        let b_large = select::compute_sb_budget(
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
        use crate::branch::trail;
        use crate::lp_bridge::session;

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
        let metrics = crate::kernel::metrics::Metrics::new();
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
        assert!(!select::arm_is_productive(&zero_arm, 10.0));
        for _ in 0..pol.sb_backoff.zero_gain_trigger_rounds.get() {
            sel.table_mut()
                .note_sb_round_outcome(branch::SbRoundOutcome::ZeroGain, pol.sb_backoff);
        }
        assert!(sel.table().in_cooldown());

        // Root (depth 0) keeps full lookahead, while deeper nodes decay smoothly by depth and
        // `combined_scale_ppm`.
        let root_budget = select::compute_sb_budget(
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

        let shallow_budget = select::compute_sb_budget(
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

        let mid_budget = select::compute_sb_budget(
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

        let deep_budget = select::compute_sb_budget(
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

        let shallow_reliable = select::compute_sb_budget(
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
        let very_deep_budget = select::compute_sb_budget(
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
        let mut rich_metrics = crate::kernel::metrics::Metrics::new();
        rich_metrics.record_phase(
            crate::kernel::metrics::Phase::NodeLp,
            clock::DetClock::work_units_to_sub_ticks(32_768),
        );
        let streak0 = select::compute_sb_budget_with_streak(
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
        let streak2 = select::compute_sb_budget_with_streak(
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
        let streak8 = select::compute_sb_budget_with_streak(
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
        use crate::branch::trail;
        use crate::lp_bridge::session;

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
        let metrics = crate::kernel::metrics::Metrics::new();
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
        let est = select::probe_arm_estimate(&arm, Some(&obj_state), obj_state.offset);
        assert_eq!(est, number::Rational::from(9_i128));

        // Partial safe bound on Unsolved also snaps cleanly.
        let partial = probe::ProbeArmOutcome::Unsolved {
            partial_bound: Some(number::Rational::new(7, 2).unwrap()),
        };
        assert_eq!(
            select::probe_arm_estimate(&partial, Some(&obj_state), obj_state.offset),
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
        let mut m = crate::kernel::metrics::Metrics::new();
        m.record_phase(
            crate::kernel::metrics::Phase::NodeLp,
            clock::DetClock::work_units_to_sub_ticks(90_000),
        );
        m.record_phase(
            crate::kernel::metrics::Phase::StrongBranching,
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
            let mut m = crate::kernel::metrics::Metrics::new();
            m.record_phase(
                crate::kernel::metrics::Phase::NodeLp,
                clock::DetClock::work_units_to_sub_ticks(node_lp_wu),
            );
            m.record_phase(
                crate::kernel::metrics::Phase::StrongBranching,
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
}
