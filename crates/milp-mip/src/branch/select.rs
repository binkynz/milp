//! Candidate ranking and reliability strong-branching selection implementing both standalone
//! [`branch::BranchSelector`] and LP-assisted probing selection.

use std::sync::atomic::{AtomicBool, Ordering};

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::metadata;
use milp_exact::number;

use crate::branch::{self, probe, pseudocost, trail};
use crate::kernel::metrics;
use crate::lp_bridge::session;
use crate::policy;

const DEFAULT_SB_WORK_CAP_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(8_192);
const MIN_SB_WORK_CAP_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(1_024);
const SB_ROOT_LP_CAP_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(32_768);
const SB_SHALLOW_ROOT_LP_CAP_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(16_384);
const SB_WARMUP_FLOOR_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(4_096);
const SB_MAX_BACKOFF_SHIFT: u8 = 2;
const DEPTH_HALF_LIFE: u64 = 8;
const SHARE_ABORT_MIN_DEPTH: u32 = 2;
const PPM_SCALE: u64 = 1_000_000;
const MIN_SHARE_PPM: u64 = 250_000;
const MIN_SB_SCALE_PPM: u64 = 125_000;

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
        }
    }

    /// Sets the forced-fixing resolve pass index (`0` initial, `>= 1` after forced fixings).
    #[must_use]
    pub const fn with_resolve_pass(mut self, resolve_pass: usize) -> Self {
        self.resolve_pass = resolve_pass;
        self
    }
}

/// Deterministic reliability / strong / hybrid branching selector pairing
/// [`branch::PseudocostTable`] with [`probe::probe_candidate`].
#[derive(Clone, Debug)]
pub struct ReliabilitySelector {
    table: branch::PseudocostTable,
    pending: pseudocost::PendingPseudocostUpdates,
}

impl ReliabilitySelector {
    /// Creates a [`ReliabilitySelector`] initialized with deterministic seed `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            table: branch::PseudocostTable::new(seed),
            pending: pseudocost::PendingPseudocostUpdates::new(),
        }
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

        if input.depth <= 2 && self.table.in_cooldown() {
            self.table.note_sb_round_outcome(
                branch::SbRoundOutcome::ImprovedBoundOrCutoff,
                input.policy.sb_backoff,
            );
            self.pending
                .sb_rounds
                .push(branch::SbRoundOutcome::ImprovedBoundOrCutoff);
        }
        let was_in_cooldown = self.table.in_cooldown();
        if was_in_cooldown {
            self.table.step_node();
            self.pending.cooldown_steps = self.pending.cooldown_steps.saturating_add(1);
        }
        let min_obs = input.policy.scoring.reliability_threshold.get();

        let mut ranked_unreliable: Vec<(&branch::BranchCandidate, u64)> = eligible
            .iter()
            .copied()
            .filter(|c| {
                self.table
                    .entry(c.col)
                    .is_none_or(|e| !e.is_reliable(min_obs))
            })
            .map(|c| {
                let (s, _) = pseudocost::score_candidate_ppm(
                    c,
                    self.table.entry(c.col),
                    &input.policy.scoring,
                );
                (c, s)
            })
            .collect();
        ranked_unreliable.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.col.cmp(&b.0.col)));

        let budget = compute_sb_budget(
            &input,
            lp_ctx.resolve_pass,
            was_in_cooldown,
            eligible.len(),
            ranked_unreliable.len(),
        );

        let mut extra_fixings: Vec<branch::DomainBoundChange> = Vec::new();
        let mut probed_scores: Vec<(&branch::BranchCandidate, probe::StrongProbeOutcome)> =
            Vec::new();
        let mut sb_improved = false;
        let sb_work_start = clock.spent_sub_ticks();
        let mut fails = 0_usize;
        let mut probes_done = 0_usize;
        let mut best_probe_score_ppm: Option<u64> = None;

        if budget.allow_sb {
            for (cand, _) in ranked_unreliable {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err(branch::BranchError::Stopped {
                        reason: clock::StopReason::Cancelled,
                    });
                }
                if trail.bounds(cand.col).is_some_and(|b| b.is_fixed()) {
                    continue;
                }
                let elapsed = clock.spent_sub_ticks().saturating_sub(sb_work_start);
                if elapsed >= budget.work_cap
                    || probes_done >= budget.max_probes
                    || fails >= budget.eff_lookahead
                {
                    break;
                }
                let remaining_cap = budget.work_cap.saturating_sub(elapsed);

                let probe_out = probe::probe_candidate(
                    lp,
                    trail,
                    probe::ProbeRequest {
                        candidate: cand,
                        parent_obj: lp_ctx.parent_obj,
                        cutoff: lp_ctx.cutoff,
                        probe_policy: &input.policy.probe,
                        scoring_policy: &input.policy.scoring,
                        cancel,
                        arm_work_cap_sub_ticks: Some(remaining_cap),
                    },
                    clock,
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
                    self.table.note_sb_round_outcome(
                        branch::SbRoundOutcome::ImprovedBoundOrCutoff,
                        input.policy.sb_backoff,
                    );

                    return Ok(LpSelectOutcome::PruneNode { reason });
                }

                if let Some((forced_side, forced_val)) = probe_out.single_forced_fixing() {
                    sb_improved = true;
                    let res = trail.tighten(
                        cand.col,
                        forced_side,
                        forced_val,
                        crate::kernel::trail::TrailReason::Decision,
                        trail::BoxOrigin::Exact,
                        false,
                    );
                    if matches!(res, Ok(crate::kernel::trail::TightenOutcome::Conflict)) {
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
                            return Ok(LpSelectOutcome::PruneNode {
                                reason: branch::PruneReason::Infeasible,
                            });
                        }
                    }
                    let _ = lp
                        .tighten_column(cand.col, forced_side, forced_val)
                        .map_err(branch::BranchError::Session)?;
                    extra_fixings.push(branch::DomainBoundChange::new(
                        cand.col,
                        forced_side,
                        forced_val,
                    ));
                    record_probe_observations(
                        &mut self.table,
                        &mut self.pending,
                        cand,
                        lp_ctx.parent_obj,
                        &probe_out,
                        &input.policy.scoring,
                    );
                    probed_scores.push((cand, probe_out));
                    fails = 0;
                    continue;
                }

                record_probe_observations(
                    &mut self.table,
                    &mut self.pending,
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
                    let improved = match best_probe_score_ppm {
                        None => true,
                        Some(prev) => {
                            let margin = (prev / 1_000_000).max(1);
                            probe_out.combined_score_ppm > prev.saturating_add(margin)
                        }
                    };
                    if improved {
                        best_probe_score_ppm = Some(probe_out.combined_score_ppm);
                        fails = 0;
                    } else {
                        fails = fails.saturating_add(1);
                    }
                }
                probed_scores.push((cand, probe_out));
            }

            let any_fathomed = probed_scores
                .iter()
                .any(|(_, po)| po.down.is_fathomed() || po.up.is_fathomed());
            let any_productive = sb_improved || any_fathomed || !extra_fixings.is_empty();
            let sb_outcome = if any_productive {
                Some(branch::SbRoundOutcome::ImprovedBoundOrCutoff)
            } else if probed_scores.len() >= 2 {
                Some(branch::SbRoundOutcome::ZeroGain)
            } else {
                None
            };
            if let Some(outcome) = sb_outcome {
                let mut backoff = input.policy.sb_backoff;
                if backoff.max_shift.get() > SB_MAX_BACKOFF_SHIFT {
                    backoff.max_shift = policy::ShiftCap::const_clamped(SB_MAX_BACKOFF_SHIFT);
                }
                self.table.note_sb_round_outcome(outcome, backoff);
                self.pending.sb_rounds.push(outcome);
            }
        }

        if !extra_fixings.is_empty() {
            return Ok(LpSelectOutcome::TightenedResolve(extra_fixings));
        }

        let still_open = |col| trail.bounds(col).is_some_and(|b| !b.is_fixed());
        let best_probed = probed_scores
            .iter()
            .filter(|(c, _)| still_open(c.col))
            .max_by(|(a, oa), (b, ob)| {
                oa.combined_score_ppm
                    .cmp(&ob.combined_score_ppm)
                    .then_with(|| b.col.cmp(&a.col))
            });

        let best_reliable = eligible
            .iter()
            .copied()
            .filter(|c| still_open(c.col))
            .filter(|c| {
                probed_scores.is_empty()
                    || self
                        .table
                        .entry(c.col)
                        .is_some_and(|e| e.is_reliable(min_obs))
            })
            .map(|c| {
                let (score, origin) = pseudocost::score_candidate_ppm(
                    c,
                    self.table.entry(c.col),
                    &input.policy.scoring,
                );
                (c, score, origin)
            })
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.col.cmp(&a.0.col)));

        let best_estimated = if best_probed.is_some() || best_reliable.is_some() {
            best_reliable
        } else {
            eligible
                .iter()
                .copied()
                .filter(|c| still_open(c.col))
                .map(|c| {
                    let (score, origin) = pseudocost::score_candidate_ppm(
                        c,
                        self.table.entry(c.col),
                        &input.policy.scoring,
                    );
                    (c, score, origin)
                })
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.col.cmp(&a.0.col)))
        };

        let Some((selected, score_ppm, score_origin)) = (match (best_probed, best_estimated) {
            (Some((pc, po)), Some((ec, es, eo))) => {
                if po.combined_score_ppm >= es {
                    Some((
                        *pc,
                        po.combined_score_ppm,
                        branch::BranchScoreOrigin::StrongBranchProbe,
                    ))
                } else {
                    Some((ec, es, eo))
                }
            }
            (Some((pc, po)), None) => Some((
                *pc,
                po.combined_score_ppm,
                branch::BranchScoreOrigin::StrongBranchProbe,
            )),
            (None, Some((ec, es, eo))) => Some((ec, es, eo)),
            (None, None) => None,
        }) else {
            return Ok(LpSelectOutcome::TightenedResolve(extra_fixings));
        };

        let cur_bounds = trail
            .bounds(selected.col)
            .unwrap_or(selected.current_bounds);
        let (floor_val, ceil_val) = probe::split_bounds_around_lp(
            selected.lp_value,
            cur_bounds.lower(),
            cur_bounds.upper(),
        );

        let (down_est, up_est) =
            if let Some((_, po)) = probed_scores.iter().find(|(c, _)| c.col == selected.col) {
                (
                    probe_arm_estimate(&po.down, lp_ctx.obj_offset),
                    probe_arm_estimate(&po.up, lp_ctx.obj_offset),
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

        let best = input
            .candidates
            .iter()
            .filter(|c| !honor_priorities || c.priority_class == top_priority)
            .map(|c| {
                let (score, origin) = pseudocost::score_candidate_ppm(
                    c,
                    self.table.entry(c.col),
                    &input.policy.scoring,
                );
                (c, score, origin)
            })
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.col.cmp(&a.0.col)));

        let Some((selected, score_ppm, score_origin)) = best else {
            return Err(branch::BranchError::EmptyCandidateSet);
        };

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

fn record_probe_observations(
    table: &mut branch::PseudocostTable,
    pending: &mut pseudocost::PendingPseudocostUpdates,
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
        let ppm = pseudocost::compute_unit_gain_ppm(
            cand.lp_value,
            parent_obj,
            objective_approx,
            branch::BranchDirection::Down,
        );
        table.record_observation(
            cand.col,
            branch::BranchDirection::Down,
            ppm,
            half_work,
            *scoring,
        );
        pending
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
        let ppm = pseudocost::compute_unit_gain_ppm(
            cand.lp_value,
            parent_obj,
            objective_approx,
            branch::BranchDirection::Up,
        );
        table.record_observation(
            cand.col,
            branch::BranchDirection::Up,
            ppm,
            probe.work_sub_ticks.saturating_sub(half_work),
            *scoring,
        );
        pending
            .observations
            .push(pseudocost::PseudocostObservation {
                col: cand.col,
                dir: branch::BranchDirection::Up,
                unit_gain_ppm: ppm,
                probe_work_sub_ticks: probe.work_sub_ticks.saturating_sub(half_work),
            });
    }
}

fn probe_arm_estimate(arm: &probe::ProbeArmOutcome, obj_offset: i128) -> number::Rational {
    match arm {
        probe::ProbeArmOutcome::Optimal {
            safe_bound: Some(sb),
            ..
        }
        | probe::ProbeArmOutcome::Cutoff { safe_bound: sb } => {
            sb.clone() + number::Rational::from(obj_offset)
        }
        _ => number::Rational::zero(),
    }
}

#[derive(Clone, Copy, Debug)]
struct SbBudget {
    allow_sb: bool,
    eff_lookahead: usize,
    max_probes: usize,
    work_cap: u64,
}

fn compute_sb_budget(
    input: &branch::BranchInput<'_>,
    resolve_pass: usize,
    was_in_cooldown: bool,
    total_eligible: usize,
    unreliable_count: usize,
) -> SbBudget {
    let sb_sub = input
        .metrics
        .phase_sub_ticks(metrics::Phase::StrongBranching);
    let node_lp_sub = input.metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let root_lp_sub = input.metrics.phase_sub_ticks(metrics::Phase::RootLp);
    let effective_lp_sub = node_lp_sub
        .saturating_add(root_lp_sub.min(node_lp_sub.max(SB_ROOT_LP_CAP_SUB_TICKS)))
        .saturating_add(SB_WARMUP_FLOOR_SUB_TICKS);
    let sb_within_share = sb_sub.saturating_mul(3) <= effective_lp_sub;
    let share_abort =
        (input.depth >= SHARE_ABORT_MIN_DEPTH || resolve_pass >= 1) && !sb_within_share;
    let allow_sb = input.policy.probe.max_pivots.get() > 0 && !was_in_cooldown && !share_abort;

    let depth_ppm = PPM_SCALE.saturating_mul(DEPTH_HALF_LIFE)
        / DEPTH_HALF_LIFE.saturating_add(u64::from(input.depth));
    let reliable_count = total_eligible.saturating_sub(unreliable_count);
    let rel_scale_ppm = if total_eligible == 0 {
        PPM_SCALE
    } else {
        PPM_SCALE.saturating_sub(
            500_000_u64.saturating_mul(u64::try_from(reliable_count).unwrap_or(u64::MAX))
                / u64::try_from(total_eligible).unwrap_or(1),
        )
    };
    let target_sb_sub = (effective_lp_sub / 4).max(1);
    let share_ppm = if sb_sub <= target_sb_sub {
        PPM_SCALE
    } else {
        (target_sb_sub.saturating_mul(PPM_SCALE) / sb_sub).clamp(MIN_SHARE_PPM, PPM_SCALE)
    };
    let combined_scale_ppm =
        ((u128::from(depth_ppm) * u128::from(rel_scale_ppm) * u128::from(share_ppm))
            / (u128::from(PPM_SCALE) * u128::from(PPM_SCALE)))
        .clamp(u128::from(MIN_SB_SCALE_PPM), u128::from(PPM_SCALE));

    let policy_cap = clock::DetClock::work_units_to_sub_ticks(
        u64::from(input.policy.probe.max_pivots.get()).saturating_mul(128),
    );
    let shallow_lp_anchor = node_lp_sub.max(root_lp_sub.min(SB_SHALLOW_ROOT_LP_CAP_SUB_TICKS));
    let anchor_cap = if input.depth <= 2 {
        (shallow_lp_anchor / 2).min(DEFAULT_SB_WORK_CAP_SUB_TICKS.saturating_mul(2))
    } else {
        (shallow_lp_anchor / 2).min(DEFAULT_SB_WORK_CAP_SUB_TICKS)
    };
    let base_work_cap = anchor_cap.min(policy_cap).max(MIN_SB_WORK_CAP_SUB_TICKS);
    let scaled_work_cap =
        u64::try_from((u128::from(base_work_cap) * combined_scale_ppm) / u128::from(PPM_SCALE))
            .unwrap_or(base_work_cap)
            .max(MIN_SB_WORK_CAP_SUB_TICKS);
    let pass_shift = u32::try_from(resolve_pass).unwrap_or(16).min(16);
    let work_cap = (scaled_work_cap >> pass_shift).max(MIN_SB_WORK_CAP_SUB_TICKS);

    let lookahead_cap = usize::try_from(input.policy.probe.lookahead_cap.get()).unwrap_or(8);
    let (eff_lookahead, max_probes) = if resolve_pass >= 1 {
        let probe_shift = u32::try_from(resolve_pass.saturating_sub(1))
            .unwrap_or(8)
            .min(8);
        (
            1_usize.min(lookahead_cap),
            (2_usize >> probe_shift).max(1).min(lookahead_cap),
        )
    } else {
        match input.depth {
            0..=2 => (lookahead_cap, lookahead_cap),
            3..=6 => (
                (lookahead_cap / 2).max(3).min(lookahead_cap),
                6_usize.min(lookahead_cap),
            ),
            _ => (2_usize.min(lookahead_cap), 4_usize.min(lookahead_cap)),
        }
    };

    SbBudget {
        allow_sb,
        eff_lookahead,
        max_probes,
        work_cap,
    }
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

    use crate::branch::{self, BranchSelector as _, select};
    use crate::policy;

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
        // 2 x0 + 2 x1 >= 3, min x0 + 2 x1 -> LP optimal (x0=1, x1=0.5); probing x1<=0 fathoms -> fixes x1>=1!
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(0),
            ),
        )
        .unwrap();
        mb.add_level(
            milp_core::problem::objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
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
        let cands = vec![branch::BranchCandidate {
            col: x1,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        }];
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
    fn sb_share_gate_caps_root_lp_and_scales_with_depth_and_reliability() {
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

        // Huge RootLp alone must be capped at 32,768 WU: with NodeLp = 0 and RootLp = 300,000 WU,
        // effective_lp = 32,768 + 4,096 = 36,864 WU -> SB = 13,000 WU (13_000 * 3 = 39_000 > 36_864)
        // must abort SB at depth >= 2, whereas depth 0 only tapers share_ppm smoothly.
        let mut m = crate::kernel::metrics::Metrics::new();
        m.record_phase(
            crate::kernel::metrics::Phase::RootLp,
            clock::DetClock::work_units_to_sub_ticks(300_000),
        );
        m.record_phase(
            crate::kernel::metrics::Phase::StrongBranching,
            clock::DetClock::work_units_to_sub_ticks(13_000),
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
        assert!(b0.work_cap < select::DEFAULT_SB_WORK_CAP_SUB_TICKS);

        let depth2_input = branch::BranchInput {
            depth: 2,
            ..depth0_input
        };
        let b2 = select::compute_sb_budget(&depth2_input, 0, false, 4, 4);
        assert!(!b2.allow_sb);

        // Once NodeLp grows to 100,000 WU, SB share (12,000 * 3 = 36,000 <= 134,816) is allowed again,
        // and reliability scaling reduces per-node work cap monotonically.
        let mut m_with_node = m.clone();
        m_with_node.record_phase(
            crate::kernel::metrics::Phase::NodeLp,
            clock::DetClock::work_units_to_sub_ticks(100_000),
        );
        let depth8_input = branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 8,
            policy: &pol,
            candidates: &cands,
            metrics: &m_with_node,
        };
        let depth8_unrel = select::compute_sb_budget(&depth8_input, 0, false, 4, 4);
        let depth8_half_rel = select::compute_sb_budget(&depth8_input, 0, false, 4, 2);
        assert!(depth8_unrel.allow_sb);
        assert!(depth8_half_rel.work_cap < depth8_unrel.work_cap);

        // Resolve passes >= 1 halve budget smoothly when within SB share and abort when over share.
        let pass0 = select::compute_sb_budget(&depth0_input, 0, false, 4, 4);
        let pass2_over_share = select::compute_sb_budget(&depth0_input, 2, false, 4, 4);
        assert!(!pass2_over_share.allow_sb);
        let pass1_within = select::compute_sb_budget(&depth8_input, 1, false, 4, 4);
        let pass2_within = select::compute_sb_budget(&depth8_input, 2, false, 4, 4);
        assert!(pass1_within.allow_sb);
        assert!(pass2_within.allow_sb);
        assert!(pass2_within.work_cap <= pass1_within.work_cap);
        assert!(pass1_within.max_probes >= pass2_within.max_probes);
        let _ = pass0;

        // Shallow depth <= 2 work_cap scales proportionally with node_lp_sub.max(root_lp_sub.min(16_384 WU)).
        let mut m_small = crate::kernel::metrics::Metrics::new();
        m_small.record_phase(
            crate::kernel::metrics::Phase::RootLp,
            clock::DetClock::work_units_to_sub_ticks(4_000),
        );
        let mut m_large = crate::kernel::metrics::Metrics::new();
        m_large.record_phase(
            crate::kernel::metrics::Phase::NodeLp,
            clock::DetClock::work_units_to_sub_ticks(32_768),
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
        assert!(b_small.work_cap < b_large.work_cap);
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

        // Probing x0 triggers TightenedResolve while continuing to probe x1 in the same batch.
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
        assert!(matches!(out, select::LpSelectOutcome::TightenedResolve(_)));
        assert!(sel.table().entry(x0).is_some());
        assert!(sel.table().entry(x1).is_some());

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

        // Shallow nodes (depth <= 2) must reset cooldown immediately and keep full lookahead.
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
        assert_eq!(shallow_budget.eff_lookahead, 8);
        assert_eq!(shallow_budget.max_probes, 8);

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
        assert_eq!(mid_budget.eff_lookahead, 4);
        assert_eq!(mid_budget.max_probes, 6);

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
        assert_eq!(deep_budget.eff_lookahead, 2);
        assert_eq!(deep_budget.max_probes, 4);

        // Calling select_with_lp at depth <= 2 must clear active cooldown immediately and
        // probing only 1 candidate must never emit SbRoundOutcome::ZeroGain.
        let mut sel_shallow = select::ReliabilitySelector::new(3);
        for _ in 0..pol.sb_backoff.zero_gain_trigger_rounds.get() {
            sel_shallow
                .table_mut()
                .note_sb_round_outcome(branch::SbRoundOutcome::ZeroGain, pol.sb_backoff);
        }
        assert!(sel_shallow.table().in_cooldown());
        let single_cand = [branch::BranchCandidate {
            col: x1,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 100,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        }];
        let _ = sel_shallow
            .select_with_lp(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 1,
                    policy: &pol,
                    candidates: &single_cand,
                    metrics: &metrics,
                },
                select::LpSelectContext::new(parent_obj, None, 0),
                &mut lp,
                &mut tr,
                None,
                &mut clk,
            )
            .unwrap();
        assert!(!sel_shallow.table().in_cooldown());
        let pending = sel_shallow.take_pending();
        assert!(
            !pending
                .sb_rounds
                .contains(&branch::SbRoundOutcome::ZeroGain)
        );
    }

    #[test]
    fn batched_forced_fixings_resolve_multiple_implications_in_one_pass() {
        use crate::branch::trail;
        use crate::lp_bridge::session;

        let mut mb = milp_core::problem::builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        // Two independent implications: 2 x0 + 2 x1 >= 3 and 2 x2 + 2 x3 >= 3.
        // LP optimum: (1, 0.5, 1, 0.5) -> probing x1 and x3 fixes BOTH x1>=1 and x3>=1 in 1 batch!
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
            select::LpSelectOutcome::TightenedResolve(vec![
                branch::DomainBoundChange::new(x1, domain::Side::Lower, 1),
                branch::DomainBoundChange::new(x3, domain::Side::Lower, 1),
            ])
        );
    }
}
