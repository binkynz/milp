//! Candidate eligibility, probe-arm evaluation, dominance lifting, and reliability thresholds.

use milp_core::problem::{column, metadata};
use milp_core::{domain, util};
use milp_exact::number;
use milp_model::kernel::{metrics, regime, structure};
use milp_model::policy;

use super::scoring;
use crate::branch::{self, pseudocost, strong_cache};

#[derive(Clone, Debug)]
pub(super) struct EvaluatedProbe {
    pub(super) col: column::Id,
    pub(super) floor_val: i64,
    pub(super) ceil_val: i64,
    pub(super) down: strong_cache::CachedArmOutcome,
    pub(super) up: strong_cache::CachedArmOutcome,
    pub(super) conditioned_score: f64,
}

fn promote_dominated_arm(
    arm: &mut strong_cache::CachedArmOutcome,
    bound: Option<&number::Rational>,
    dominance: Option<super::DominanceTarget<'_>>,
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

pub(super) fn update_max_bound(slot: &mut Option<number::Rational>, candidate: number::Rational) {
    match slot {
        Some(existing) if *existing >= candidate => {}
        _ => *slot = Some(candidate),
    }
}

pub(super) fn apply_arm_dominance_and_lift(
    evaluated: &mut EvaluatedProbe,
    lp_ctx: &super::LpSelectContext,
    dominance: Option<super::DominanceTarget<'_>>,
    proof_bounds: &mut super::StrongBranchProofBounds,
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
    pub(super) const fn single_forced_fixing(&self) -> Option<(domain::Side, i64)> {
        match (self.down.is_fathomed(), self.up.is_fathomed()) {
            (true, false) => Some((domain::Side::Lower, self.ceil_val)),
            (false, true) => Some((domain::Side::Upper, self.floor_val)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ProbeEvalContext<'a> {
    pub(super) parent_obj: f64,
    pub(super) pseudo_cap: Option<f64>,
    pub(super) inc_presence: super::IncumbentPresence,
    pub(super) primal_urgency: f64,
    pub(super) scoring: &'a policy::BranchScoringPolicy,
}

pub(super) struct CandidateSelectionEnv<'a> {
    pub(super) table: &'a branch::PseudocostTable,
    pub(super) steering: &'a pseudocost::SteeringTable,
    pub(super) scoring: &'a policy::BranchScoringPolicy,
    pub(super) inc_presence: super::IncumbentPresence,
    pub(super) primal_urgency: f64,
    pub(super) pseudo_cap: Option<f64>,
    pub(super) lock_table: Option<&'a structure::LockTable>,
}

#[derive(Clone, Copy)]
pub(super) struct UnprobedScoreEnv<'a> {
    pub(super) global_priors: (f64, f64),
    pub(super) steering: &'a pseudocost::SteeringTable,
    pub(super) scoring: &'a policy::BranchScoringPolicy,
    pub(super) inc_presence: super::IncumbentPresence,
    pub(super) primal_urgency: f64,
    pub(super) pseudo_cap: Option<f64>,
}

pub(super) fn regime_adjusted_scoring(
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
        let raw = u32::try_from(util::f64_to_u64_clamped(scaled)).unwrap_or(policy::PerMille::MAX);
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

pub(super) struct SelectedCandidate<'a> {
    pub(super) cand: &'a branch::BranchCandidate,
    pub(super) raw_score: f64,
    pub(super) tie_score: f64,
    pub(super) origin: branch::BranchScoreOrigin,
    pub(super) probe_idx: Option<usize>,
}

pub(super) fn fill_eligible_indices(input: &branch::BranchInput<'_>, out: &mut Vec<usize>) {
    out.clear();
    let mut prev_col: Option<column::Id> = None;
    let mut already_sorted = true;
    if input.policy.scoring.honor_priority_orders.is_on() {
        let top_priority = input
            .candidates
            .iter()
            .map(|c| c.priority_class)
            .min()
            .unwrap_or_else(|| metadata::PriorityClass::new(0));
        for (idx, c) in input.candidates.iter().enumerate() {
            if c.priority_class == top_priority {
                if let Some(prev) = prev_col
                    && c.col < prev
                {
                    already_sorted = false;
                }
                prev_col = Some(c.col);
                out.push(idx);
            }
        }
    } else {
        for (idx, c) in input.candidates.iter().enumerate() {
            if let Some(prev) = prev_col
                && c.col < prev
            {
                already_sorted = false;
            }
            prev_col = Some(c.col);
            out.push(idx);
        }
    }
    if !already_sorted {
        out.sort_by_key(|&idx| {
            input
                .candidates
                .get(idx)
                .map_or_else(|| column::Id::new(u32::MAX), |c| c.col)
        });
    }
}

pub(super) fn build_branch_step(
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

pub(super) fn compute_top_unreliable_frac_ppm(
    ranked_all: &[super::RankedEntry],
    window: usize,
) -> u64 {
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

    (score_sum.saturating_mul(super::PPM_SCALE) / denom).min(super::PPM_SCALE)
}

pub(super) fn compute_effective_reliability_threshold(
    metrics: &metrics::Metrics,
    policy_threshold: u32,
) -> u32 {
    let hi_obs = policy_threshold
        .max(1)
        .saturating_mul(super::RAMP_WARMUP_CAP_MULT)
        .min(pseudocost::EFFECTIVE_SAMPLE_CAP);
    let lo_obs = super::RAMP_SOFT_FLOOR_OBS.clamp(1, hi_obs);
    if hi_obs == lo_obs {
        return lo_obs;
    }

    let sb_sub = metrics.phase_sub_ticks(metrics::Phase::StrongBranching);
    let lo_work = super::SB_WARMUP_FLOOR_SUB_TICKS;
    // Subtract `lo_work` before dividing so the threshold never suffers a step cliff at `sb_sub == lo_work`.
    let excess_sb = sb_sub.saturating_sub(lo_work);
    let root_lp_sub = metrics.phase_sub_ticks(metrics::Phase::RootLp);
    let node_lp_sub = metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let eff_lp = node_lp_sub
        .saturating_add(root_lp_sub.min(node_lp_sub))
        .saturating_add(lo_work)
        .max(1);
    let ratio_ppm = u64::try_from(
        (u128::from(excess_sb).saturating_mul(u128::from(super::PPM_SCALE))) / u128::from(eff_lp),
    )
    .unwrap_or(u64::MAX);

    if ratio_ppm <= super::RAMP_RATIO_LO_PPM {
        return hi_obs;
    }
    if ratio_ppm >= super::RAMP_RATIO_HI_PPM {
        return lo_obs;
    }

    let span_ratio = super::RAMP_RATIO_HI_PPM.saturating_sub(super::RAMP_RATIO_LO_PPM);
    let excess_ratio = ratio_ppm.saturating_sub(super::RAMP_RATIO_LO_PPM);
    let span_obs = u64::from(hi_obs.saturating_sub(lo_obs));
    let reduction = (span_obs
        .saturating_mul(excess_ratio)
        .saturating_add(span_ratio / 2))
        / span_ratio;

    hi_obs
        .saturating_sub(u32::try_from(reduction).unwrap_or(hi_obs))
        .max(lo_obs)
}

pub(super) fn evaluate_probe_arms(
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
    let d_gain = scoring::conditioned_cached_arm_gain(
        arms.0,
        overrides.0,
        cand,
        branch::BranchDirection::Down,
        tables,
        ctx,
    );
    let u_gain = scoring::conditioned_cached_arm_gain(
        arms.1,
        overrides.1,
        cand,
        branch::BranchDirection::Up,
        tables,
        ctx,
    );
    let st_col = tables.1.column(cand.col);
    let base_score = pseudocost::scoring::score_from_gains_with_col(
        cand,
        d_gain,
        u_gain,
        Some((tables.1, st_col)),
        ctx.scoring,
    );
    let conditioned_score = scoring::apply_pre_incumbent_nudge(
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
