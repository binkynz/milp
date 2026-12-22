//! Pre-incumbent gain conditioning, near-best tie breaking, and candidate selection helpers.

use milp_core::problem::column;
use milp_exact::number;
use milp_model::kernel::structure;
use milp_model::policy;

use super::budget;
use super::probe_eval;
use crate::branch::{self, pseudocost, strong_cache, trail};

/// Extracts the non-negative finite dual gain proved by an unsolved probe arm's safe partial
/// bound relative to `parent_obj` (both in raw simplex objective space).
fn partial_bound_gain(partial_bound: Option<&number::Rational>, parent_obj: f64) -> f64 {
    if !parent_obj.is_finite() {
        return 0.0;
    }
    let Some(pb) = partial_bound else {
        return 0.0;
    };
    let val = pb.to_f64_lossy();
    if !val.is_finite() {
        return 0.0;
    }
    let diff = val - parent_obj;
    if diff.is_finite() && diff > 0.0 {
        diff
    } else {
        0.0
    }
}

/// Smoothly saturates gains above `cap` onto `[cap, 2 * cap)` while keeping `[0, cap]` exact and
/// preserving strict monotonicity for all finite gains (`C^1`-continuous at `gain == cap`).
pub(super) fn condition_pre_incumbent_gain(gain: f64, pseudo_cap: Option<f64>) -> f64 {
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

pub(super) fn conditioned_cached_arm_gain(
    arm: &strong_cache::CachedArmOutcome,
    override_gain: Option<f64>,
    cand: &branch::BranchCandidate,
    dir: branch::BranchDirection,
    tables: (&branch::PseudocostTable, &pseudocost::SteeringTable),
    ctx: probe_eval::ProbeEvalContext<'_>,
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
        strong_cache::CachedArmOutcome::Unsolved { partial_bound } => {
            let est = pseudocost::estimate(tables.0, Some(tables.1), cand.col, dir, step);
            let lb_gain = partial_bound_gain(partial_bound.as_ref(), ctx.parent_obj);
            condition_pre_incumbent_gain(est.max(lb_gain), ctx.pseudo_cap)
        }
    }
}

pub(super) fn score_unprobed_conditioned(
    cand: &branch::BranchCandidate,
    entry: Option<&branch::PseudocostEntry>,
    st_col: Option<&pseudocost::steering::SteeringColumn>,
    env: probe_eval::UnprobedScoreEnv<'_>,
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
    let d_raw = pseudocost::scoring::estimate_with_entries(
        entry,
        st_col,
        env.global_priors.0,
        branch::BranchDirection::Down,
        d_step,
    );
    let u_raw = pseudocost::scoring::estimate_with_entries(
        entry,
        st_col,
        env.global_priors.1,
        branch::BranchDirection::Up,
        u_step,
    );
    if env.pseudo_cap.is_none() {
        let s = pseudocost::scoring::score_from_gains_with_col(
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
    let base = pseudocost::scoring::score_from_gains_with_col(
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

pub(super) fn apply_pre_incumbent_nudge(
    base_score: f64,
    cand: &branch::BranchCandidate,
    steering: Option<(
        &pseudocost::SteeringTable,
        Option<&pseudocost::steering::SteeringColumn>,
    )>,
    scoring_mode: policy::HybridBranchMode,
    inc_presence: super::IncumbentPresence,
    primal_urgency: f64,
) -> f64 {
    if !base_score.is_finite() || base_score < 0.0 {
        return 0.0;
    }
    if matches!(scoring_mode, policy::HybridBranchMode::Pseudocost) {
        return base_score;
    }
    match inc_presence {
        super::IncumbentPresence::Present => base_score,
        super::IncumbentPresence::Absent => {
            let d_frac = pseudocost::fractional_step(cand.lp_value, branch::BranchDirection::Down);
            let u_frac = pseudocost::fractional_step(cand.lp_value, branch::BranchDirection::Up);
            let frac_bal = (d_frac.min(u_frac) / 0.5).clamp(0.0, 1.0);
            let cand_infer =
                (cand.inference_gain_ppm as f64 / super::PPM_SCALE as f64).clamp(0.0, 1.0);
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
            let rel_nudge = super::PRE_INCUMBENT_FRAC_NUDGE * urgency * frac_bal;
            let abs_nudge =
                super::PRE_INCUMBENT_ABS_NUDGE * urgency * (frac_bal + 0.5 * infer_norm);
            base_score * (1.0 + rel_nudge) + abs_nudge
        }
    }
}

pub(super) fn lock_impact_raw(col: column::Id, lock_table: Option<&structure::LockTable>) -> u64 {
    let (d, u) = lock_table
        .map(|t| t.get(col))
        .map_or((0, 0), |lc| (lc.down, lc.up));

    u64::from(d)
        .saturating_add(u64::from(u))
        .saturating_add(u64::from(d.min(u)).saturating_mul(2))
}

pub(super) fn near_best_band_threshold(best_raw: f64, mode: policy::HybridBranchMode) -> f64 {
    match mode {
        policy::HybridBranchMode::ReliabilityConflictInference => {
            (super::NEAR_BEST_ALPHA * best_raw * (1.0 - super::NEAR_BEST_REL_EPS)).max(0.0)
        }
        policy::HybridBranchMode::Pseudocost => best_raw,
        _ => best_raw,
    }
}

pub(super) fn is_preferred_candidate(
    cand: &probe_eval::SelectedCandidate<'_>,
    current: &probe_eval::SelectedCandidate<'_>,
) -> bool {
    cand.tie_score
        .total_cmp(&current.tie_score)
        .then_with(|| cand.raw_score.total_cmp(&current.raw_score))
        .then_with(|| current.cand.col.cmp(&cand.cand.col))
        != std::cmp::Ordering::Less
}

pub(super) fn lookup_first_probe(
    probe_order: &[(column::Id, usize)],
    col: column::Id,
) -> Option<usize> {
    let pos = probe_order.partition_point(|&(k, _)| k < col);
    probe_order
        .get(pos)
        .and_then(|&(k, idx)| (k == col).then_some(idx))
}

#[derive(Clone, Copy, Debug)]
pub(super) struct EvalCandidateEntry {
    cand_idx: usize,
    raw_score: f64,
    origin: branch::BranchScoreOrigin,
    probe_idx: Option<usize>,
}

fn compute_max_lock_over_open_entries(
    ranked_all: &[super::RankedEntry],
    candidates: &[branch::BranchCandidate],
    trail: &trail::BranchTrail,
    env: &probe_eval::CandidateSelectionEnv<'_>,
) -> u64 {
    let mut max_lock = 0_u64;
    if let Some(lt) = env.lock_table
        && !matches!(env.scoring.mode, policy::HybridBranchMode::Pseudocost)
    {
        for r in ranked_all {
            if let Some(c) = candidates.get(r.cand_idx) {
                let lock_raw = lock_impact_raw(c.col, Some(lt));
                if lock_raw > max_lock && trail.bounds(c.col).is_some_and(|b| !b.is_fixed()) {
                    max_lock = lock_raw;
                }
            }
        }
    }
    max_lock
}

fn select_from_ranked_entries_unprobed<'a>(
    ranked_all: &[super::RankedEntry],
    candidates: &'a [branch::BranchCandidate],
    trail: &trail::BranchTrail,
    env: &probe_eval::CandidateSelectionEnv<'_>,
) -> Option<probe_eval::SelectedCandidate<'a>> {
    let max_lock = compute_max_lock_over_open_entries(ranked_all, candidates, trail, env);
    let mut band_threshold: Option<f64> = None;
    let mut best: Option<probe_eval::SelectedCandidate<'a>> = None;

    for r in ranked_all {
        if let Some(thresh) = band_threshold
            && r.score.total_cmp(&thresh) == std::cmp::Ordering::Less
        {
            break;
        }
        let Some(c) = candidates.get(r.cand_idx) else {
            continue;
        };
        if !trail.bounds(c.col).is_some_and(|b| !b.is_fixed()) {
            continue;
        }
        let thresh = *band_threshold
            .get_or_insert_with(|| near_best_band_threshold(r.score, env.scoring.mode));
        if r.score.total_cmp(&thresh) == std::cmp::Ordering::Less {
            break;
        }
        let st_col = env.steering.column(c.col);
        let tie_score = compute_near_best_tie_score(c, st_col, env, max_lock);
        let cand = probe_eval::SelectedCandidate {
            cand: c,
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

fn pick_best_in_band<'a>(
    eval_buf: &[EvalCandidateEntry],
    candidates: &'a [branch::BranchCandidate],
    thresh: f64,
    max_lock: u64,
    env: &probe_eval::CandidateSelectionEnv<'_>,
) -> Option<probe_eval::SelectedCandidate<'a>> {
    let mut best: Option<probe_eval::SelectedCandidate<'a>> = None;
    for entry in eval_buf {
        if entry.raw_score.total_cmp(&thresh) == std::cmp::Ordering::Less {
            continue;
        }
        let Some(c) = candidates.get(entry.cand_idx) else {
            continue;
        };
        let st_col = env.steering.column(c.col);
        let tie_score = compute_near_best_tie_score(c, st_col, env, max_lock);
        let cand = probe_eval::SelectedCandidate {
            cand: c,
            raw_score: entry.raw_score,
            tie_score,
            origin: entry.origin,
            probe_idx: entry.probe_idx,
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

fn select_from_ranked_entries_with_cached_probes<'a>(
    ranked_all: &[super::RankedEntry],
    candidates: &'a [branch::BranchCandidate],
    probed_scores: &[probe_eval::EvaluatedProbe],
    trail: &trail::BranchTrail,
    env: &probe_eval::CandidateSelectionEnv<'_>,
    probe_order: &mut Vec<(column::Id, usize)>,
    eval_buf: &mut Vec<EvalCandidateEntry>,
) -> Option<probe_eval::SelectedCandidate<'a>> {
    budget::FirstIndexCursor::fill_order(probed_scores.iter().map(|ep| ep.col), probe_order);
    let max_lock = compute_max_lock_over_open_entries(ranked_all, candidates, trail, env);
    eval_buf.clear();
    let mut best_raw: Option<f64> = None;
    for r in ranked_all {
        let Some(c) = candidates.get(r.cand_idx) else {
            continue;
        };
        if !trail.bounds(c.col).is_some_and(|b| !b.is_fixed()) {
            continue;
        }
        let probe_idx = lookup_first_probe(probe_order, c.col);
        let (raw_score, origin) = if let Some(ep) = probe_idx.and_then(|i| probed_scores.get(i)) {
            (
                ep.conditioned_score,
                branch::BranchScoreOrigin::StrongBranchProbe,
            )
        } else {
            (r.score, r.origin)
        };
        if best_raw.is_none_or(|cur| raw_score.total_cmp(&cur) == std::cmp::Ordering::Greater) {
            best_raw = Some(raw_score);
        }
        eval_buf.push(EvalCandidateEntry {
            cand_idx: r.cand_idx,
            raw_score,
            origin,
            probe_idx,
        });
    }
    let thresh = near_best_band_threshold(best_raw?, env.scoring.mode);
    pick_best_in_band(eval_buf, candidates, thresh, max_lock, env)
}

pub(super) fn select_near_best_from_unsorted_entries<'a>(
    ranked_all: &[super::RankedEntry],
    candidates: &'a [branch::BranchCandidate],
    trail: &trail::BranchTrail,
    env: probe_eval::CandidateSelectionEnv<'_>,
) -> Option<probe_eval::SelectedCandidate<'a>> {
    if ranked_all.is_empty() {
        return None;
    }
    let compute_lock = env.lock_table.is_some()
        && !matches!(env.scoring.mode, policy::HybridBranchMode::Pseudocost);
    let mut max_lock = 0_u64;
    let mut best_raw: Option<f64> = None;
    for r in ranked_all {
        if !trail.bounds(r.col).is_some_and(|b| !b.is_fixed()) {
            continue;
        }
        if compute_lock {
            max_lock = max_lock.max(lock_impact_raw(r.col, env.lock_table));
        }
        if best_raw.is_none_or(|cur| r.score.total_cmp(&cur) == std::cmp::Ordering::Greater) {
            best_raw = Some(r.score);
        }
    }
    let thresh = near_best_band_threshold(best_raw?, env.scoring.mode);
    let mut best: Option<probe_eval::SelectedCandidate<'a>> = None;
    for r in ranked_all {
        if r.score.total_cmp(&thresh) == std::cmp::Ordering::Less {
            continue;
        }
        if !trail.bounds(r.col).is_some_and(|b| !b.is_fixed()) {
            continue;
        }
        let Some(c) = candidates.get(r.cand_idx) else {
            continue;
        };
        let st_col = env.steering.column(r.col);
        let tie_score = compute_near_best_tie_score(c, st_col, &env, max_lock);
        let cand = probe_eval::SelectedCandidate {
            cand: c,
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

pub(super) fn select_near_best_from_ranked_entries<'a>(
    ranked_all: &[super::RankedEntry],
    candidates: &'a [branch::BranchCandidate],
    probed_scores: &[probe_eval::EvaluatedProbe],
    trail: &trail::BranchTrail,
    env: probe_eval::CandidateSelectionEnv<'_>,
    probe_order: &mut Vec<(column::Id, usize)>,
    eval_buf: &mut Vec<EvalCandidateEntry>,
) -> Option<probe_eval::SelectedCandidate<'a>> {
    if ranked_all.is_empty() {
        return None;
    }
    if probed_scores.is_empty() {
        select_from_ranked_entries_unprobed(ranked_all, candidates, trail, &env)
    } else {
        select_from_ranked_entries_with_cached_probes(
            ranked_all,
            candidates,
            probed_scores,
            trail,
            &env,
            probe_order,
            eval_buf,
        )
    }
}

pub(super) fn select_near_best_eligible_with_scratch<'a>(
    eligible_indices: &[usize],
    candidates: &'a [branch::BranchCandidate],
    probed_scores: &[probe_eval::EvaluatedProbe],
    trail: &trail::BranchTrail,
    env: probe_eval::CandidateSelectionEnv<'_>,
    probe_order: &mut Vec<(column::Id, usize)>,
    eval_buf: &mut Vec<EvalCandidateEntry>,
) -> Option<probe_eval::SelectedCandidate<'a>> {
    if eligible_indices.is_empty() {
        return None;
    }
    let global_priors = pseudocost::scoring::resolved_global_priors(env.table, Some(env.steering));
    budget::FirstIndexCursor::fill_order(probed_scores.iter().map(|ep| ep.col), probe_order);
    let mut probe_cursor = budget::FirstIndexCursor::from_sorted(probe_order);
    let compute_lock = env.lock_table.is_some()
        && !matches!(env.scoring.mode, policy::HybridBranchMode::Pseudocost);
    let mut max_lock = 0_u64;

    eval_buf.clear();
    let mut best_raw: Option<f64> = None;
    for &cand_idx in eligible_indices {
        let Some(c) = candidates.get(cand_idx) else {
            continue;
        };
        if !trail.bounds(c.col).is_some_and(|b| !b.is_fixed()) {
            continue;
        }
        if compute_lock {
            max_lock = max_lock.max(lock_impact_raw(c.col, env.lock_table));
        }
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
                probe_eval::UnprobedScoreEnv {
                    global_priors,
                    steering: env.steering,
                    scoring: env.scoring,
                    inc_presence: env.inc_presence,
                    primal_urgency: env.primal_urgency,
                    pseudo_cap: env.pseudo_cap,
                },
            )
        };
        if best_raw.is_none_or(|cur| raw_score.total_cmp(&cur) == std::cmp::Ordering::Greater) {
            best_raw = Some(raw_score);
        }
        eval_buf.push(EvalCandidateEntry {
            cand_idx,
            raw_score,
            origin,
            probe_idx,
        });
    }
    let band_threshold = near_best_band_threshold(best_raw?, env.scoring.mode);
    pick_best_in_band(eval_buf, candidates, band_threshold, max_lock, &env)
}

pub(super) fn compute_near_best_tie_score(
    cand: &branch::BranchCandidate,
    st_col: Option<&pseudocost::steering::SteeringColumn>,
    env: &probe_eval::CandidateSelectionEnv<'_>,
    max_lock: u64,
) -> f64 {
    if matches!(env.scoring.mode, policy::HybridBranchMode::Pseudocost) {
        return 0.0;
    }
    let cand_infer = (cand.inference_gain_ppm as f64 / super::PPM_SCALE as f64).clamp(0.0, 1.0);
    let infer_norm = if env.steering.has_inferences() {
        env.steering.inference_norm_of(st_col).max(cand_infer)
    } else {
        cand_infer
    };
    let cand_conflict = (cand.conflict_score_ppm as f64 / super::PPM_SCALE as f64).clamp(0.0, 1.0);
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
        super::IncumbentPresence::Absent => (super::TIE_WEIGHT_INFER, super::TIE_WEIGHT_CONFLICT),
        super::IncumbentPresence::Present => {
            let w_inf = f64::from(env.scoring.inference_weight_per_mille.get());
            let w_conf = f64::from(env.scoring.conflict_weight_per_mille.get());
            let w_sum = w_inf + w_conf;
            if w_sum > 0.0 {
                let share = super::TIE_WEIGHT_INFER + super::TIE_WEIGHT_CONFLICT;
                (share * (w_inf / w_sum), share * (w_conf / w_sum))
            } else {
                (super::TIE_WEIGHT_INFER, super::TIE_WEIGHT_CONFLICT)
            }
        }
    };

    tie_infer * infer_norm + tie_conflict * conflict_norm + super::TIE_WEIGHT_LOCK * lock_norm
}
