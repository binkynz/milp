//! Per-unit pseudocost gain conversion, directional estimation, and hybrid candidate scoring.

use milp_core::problem::column;
use milp_model::policy;

use super::{
    GLOBAL_FALLBACK_FLOOR, MAX_FINITE_UNIT_GAIN, PPM_SCALE, SCORE_FLOOR, SteeringColumn,
    SteeringTable,
};
use crate::branch;

const MIN_FRAC_DENOM: f64 = 1e-9;
const MAX_FRAC_DISTANCE: f64 = 0.5;
const AUX_REL_SCALE: f64 = 1e-6;
const AUX_SCORE_SCALE: f64 = 1e-13;
const CLOSURE_TIE_WEIGHT: f64 = 0.2;
const FRAC_TIE_WEIGHT: f64 = 0.01;

/// Converts a parent-to-child objective gain `(child_obj - parent_obj).max(0)` and LP fractional
/// displacement into full-precision `f64` per-unit pseudocost gain, guarding against non-finite or
/// overflowed big-M values.
#[must_use]
pub fn compute_unit_gain_f64(
    lp_value: f64,
    parent_obj: f64,
    child_obj: f64,
    dir: branch::BranchDirection,
) -> f64 {
    if !child_obj.is_finite() || !parent_obj.is_finite() {
        return 0.0;
    }
    let raw_gain = (child_obj - parent_obj).max(0.0);
    if raw_gain <= 0.0 {
        return 0.0;
    }
    let frac = fractional_step(lp_value, dir).max(MIN_FRAC_DENOM);
    let unit = raw_gain / frac;
    let max_gain = MAX_FINITE_UNIT_GAIN;
    if unit.is_finite() && unit > 0.0 {
        unit.min(max_gain)
    } else {
        max_gain
    }
}

/// Converts a parent-to-child objective gain `(child_obj - parent_obj).max(0)` and LP fractional
/// displacement into parts-per-million unit pseudocost gain.
#[expect(dead_code, reason = "retained pseudocost scoring helper")]
#[must_use]
pub fn compute_unit_gain_ppm(
    lp_value: f64,
    parent_obj: f64,
    child_obj: f64,
    dir: branch::BranchDirection,
) -> u64 {
    let unit = compute_unit_gain_f64(lp_value, parent_obj, child_obj, dir);

    float_to_clamped_ppm(unit)
}

/// Pre-resolved global `(down_prior, up_prior)` unit pseudocost priors using [`SteeringTable`]
/// first when populated and falling back to [`branch::PseudocostTable`] or `1.0`.
#[inline]
pub(crate) fn resolved_global_priors(
    table: &branch::PseudocostTable,
    steering: Option<&SteeringTable>,
) -> (f64, f64) {
    let floor = GLOBAL_FALLBACK_FLOOR;
    let global_down = steering
        .and_then(|st| st.global_mean(branch::BranchDirection::Down))
        .map(|(m, _)| m.max(floor))
        .or_else(|| {
            table
                .global_down_mean_ppm()
                .map(|p| ((p as f64) / PPM_SCALE).max(floor))
        })
        .unwrap_or_else(|| 1.0_f64.max(floor));
    let global_up = steering
        .and_then(|st| st.global_mean(branch::BranchDirection::Up))
        .map(|(m, _)| m.max(floor))
        .or_else(|| {
            table
                .global_up_mean_ppm()
                .map(|p| ((p as f64) / PPM_SCALE).max(floor))
        })
        .unwrap_or_else(|| 1.0_f64.max(floor));
    (global_down, global_up)
}

/// Estimates objective gain for branching in `dir` over `distance` from pre-fetched column entries
/// and global directional prior, matching [`estimate`] bit-for-bit.
#[inline]
pub(crate) fn estimate_with_entries(
    entry: Option<&branch::PseudocostEntry>,
    st_col: Option<&SteeringColumn>,
    global_prior: f64,
    dir: branch::BranchDirection,
    distance: f64,
) -> f64 {
    if !distance.is_finite() || distance <= 0.0 {
        return 0.0;
    }
    let per_unit = SteeringTable::side_mean_of(st_col, dir)
        .filter(|&(_, cnt)| cnt > 0)
        .map(|(m, _)| m)
        .or_else(|| match dir {
            branch::BranchDirection::Down => entry
                .filter(|e| e.down_obs > 0)
                .map(|e| (e.down_ema_ppm as f64) / PPM_SCALE),
            branch::BranchDirection::Up => entry
                .filter(|e| e.up_obs > 0)
                .map(|e| (e.up_ema_ppm as f64) / PPM_SCALE),
        })
        .unwrap_or(global_prior);

    (per_unit * distance).max(0.0)
}

/// Estimates objective gain for branching `col` in `dir` over `distance`, consulting
/// full-precision [`SteeringTable`] records first whenever `count > 0` and enforcing a positive
/// floor on global per-direction fallback averages.
#[must_use]
pub fn estimate(
    table: &branch::PseudocostTable,
    steering: Option<&SteeringTable>,
    col: column::Id,
    dir: branch::BranchDirection,
    distance: f64,
) -> f64 {
    if !distance.is_finite() || distance <= 0.0 {
        return 0.0;
    }
    let floor = GLOBAL_FALLBACK_FLOOR;
    let entry = table.entry(col);
    let st_col = steering.and_then(|st| st.column(col));
    let per_unit = SteeringTable::side_mean_of(st_col, dir)
        .filter(|&(_, cnt)| cnt > 0)
        .map(|(m, _)| m)
        .or_else(|| match dir {
            branch::BranchDirection::Down => entry
                .filter(|e| e.down_obs > 0)
                .map(|e| (e.down_ema_ppm as f64) / PPM_SCALE),
            branch::BranchDirection::Up => entry
                .filter(|e| e.up_obs > 0)
                .map(|e| (e.up_ema_ppm as f64) / PPM_SCALE),
        })
        .or_else(|| {
            steering
                .and_then(|st| st.global_mean(dir))
                .map(|(m, _)| m.max(floor))
        })
        .or_else(|| match dir {
            branch::BranchDirection::Down => table
                .global_down_mean_ppm()
                .map(|p| ((p as f64) / PPM_SCALE).max(floor)),
            branch::BranchDirection::Up => table
                .global_up_mean_ppm()
                .map(|p| ((p as f64) / PPM_SCALE).max(floor)),
        })
        .unwrap_or_else(|| 1.0_f64.max(floor));

    (per_unit * distance).max(0.0)
}

/// Computes full-precision `f64` branching score `d.max(1e-6) * u.max(1e-6)` plus additive
/// normalized auxiliary tie-breaking from conflict, closure, inference, and fractionality.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "test compatibility entry point")
)]
#[must_use]
pub fn score_candidate(
    cand: &branch::BranchCandidate,
    entry: Option<&branch::PseudocostEntry>,
    global_priors_ppm: (Option<u64>, Option<u64>),
    steering: Option<&SteeringTable>,
    scoring: &policy::BranchScoringPolicy,
) -> (f64, branch::BranchScoreOrigin) {
    let down_frac = fractional_step(cand.lp_value, branch::BranchDirection::Down);
    let up_frac = fractional_step(cand.lp_value, branch::BranchDirection::Up);
    let floor = GLOBAL_FALLBACK_FLOOR;

    let global_down = steering
        .and_then(|st| st.global_mean(branch::BranchDirection::Down))
        .filter(|&(_, cnt)| global_priors_ppm.0.is_none() || cnt > 0)
        .map(|(m, _)| m.max(floor))
        .or_else(|| {
            global_priors_ppm
                .0
                .map(|p| ((p as f64) / PPM_SCALE).max(floor))
        })
        .unwrap_or_else(|| 1.0_f64.max(floor));
    let global_up = steering
        .and_then(|st| st.global_mean(branch::BranchDirection::Up))
        .filter(|&(_, cnt)| global_priors_ppm.1.is_none() || cnt > 0)
        .map(|(m, _)| m.max(floor))
        .or_else(|| {
            global_priors_ppm
                .1
                .map(|p| ((p as f64) / PPM_SCALE).max(floor))
        })
        .unwrap_or_else(|| 1.0_f64.max(floor));

    let down_obs_mean = steering
        .and_then(|st| st.side_mean(cand.col, branch::BranchDirection::Down))
        .filter(|&(_, cnt)| cnt > 0)
        .map(|(m, _)| m)
        .or_else(|| {
            entry
                .filter(|e| e.down_obs > 0)
                .map(|e| (e.down_ema_ppm as f64) / PPM_SCALE)
        });
    let up_obs_mean = steering
        .and_then(|st| st.side_mean(cand.col, branch::BranchDirection::Up))
        .filter(|&(_, cnt)| cnt > 0)
        .map(|(m, _)| m)
        .or_else(|| {
            entry
                .filter(|e| e.up_obs > 0)
                .map(|e| (e.up_ema_ppm as f64) / PPM_SCALE)
        });

    let (down_psi, up_psi, origin) = match (down_obs_mean, up_obs_mean) {
        (Some(d), Some(u)) => (d, u, branch::BranchScoreOrigin::PseudocostEstimate),
        (Some(d), None) => (d, global_up, branch::BranchScoreOrigin::PseudocostEstimate),
        (None, Some(u)) => (
            global_down,
            u,
            branch::BranchScoreOrigin::PseudocostEstimate,
        ),
        (None, None) => (
            global_down,
            global_up,
            branch::BranchScoreOrigin::ConflictInferenceHybrid,
        ),
    };

    let d_gain = down_psi * down_frac;
    let u_gain = up_psi * up_frac;
    let total = score_from_gains(cand, d_gain, u_gain, steering, scoring);

    (total, origin)
}

/// Computes full-precision product score `d.max(1e-6) * u.max(1e-6)` plus additive normalized
/// auxiliary tie-break from explicit `(down_gain, up_gain)` estimates using a pre-fetched column
/// steering record when available.
#[inline]
pub(crate) fn score_from_gains_with_col(
    cand: &branch::BranchCandidate,
    down_gain: f64,
    up_gain: f64,
    steering: Option<(&SteeringTable, Option<&SteeringColumn>)>,
    scoring: &policy::BranchScoringPolicy,
) -> f64 {
    let d = if down_gain.is_finite() && down_gain > 0.0 {
        down_gain
    } else {
        0.0
    };
    let u = if up_gain.is_finite() && up_gain > 0.0 {
        up_gain
    } else {
        0.0
    };
    let base = d.max(SCORE_FLOOR) * u.max(SCORE_FLOOR);

    match scoring.mode {
        policy::HybridBranchMode::Pseudocost => base,
        policy::HybridBranchMode::ReliabilityConflictInference => {
            let cand_conflict = (cand.conflict_score_ppm as f64 / PPM_SCALE).clamp(0.0, 1.0);
            let conflict_norm = match steering {
                Some((st, col_rec)) if st.has_conflicts() => st.conflict_norm_of(col_rec),
                _ => cand_conflict,
            };
            let closure_bonus =
                steering.map_or(0.0, |(_, col_rec)| SteeringTable::closure_bonus_of(col_rec));
            let cand_infer = (cand.inference_gain_ppm as f64 / PPM_SCALE).clamp(0.0, 1.0);
            let inference_norm = match steering {
                Some((st, col_rec)) if st.has_inferences() => {
                    st.inference_norm_of(col_rec).max(cand_infer)
                }
                _ => cand_infer,
            };
            let frac = fractional_step(cand.lp_value, branch::BranchDirection::Down)
                .min(fractional_step(cand.lp_value, branch::BranchDirection::Up))
                .clamp(SCORE_FLOOR, MAX_FRAC_DISTANCE);

            let conflict_w = f64::from(scoring.conflict_weight_per_mille.get()) / 1_000.0;
            let inference_w = f64::from(scoring.inference_weight_per_mille.get()) / 1_000.0;
            let aux = conflict_w * conflict_norm
                + CLOSURE_TIE_WEIGHT * closure_bonus
                + inference_w * inference_norm
                + FRAC_TIE_WEIGHT * frac;

            base * (1.0 + AUX_REL_SCALE * aux) + AUX_SCORE_SCALE * aux
        }
        _ => base,
    }
}

/// Computes full-precision product score `d.max(1e-6) * u.max(1e-6)` plus additive normalized
/// auxiliary tie-break from explicit `(down_gain, up_gain)` estimates.
#[must_use]
pub fn score_from_gains(
    cand: &branch::BranchCandidate,
    down_gain: f64,
    up_gain: f64,
    steering: Option<&SteeringTable>,
    scoring: &policy::BranchScoringPolicy,
) -> f64 {
    let steering_with_col = steering.map(|st| (st, st.column(cand.col)));

    score_from_gains_with_col(cand, down_gain, up_gain, steering_with_col, scoring)
}

/// Computes canonical product score in parts-per-million using observed directional means
/// (falling back per unobserved side to `global_priors_ppm`), preserving external compatibility.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "test compatibility entry point")
)]
#[must_use]
pub fn score_candidate_ppm(
    cand: &branch::BranchCandidate,
    entry: Option<&branch::PseudocostEntry>,
    global_priors_ppm: (Option<u64>, Option<u64>),
    scoring: &policy::BranchScoringPolicy,
) -> (u64, branch::BranchScoreOrigin) {
    let (score, origin) = score_candidate(cand, entry, global_priors_ppm, None, scoring);

    (float_to_clamped_ppm(score), origin)
}

/// Chooses the preferred plunge child direction (`Down` or `Up`) for candidate `cand`.
#[must_use]
pub fn preferred_direction(
    cand: &branch::BranchCandidate,
    entry: Option<&branch::PseudocostEntry>,
) -> branch::BranchDirection {
    let d_step = fractional_step(cand.lp_value, branch::BranchDirection::Down);
    let u_step = fractional_step(cand.lp_value, branch::BranchDirection::Up);
    let (d_cost, u_cost) = entry.map_or((d_step, u_step), |e| {
        (
            (e.down_ema_ppm as f64) * d_step,
            (e.up_ema_ppm as f64) * u_step,
        )
    });
    // Plunge toward the smaller expected bound deterioration (or nearest bound on exact ties).
    match d_cost.total_cmp(&u_cost) {
        std::cmp::Ordering::Less => branch::BranchDirection::Down,
        std::cmp::Ordering::Greater => branch::BranchDirection::Up,
        std::cmp::Ordering::Equal if d_step <= u_step => branch::BranchDirection::Down,
        std::cmp::Ordering::Equal => branch::BranchDirection::Up,
    }
}

/// Computes `x - floor(x)` (`Down`) or `ceil(x) - x` (`Up`), falling back cleanly to `0.5`.
#[must_use]
pub fn fractional_step(lp_value: f64, dir: branch::BranchDirection) -> f64 {
    if !lp_value.is_finite() {
        return 0.5;
    }
    let frac = lp_value - lp_value.floor();
    let clamped = frac.clamp(0.0, 1.0);
    match dir {
        branch::BranchDirection::Down => clamped.max(MIN_FRAC_DENOM),
        branch::BranchDirection::Up => (1.0 - clamped).max(MIN_FRAC_DENOM),
    }
}

pub(crate) fn float_to_clamped_ppm(value: f64) -> u64 {
    if !value.is_finite() || value <= 0.0 {
        return 0;
    }
    let scaled = value * PPM_SCALE;
    if scaled >= (u64::MAX / 4) as f64 {
        return u64::MAX / 4;
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "scaled is finite, >= 0.0, and bounded strictly below u64::MAX / 4"
    )]
    {
        scaled.round() as u64
    }
}
