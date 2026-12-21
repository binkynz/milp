//! Fractional branching-candidate extraction and dense scoring helpers.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::{self, column};

use crate::branch::{self, trail};

/// Borrowed dense slot-indexed conflict and inference scores for fractional candidate scoring.
pub(crate) struct DenseCandidateScores<'a> {
    pub(crate) conflict_scores: &'a [f64],
    pub(crate) conflict_max: f64,
    pub(crate) inference_gains: &'a [u64],
}

/// Extracts fractional integer branching candidates from relaxation `primals` and active `trail`.
#[must_use]
pub fn collect_fractional_candidates(
    prob: &problem::Problem,
    branch_trail: &trail::BranchTrail,
    primals: &[f64],
    conflict_scores: &BTreeMap<column::Id, f64>,
    inference_gains: &BTreeMap<column::Id, u64>,
) -> Vec<branch::BranchCandidate> {
    let conflict_max = conflict_scores
        .values()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(0.0_f64, f64::max);

    collect_fractional_candidates_with(
        prob,
        branch_trail,
        primals,
        |col_id| {
            if conflict_max > 0.0 {
                conflict_scores
                    .get(&col_id)
                    .filter(|s| s.is_finite() && **s > 0.0)
                    .map_or(0, |s| {
                        float_score_to_ppm((*s / conflict_max).clamp(0.0, 1.0))
                    })
            } else {
                0
            }
        },
        |col_id| inference_gains.get(&col_id).copied().unwrap_or(0),
    )
}

/// Extracts fractional integer branching candidates using dense slot-indexed conflict scores
/// and precomputed `conflict_max` / dense inference gains (`&[]` when populated later).
pub(crate) fn collect_fractional_candidates_dense(
    prob: &problem::Problem,
    branch_trail: &trail::BranchTrail,
    primals: &[f64],
    conflict_scores: &[f64],
    conflict_max: f64,
    inference_gains: &[u64],
) -> Vec<branch::BranchCandidate> {
    let scores = DenseCandidateScores {
        conflict_scores,
        conflict_max,
        inference_gains,
    };
    collect_fractional_candidates_with(
        prob,
        branch_trail,
        primals,
        |col_id| dense_conflict_ppm(scores.conflict_scores, scores.conflict_max, col_id),
        |col_id| {
            scores
                .inference_gains
                .get(col_id.slot())
                .copied()
                .unwrap_or(0)
        },
    )
}

/// Extracts fractional integer branching candidates over `basic_cols` and sorts into canonical
/// column order (`<= O(m)` instead of `O(n)`).
pub(crate) fn collect_fractional_candidates_basic_dense(
    prob: &problem::Problem,
    branch_trail: &trail::BranchTrail,
    primals: &[f64],
    scores: DenseCandidateScores<'_>,
    basic_cols: impl Iterator<Item = column::Id>,
) -> Vec<branch::BranchCandidate> {
    let priorities = prob.priorities();
    let conflict_ppm_fn =
        |col_id| dense_conflict_ppm(scores.conflict_scores, scores.conflict_max, col_id);
    let infer_ppm_fn = |col_id: column::Id| {
        scores
            .inference_gains
            .get(col_id.slot())
            .copied()
            .unwrap_or(0)
    };
    let mut out = Vec::new();

    for col_id in basic_cols {
        if let Some(col_def) = prob.columns().get(col_id)
            && let Some(cand) = build_fractional_candidate(
                col_id,
                col_def,
                (branch_trail, primals, priorities),
                &conflict_ppm_fn,
                &infer_ppm_fn,
            )
        {
            out.push(cand);
        }
    }
    out.sort_unstable_by_key(|c| c.col);
    out
}

/// Returns `true` if any unfixed integer column in `cols` has a fractional primal value.
pub(crate) fn has_fractional_integer_in(
    prob: &problem::Problem,
    branch_trail: &trail::BranchTrail,
    primals: &[f64],
    cols: impl Iterator<Item = column::Id>,
) -> bool {
    cols.into_iter().any(|col_id| {
        prob.columns().get(col_id).is_some_and(|col_def| {
            is_column_fractional(col_id, col_def, branch_trail, primals).is_some()
        })
    })
}

fn dense_conflict_ppm(conflict_scores: &[f64], conflict_max: f64, col_id: column::Id) -> u64 {
    if conflict_max > 0.0 {
        conflict_scores
            .get(col_id.slot())
            .copied()
            .filter(|s| s.is_finite() && *s > 0.0)
            .map_or(0, |s| {
                float_score_to_ppm((s / conflict_max).clamp(0.0, 1.0))
            })
    } else {
        0
    }
}

fn is_column_fractional(
    col_id: column::Id,
    col_def: &column::Column,
    branch_trail: &trail::BranchTrail,
    primals: &[f64],
) -> Option<(domain::Bounds, f64)> {
    if col_def.integrality() != column::Integrality::Integer {
        return None;
    }
    let bounds = branch_trail.bounds(col_id)?;
    if bounds.is_fixed() {
        return None;
    }
    let &lp_val = primals.get(col_id.slot())?;
    if !lp_val.is_finite() {
        return None;
    }
    let frac = (lp_val - lp_val.round()).abs();
    (frac > branch::INTEGRALITY_EPS).then_some((bounds, lp_val))
}

fn build_fractional_candidate<F, G>(
    col_id: column::Id,
    col_def: &column::Column,
    (branch_trail, primals, priorities): (
        &trail::BranchTrail,
        &[f64],
        &problem::metadata::PriorityOrder,
    ),
    conflict_ppm_fn: &F,
    infer_ppm_fn: &G,
) -> Option<branch::BranchCandidate>
where
    F: Fn(column::Id) -> u64,
    G: Fn(column::Id) -> u64,
{
    let (bounds, lp_val) = is_column_fractional(col_id, col_def, branch_trail, primals)?;
    let p_class = priorities
        .class(col_id)
        .unwrap_or_else(|| problem::metadata::PriorityClass::new(u32::MAX / 2));

    Some(branch::BranchCandidate {
        col: col_id,
        lp_value: lp_val,
        current_bounds: bounds,
        conflict_score_ppm: conflict_ppm_fn(col_id),
        inference_gain_ppm: infer_ppm_fn(col_id),
        priority_class: p_class,
    })
}

fn collect_fractional_candidates_with<F, G>(
    prob: &problem::Problem,
    branch_trail: &trail::BranchTrail,
    primals: &[f64],
    conflict_ppm_fn: F,
    infer_ppm_fn: G,
) -> Vec<branch::BranchCandidate>
where
    F: Fn(column::Id) -> u64,
    G: Fn(column::Id) -> u64,
{
    let priorities = prob.priorities();
    let mut out = Vec::new();

    for (col_id, col_def) in prob.columns().iter() {
        if let Some(cand) = build_fractional_candidate(
            col_id,
            col_def,
            (branch_trail, primals, priorities),
            &conflict_ppm_fn,
            &infer_ppm_fn,
        ) {
            out.push(cand);
        }
    }

    out
}

fn float_score_to_ppm(s: f64) -> u64 {
    if !s.is_finite() || s <= 0.0 {
        return 0;
    }
    let scaled = (s * 1_000_000.0).min((u64::MAX / 4) as f64);

    #[expect(
        clippy::cast_possible_truncation,
        reason = "scaled >= 0.0 is clamped strictly below u64::MAX / 4"
    )]
    {
        scaled.round() as u64
    }
}
