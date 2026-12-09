//! Candidate cut scoring, efficacy filtering, parallelism/orthogonality selection, and
//! canonical dominance checks.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.
//! - F. Wesselmann, U. H. Suhl (2012). Implementing cutting plane management and selection
//!   techniques. Technical report, University of Paderborn. Optimization Online 2012/12/3714.
//! - Giuseppe Andreello, Alberto Caprara, Matteo Fischetti (2007). Embedding {0,1/2}-cuts in a
//!   branch-and-cut framework: a computational study. INFORMS Journal on Computing 19(2):229-238.

use milp_core::model::{column as model_col, level as model_level, problem};
use milp_core::row_origin;
use milp_lp::node::view as lp_view;

use crate::{cut, pool, settings};

const PRE_TRIM_CANDIDATES: usize = 10_000;

/// Result of ranking and orthogonality-filtering candidate and re-offered cuts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SelectionOutput {
    pub(crate) fresh: Vec<cut::Cut>,
    pub(crate) reoffered: Vec<row_origin::PoolRef>,
    pub(crate) scanned: Vec<(row_origin::PoolRef, pool::ScanStatus)>,
    pub(crate) filtered_parallel: u64,
    pub(crate) filtered_duplicate: u64,
}

pub(crate) fn select_candidates(
    pool_ref: &pool::CutPool,
    candidates: Vec<cut::Cut>,
    reoffered: Vec<(row_origin::PoolRef, cut::Cut)>,
    scanned: Vec<(row_origin::PoolRef, pool::ScanStatus)>,
    ctx: &SelectionContext<'_>,
    scratch: &mut Vec<f64>,
) -> SelectionOutput {
    let min_efficacy = ctx
        .overrides
        .min_efficacy
        .unwrap_or_else(|| ctx.config.min_efficacy.approximate());
    let round_cap = ctx
        .overrides
        .round_cap
        .unwrap_or_else(|| ctx.config.round_cap.as_usize());
    let max_cosine_scale = ctx.overrides.max_cosine_scale;

    let cand_count = candidates.len();
    let max_support = ctx
        .config
        .min_support_cap
        .map(|cap| ctx.problem.columns().len().max(cap.as_usize()));
    let max_dynamism = ctx.config.max_dynamism.map(|d| u128::from(d.get()));
    let mut filtered: Vec<(usize, f64, cut::Cut)> = Vec::new();
    let mut filtered_duplicate = 0_u64;

    for (idx, cut) in candidates.into_iter().enumerate() {
        let eff = cut.efficacy(ctx.point);
        if !is_eligible_cut(&cut, eff, min_efficacy, max_support, max_dynamism) {
            continue;
        }
        if !pool_ref.is_fresh_candidate(&cut) {
            filtered_duplicate = filtered_duplicate.saturating_add(1);
            continue;
        }
        filtered.push((idx, eff, cut));
    }

    for (idx, (_, cut)) in reoffered.iter().enumerate() {
        let eff = cut.efficacy(ctx.point);
        if !is_eligible_cut(cut, eff, min_efficacy, max_support, max_dynamism) {
            continue;
        }
        filtered.push((cand_count.saturating_add(idx), eff, cut.clone()));
    }

    let obj_state = if matches!(ctx.config.score, settings::ScoreRule::Weighted(_)) {
        populate_objective_vector(ctx.problem, ctx.level, scratch)
    } else {
        None
    };

    let mut ranked: Vec<(usize, f64, cut::Cut)> = filtered
        .into_iter()
        .map(|(idx, eff, cut)| {
            let obj_par = obj_state.map(|obj_norm| objective_parallelism(&cut, scratch, obj_norm));
            let score = score_cut(&cut, eff, obj_par, ctx);
            (idx, score, cut)
        })
        .collect();

    if matches!(ctx.config.score, settings::ScoreRule::Weighted(_)) {
        clear_objective_vector(ctx.problem, ctx.level, scratch);
    }

    let cmp_ranked = |left: &(usize, f64, cut::Cut), right: &(usize, f64, cut::Cut)| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    };
    if ranked.len() > PRE_TRIM_CANDIDATES {
        ranked.select_nth_unstable_by(PRE_TRIM_CANDIDATES - 1, cmp_ranked);
        ranked.truncate(PRE_TRIM_CANDIDATES);
    }
    ranked.sort_by(cmp_ranked);

    let best_score = ranked.first().map_or(0.0, |(_, s, _)| *s);
    let active_cuts = pool_ref.active_cuts_for_parallel_check(ctx.point);

    let kept = if ctx.config.per_column == settings::PerColumnPolicy::On {
        select_per_column(&ranked, ctx.problem, ctx.point, round_cap, scratch)
    } else {
        select_orthogonal(
            &ranked,
            &active_cuts,
            OrthogonalPolicy {
                parallel: ctx.config.parallel,
                best_score,
                max_cosine_scale,
                round_cap,
                ncols: ctx.problem.columns().len(),
            },
            scratch,
        )
    };
    let filtered_parallel = u64::try_from(ranked.len().saturating_sub(kept.len())).unwrap_or(0);

    let mut fresh = Vec::new();
    let mut again = Vec::new();
    for (orig_idx, cut) in kept {
        if orig_idx < cand_count {
            fresh.push(cut);
        } else if let Some(rel) = orig_idx.checked_sub(cand_count)
            && let Some(&(pref, _)) = reoffered.get(rel)
        {
            again.push(pref);
        }
    }

    SelectionOutput {
        fresh,
        reoffered: again,
        scanned,
        filtered_parallel,
        filtered_duplicate,
    }
}

/// Parameters borrowed during candidate selection.
pub(crate) struct SelectionContext<'a> {
    pub(crate) problem: &'a problem::MipProblem,
    pub(crate) bound_sides: &'a [lp_view::BoundSides],
    pub(crate) level: model_level::Id,
    pub(crate) point: &'a [f64],
    pub(crate) config: settings::SelectionConfig,
    pub(crate) overrides: pool::SelectionOverrides,
}

fn populate_objective_vector(
    problem: &problem::MipProblem,
    level: model_level::Id,
    scratch: &mut Vec<f64>,
) -> Option<f64> {
    let lvl = problem.objectives().level(level)?;
    let obj = problem.objectives().objective(lvl.objective())?;
    let ncols = problem.columns().len();
    if scratch.len() < ncols {
        scratch.resize(ncols, 0.0);
    }
    let mut sq_sum = 0.0_f64;
    for &(col, coeff) in obj.terms() {
        if let Some(slot) = scratch.get_mut(col.slot()) {
            let val = coeff as f64;
            *slot += val;
            sq_sum += val * val;
        }
    }
    let norm = sq_sum.sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return None;
    }

    Some(norm)
}

fn clear_objective_vector(
    problem: &problem::MipProblem,
    level: model_level::Id,
    scratch: &mut [f64],
) {
    let Some(lvl) = problem.objectives().level(level) else {
        return;
    };
    let Some(obj) = problem.objectives().objective(lvl.objective()) else {
        return;
    };
    for &(col, _) in obj.terms() {
        if let Some(slot) = scratch.get_mut(col.slot()) {
            *slot = 0.0;
        }
    }
}

fn integer_support_ratio(cut: &cut::Cut, problem: &problem::MipProblem) -> f64 {
    let int_count = cut
        .terms()
        .iter()
        .filter(|&&(col, _)| {
            problem
                .columns()
                .get(col)
                .is_some_and(|c| c.integrality() == model_col::Integrality::Integer)
        })
        .count();

    (int_count as f64) / (cut.terms().len().max(1) as f64)
}

fn movable_norm_sq(cut: &cut::Cut, ctx: &SelectionContext<'_>) -> f64 {
    cut.terms()
        .iter()
        .filter(|&&(col, coeff)| !is_at_minimizing_bound(col, coeff, ctx))
        .map(|&(_, coeff)| (coeff as f64).powi(2))
        .sum()
}

fn objective_parallelism(cut: &cut::Cut, obj_coeffs: &[f64], obj_norm: f64) -> f64 {
    let dot: f64 = cut
        .terms()
        .iter()
        .map(|&(col, coeff)| (coeff as f64) * obj_coeffs.get(col.slot()).copied().unwrap_or(0.0))
        .sum();

    (dot.abs() / (obj_norm * cut.norm())).clamp(0.0, 1.0)
}

fn score_cut(
    cut: &cut::Cut,
    efficacy: f64,
    obj_parallelism: Option<f64>,
    ctx: &SelectionContext<'_>,
) -> f64 {
    match ctx.config.score {
        settings::ScoreRule::Efficacy => efficacy,
        settings::ScoreRule::Integral => {
            let ratio = integer_support_ratio(cut, ctx.problem);
            efficacy * (1.0 + 0.25 * ratio)
        }
        settings::ScoreRule::Movable => {
            let sq = movable_norm_sq(cut, ctx);
            if sq > 0.0 {
                (cut.activity(ctx.point) - (cut.upper() as f64)) / sq.sqrt()
            } else {
                efficacy
            }
        }
        settings::ScoreRule::Weighted(weights) => {
            let obj_par = obj_parallelism.unwrap_or(0.0);
            let int_ratio = integer_support_ratio(cut, ctx.problem);
            let mov_ratio = (movable_norm_sq(cut, ctx).sqrt() / cut.norm()).clamp(0.0, 1.0);
            let w_eff = f64::from(weights.efficacy_milli) / 1_000.0;
            let w_obj = f64::from(weights.obj_parallelism_milli) / 1_000.0;
            let w_int = f64::from(weights.integral_support_milli) / 1_000.0;
            let w_mov = f64::from(weights.movable_support_milli) / 1_000.0;

            efficacy * (w_eff + w_obj * obj_par + w_int * int_ratio + w_mov * mov_ratio)
        }
    }
}

fn is_at_minimizing_bound(col: model_col::Id, coeff: i64, ctx: &SelectionContext<'_>) -> bool {
    let Some(sides) = ctx.bound_sides.get(col.slot()) else {
        return false;
    };
    let bound = if coeff > 0 {
        sides.bounds.lower()
    } else {
        sides.bounds.upper()
    };
    let val = ctx.point.get(col.slot()).copied().unwrap_or(0.0);

    (val - (bound as f64)).abs() <= 1e-6
}

#[derive(Clone, Copy)]
struct OrthogonalPolicy {
    parallel: settings::ParallelPolicy,
    best_score: f64,
    max_cosine_scale: f64,
    round_cap: usize,
    ncols: usize,
}

#[inline]
fn dense_dot_parallelism(
    cand: &cut::Cut,
    other: &cut::Cut,
    scratch: &[f64],
    cand_in_bounds: bool,
) -> f64 {
    if cand_in_bounds
        && other
            .terms()
            .last()
            .is_none_or(|&(col, _)| col.slot() < scratch.len())
    {
        let dot: f64 = other
            .terms()
            .iter()
            .map(|&(col, v)| (v as f64) * scratch.get(col.slot()).copied().unwrap_or(0.0))
            .sum();

        dot.abs() / (other.norm() * cand.norm())
    } else {
        other.parallelism(cand)
    }
}

fn select_orthogonal(
    ranked: &[(usize, f64, cut::Cut)],
    active_cuts: &[(&cut::Cut, u64, f64)],
    policy: OrthogonalPolicy,
    scratch: &mut Vec<f64>,
) -> Vec<(usize, cut::Cut)> {
    if scratch.len() < policy.ncols {
        scratch.resize(policy.ncols, 0.0);
    }
    let mut kept: Vec<(usize, u64, cut::Cut)> =
        Vec::with_capacity(policy.round_cap.min(ranked.len()));
    for (orig_idx, score, cut) in ranked {
        if kept.len() >= policy.round_cap {
            break;
        }
        let cand_mask = cut.sig_mask();
        let mut all_in_bounds = true;
        for &(col, coeff) in cut.terms() {
            if let Some(slot) = scratch.get_mut(col.slot()) {
                *slot = coeff as f64;
            } else {
                all_in_bounds = false;
            }
        }

        let near_kept = kept.iter().any(|(_, other_mask, other)| {
            (cand_mask & *other_mask) != 0
                && policy.parallel.rejects(
                    dense_dot_parallelism(cut, other, scratch, all_in_bounds),
                    *score,
                    policy.best_score,
                    policy.max_cosine_scale,
                )
        });
        let near_active = !near_kept
            && active_cuts
                .iter()
                .any(|&(active, active_mask, active_eff)| {
                    active_eff > 1e-6
                        && (cand_mask & active_mask) != 0
                        && policy.parallel.rejects(
                            dense_dot_parallelism(cut, active, scratch, all_in_bounds),
                            *score,
                            policy.best_score,
                            policy.max_cosine_scale,
                        )
                });

        for &(col, _) in cut.terms() {
            if let Some(slot) = scratch.get_mut(col.slot()) {
                *slot = 0.0;
            }
        }

        if near_kept || near_active {
            continue;
        }
        kept.push((*orig_idx, cand_mask, cut.clone()));
    }

    kept.into_iter().map(|(idx, _, cut)| (idx, cut)).collect()
}

fn select_per_column(
    ranked: &[(usize, f64, cut::Cut)],
    problem: &problem::MipProblem,
    point: &[f64],
    round_cap: usize,
    scratch: &mut Vec<f64>,
) -> Vec<(usize, cut::Cut)> {
    let ncols = problem.columns().len();
    if scratch.len() < ncols {
        scratch.resize(ncols, 0.0);
    }
    let mut frac_slots = Vec::new();
    for (col, info) in problem.columns().iter() {
        if info.integrality() != model_col::Integrality::Integer {
            continue;
        }
        let slot_idx = col.slot();
        let val = point.get(slot_idx).copied().unwrap_or(0.0);
        let frac = val - val.floor();
        if frac > 1e-6
            && frac < 1.0 - 1e-6
            && let Some(marker) = scratch.get_mut(slot_idx)
        {
            *marker = 1.0;
            frac_slots.push(slot_idx);
        }
    }
    let mut kept = Vec::new();
    for (orig_idx, _, cut) in ranked {
        if kept.len() >= round_cap {
            break;
        }
        let mut newly_claimed = 0_usize;
        for &(col, _) in cut.terms() {
            if let Some(marker) = scratch.get_mut(col.slot())
                && *marker > 0.5
                && *marker < 1.5
            {
                *marker = 2.0;
                newly_claimed += 1;
            }
        }
        if newly_claimed > 0 {
            kept.push((*orig_idx, cut.clone()));
        }
    }
    for slot_idx in frac_slots {
        if let Some(marker) = scratch.get_mut(slot_idx) {
            *marker = 0.0;
        }
    }

    kept
}

fn is_eligible_cut(
    cut: &cut::Cut,
    efficacy: f64,
    min_efficacy: f64,
    max_support: Option<usize>,
    max_dynamism: Option<u128>,
) -> bool {
    efficacy.is_finite()
        && efficacy >= min_efficacy
        && max_support.is_none_or(|cap| cut.support() <= cap)
        && max_dynamism.is_none_or(|lim| cut.dynamism().is_some_and(|dyn_val| dyn_val <= lim))
}
