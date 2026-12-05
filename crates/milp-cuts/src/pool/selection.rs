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

use std::collections::BTreeSet;

use milp_core::model::{column as model_col, problem};
use milp_core::row_origin;
use milp_lp::node::view as lp_view;

use crate::{cut, pool, settings};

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
) -> SelectionOutput {
    let min_efficacy = ctx
        .min_efficacy_override
        .unwrap_or_else(|| ctx.config.min_efficacy.approximate());
    let round_cap = ctx
        .round_cap_override
        .unwrap_or_else(|| ctx.config.round_cap.as_usize());
    let max_cosine_scale = ctx.max_cosine_scale;

    let cand_count = candidates.len();
    let mut ranked: Vec<(usize, f64, cut::Cut)> = Vec::new();
    let mut filtered_duplicate = 0_u64;

    for (idx, cut) in candidates.into_iter().enumerate() {
        let eff = cut.efficacy(ctx.point);
        if !eff.is_finite() || eff < min_efficacy {
            continue;
        }
        if !pool_ref.is_fresh_candidate(&cut) {
            filtered_duplicate = filtered_duplicate.saturating_add(1);
            continue;
        }
        let score = score_cut(&cut, eff, ctx);
        ranked.push((idx, score, cut));
    }

    for (idx, (_, cut)) in reoffered.iter().enumerate() {
        let eff = cut.efficacy(ctx.point);
        if !eff.is_finite() || eff < min_efficacy {
            continue;
        }
        let score = score_cut(cut, eff, ctx);
        ranked.push((cand_count.saturating_add(idx), score, cut.clone()));
    }

    ranked.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });

    let best_score = ranked.first().map_or(0.0, |(_, s, _)| *s);
    let active_cuts: Vec<(&cut::Cut, f64)> = pool_ref.active_cuts_for_parallel_check(ctx.point);

    let kept = if ctx.config.per_column == settings::PerColumnPolicy::On {
        select_per_column(&ranked, ctx.problem, ctx.point, round_cap)
    } else {
        select_orthogonal(
            &ranked,
            &active_cuts,
            ctx.config.parallel,
            best_score,
            max_cosine_scale,
            round_cap,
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
    pub(crate) point: &'a [f64],
    pub(crate) config: settings::SelectionConfig,
    pub(crate) min_efficacy_override: Option<f64>,
    pub(crate) round_cap_override: Option<usize>,
    pub(crate) max_cosine_scale: f64,
}

fn score_cut(cut: &cut::Cut, efficacy: f64, ctx: &SelectionContext<'_>) -> f64 {
    match ctx.config.score {
        settings::ScoreRule::Efficacy => efficacy,
        settings::ScoreRule::Integral => {
            let int_count = cut
                .terms()
                .iter()
                .filter(|&&(col, _)| {
                    ctx.problem
                        .columns()
                        .get(col)
                        .is_some_and(|c| c.integrality() == model_col::Integrality::Integer)
                })
                .count();
            let ratio = (int_count as f64) / (cut.terms().len().max(1) as f64);
            efficacy * (1.0 + 0.25 * ratio)
        }
        settings::ScoreRule::Movable => {
            let sq: f64 = cut
                .terms()
                .iter()
                .filter(|&&(col, coeff)| !is_at_minimizing_bound(col, coeff, ctx))
                .map(|&(_, coeff)| (coeff as f64).powi(2))
                .sum();
            if sq > 0.0 {
                (cut.activity(ctx.point) - (cut.upper() as f64)) / sq.sqrt()
            } else {
                efficacy
            }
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

fn select_orthogonal(
    ranked: &[(usize, f64, cut::Cut)],
    active_cuts: &[(&cut::Cut, f64)],
    parallel: settings::ParallelPolicy,
    best_score: f64,
    max_cosine_scale: f64,
    round_cap: usize,
) -> Vec<(usize, cut::Cut)> {
    let mut kept: Vec<(usize, cut::Cut)> = Vec::with_capacity(round_cap.min(ranked.len()));
    for (orig_idx, score, cut) in ranked {
        if kept.len() >= round_cap {
            break;
        }
        let near_kept = kept.iter().any(|(_, other)| {
            parallel.rejects(other.parallelism(cut), *score, best_score, max_cosine_scale)
        });
        if near_kept {
            continue;
        }
        let near_active = active_cuts.iter().any(|&(active, active_eff)| {
            active_eff > 1e-6
                && parallel.rejects(
                    active.parallelism(cut),
                    *score,
                    best_score,
                    max_cosine_scale,
                )
        });
        if near_active {
            continue;
        }
        kept.push((*orig_idx, cut.clone()));
    }

    kept
}

fn select_per_column(
    ranked: &[(usize, f64, cut::Cut)],
    problem: &problem::MipProblem,
    point: &[f64],
    round_cap: usize,
) -> Vec<(usize, cut::Cut)> {
    let fractional: BTreeSet<model_col::Id> = problem
        .columns()
        .iter()
        .filter(|&(col, info)| {
            if info.integrality() != model_col::Integrality::Integer {
                return false;
            }
            let val = point.get(col.slot()).copied().unwrap_or(0.0);
            let frac = val - val.floor();
            frac > 1e-6 && frac < 1.0 - 1e-6
        })
        .map(|(col, _)| col)
        .collect();
    let mut claimed: BTreeSet<model_col::Id> = BTreeSet::new();
    let mut kept = Vec::new();
    for (orig_idx, _, cut) in ranked {
        if kept.len() >= round_cap {
            break;
        }
        let newly_claimed = cut
            .terms()
            .iter()
            .filter(|&&(col, _)| fractional.contains(&col) && claimed.insert(col))
            .count();
        if newly_claimed > 0 {
            kept.push((*orig_idx, cut.clone()));
        }
    }

    kept
}
