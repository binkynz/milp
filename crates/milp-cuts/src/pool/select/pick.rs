//! Two-phase candidate preparation, scoring, sorting, and orthogonal greedy cut selection.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::row_origin;
use milp_model::kernel::cut;

use super::super::obj as pool_obj;
use super::{dedup, score};

struct PreparedEntry {
    score: f64,
    idx: usize,
    header: score::CutHeader,
    replaced: Option<row_origin::RowRef>,
    max_cos: Option<f64>,
}

struct EvalState<'a> {
    existing_by_digest: BTreeMap<u64, Vec<&'a cut::Cut>>,
    violated_active_cuts: Vec<score::ActiveCut<'a>>,
    obj_vec: Option<pool_obj::ObjectiveProjection>,
    col_count: usize,
    dot_scratch: score::DotScratch,
    rejected_count: usize,
    work_ops: u64,
}

/// Runs deduplication, optional tightening, scoring, deterministic ordering, and orthogonal
/// greedy selection for [`super::select_cuts`].
pub(super) fn select_cuts_impl(
    req: &super::SelectionRequest<'_>,
    mut candidates: Vec<cut::Cut>,
) -> super::SelectedCuts {
    let cuts_budget = req.budgets.cuts_budget;
    let nnz_budget = req.budgets.nnz_budget;
    if cuts_budget == 0 || nnz_budget == 0 || candidates.is_empty() {
        return super::SelectedCuts {
            accepted: Vec::new(),
            unselected_valid: Vec::new(),
            replaced_pool_refs: Vec::new(),
            total_nnz: 0,
            rejected_count: candidates.len(),
            work_ops: 0,
        };
    }

    let base_ortho =
        (f64::from(req.settings.policy.min_ortho_per_mille.get()) / 1_000.0).clamp(0.0, 1.0);
    let mut work_ops = 0_u64;
    let (existing_by_digest, violated_active_cuts) =
        dedup::build_active_index(req.active_cuts, req.relaxation.point, &mut work_ops);
    let obj_vec =
        pool_obj::objective_vector(req.relaxation.problem, req.relaxation.level, &mut work_ops);
    let mut state = EvalState {
        existing_by_digest,
        violated_active_cuts,
        obj_vec,
        col_count: req.relaxation.problem.columns().len(),
        dot_scratch: score::DotScratch::new(),
        rejected_count: 0,
        work_ops,
    };

    let mut prepared = prepare_candidates(req, &mut candidates, &mut state);
    prepared.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.header.support.cmp(&right.header.support))
            .then_with(|| left.header.digest.cmp(&right.header.digest))
            .then_with(|| left.idx.cmp(&right.idx))
    });

    greedy_select(req, candidates, prepared, base_ortho, &mut state)
}

fn prepare_candidates(
    req: &super::SelectionRequest<'_>,
    candidates: &mut [cut::Cut],
    state: &mut EvalState<'_>,
) -> Vec<PreparedEntry> {
    let problem = req.relaxation.problem;
    let point = req.relaxation.point;
    let cfg = req.settings;

    let cfg_max_dyn = u128::from(cfg.mir.max_dynamism.max(1));
    let max_dyn = cfg_max_dyn.clamp(1, super::MAX_SAFE_DYNAMISM);
    let wide_dyn_guard = u128::from(cfg.policy.numeric.wide_dynamism_guard.get());
    let tighten_dyn_limit = wide_dyn_guard.min(cfg_max_dyn).max(1);
    let tighten_trigger = cfg.policy.numeric.tighten_pass_trigger_coeff.get();
    let eff_floor = cfg
        .structural
        .min_efficacy
        .approximate()
        .max(cfg.knapsack.min_efficacy.approximate());
    let soft_pressure =
        req.budgets.active_footprint.active_lp_nnz >= req.budgets.active_footprint.soft_cap;

    let mut prepared: Vec<PreparedEntry> = Vec::with_capacity(candidates.len());
    for (idx, cand) in candidates.iter_mut().enumerate() {
        state.work_ops = state.work_ops.saturating_add(1);
        let mut digest = cand.hash().digest;
        let mut replaced = match dedup::match_existing_or_pool(
            &state.existing_by_digest,
            req.cut_pool,
            req.pool_dedup_scope,
            cand,
            digest,
            &mut state.work_ops,
        ) {
            dedup::PoolLookup::Dominated => {
                state.rejected_count = state.rejected_count.saturating_add(1);
                continue;
            }
            dedup::PoolLookup::Unique { superseded_dormant } => superseded_dormant,
        };
        let mut stats = score::scan_term_stats(cand);
        if stats.max_abs >= tighten_trigger && stats.dynamism.is_none_or(|d| d > tighten_dyn_limit)
        {
            if let Some(repaired) = dedup::try_tighten_candidate(cand, req, tighten_dyn_limit) {
                *cand = repaired;
                digest = cand.hash().digest;
                stats = score::scan_term_stats(cand);
            }
            replaced = match dedup::match_existing_or_pool(
                &state.existing_by_digest,
                req.cut_pool,
                req.pool_dedup_scope,
                cand,
                digest,
                &mut state.work_ops,
            ) {
                dedup::PoolLookup::Dominated => {
                    state.rejected_count = state.rejected_count.saturating_add(1);
                    continue;
                }
                dedup::PoolLookup::Unique { superseded_dormant } => superseded_dormant,
            };
        }

        if stats.dynamism.is_none_or(|d| d > max_dyn) {
            state.rejected_count = state.rejected_count.saturating_add(1);
            continue;
        }
        let terms = cand.terms();
        let raw_eff = score::efficacy_with_norm(terms, cand.upper(), stats.header.norm, point);
        if !raw_eff.is_finite() || raw_eff < eff_floor {
            state.rejected_count = state.rejected_count.saturating_add(1);
            continue;
        }

        let int_ratio = score::integer_support_ratio(terms, problem);
        let obj_par = pool_obj::objective_parallelism(
            terms,
            stats.header.norm,
            state.obj_vec.as_ref(),
            &mut state.work_ops,
        );
        let inc_scale = score::incumbent_clearance_factor(
            terms,
            cand.upper(),
            stats.header.norm,
            req.relaxation.incumbent,
            &mut state.work_ops,
        );
        let mut score_val = raw_eff
            * (1.0
                + super::INTEGRAL_SUPPORT_BONUS * int_ratio
                + super::OBJ_PARALLELISM_BONUS * obj_par)
            * inc_scale;
        let max_cos = if soft_pressure && !state.violated_active_cuts.is_empty() {
            let mc = score::max_cosine_against(
                terms,
                &stats.header,
                &state.violated_active_cuts,
                &mut state.dot_scratch,
                state.col_count,
                &mut state.work_ops,
            );
            if mc.is_finite() {
                score_val += super::SOFT_CAP_DIVERSITY_TIE_WEIGHT * (1.0 - mc).clamp(0.0, 1.0);
            }
            Some(mc)
        } else {
            None
        };

        prepared.push(PreparedEntry {
            score: score_val,
            idx,
            header: stats.header,
            replaced,
            max_cos,
        });
    }

    prepared
}

fn greedy_select(
    req: &super::SelectionRequest<'_>,
    candidates: Vec<cut::Cut>,
    prepared: Vec<PreparedEntry>,
    base_ortho: f64,
    state: &mut EvalState<'_>,
) -> super::SelectedCuts {
    let cuts_budget = req.budgets.cuts_budget;
    let nnz_budget = req.budgets.nnz_budget;
    let reserve = cuts_budget.min(prepared.len());
    let mut cand_slots: Vec<Option<cut::Cut>> = candidates.into_iter().map(Some).collect();
    let mut accepted: Vec<cut::Cut> = Vec::with_capacity(reserve);
    let mut accepted_headers: Vec<score::CutHeader> = Vec::with_capacity(reserve);
    let mut unselected_valid: Vec<cut::Cut> = Vec::new();
    let mut replaced_pool_refs: Vec<(row_origin::RowRef, cut::Cut)> = Vec::new();
    let mut replaced_seen: BTreeSet<row_origin::RowRef> = BTreeSet::new();
    let mut total_nnz = 0_usize;

    let best_score = prepared.first().map_or(0.0, |entry| entry.score);
    let escalated_ortho = (super::SOFT_CAP_ORTHO_MULTIPLIER * base_ortho)
        .max(super::SOFT_CAP_ESCALATED_ORTHO)
        .clamp(0.0, 0.99);
    let max_sim =
        (1.0 - base_ortho).clamp(super::MIN_COSINE_THRESHOLD, super::MAX_COSINE_THRESHOLD);
    let escalated_max_sim =
        (1.0 - escalated_ortho).clamp(super::MIN_COSINE_THRESHOLD, super::MAX_COSINE_THRESHOLD);
    let near_best_max_sim = (max_sim + super::NEAR_BEST_COSINE_BONUS)
        .min(super::NEAR_BEST_COSINE_CAP)
        .max(max_sim);

    for entry in prepared {
        let Some(cand) = cand_slots.get_mut(entry.idx).and_then(Option::take) else {
            continue;
        };
        let nnz = entry.header.support;
        let active_nnz_after = req
            .budgets
            .active_footprint
            .active_lp_nnz
            .saturating_add(total_nnz)
            .saturating_add(nnz);
        let at_soft_cap = req
            .budgets
            .active_footprint
            .active_lp_nnz
            .saturating_add(total_nnz)
            >= req.budgets.active_footprint.soft_cap;
        let exceeds_hard = active_nnz_after > req.budgets.active_footprint.hard_cap;
        let over_budget = accepted.len() >= cuts_budget
            || (total_nnz.saturating_add(nnz) > nnz_budget && !accepted.is_empty())
            || exceeds_hard;

        let orthogonal_ok = if over_budget {
            false
        } else {
            let sim_limit = if at_soft_cap {
                escalated_max_sim
            } else if best_score > 0.0
                && entry.score >= super::NEAR_BEST_EFFICACY_RATIO * best_score
            {
                near_best_max_sim
            } else {
                max_sim
            };
            let cand_terms = cand.terms();
            let active_checks = if entry.max_cos.is_none() {
                state.violated_active_cuts.len()
            } else {
                0
            };
            state.dot_scratch.clear_loaded();
            if accepted.len().saturating_add(active_checks) >= score::DENSE_SCRATCH_MIN_CHECKS {
                let _ = state.dot_scratch.load(cand_terms, state.col_count);
            }
            let orthogonal_accepted =
                accepted
                    .iter()
                    .zip(accepted_headers.iter())
                    .all(|(prev, prev_header)| {
                        score::is_ortho(
                            cand_terms,
                            &entry.header,
                            prev.terms(),
                            prev_header,
                            sim_limit,
                            &state.dot_scratch,
                            &mut state.work_ops,
                        )
                    });
            let orthogonal_active = match entry.max_cos {
                Some(mc) => mc <= sim_limit,
                None => state.violated_active_cuts.iter().all(|prev| {
                    score::is_ortho(
                        cand_terms,
                        &entry.header,
                        prev.terms,
                        &prev.header,
                        sim_limit,
                        &state.dot_scratch,
                        &mut state.work_ops,
                    )
                }),
            };
            state.dot_scratch.clear_loaded();
            orthogonal_accepted && orthogonal_active
        };

        if !orthogonal_ok {
            state.rejected_count = state.rejected_count.saturating_add(1);
            let dominated_by_accepted =
                accepted
                    .iter()
                    .zip(accepted_headers.iter())
                    .any(|(prev, prev_header)| {
                        prev_header.digest == entry.header.digest
                            && prev_header.support == entry.header.support
                            && prev.terms() == cand.terms()
                            && prev.validity() == cand.validity()
                            && prev.upper() <= cand.upper()
                    });
            if !dominated_by_accepted {
                if let Some(rref) = entry.replaced
                    && replaced_seen.insert(rref)
                {
                    replaced_pool_refs.push((rref, cand.clone()));
                }
                unselected_valid.push(cand);
            }
            continue;
        }
        if let Some(rref) = entry.replaced
            && replaced_seen.insert(rref)
        {
            replaced_pool_refs.push((rref, cand.clone()));
        }
        total_nnz = total_nnz.saturating_add(nnz);
        accepted_headers.push(entry.header);
        accepted.push(cand);
    }

    super::SelectedCuts {
        accepted,
        unselected_valid,
        replaced_pool_refs,
        total_nnz,
        rejected_count: state.rejected_count,
        work_ops: state.work_ops,
    }
}
