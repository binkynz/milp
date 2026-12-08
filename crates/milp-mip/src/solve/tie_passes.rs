//! Sequential lexicographic tie-breaking passes over the settled optimal face, with exact
//! integer bound propagation and superincreasing coordinate decomposition.
//!
//! # References
//!
//! - Matthias Ehrgott (2005). Multicriteria Optimization, 2nd edition. Springer, Berlin.
//! - Nour ElHouda Tellache, Frédéric Meunier, Axel Parmentier (2022). Linear lexicographic
//!   optimization and preferential bidding system. arXiv:2201.08907.

use std::collections::BTreeMap;
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive as _, Zero as _};

use milp_core::model::{column, level, objective, problem, row, tie};
use milp_core::{check, clock, domain, exec};
use milp_exact::{integer, number};

use crate::config::{self, types};
use crate::metrics;
use crate::node::{candidate, state};
use crate::solve::{self, holds, levels};

const MAX_PROP_ROUNDS: usize = 8;
const MAX_TIE_WINDOW_COEFF: i128 = 1_i128 << 20;
const WIDE_TIE_RATIO: i128 = 100_000;

/// Outcome of sequential lexicographic tie-breaking for a single component.
pub(crate) struct TieResolutionOutcome {
    pub(crate) settled: bool,
    pub(crate) stop_reason: solve::StopReason,
}

/// Read-only inputs required to resolve tie-breaking coordinates on one component.
pub(crate) struct TiePassContext<'a> {
    pub(crate) comp_idx: usize,
    pub(crate) comp: &'a holds::ComponentInput,
    pub(crate) level_defs: &'a [(level::Id, level::Level)],
    pub(crate) hold_table: &'a holds::HoldTable,
    pub(crate) last_level_face_fixings: &'a [(column::Id, domain::Side, i64)],
    pub(crate) cfg: &'a config::EngineConfig,
    pub(crate) opts: &'a solve::SolveOptions,
    pub(crate) base_execution: &'a exec::Execution,
    pub(crate) solve_id: exec::SolveId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PropagationOutcome {
    Consistent,
    Infeasible,
}

/// Clones `problem` with `tie::Order::default()`, preserving columns, rows, indicators,
/// objectives, priorities, annotations, caller `keys`, and lazy `families`.
pub(crate) fn strip_tie_order(
    problem: &problem::MipProblem,
) -> Result<problem::MipProblem, holds::HoldError> {
    rebuild_problem_with(
        problem,
        problem.columns().clone(),
        problem.rows().clone(),
        problem.objectives().clone(),
        tie::Order::default(),
    )
}

/// Resolves all declared tie-breaking coordinates for `ctx.comp` on the settled optimal face of
/// all user-declared objective levels.
pub(crate) fn resolve_component_ties(
    ctx: &TiePassContext<'_>,
    comp_incumbents: &mut [Option<state::IncumbentState>],
    agg_metrics: &mut metrics::SearchMetrics,
) -> Result<TieResolutionOutcome, solve::LexError> {
    let m = ctx.level_defs.len();
    let Some(&(last_lvl_id, _)) = ctx.level_defs.last() else {
        return Ok(TieResolutionOutcome {
            settled: true,
            stop_reason: solve::StopReason::Completed,
        });
    };
    let Some(mut prev_inc) = comp_incumbents.get(ctx.comp_idx).and_then(Clone::clone) else {
        return Ok(TieResolutionOutcome {
            settled: false,
            stop_reason: solve::StopReason::Completed,
        });
    };
    let Some(last_exact_val) = prev_inc
        .candidate
        .level_values
        .get(last_lvl_id.slot())
        .cloned()
    else {
        return Ok(TieResolutionOutcome {
            settled: false,
            stop_reason: solve::StopReason::Completed,
        });
    };

    let mut exact_held = ctx
        .hold_table
        .active_exact_holds_for_component(ctx.comp_idx, m.saturating_sub(1));
    exact_held.push((last_lvl_id, last_exact_val));

    let held_face = match holds::apply_exact_holds_to_problem(&ctx.comp.problem, &exact_held) {
        Ok(p) => p,
        Err(holds::HoldError::Overflow | holds::HoldError::Infeasible) => {
            return Ok(TieResolutionOutcome {
                settled: false,
                stop_reason: solve::StopReason::Completed,
            });
        }
        Err(err) => return Err(err.into()),
    };
    let mut face_problem = strip_tie_order(&held_face)?;

    if !ctx.last_level_face_fixings.is_empty()
        && apply_integer_fixings(&mut face_problem, ctx.last_level_face_fixings)?
            == PropagationOutcome::Infeasible
    {
        return Ok(TieResolutionOutcome {
            settled: false,
            stop_reason: solve::StopReason::Completed,
        });
    }
    if propagate_exact_bounds(&mut face_problem, MAX_PROP_ROUNDS) == PropagationOutcome::Infeasible
    {
        return Ok(TieResolutionOutcome {
            settled: false,
            stop_reason: solve::StopReason::Completed,
        });
    }

    let Some(grouped_coords) = group_tie_coordinates(ctx.comp.problem.tie()) else {
        return Ok(TieResolutionOutcome {
            settled: false,
            stop_reason: solve::StopReason::Completed,
        });
    };

    let total_coords = grouped_coords.len();
    let coordinator_drv = solve::EpochCoordinator::new();

    for (coord_idx, (_, col_weights)) in grouped_coords.into_iter().enumerate() {
        let has_more_coords = coord_idx + 1 < total_coords;
        let coord_terms: Vec<(column::Id, i128)> = col_weights.into_iter().collect();
        if coord_terms.is_empty() {
            continue;
        }

        let (inc_val, dom_ub) = eval_tie_terms_and_dom_ub(
            face_problem.columns(),
            &prev_inc.candidate.values,
            &coord_terms,
        );
        if let Some(ref ub) = dom_ub
            && BigRational::from_integer(ub.clone()) <= inc_val
        {
            if has_more_coords
                && lock_optimal_box_or_hold_row(
                    &mut face_problem,
                    &coord_terms,
                    &inc_val,
                    ub,
                    last_lvl_id,
                )? == PropagationOutcome::Infeasible
            {
                return Ok(TieResolutionOutcome {
                    settled: false,
                    stop_reason: solve::StopReason::Completed,
                });
            }
            continue;
        }

        let active_terms: Vec<(column::Id, i128)> = coord_terms
            .iter()
            .copied()
            .filter(|&(col, _)| {
                face_problem
                    .columns()
                    .get(col)
                    .and_then(column::Column::finite)
                    .is_none_or(|b| !b.is_fixed())
            })
            .collect();
        if active_terms.is_empty() {
            continue;
        }

        let chunks = decompose_superincreasing(&active_terms, face_problem.columns());
        let total_chunks = chunks.len();
        for (chunk_idx, chunk) in chunks.into_iter().enumerate() {
            let has_more_after_chunk = has_more_coords || (chunk_idx + 1 < total_chunks);
            let (chunk_inc_val, chunk_dom_ub) = eval_tie_terms_and_dom_ub(
                face_problem.columns(),
                &prev_inc.candidate.values,
                &chunk,
            );
            if let Some(ref ub) = chunk_dom_ub
                && BigRational::from_integer(ub.clone()) <= chunk_inc_val
            {
                if has_more_after_chunk
                    && lock_optimal_box_or_hold_row(
                        &mut face_problem,
                        &chunk,
                        &chunk_inc_val,
                        ub,
                        last_lvl_id,
                    )? == PropagationOutcome::Infeasible
                {
                    return Ok(TieResolutionOutcome {
                        settled: false,
                        stop_reason: solve::StopReason::Completed,
                    });
                }
                continue;
            }

            let Some((neg_terms, _)) =
                prepare_negated_terms_and_rhs(face_problem.columns(), &chunk, &chunk_inc_val)
            else {
                return Ok(TieResolutionOutcome {
                    settled: false,
                    stop_reason: solve::StopReason::Completed,
                });
            };

            if clock::CancelToken::any_cancelled(ctx.opts.runtime.cancel.as_ref()) {
                return Ok(TieResolutionOutcome {
                    settled: false,
                    stop_reason: solve::StopReason::Cancelled,
                });
            }
            let remaining_global = ctx
                .cfg
                .control
                .work
                .work_limit
                .map(|lim| lim.saturating_sub(agg_metrics.total_raw()));
            if remaining_global == Some(0) {
                return Ok(TieResolutionOutcome {
                    settled: false,
                    stop_reason: solve::StopReason::WorkLimit,
                });
            }

            let tie_problem = build_single_level_tie_problem(&face_problem, &neg_terms)?;
            let initial_incumbent = build_tie_warm_incumbent(
                &tie_problem,
                &neg_terms,
                &prev_inc.candidate.values,
                prev_inc.candidate.optimality,
            );

            let mut tie_cfg = *ctx.cfg;
            tie_cfg.runtime.certified = types::CertifiedMode::Off;
            tie_cfg.control.work.work_limit = remaining_global;

            let tie_problem_arc = Arc::new(tie_problem);
            let tie_level = level::Id::new(0);
            let spec = solve::LevelSpec::from_request(
                &solve::SolveRequest::new(tie_problem_arc, tie_level),
                Arc::new(tie_cfg),
                ctx.base_execution.clone(),
                ctx.solve_id,
            )
            .with_initial_incumbent(Some(initial_incumbent));

            let res = coordinator_drv.solve_level(
                spec,
                solve::LevelRuntime::new(ctx.opts.runtime.cancel.as_ref())
                    .with_prior_work(agg_metrics.total_raw()),
            )?;
            agg_metrics.merge_delta(levels::metrics_to_delta(&res.metrics));

            if let Some(ref tie_inc) = res.witnesses.incumbent
                && let Some(improved) =
                    reconstruct_component_incumbent(ctx.comp, &exact_held, &prev_inc, tie_inc)
            {
                if let Some(dst) = comp_incumbents.get_mut(ctx.comp_idx) {
                    *dst = Some(improved.clone());
                }
                prev_inc = improved;
            }

            if res.verdict != solve::LevelVerdict::Optimal {
                return Ok(TieResolutionOutcome {
                    settled: false,
                    stop_reason: res.stop_reason,
                });
            }

            if has_more_after_chunk {
                let Some(z_chunk_rhs) = exact_neg_terms_rhs(&neg_terms, &prev_inc.candidate.values)
                else {
                    return Ok(TieResolutionOutcome {
                        settled: false,
                        stop_reason: solve::StopReason::Completed,
                    });
                };
                if !domain::Bounds::admits(i128::from(z_chunk_rhs))
                    || !clipped_activity_within_bound_limit(
                        face_problem.columns(),
                        &neg_terms,
                        z_chunk_rhs,
                    )
                {
                    return Ok(TieResolutionOutcome {
                        settled: false,
                        stop_reason: solve::StopReason::Completed,
                    });
                }
                append_row_to_problem(
                    &mut face_problem,
                    row::Row::at_most(neg_terms, z_chunk_rhs, row::Origin::Level(last_lvl_id)),
                )?;
                if !res.witnesses.warm_start.optimal_face_fixings.is_empty()
                    && apply_integer_fixings(
                        &mut face_problem,
                        &res.witnesses.warm_start.optimal_face_fixings,
                    )? == PropagationOutcome::Infeasible
                {
                    return Ok(TieResolutionOutcome {
                        settled: false,
                        stop_reason: solve::StopReason::Completed,
                    });
                }
                if propagate_exact_bounds(&mut face_problem, MAX_PROP_ROUNDS)
                    == PropagationOutcome::Infeasible
                {
                    return Ok(TieResolutionOutcome {
                        settled: false,
                        stop_reason: solve::StopReason::Completed,
                    });
                }
            }
        }
    }

    Ok(TieResolutionOutcome {
        settled: true,
        stop_reason: solve::StopReason::Completed,
    })
}

/// Decomposes active tie coordinate terms `(col, weight)` into an ordered list of exact
/// lexicographic chunks `(col, reduced_weight)` sorted high-to-low by importance, canonicalized
/// within each chunk by ascending [`column::Id`].
pub(crate) fn decompose_superincreasing(
    terms: &[(column::Id, i128)],
    columns: &column::Columns,
) -> Vec<Vec<(column::Id, i128)>> {
    let active: Vec<(column::Id, i128)> = terms.iter().copied().filter(|&(_, w)| w != 0).collect();
    if active.is_empty() {
        return Vec::new();
    }

    let mut all_bounded_integers = true;
    let mut max_abs = 0_u128;
    let mut min_abs = u128::MAX;
    let mut raw_coeffs_ok = true;
    let mut act_lo: Option<i128> = Some(0);
    let mut act_hi: Option<i128> = Some(0);

    for &(col_id, weight) in &active {
        let mag = weight.unsigned_abs();
        max_abs = max_abs.max(mag);
        min_abs = min_abs.min(mag);
        if !weight
            .checked_neg()
            .is_some_and(domain::Coefficient::admits)
        {
            raw_coeffs_ok = false;
        }
        let Some(col_def) = columns.get(col_id) else {
            all_bounded_integers = false;
            continue;
        };
        if col_def.integrality() != column::Integrality::Integer {
            all_bounded_integers = false;
            continue;
        }
        let Some(bounds) = col_def.finite() else {
            all_bounded_integers = false;
            continue;
        };
        if let Some(neg_w) = weight.checked_neg() {
            let p_lo = neg_w.checked_mul(i128::from(bounds.lower()));
            let p_hi = neg_w.checked_mul(i128::from(bounds.upper()));
            match (p_lo, p_hi) {
                (Some(a), Some(b)) => {
                    act_lo = act_lo.and_then(|acc| acc.checked_add(a.min(b)));
                    act_hi = act_hi.and_then(|acc| acc.checked_add(a.max(b)));
                }
                _ => {
                    act_lo = None;
                    act_hi = None;
                }
            }
        } else {
            act_lo = None;
            act_hi = None;
        }
    }

    let raw_activity_ok =
        act_lo.is_some_and(domain::Bounds::admits) && act_hi.is_some_and(domain::Bounds::admits);
    let max_window_u128 = MAX_TIE_WINDOW_COEFF.unsigned_abs();
    let wide_ratio_u128 = WIDE_TIE_RATIO.unsigned_abs();
    let needs_split = all_bounded_integers
        && (max_abs > max_window_u128
            || (min_abs > 0 && max_abs / min_abs > wide_ratio_u128)
            || !raw_coeffs_ok
            || !raw_activity_ok);

    if !needs_split {
        let mut g = 0_u128;
        for &(_, w) in &active {
            g = integer::gcd_u128(g, w.unsigned_abs());
        }
        let g = g.max(1);
        let mut chunk: Vec<(column::Id, i128)> = active
            .into_iter()
            .map(|(col, w)| (col, div_exact_u128(w, g)))
            .collect();
        chunk.sort_by_key(|&(col, _)| col);
        return vec![chunk];
    }

    let mut sorted = active;
    sorted.sort_by(|&(col_a, w_a), &(col_b, w_b)| {
        w_b.unsigned_abs()
            .cmp(&w_a.unsigned_abs())
            .then_with(|| col_a.cmp(&col_b))
    });

    let n = sorted.len();
    let mut rem = vec![BigInt::zero(); n + 1];
    for idx in (0..n).rev() {
        let (col_id, weight) = sorted.get(idx).copied().unwrap_or((column::Id::new(0), 0));
        let span = columns
            .get(col_id)
            .and_then(column::Column::finite)
            .map_or_else(BigInt::zero, |b| {
                BigInt::from(b.upper()) - BigInt::from(b.lower())
            });
        let term_range = BigInt::from(weight.unsigned_abs()) * span;
        let next_rem = rem.get(idx + 1).cloned().unwrap_or_default();
        if let Some(slot) = rem.get_mut(idx) {
            *slot = next_rem + term_range;
        }
    }

    let coeff_limit_u128 = u128::from(domain::COEFFICIENT_LIMIT.unsigned_abs());
    let bound_limit_big = BigInt::from(domain::BOUND_LIMIT);
    let twice_bound_limit_big = BigInt::from(2 * i128::from(domain::BOUND_LIMIT));
    let mut chunks = Vec::new();
    let mut start = 0_usize;
    while start < n {
        let max_mag_in_chunk = sorted.get(start).map_or(0, |&(_, w)| w.unsigned_abs());
        let mut g = 0_u128;
        let mut unscaled_act_lo = BigInt::zero();
        let mut unscaled_act_hi = BigInt::zero();
        let mut best_fitting: Option<(usize, u128)> = None;
        let mut first_exact: Option<(usize, u128)> = None;

        for end in (start + 1)..=n {
            let (col_id, w) = sorted
                .get(end - 1)
                .copied()
                .unwrap_or((column::Id::new(0), 0));
            let w_mag = w.unsigned_abs();
            g = integer::gcd_u128(g, w_mag);
            if let Some(bounds) = columns.get(col_id).and_then(column::Column::finite) {
                let neg_w = -BigInt::from(w);
                let t_lo = &neg_w * BigInt::from(bounds.lower());
                let t_hi = &neg_w * BigInt::from(bounds.upper());
                unscaled_act_lo += (&t_lo).min(&t_hi);
                unscaled_act_hi += (&t_lo).max(&t_hi);
            }
            let g_big = BigInt::from(g);
            let rem_end = rem.get(end).cloned().unwrap_or_default();
            let window_ok = g > 0 && max_mag_in_chunk / g <= max_window_u128;
            if rem_end < g_big {
                if first_exact.is_none() {
                    first_exact = Some((end, g));
                }
                let coeff_ok = g > 0 && max_mag_in_chunk / g <= coeff_limit_u128;
                let neg_act_ok = g > 0
                    && (-&bound_limit_big * &g_big) <= unscaled_act_lo
                    && unscaled_act_hi <= (&bound_limit_big * &g_big);
                if window_ok && coeff_ok && neg_act_ok {
                    best_fitting = Some((end, g));
                }
            }
            let span = &unscaled_act_hi - &unscaled_act_lo;
            if first_exact.is_some() && (!window_ok || span > (&twice_bound_limit_big * &g_big)) {
                break;
            }
        }

        let (chosen_end, chosen_g) = best_fitting.or(first_exact).unwrap_or((n, g.max(1)));
        let chosen_g = chosen_g.max(1);
        let slice = sorted.get(start..chosen_end).unwrap_or(&[]);
        let mut chunk: Vec<(column::Id, i128)> = slice
            .iter()
            .map(|&(col, w)| (col, div_exact_u128(w, chosen_g)))
            .collect();
        chunk.sort_by_key(|&(col, _)| col);
        chunks.push(chunk);
        start = chosen_end;
    }

    chunks
}

/// Runs deterministic `O(nnz)` exact integer bound propagation across `problem.rows()` for up to
/// `max_rounds` passes until fixed point or infeasibility.
pub(crate) fn propagate_exact_bounds(
    problem: &mut problem::MipProblem,
    max_rounds: usize,
) -> PropagationOutcome {
    let mut cols: Vec<column::Column> = problem.columns().iter().map(|(_, c)| *c).collect();
    let mut any_changed = false;
    let mut term_scratch: Vec<(column::Id, i128, i128, i128)> = Vec::new();

    for _round in 0..max_rounds {
        let mut round_changed = false;
        for (_, r_def) in problem.rows().iter() {
            let (r_lo_opt, r_hi_opt) = r_def.bounds();
            if r_lo_opt.is_none() && r_hi_opt.is_none() {
                continue;
            }
            term_scratch.clear();
            let mut min_act: i128 = 0;
            let mut max_act: i128 = 0;
            let mut row_eligible = true;

            for &(col_id, coeff) in r_def.terms() {
                if coeff == 0 {
                    continue;
                }
                let Some(col) = cols.get(col_id.slot()) else {
                    row_eligible = false;
                    break;
                };
                let Some(bounds) = col.finite() else {
                    row_eligible = false;
                    break;
                };
                let c = i128::from(coeff);
                let Some(p_lo) = c.checked_mul(i128::from(bounds.lower())) else {
                    row_eligible = false;
                    break;
                };
                let Some(p_hi) = c.checked_mul(i128::from(bounds.upper())) else {
                    row_eligible = false;
                    break;
                };
                let t_min = p_lo.min(p_hi);
                let t_max = p_lo.max(p_hi);
                let (Some(next_min), Some(next_max)) =
                    (min_act.checked_add(t_min), max_act.checked_add(t_max))
                else {
                    row_eligible = false;
                    break;
                };
                min_act = next_min;
                max_act = next_max;
                term_scratch.push((col_id, c, t_min, t_max));
            }
            if !row_eligible {
                continue;
            }
            if r_hi_opt.is_some_and(|hi| min_act > i128::from(hi))
                || r_lo_opt.is_some_and(|lo| max_act < i128::from(lo))
            {
                return PropagationOutcome::Infeasible;
            }

            for &(col_id, c, t_min, t_max) in &term_scratch {
                let Some(col) = cols.get_mut(col_id.slot()) else {
                    continue;
                };
                if col.integrality() != column::Integrality::Integer {
                    continue;
                }
                let bounds = col.bounds();
                let mut new_lo = bounds.lower();
                let mut new_hi = bounds.upper();

                if let Some(r_hi) = r_hi_opt
                    && let Some(min_without) = min_act.checked_sub(t_min)
                    && let Some(rem) = i128::from(r_hi).checked_sub(min_without)
                {
                    if c > 0 {
                        if let Some(ub) = floor_div_pos(rem, c) {
                            if ub < i128::from(new_lo) {
                                return PropagationOutcome::Infeasible;
                            }
                            if ub < i128::from(new_hi)
                                && let Ok(ub_i64) = i64::try_from(ub)
                            {
                                new_hi = ub_i64;
                            }
                        }
                    } else if let Some(neg_c) = c.checked_neg()
                        && let Some(neg_rem) = rem.checked_neg()
                        && let Some(lb) = ceil_div_pos(neg_rem, neg_c)
                    {
                        if lb > i128::from(new_hi) {
                            return PropagationOutcome::Infeasible;
                        }
                        if lb > i128::from(new_lo)
                            && let Ok(lb_i64) = i64::try_from(lb)
                        {
                            new_lo = lb_i64;
                        }
                    }
                }

                if let Some(r_lo) = r_lo_opt
                    && let Some(max_without) = max_act.checked_sub(t_max)
                    && let Some(rem) = i128::from(r_lo).checked_sub(max_without)
                {
                    if c > 0 {
                        if let Some(lb) = ceil_div_pos(rem, c) {
                            if lb > i128::from(new_hi) {
                                return PropagationOutcome::Infeasible;
                            }
                            if lb > i128::from(new_lo)
                                && let Ok(lb_i64) = i64::try_from(lb)
                            {
                                new_lo = lb_i64;
                            }
                        }
                    } else if let Some(neg_c) = c.checked_neg()
                        && let Some(neg_rem) = rem.checked_neg()
                        && let Some(ub) = floor_div_pos(neg_rem, neg_c)
                    {
                        if ub < i128::from(new_lo) {
                            return PropagationOutcome::Infeasible;
                        }
                        if ub < i128::from(new_hi)
                            && let Ok(ub_i64) = i64::try_from(ub)
                        {
                            new_hi = ub_i64;
                        }
                    }
                }

                if new_lo > new_hi {
                    return PropagationOutcome::Infeasible;
                }
                if (new_lo != bounds.lower() || new_hi != bounds.upper())
                    && let Ok(updated_bounds) = domain::Bounds::new(new_lo, new_hi)
                {
                    *col = column::Column::new(updated_bounds, col.integrality());
                    round_changed = true;
                    any_changed = true;
                }
            }
        }
        if !round_changed {
            break;
        }
    }

    if any_changed
        && let Ok(rebuilt) = rebuild_problem_with(
            problem,
            column::Columns::new(cols),
            problem.rows().clone(),
            problem.objectives().clone(),
            problem.tie().clone(),
        )
    {
        *problem = rebuilt;
    }

    PropagationOutcome::Consistent
}

fn rebuild_problem_with(
    template: &problem::MipProblem,
    columns: column::Columns,
    rows: row::Rows,
    objectives: objective::Objectives,
    tie: tie::Order,
) -> Result<problem::MipProblem, holds::HoldError> {
    let col_len = columns.len();
    let row_len = rows.len();
    let mut next = problem::MipProblem::new(
        columns,
        rows,
        template.indicators().clone(),
        objectives,
        tie,
        template.priorities().clone(),
        template.annotations().clone(),
    );
    if !template.keys().is_empty() && template.keys().fits(col_len, row_len) {
        next = next
            .keyed(template.keys().clone())
            .map_err(|_| holds::HoldError::InvalidState)?;
    }
    if !template.families().is_empty() {
        next = next
            .with_families(template.families().clone())
            .map_err(|_| holds::HoldError::InvalidState)?;
    }

    Ok(next)
}

fn append_row_to_problem(
    problem: &mut problem::MipProblem,
    new_row: row::Row,
) -> Result<(), holds::HoldError> {
    let mut rows: Vec<row::Row> = problem.rows().iter().map(|(_, r)| r.clone()).collect();
    rows.push(new_row);
    *problem = rebuild_problem_with(
        problem,
        problem.columns().clone(),
        row::Rows::new(rows),
        problem.objectives().clone(),
        problem.tie().clone(),
    )?;

    Ok(())
}

fn apply_integer_fixings(
    problem: &mut problem::MipProblem,
    fixings: &[(column::Id, domain::Side, i64)],
) -> Result<PropagationOutcome, holds::HoldError> {
    let mut cols: Vec<column::Column> = problem.columns().iter().map(|(_, c)| *c).collect();
    let mut any_changed = false;
    for &(col_id, side, val) in fixings {
        let Some(col) = cols.get_mut(col_id.slot()) else {
            continue;
        };
        if col.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(bounds) = col.finite() else {
            continue;
        };
        let (lo, hi) = (bounds.lower(), bounds.upper());
        let (new_lo, new_hi) = match side {
            domain::Side::Lower => (lo.max(val), hi),
            domain::Side::Upper => (lo, hi.min(val)),
        };
        if new_lo > new_hi {
            return Ok(PropagationOutcome::Infeasible);
        }
        if (new_lo != lo || new_hi != hi)
            && let Ok(new_bounds) = domain::Bounds::new(new_lo, new_hi)
        {
            *col = column::Column::new(new_bounds, col.integrality());
            any_changed = true;
        }
    }
    if any_changed {
        *problem = rebuild_problem_with(
            problem,
            column::Columns::new(cols),
            problem.rows().clone(),
            problem.objectives().clone(),
            problem.tie().clone(),
        )?;
    }

    Ok(PropagationOutcome::Consistent)
}

fn group_tie_coordinates(order: &tie::Order) -> Option<BTreeMap<u32, BTreeMap<column::Id, i128>>> {
    let mut grouped: BTreeMap<u32, BTreeMap<column::Id, i128>> = BTreeMap::new();
    for entry in order.entries() {
        let coord_map = grouped.entry(entry.coordinate().get()).or_default();
        let slot = coord_map.entry(entry.column()).or_insert(0);
        *slot = slot.checked_add(i128::from(entry.scale()))?;
    }
    for coord_map in grouped.values_mut() {
        coord_map.retain(|_, w| *w != 0);
    }
    grouped.retain(|_, coord_map| !coord_map.is_empty());

    Some(grouped)
}

fn eval_tie_terms_and_dom_ub(
    columns: &column::Columns,
    values: &[number::Rational],
    terms: &[(column::Id, i128)],
) -> (BigRational, Option<BigInt>) {
    let mut inc_val = BigRational::zero();
    let mut dom_ub = Some(BigInt::zero());
    for &(col, weight) in terms {
        let w_big = BigInt::from(weight);
        if let Some(v) = values.get(col.slot()) {
            inc_val += BigRational::from_integer(w_big.clone()) * v.to_big_rational();
        }
        if let Some(ref mut ub) = dom_ub {
            let bound_opt = columns.get(col).and_then(|c| {
                let b = c.finite()?;
                if weight >= 0 {
                    Some(b.upper())
                } else {
                    Some(b.lower())
                }
            });
            match bound_opt {
                Some(b) => *ub += w_big * BigInt::from(b),
                None => dom_ub = None,
            }
        }
    }

    (inc_val, dom_ub)
}

fn lock_optimal_box_or_hold_row(
    face_problem: &mut problem::MipProblem,
    terms: &[(column::Id, i128)],
    inc_val: &BigRational,
    dom_ub: &BigInt,
    last_lvl_id: level::Id,
) -> Result<PropagationOutcome, solve::LexError> {
    let ub_rat = BigRational::from_integer(dom_ub.clone());
    if ub_rat < *inc_val {
        return Ok(PropagationOutcome::Infeasible);
    }
    let all_bounded_integers = terms.iter().filter(|&&(_, w)| w != 0).all(|&(col_id, _)| {
        face_problem.columns().get(col_id).is_some_and(|col| {
            col.integrality() == column::Integrality::Integer && col.finite().is_some()
        })
    });
    if ub_rat == *inc_val && all_bounded_integers {
        let mut box_fixings = Vec::new();
        for &(col_id, weight) in terms {
            if weight == 0 {
                continue;
            }
            if let Some(col_def) = face_problem.columns().get(col_id)
                && let Some(bounds) = col_def.finite()
                && !bounds.is_fixed()
            {
                if weight > 0 {
                    box_fixings.push((col_id, domain::Side::Lower, bounds.upper()));
                } else {
                    box_fixings.push((col_id, domain::Side::Upper, bounds.lower()));
                }
            }
        }
        if !box_fixings.is_empty() {
            if apply_integer_fixings(face_problem, &box_fixings)? == PropagationOutcome::Infeasible
            {
                return Ok(PropagationOutcome::Infeasible);
            }
            return Ok(propagate_exact_bounds(face_problem, MAX_PROP_ROUNDS));
        }
        return Ok(PropagationOutcome::Consistent);
    }

    if let Some((neg_terms, rhs)) =
        prepare_negated_terms_and_rhs(face_problem.columns(), terms, inc_val)
    {
        append_row_to_problem(
            face_problem,
            row::Row::at_most(neg_terms, rhs, row::Origin::Level(last_lvl_id)),
        )?;
        return Ok(propagate_exact_bounds(face_problem, MAX_PROP_ROUNDS));
    }

    Ok(PropagationOutcome::Infeasible)
}

fn prepare_negated_terms_and_rhs(
    columns: &column::Columns,
    terms: &[(column::Id, i128)],
    inc_val: &BigRational,
) -> Option<(Vec<(column::Id, i64)>, i64)> {
    if !inc_val.is_integer() {
        return None;
    }
    let neg_inc_big = -inc_val.to_integer();
    let rhs_i64 = neg_inc_big.to_i64()?;
    if !domain::Bounds::admits(i128::from(rhs_i64)) {
        return None;
    }

    let mut neg_terms = Vec::with_capacity(terms.len());
    for &(col, w) in terms {
        if w == 0 {
            continue;
        }
        let neg_w = w.checked_neg()?;
        if !domain::Coefficient::admits(neg_w) {
            return None;
        }
        let coeff = i64::try_from(neg_w).ok()?;
        neg_terms.push((col, coeff));
    }
    neg_terms.sort_by_key(|&(col, _)| col);

    if !clipped_activity_within_bound_limit(columns, &neg_terms, rhs_i64) {
        return None;
    }

    Some((neg_terms, rhs_i64))
}

fn clipped_activity_within_bound_limit(
    columns: &column::Columns,
    terms: &[(column::Id, i64)],
    upper_rhs: i64,
) -> bool {
    let mut act_lower: Option<i128> = Some(0);
    let mut act_upper: Option<i128> = Some(0);
    for &(col_id, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(col) = columns.get(col_id) else {
            return false;
        };
        let coeff_128 = i128::from(coeff);
        let lo_term = match col.lower() {
            column::Side::Finite(l) => match coeff_128.checked_mul(i128::from(l)) {
                Some(v) => Some(v),
                None => return false,
            },
            column::Side::Free => None,
        };
        let hi_term = match col.upper() {
            column::Side::Finite(u) => match coeff_128.checked_mul(i128::from(u)) {
                Some(v) => Some(v),
                None => return false,
            },
            column::Side::Free => None,
        };
        let (min_contrib, max_contrib) = if coeff > 0 {
            (lo_term, hi_term)
        } else {
            (hi_term, lo_term)
        };
        act_lower = match (act_lower, min_contrib) {
            (Some(acc), Some(t)) => match acc.checked_add(t) {
                Some(sum) => Some(sum),
                None => return false,
            },
            _ => None,
        };
        act_upper = match (act_upper, max_contrib) {
            (Some(acc), Some(t)) => match acc.checked_add(t) {
                Some(sum) => Some(sum),
                None => return false,
            },
            _ => None,
        };
    }

    let rhs_128 = i128::from(upper_rhs);
    let clipped_upper = act_upper.map_or(rhs_128, |hi| hi.min(rhs_128));

    act_lower.is_none_or(domain::Bounds::admits) && domain::Bounds::admits(clipped_upper)
}

fn build_single_level_tie_problem(
    face_problem: &problem::MipProblem,
    neg_terms: &[(column::Id, i64)],
) -> Result<problem::MipProblem, holds::HoldError> {
    let grid = derive_grid(face_problem.columns(), neg_terms);
    let obj = objective::Objective::new(neg_terms.to_vec());
    let lvl = level::Level::new(
        objective::Id::new(0),
        0,
        grid,
        level::Rule::Exact,
        None,
        level::Position::Last,
    );
    let objectives = objective::Objectives::new(vec![obj], vec![lvl]);

    rebuild_problem_with(
        face_problem,
        face_problem.columns().clone(),
        face_problem.rows().clone(),
        objectives,
        tie::Order::default(),
    )
}

fn derive_grid(columns: &column::Columns, terms: &[(column::Id, i64)]) -> Option<i128> {
    let mut gcd: u128 = 0;
    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let info = columns.get(col)?;
        if info.integrality() != column::Integrality::Integer {
            return None;
        }
        gcd = integer::gcd_u128(gcd, i128::from(coeff).unsigned_abs());
    }
    let step = if gcd == 0 { 1 } else { gcd };

    i128::try_from(step).ok()
}

fn build_tie_warm_incumbent(
    tie_problem: &problem::MipProblem,
    neg_terms: &[(column::Id, i64)],
    values: &[number::Rational],
    optimality: milp_core::certificate::Optimality,
) -> state::IncumbentState {
    let mut active_br = BigRational::zero();
    for &(col, coeff) in neg_terms {
        if let Some(val) = values.get(col.slot()) {
            active_br += BigRational::from_integer(BigInt::from(coeff)) * val.to_big_rational();
        }
    }
    let active_value = number::Rational::from_big(active_br);
    let cand = candidate::AcceptedCandidate::new(
        values.to_vec(),
        vec![active_value.clone()],
        active_value,
        optimality,
    );

    state::IncumbentState::from_accepted(tie_problem, cand)
}

fn exact_neg_terms_rhs(
    neg_terms: &[(column::Id, i64)],
    values: &[number::Rational],
) -> Option<i64> {
    let mut total = BigRational::zero();
    for &(col, coeff) in neg_terms {
        let val = values.get(col.slot())?;
        total += BigRational::from_integer(BigInt::from(coeff)) * val.to_big_rational();
    }
    if !total.is_integer() {
        return None;
    }

    total.to_integer().to_i64()
}

fn reconstruct_component_incumbent(
    comp: &holds::ComponentInput,
    exact_held: &[(level::Id, number::Rational)],
    prev_inc: &state::IncumbentState,
    tie_inc: &state::IncumbentState,
) -> Option<state::IncumbentState> {
    let values = tie_inc.candidate.values.clone();
    let level_values =
        check::check_problem(&comp.problem, &values, check::CheckMode::Integral).ok()?;

    for (held_lvl, limit) in exact_held {
        let val = level_values.get(held_lvl.slot())?;
        if val > limit {
            return None;
        }
    }
    if level_values.last() != prev_inc.candidate.level_values.last() {
        return None;
    }
    let active_value = level_values.last().cloned()?;

    let mut comp_cand = candidate::AcceptedCandidate::new(
        values,
        level_values,
        active_value,
        tie_inc.candidate.optimality,
    );
    if let (Some(raw_model), Some(rescale)) = (&comp.raw_model, &comp.rescale) {
        let unscaled = rescale.unscale_primal(&comp_cand.values).ok()?;
        let raw_objs = check::check_raw(raw_model, &unscaled, check::CheckMode::Integral).ok()?;
        comp_cand.raw_values = Some(unscaled);
        comp_cand.raw_objectives = Some(raw_objs);
    }

    let next_inc = state::IncumbentState::from_accepted(&comp.problem, comp_cand);
    if next_inc.exact_tie > prev_inc.exact_tie {
        Some(next_inc)
    } else {
        None
    }
}

fn div_exact_u128(w: i128, g: u128) -> i128 {
    if g <= 1 {
        return w;
    }
    let q = w.unsigned_abs() / g;
    let q_i128 = i128::try_from(q).unwrap_or(i128::MAX);
    if w < 0 { -q_i128 } else { q_i128 }
}

fn floor_div_pos(n: i128, d: i128) -> Option<i128> {
    if d <= 0 {
        return None;
    }
    let q = n.checked_div(d)?;
    let r = n.checked_rem(d)?;
    if r < 0 { q.checked_sub(1) } else { Some(q) }
}

fn ceil_div_pos(n: i128, d: i128) -> Option<i128> {
    if d <= 0 {
        return None;
    }
    let q = n.checked_div(d)?;
    let r = n.checked_rem(d)?;
    if r > 0 { q.checked_add(1) } else { Some(q) }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_core::domain;
    use milp_core::model::{builder, column, level, row, tie};

    use crate::solve::tie_passes;

    #[test]
    fn decompose_superincreasing_splits_44bit_powers_and_preserves_signs() {
        let mut cols = Vec::with_capacity(44);
        let mut terms = Vec::with_capacity(44);
        let bin = domain::Bounds::new(0, 1).unwrap();
        for bit in 0_u32..44 {
            cols.push(column::Column::new(bin, column::Integrality::Integer));
            let sign = if bit % 2 == 0 { 1_i128 } else { -1_i128 };
            terms.push((column::Id::new(bit), sign * (1_i128 << bit)));
        }
        let columns = column::Columns::new(cols);

        let chunks = tie_passes::decompose_superincreasing(&terms, &columns);
        assert_eq!(chunks.len(), 3);

        // Highest window: bits 23..=43 (21 bits), divided by gcd = 2^23 -> weights 2^(bit - 23).
        let expected_c0: Vec<(column::Id, i128)> = (23_u32..44)
            .map(|bit| {
                let sign = if bit % 2 == 0 { 1_i128 } else { -1_i128 };
                (column::Id::new(bit), sign * (1_i128 << (bit - 23)))
            })
            .collect();
        // Middle window: bits 2..=22 (21 bits), divided by gcd = 2^2 -> weights 2^(bit - 2).
        let expected_c1: Vec<(column::Id, i128)> = (2_u32..23)
            .map(|bit| {
                let sign = if bit % 2 == 0 { 1_i128 } else { -1_i128 };
                (column::Id::new(bit), sign * (1_i128 << (bit - 2)))
            })
            .collect();
        // Lowest window: bits 0..=1, weights +1, -2.
        let expected_c2 = vec![(column::Id::new(0), 1), (column::Id::new(1), -2)];

        assert_eq!(chunks.first(), Some(&expected_c0));
        assert_eq!(chunks.get(1), Some(&expected_c1));
        assert_eq!(chunks.get(2), Some(&expected_c2));
    }

    #[test]
    fn decompose_superincreasing_keeps_non_superincreasing_100_60_50_in_single_chunk() {
        let bin = domain::Bounds::new(0, 1).unwrap();
        let columns = column::Columns::new(vec![
            column::Column::new(bin, column::Integrality::Integer),
            column::Column::new(bin, column::Integrality::Integer),
            column::Column::new(bin, column::Integrality::Integer),
        ]);
        let terms = vec![
            (column::Id::new(0), 100),
            (column::Id::new(1), 60),
            (column::Id::new(2), 50),
        ];

        // Non-wide 100/60/50 reduces cleanly by gcd = 10 -> [10, 6, 5] in one chunk.
        let chunks = tie_passes::decompose_superincreasing(&terms, &columns);
        assert_eq!(
            chunks,
            vec![vec![
                (column::Id::new(0), 10),
                (column::Id::new(1), 6),
                (column::Id::new(2), 5),
            ]]
        );

        // Even when scaled past MAX_TIE_WINDOW_COEFF, 60 + 50 = 110 >= 100 blocks splitting [100].
        let scaled_terms: Vec<(column::Id, i128)> = terms
            .iter()
            .map(|&(col, w)| (col, w * (1_i128 << 20)))
            .collect();
        let scaled_chunks = tie_passes::decompose_superincreasing(&scaled_terms, &columns);
        assert_eq!(scaled_chunks, chunks);
    }

    #[test]
    fn propagate_exact_bounds_tightens_chain_and_detects_infeasibility() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .column(
                domain::Bounds::new(0, 10).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x1 = mb
            .column(
                domain::Bounds::new(0, 10).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x2 = mb
            .column(
                domain::Bounds::new(0, 10).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let xc = mb
            .column(
                domain::Bounds::new(1, 4).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let xfree = mb
            .sided(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Finite(5),
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();

        // 2*x0 >= 5 => x0 >= ceil(5/2) = 3.
        mb.row(
            vec![(x0, 2)],
            domain::Range::AtLeast(5),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        // x0 + x1 <= 4 => x1 <= 1.
        mb.row(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(4),
            row::Origin::Model(row::Tag::new(1)),
        )
        .unwrap();
        // -3*x1 + 2*x2 <= 3 (with x1 <= 1 => 2*x2 <= 3 + 3 = 6 => x2 <= 3).
        mb.row(
            vec![(x1, -3), (x2, 2)],
            domain::Range::AtMost(3),
            row::Origin::Model(row::Tag::new(2)),
        )
        .unwrap();
        // Continuous xc <= 2? 2*xc >= 3 => xc >= 1.5, must NOT round xc.lower to 2!
        mb.row(
            vec![(xc, 2)],
            domain::Range::AtLeast(3),
            row::Origin::Model(row::Tag::new(3)),
        )
        .unwrap();
        // Row with free column must be skipped cleanly without corrupting xfree.
        mb.row(
            vec![(xfree, 1), (x0, 1)],
            domain::Range::AtMost(10),
            row::Origin::Model(row::Tag::new(4)),
        )
        .unwrap();
        let obj = mb.objective(vec![(x0, 1)]).unwrap();
        mb.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();

        let mut prob = mb.build();
        assert_eq!(
            tie_passes::propagate_exact_bounds(&mut prob, 8),
            tie_passes::PropagationOutcome::Consistent
        );
        assert_eq!(prob.columns().get(x0).unwrap().bounds().lower(), 3);
        assert_eq!(prob.columns().get(x1).unwrap().bounds().upper(), 1);
        assert_eq!(prob.columns().get(x2).unwrap().bounds().upper(), 3);
        // Continuous xc remains untouched at [1, 4].
        assert_eq!(prob.columns().get(xc).unwrap().bounds().lower(), 1);
        assert_eq!(prob.columns().get(xc).unwrap().bounds().upper(), 4);
        assert!(prob.columns().get(xfree).unwrap().lower().is_free());

        // Add contradicting row x0 + x1 >= 6 (max_act = 10 + 1 = 11 before, wait: x0 <= 10! So x0 <= 4 from x0 + x1 <= 4 => x0 <= 4, x1 <= 1 => x0 + x1 <= 5 < 6!).
        let mut rows: Vec<row::Row> = prob.rows().iter().map(|(_, r)| r.clone()).collect();
        rows.push(row::Row::at_least(
            vec![(x0, 1), (x1, 1)],
            6,
            row::Origin::Model(row::Tag::new(5)),
        ));
        let mut inf_prob = tie_passes::rebuild_problem_with(
            &prob,
            prob.columns().clone(),
            row::Rows::new(rows),
            prob.objectives().clone(),
            prob.tie().clone(),
        )
        .unwrap();
        assert_eq!(
            tie_passes::propagate_exact_bounds(&mut inf_prob, 8),
            tie_passes::PropagationOutcome::Infeasible
        );
    }

    #[test]
    fn decompose_superincreasing_respects_bounds_limit_on_wide_integer_box() {
        let wide = domain::Bounds::new(0, 1_i64 << 53).unwrap();
        let bin = domain::Bounds::new(0, 1).unwrap();
        let columns = column::Columns::new(vec![
            column::Column::new(wide, column::Integrality::Integer),
            column::Column::new(bin, column::Integrality::Integer),
            column::Column::new(bin, column::Integrality::Integer),
        ]);
        let terms = vec![
            (column::Id::new(0), 1_i128 << 40),
            (column::Id::new(1), 1_i128 << 39),
            (column::Id::new(2), 1_i128),
        ];

        // Merging [x0, x1] yields weights [2, 1] whose activity [-2^54 - 1, 0] exceeds
        // domain::Bounds::LIMIT (2^53), so decomposition must split x0 alone with weight 1.
        let chunks = tie_passes::decompose_superincreasing(&terms, &columns);
        assert_eq!(
            chunks,
            vec![
                vec![(column::Id::new(0), 1)],
                vec![(column::Id::new(1), 1)],
                vec![(column::Id::new(2), 1)],
            ]
        );
    }

    #[test]
    fn decompose_superincreasing_allows_exact_single_negative_extreme_weight() {
        let bin = domain::Bounds::new(0, 1).unwrap();
        let columns = column::Columns::new(vec![
            column::Column::new(bin, column::Integrality::Integer),
            column::Column::new(bin, column::Integrality::Integer),
        ]);
        let terms = vec![
            (column::Id::new(0), i128::from(i64::MIN)),
            (column::Id::new(1), -1_i128),
        ];

        let chunks = tie_passes::decompose_superincreasing(&terms, &columns);
        assert_eq!(
            chunks,
            vec![
                vec![(column::Id::new(0), -1)],
                vec![(column::Id::new(1), -1)],
            ]
        );
    }

    #[test]
    fn lock_optimal_box_or_hold_row_fails_closed_when_inc_exceeds_dom_ub() {
        let mut mb = builder::Builder::new();
        let x = mb
            .column(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let obj = mb.objective(vec![(x, 1)]).unwrap();
        let lvl = mb
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let mut prob = mb.build();
        let outcome = tie_passes::lock_optimal_box_or_hold_row(
            &mut prob,
            &[(x, 1)],
            &BigRational::new(BigInt::from(3), BigInt::from(2)),
            &BigInt::from(1),
            lvl,
        )
        .unwrap();
        assert_eq!(outcome, tie_passes::PropagationOutcome::Infeasible);
    }

    #[test]
    fn group_tie_coordinates_sums_duplicate_i64_min_entries_in_i128() {
        let coord = tie::Coordinate::new(0);
        let x0 = column::Id::new(0);
        let x1 = column::Id::new(1);
        let order = tie::Order::new(vec![
            tie::Entry::new(coord, x0, i64::MIN),
            tie::Entry::new(coord, x0, i64::MIN),
            tie::Entry::new(coord, x1, 3),
        ]);
        let grouped = tie_passes::group_tie_coordinates(&order).unwrap();
        let coord0 = grouped.get(&0).unwrap();
        assert_eq!(coord0.get(&x0), Some(&(2 * i128::from(i64::MIN))));
        assert_eq!(coord0.get(&x1), Some(&3_i128));
    }
}
