//! Optimal-face lexicographic tie-breaking passes with superincreasing chunking and verification.

use std::collections::BTreeMap;

use milp_core::{check, clock, domain, exec, problem, space};
use milp_exact::number;
use milp_heur::heur;
use milp_model::kernel::metrics;
use milp_model::policy;

use crate::search;
use crate::search::{coordinator, holds};

/// Context passed into [`resolve_optimal_face_ties`].
pub(crate) struct TiePassRequest<'a> {
    pub(crate) base_problem: &'a problem::Problem,
    pub(crate) exact_holds: &'a [(problem::objective::LevelId, number::Rational)],
    pub(crate) face_fixings: &'a [(problem::column::Id, domain::Side, i64)],
    pub(crate) current_incumbent: search::IncumbentRecord,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) execution: &'a exec::Execution,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
    pub(crate) cumulative_sub_ticks: &'a mut u64,
    pub(crate) cumulative_stats: &'a mut clock::UnweightedStats,
    pub(crate) metrics_acc: &'a mut metrics::Metrics,
    pub(crate) heur_acc: &'a mut heur::scheduler::HeurScheduler,
}

/// Resolves all declared tie coordinates on the settled optimal face of `base_problem` after
/// every lexicographic objective level has settled `Optimal`, using bounded superincreasing
/// coordinate chunking (`superincreasing_chunk_shift`).
///
/// Returns `(best_incumbent, stop_reason_if_unsettled)`.
pub(crate) fn resolve_optimal_face_ties(
    req: TiePassRequest<'_>,
) -> Result<(search::IncumbentRecord, Option<clock::StopReason>), search::SearchError> {
    let lex_pol = &req.mip_policy.search.lex_hold;
    if lex_pol.optimal_face_tie_resolution.is_off() || req.base_problem.tie().entries().is_empty() {
        return Ok((req.current_incumbent, None));
    }

    let mut coord_map: BTreeMap<u32, Vec<(problem::column::Id, i64)>> = BTreeMap::new();
    for entry in req.base_problem.tie().entries() {
        coord_map
            .entry(entry.coordinate().get())
            .or_default()
            .push((entry.column(), entry.scale()));
    }
    if coord_map.is_empty() {
        return Ok((req.current_incumbent, None));
    }

    let mut working_face = req.current_incumbent.clone();
    let working_rank = compute_rank(req.base_problem, &working_face.point.values)?;
    let max_chunk_shift = lex_pol.superincreasing_chunk_shift.get().min(30);
    let max_chunk_coeff = 1_i128 << u32::from(max_chunk_shift);

    let mut face_holds = req.exact_holds.to_vec();
    if let Some((last_lvl, _)) = req.base_problem.objectives().levels().last()
        && !face_holds.iter().any(|(l, _)| *l == last_lvl)
        && let Some(val) = working_face.rank_objectives.get(last_lvl.slot())
    {
        face_holds.push((last_lvl, val.clone()));
    }

    let mut held_prob_clone = holds::LexWorkingClone::new(req.base_problem.clone(), req.mip_policy);
    let mut tie_clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        req.mip_policy.execution.family_weights(),
    );
    let tie_lvl = req
        .base_problem
        .objectives()
        .levels()
        .last()
        .map_or_else(|| problem::objective::LevelId::new(0), |(id, _)| id);
    if !held_prob_clone.tighten_holds_with_fixings(
        &face_holds,
        req.face_fixings,
        tie_lvl,
        lex_pol,
        &mut tie_clk,
    )? {
        return Ok((working_face, None));
    }
    let mut face_problem = held_prob_clone.current_problem;
    let mut best_rank = working_rank;

    for (_coord_slot, terms) in coord_map {
        if clock::CancelToken::any_cancelled(req.cancel) {
            return Ok((working_face, Some(clock::StopReason::Cancelled)));
        }
        if search::execution_limit_reached(req.mip_policy, *req.cumulative_sub_ticks) {
            return Ok((working_face, Some(clock::StopReason::WorkLimit)));
        }
        let chunks = partition_superincreasing_chunks(&terms, max_chunk_coeff);
        for chunk in chunks {
            if chunk.is_empty() {
                continue;
            }
            let tie_single_problem = build_single_tie_problem(&face_problem, &chunk)?;
            let mut single_clone = holds::LexWorkingClone::new(tie_single_problem, req.mip_policy);
            single_clone.carried_incumbent = Some(working_face.clone());

            let single_input = coordinator::SingleLevelInput {
                clone_state: single_clone,
                active_level: problem::objective::LevelId::new(0),
                held_limits: Vec::new(),
                exact_held: Vec::new(),
                warm_start_points: vec![working_face.point.values.clone()],
                historical_sub_ticks: *req.cumulative_sub_ticks,
                historical_stats: *req.cumulative_stats,
            };

            let res = coordinator::solve_single_level(
                single_input,
                req.mip_policy,
                req.execution,
                req.cancel,
                // The chunk objective is a synthetic tie key, not a user objective level.
                &mut search::NullObserver,
            )?;
            *req.cumulative_sub_ticks = res.cumulative_sub_ticks;
            *req.cumulative_stats = res.cumulative_stats;
            let delta = metrics::MetricsDelta {
                phase_sub_ticks: *res.metrics.all_phase_sub_ticks(),
                heur_lp_sub_ticks: res.metrics.heur_lp_sub_ticks(),
                node_lp_sub_ticks: res.metrics.node_lp_sub_ticks(),
                nodes_processed: res.metrics.nodes_processed(),
                lp_solves: res.metrics.lp_solves(),
                simplex_pivots: res.metrics.simplex_pivots(),
                cuts_applied: res.metrics.cuts_applied(),
                clauses_learned: res.metrics.clauses_learned(),
                tightenings: res.metrics.tightenings(),
                restarts: res.metrics.restarts(),
            };
            req.metrics_acc.merge_delta(&delta);
            req.heur_acc.merge_delta(&res.heur_delta);

            if let Some(improved) = res.incumbent {
                let rats = &improved.point.values;
                if check::check_problem(req.base_problem, rats, check::CheckMode::Integral).is_ok()
                    && holds_satisfied_exact(req.base_problem, rats, &face_holds)
                    && let Ok(full_rank) = compute_rank(req.base_problem, rats)
                    && full_rank < best_rank
                {
                    best_rank = full_rank;
                    working_face = search::IncumbentRecord::new(
                        heur::PrimalCandidate {
                            values: rats.clone(),
                            objective: working_face.point.objective.clone(),
                            source: improved.point.source,
                            rule: improved.point.rule,
                        },
                        improved.found_at_node,
                        working_face
                            .found_work_sub_ticks
                            .saturating_add(improved.found_work_sub_ticks),
                        working_face.rank_objectives.clone(),
                        improved.found().origin,
                        improved.found().discovery,
                    )
                    .with_attribution_of(&improved)
                    .succeeding(Some(&working_face));
                }
            }

            match res.outcome.status {
                search::SolveStatus::Optimal => {}
                search::SolveStatus::FeasibleStopped { reason }
                | search::SolveStatus::UnsettledStopped { reason } => {
                    return Ok((working_face, Some(reason)));
                }
                search::SolveStatus::Infeasible
                | search::SolveStatus::Unbounded
                | search::SolveStatus::InfeasibleOrUnbounded => {
                    return Ok((working_face, Some(clock::StopReason::Cancelled)));
                }
            }
            face_problem = fix_tie_chunk_lower_bound(&face_problem, &chunk, &working_face)?;
        }
    }

    Ok((working_face, None))
}

fn partition_superincreasing_chunks(
    terms: &[(problem::column::Id, i64)],
    max_coeff: i128,
) -> Vec<Vec<(problem::column::Id, i64)>> {
    let mut sorted = terms.to_vec();
    sorted.sort_by(|a, b| b.1.abs().cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0)));
    let mut chunks = Vec::new();
    let mut cur = Vec::new();
    let mut cur_max = 0_i128;

    for (col, coeff) in sorted {
        if coeff == 0 {
            continue;
        }
        let abs_c = i128::from(coeff).abs();
        if !cur.is_empty() && cur_max.saturating_add(abs_c) > max_coeff {
            chunks.push(cur);
            cur = Vec::new();
            cur_max = 0;
        }
        cur_max = cur_max.max(abs_c);
        cur.push((col, coeff));
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }

    chunks
}

fn build_single_tie_problem(
    face_problem: &problem::Problem,
    chunk: &[(problem::column::Id, i64)],
) -> Result<problem::Problem, search::SearchError> {
    let neg_terms: Vec<(problem::column::Id, i64)> = chunk
        .iter()
        .map(|&(c, w)| (c, w.saturating_neg()))
        .collect();
    let obj = problem::objective::Objective::new(neg_terms);
    let lvl = problem::objective::Level::new(
        problem::objective::ObjectiveId::new(0),
        0,
        None,
        problem::objective::HoldRule::Exact,
        None,
        problem::objective::Position::Last,
    );
    let objs = problem::objective::Objectives::new(vec![obj], vec![lvl]);

    let cols: Vec<problem::column::Column> =
        face_problem.columns().iter().map(|(_, c)| *c).collect();
    let constraints: Vec<problem::constraint::Constraint> = face_problem
        .constraints()
        .iter()
        .map(|(_, c)| c.clone())
        .collect();

    let base = problem::Problem::new(
        problem::column::Columns::new(cols),
        problem::constraint::Constraints::new(constraints),
        objs,
        problem::metadata::TieOrder::default(),
        face_problem.priorities().clone(),
        face_problem.annotations().clone(),
    );
    let keyed =
        base.keyed(face_problem.keys().clone())
            .map_err(|err| search::SearchError::Model {
                detail: err.to_string(),
            })?;
    keyed
        .with_families(face_problem.families().clone())
        .map_err(|err| search::SearchError::Model {
            detail: err.to_string(),
        })
}

fn fix_tie_chunk_lower_bound(
    face_problem: &problem::Problem,
    chunk: &[(problem::column::Id, i64)],
    incumbent: &search::IncumbentRecord,
) -> Result<problem::Problem, search::SearchError> {
    let mut sum: i128 = 0;
    for &(col, w) in chunk {
        let x = incumbent
            .point
            .values
            .get(col.slot())
            .and_then(number::Rational::as_i128)
            .unwrap_or(0);
        sum = sum.saturating_add(i128::from(w).saturating_mul(x));
    }
    let Ok(rhs_i64) = i64::try_from(sum) else {
        return Ok(face_problem.clone());
    };
    let cols: Vec<problem::column::Column> =
        face_problem.columns().iter().map(|(_, c)| *c).collect();
    let mut constraints: Vec<problem::constraint::Constraint> = face_problem
        .constraints()
        .iter()
        .map(|(_, c)| c.clone())
        .collect();
    let lin =
        problem::constraint::LinearConstraint::new(chunk.to_vec(), domain::Range::AtLeast(rhs_i64));
    constraints.push(problem::constraint::Constraint::linear(
        lin,
        problem::constraint::Origin::Level(problem::objective::LevelId::new(0)),
    ));

    let base = problem::Problem::new(
        problem::column::Columns::new(cols),
        problem::constraint::Constraints::new(constraints),
        face_problem.objectives().clone(),
        problem::metadata::TieOrder::default(),
        face_problem.priorities().clone(),
        face_problem.annotations().clone(),
    );
    let keyed =
        base.keyed(face_problem.keys().clone())
            .map_err(|err| search::SearchError::Model {
                detail: err.to_string(),
            })?;
    keyed
        .with_families(face_problem.families().clone())
        .map_err(|err| search::SearchError::Model {
            detail: err.to_string(),
        })
}

fn holds_satisfied_exact(
    prob: &problem::Problem,
    point: &[number::Rational],
    holds: &[(problem::objective::LevelId, number::Rational)],
) -> bool {
    for &(lvl_id, ref lim) in holds {
        let Some(lvl) = prob.objectives().level(lvl_id) else {
            return false;
        };
        let Some(obj) = prob.objectives().objective(lvl.objective()) else {
            return false;
        };
        let mut val = number::Rational::from(lvl.offset());
        for &(col, coeff) in obj.terms() {
            if let Some(x) = point.get(col.slot()) {
                val += number::Rational::from(coeff) * x;
            }
        }
        if val > *lim {
            return false;
        }
    }
    true
}

fn compute_rank(
    prob: &problem::Problem,
    point: &[number::Rational],
) -> Result<space::Rank, search::SearchError> {
    let mut lvl_vals = Vec::with_capacity(prob.objectives().levels().count());
    for (_lvl_id, lvl) in prob.objectives().levels() {
        let Some(obj) = prob.objectives().objective(lvl.objective()) else {
            return Err(search::SearchError::Model {
                detail: "missing objective in tie evaluation".to_owned(),
            });
        };
        let mut val = number::Rational::from(lvl.offset());
        for &(col, coeff) in obj.terms() {
            if let Some(x) = point.get(col.slot()) {
                val += number::Rational::from(coeff) * x;
            }
        }
        lvl_vals.push(holds::rational_to_core_value(&val)?);
    }

    let max_coord = prob
        .tie()
        .entries()
        .iter()
        .map(|e| e.coordinate().get())
        .max()
        .map_or(0, |m| m as usize + 1);
    let mut tie_vals = vec![0_i64; max_coord];
    for entry in prob.tie().entries() {
        if let Some(slot) = tie_vals.get_mut(entry.coordinate().get() as usize)
            && let Some(x) = point
                .get(entry.column().slot())
                .and_then(number::Rational::as_i128)
        {
            let term = i128::from(entry.scale()).saturating_mul(x);
            *slot = slot.saturating_add(i64::try_from(term).unwrap_or(i64::MAX));
        }
    }

    Ok(space::Rank::new(lvl_vals, tie_vals))
}
