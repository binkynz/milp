//! Root cutting-plane separation rounds and exact unboundedness ray verification.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_core::certificate;
use milp_core::model::{column, level, problem};
use milp_core::space::{lazy, point};
use milp_core::{clock, domain, invariant, raw, row_origin};
use milp_cuts::{cut, round, scheduler};
use milp_exact::{integer, number};
use milp_lp::{basis, node as lp_node, solver as lp_solver};

use crate::metrics;
use crate::node::{candidate, eval, store, trail};
use crate::schedule;
use crate::solve::{self, barrier, level_state, root, root_heuristics};

pub(crate) const RAY_CHECK_MAX_PIVOTS: u32 = 100_000;

/// Maximum consecutive root cutting-plane rounds without a strict dual bound improvement.
const ROOT_CUT_STALL_LIMIT: u32 = 2;
/// Minimum cumulative LP re-solve work allowed across degenerate root-cut stall rounds.
const ROOT_CUT_RESOLVE_FLOOR: u64 = 262_144;
/// Minimum cuts applied in a non-improving root round to justify another stall round.
const ROOT_CUT_STALL_MIN_APPLIED: usize = 16;

pub(crate) fn run_root_cuts(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    root_node: &mut store::NodeRecord,
    cancel_atomic: Option<&AtomicBool>,
) -> Result<Option<solve::LevelResult>, solve::SolveError> {
    let cfg = &spec.execution.cfg;
    let max_rounds = cfg.relaxation.cuts.schedule.root_rounds.get();
    if max_rounds == 0 {
        return Ok(None);
    }
    let pending_lp = runner
        .slots
        .first()
        .map(|slot_arc| {
            slot_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .state
                .pending
                .metrics
                .work
                .node_lp_raw
        })
        .unwrap_or(0);
    let root_lp_raw = st
        .shared
        .state
        .metrics
        .node_lp_raw()
        .saturating_add(pending_lp);
    let seeded_lp = root_lp_raw.clamp(
        cfg.search.heur.pace.lp_floor.get(),
        schedule::ROOT_CUT_SEED_LP_CAP,
    );
    st.shared
        .state
        .cuts
        .cut_scheduler
        .enter_node(scheduler::ContextMode::Root);
    st.shared
        .state
        .cuts
        .cut_scheduler
        .seed_opening_lp(seeded_lp);
    let root_cut_cap = u64::from(cfg.relaxation.cuts.limits.work_cap_multiple.get())
        .saturating_mul(root_lp_raw)
        .max(cfg.relaxation.cuts.limits.work_cap_floor.get());
    let mut root_cuts_spent = 0_u64;
    let eff_families = schedule::effective_cut_families(
        &cfg.relaxation.cuts,
        &st.shared.ctx.problems.problem,
        &st.shared.ctx.problems.structure,
        schedule::CutScope::Root,
    );
    let round_driver = round::CutRound::new();
    let mut root_cuts_applied = false;
    let resolve_stall_cap = root_lp_raw.saturating_mul(2).max(ROOT_CUT_RESOLVE_FLOOR);
    let mut lp_resolve_total: u64 = 0;
    let mut stall_rounds: u32 = 0;
    let prob_rows = st.shared.ctx.problems.problem.rows().len();
    let prob_cols = st.shared.ctx.problems.problem.columns().len();

    struct RootCutRoundStep {
        limit_hit: bool,
        round_out: Option<round::RoundOutcome>,
        lp_out: Option<lp_node::NodeOutcome>,
        lp_resolve_work: u64,
        primals: Option<Vec<f64>>,
        basis: Option<basis::BasisSnapshot>,
        polished_lb: Option<number::Rational>,
        all_int: bool,
    }

    for round_idx in 0..max_rounds {
        if clock::CancelToken::flag_cancelled(cancel_atomic)
            || root_cuts_spent >= root_cut_cap
            || (round_idx > 0 && st.shared.state.cuts.cut_scheduler.should_stop_node())
        {
            break;
        }
        let prev_lb = root_node.bound.lower.clone();
        let round_families = if cfg.relaxation.cuts.policy.family_boost.allows_cglp_root(
            prob_rows,
            prob_cols,
            stall_rounds,
        ) {
            eff_families | (1_u16 << cut::SeparatorSlot::Cglp.index())
        } else {
            eff_families
        };
        let cut_settings = cfg
            .relaxation
            .cuts
            .to_cut_settings_with_families(round_families);
        let step = {
            let slot_arc = runner.slots.first().ok_or_else(|| {
                solve::SolveError::Invariant(invariant::Error::new(
                    &"milp_mip::solve::root_cuts::slot",
                ))
            })?;
            let mut slot = slot_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let live_total = st
                .shared
                .state
                .metrics
                .total_raw()
                .saturating_add(slot.state.runtime.clock.unflushed_raw());
            if cfg
                .control
                .work
                .work_limit
                .is_some_and(|limit| live_total >= limit)
            {
                RootCutRoundStep {
                    limit_hit: true,
                    round_out: None,
                    lp_out: None,
                    lp_resolve_work: 0,
                    primals: None,
                    basis: None,
                    polished_lb: None,
                    all_int: false,
                }
            } else {
                let rem_cut = cfg
                    .control
                    .work
                    .work_limit
                    .map(|lim| lim.saturating_sub(live_total));
                let rreq = round::RoundRequest::new(
                    st.shared.ctx.objective.active_level,
                    st.shared.ctx.objective.base_validity,
                    &st.shared.ctx.problems.structure,
                    cut_settings,
                )
                .with_base_cache(Some(&st.shared.ctx.problems.base_cache))
                .with_cancel(cancel_atomic);

                let cut_before = slot.state.runtime.clock.spent_raw();
                let r_out = {
                    let w = &mut slot.state;
                    let mut wl_frame = w.runtime.clock.push_frame(rem_cut.unwrap_or(u64::MAX / 2));
                    let out = round_driver.run(
                        &mut w.relaxation.node_lp,
                        &mut st.shared.state.cuts.cut_pool,
                        &mut st.shared.state.cuts.cut_scheduler,
                        wl_frame.clock_mut(),
                        rreq,
                    )?;
                    wl_frame.finish();
                    out
                };
                let cut_spent = slot
                    .state
                    .runtime
                    .clock
                    .spent_raw()
                    .saturating_sub(cut_before);
                root_cuts_spent = root_cuts_spent.saturating_add(cut_spent);
                slot.state
                    .pending
                    .metrics
                    .record_phase(metrics::Phase::RootCuts, cut_spent);
                slot.state.pending.metrics.cuts.generated = slot
                    .state
                    .pending
                    .metrics
                    .cuts
                    .generated
                    .saturating_add(r_out.stats.total_generated());
                slot.state.pending.metrics.cuts.applied = slot
                    .state
                    .pending
                    .metrics
                    .cuts
                    .applied
                    .saturating_add(r_out.stats.total_applied());
                for rref in &r_out.applied_refs {
                    if matches!(rref, row_origin::RowRef::Local(_)) {
                        slot.cuts.local_cut_refs.insert(*rref);
                    }
                }
                if !r_out.applied_refs.is_empty() {
                    root_cuts_applied = true;
                }

                let live_after_cut = st
                    .shared
                    .state
                    .metrics
                    .total_raw()
                    .saturating_add(slot.state.runtime.clock.unflushed_raw());
                let hit_after = cfg
                    .control
                    .work
                    .work_limit
                    .is_some_and(|limit| live_after_cut >= limit);
                let inc_bound = st.shared.state.incumbent_objective().cloned();
                if r_out.applied_refs.is_empty() || hit_after {
                    let summary = eval::build_round_outcome_summary(
                        0,
                        prev_lb.as_ref(),
                        prev_lb.as_ref(),
                        inc_bound.as_ref(),
                        &st.shared.ctx.objective.cutoff_config,
                    );
                    st.shared.state.cuts.cut_scheduler.finish_round(summary);
                    RootCutRoundStep {
                        limit_hit: hit_after,
                        round_out: Some(r_out),
                        lp_out: None,
                        lp_resolve_work: 0,
                        primals: None,
                        basis: None,
                        polished_lb: None,
                        all_int: false,
                    }
                } else {
                    let lp_before = slot.state.runtime.clock.spent_raw();
                    let lo = root::solve_root_lp_chunked(spec, st, &mut slot, None, cancel_atomic)?;
                    let lp_resolve_work = slot
                        .state
                        .runtime
                        .clock
                        .spent_raw()
                        .saturating_sub(lp_before);
                    let mut prims = slot
                        .state
                        .relaxation
                        .node_lp
                        .iterate()
                        .map(|it| it.col_values());
                    let mut bas = Some(
                        slot.state
                            .relaxation
                            .node_lp
                            .save_basis(basis::WeightRetention::Keep),
                    );
                    let mut polished_lb = None;
                    let mut all_int = false;
                    match &lo {
                        lp_node::NodeOutcome::Optimal {
                            safe_bound: sb_opt, ..
                        } => {
                            let cand_lb = sb_opt
                                .as_ref()
                                .map(|b| st.shared.ctx.objective.cutoff_config.bound_from_safe(b))
                                .max(prev_lb.clone());
                            polished_lb = root::polish_root_slot_dual_bound(
                                spec,
                                st,
                                &mut slot,
                                cand_lb.as_ref(),
                                cancel_atomic,
                            );
                            all_int = slot.state.relaxation.node_lp.iterate().is_some_and(|it| {
                                slot.state
                                    .policies
                                    .branch_scheduler
                                    .collect_candidates(
                                        &st.shared.ctx.problems.problem,
                                        &it,
                                        &slot.state.relaxation.trail,
                                    )
                                    .is_empty()
                            });
                            let next_lb = sb_opt
                                .as_ref()
                                .map(|b| st.shared.ctx.objective.cutoff_config.bound_from_safe(b))
                                .max(polished_lb.clone())
                                .max(prev_lb.clone());
                            let summary = eval::build_round_outcome_summary(
                                lp_resolve_work,
                                prev_lb.as_ref(),
                                next_lb.as_ref(),
                                inc_bound.as_ref(),
                                &st.shared.ctx.objective.cutoff_config,
                            );
                            let deactivated = round_driver.settle_post_resolve(
                                &mut slot.state.relaxation.node_lp,
                                &mut st.shared.state.cuts.cut_pool,
                                &mut st.shared.state.cuts.cut_scheduler,
                                &r_out.applied_refs,
                                cut_settings.purge,
                                summary,
                            )?;
                            if deactivated > 0 {
                                let _ = root::solve_root_lp_chunked(
                                    spec,
                                    st,
                                    &mut slot,
                                    None,
                                    cancel_atomic,
                                )?;
                                prims = slot
                                    .state
                                    .relaxation
                                    .node_lp
                                    .iterate()
                                    .map(|it| it.col_values());
                                bas = Some(
                                    slot.state
                                        .relaxation
                                        .node_lp
                                        .save_basis(basis::WeightRetention::Keep),
                                );
                            }
                        }
                        lp_node::NodeOutcome::Infeasible { .. }
                        | lp_node::NodeOutcome::Cutoff { .. } => {
                            let summary = eval::fathom_round_outcome_summary(
                                lp_resolve_work,
                                prev_lb.as_ref(),
                                inc_bound.as_ref(),
                            );
                            st.shared.state.cuts.cut_scheduler.finish_round(summary);
                        }
                        _ => {
                            let summary = eval::build_round_outcome_summary(
                                lp_resolve_work,
                                prev_lb.as_ref(),
                                prev_lb.as_ref(),
                                inc_bound.as_ref(),
                                &st.shared.ctx.objective.cutoff_config,
                            );
                            st.shared.state.cuts.cut_scheduler.finish_round(summary);
                        }
                    }
                    RootCutRoundStep {
                        limit_hit: false,
                        round_out: Some(r_out),
                        lp_out: Some(lo),
                        lp_resolve_work,
                        primals: prims,
                        basis: bas,
                        polished_lb,
                        all_int,
                    }
                }
            }
        };

        if step.limit_hit {
            break;
        }
        if step
            .round_out
            .as_ref()
            .is_none_or(|r| r.applied_refs.is_empty())
        {
            break;
        }
        if let Some(prims) = step.primals {
            level_state::set_root_primals(st, Some(prims));
        }
        if let Some(bas) = step.basis {
            st.root.warm.basis = Some(bas);
        }
        match step.lp_out {
            Some(lp_node::NodeOutcome::Infeasible { .. }) => {
                let out = runner.flush_main_slot();
                st.shared
                    .state
                    .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
                return Ok(Some(solve::LevelResult::new(
                    solve::LevelVerdict::Infeasible,
                    solve::StopReason::Completed,
                    st.shared.state.metrics.clone(),
                )));
            }
            Some(lp_node::NodeOutcome::Optimal {
                safe_bound: sb_opt,
                objective_approx,
                primals_approx,
                reduced_costs,
                ..
            }) => {
                if cfg.relaxation.cuts.policy.root_fixing.is_on()
                    && !cfg.runtime.certified.is_on()
                    && let Some(ref raw_sb) = sb_opt
                {
                    level_state::record_root_reduced_costs(
                        spec,
                        st,
                        runner,
                        Some(raw_sb),
                        &reduced_costs,
                    );
                }
                let Some(mut sb) = sb_opt
                    .as_ref()
                    .map(|b| st.shared.ctx.objective.cutoff_config.bound_from_safe(b))
                    .max(step.polished_lb)
                else {
                    break;
                };
                let improved = Some(&sb) > prev_lb.as_ref();
                lp_resolve_total = lp_resolve_total.saturating_add(step.lp_resolve_work);
                if improved {
                    stall_rounds = 0;
                } else {
                    stall_rounds = stall_rounds.saturating_add(1);
                }
                root_node.bound.lower = root_node.bound.lower.clone().max(Some(sb.clone()));
                root_node.bound.estimate = objective_approx;
                st.shared
                    .state
                    .metrics
                    .update_bounds(Some(sb.clone()), None);
                if step.all_int {
                    let int_vals = root_heuristics::extract_rounded_integers(
                        &st.shared.ctx.problems.problem,
                        &primals_approx,
                    );
                    let eval_res = {
                        let mut slot = runner
                            .slots
                            .first()
                            .ok_or_else(|| {
                                solve::SolveError::Invariant(invariant::Error::new(
                                    &"milp_mip::solve::root_cuts::slot",
                                ))
                            })?
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let eval_before = slot.state.runtime.clock.spent_raw();
                        let res = eval::evaluate_candidate_with_limit(
                            &st.shared.ctx,
                            st.shared.state.incumbent_objective(),
                            candidate::CandidatePoint::ReducedIntegral(point::Point::new(int_vals)),
                            None,
                            &mut slot.state.runtime.clock,
                            cancel_atomic,
                        );
                        let eval_spent = slot
                            .state
                            .runtime
                            .clock
                            .spent_raw()
                            .saturating_sub(eval_before);
                        slot.state
                            .pending
                            .metrics
                            .record_heur_lp(metrics::Phase::RootCuts, eval_spent);
                        res
                    };
                    if let Some(inc) = eval_res.incumbent {
                        st.shared.state.offer_incumbent(inc);
                        level_state::refresh_after_incumbent(spec, st);
                        if let Some(inc_obj) = st.shared.state.incumbent_objective().cloned()
                            && !level_state::bound_closes_incumbent(&st.shared.ctx, &sb, &inc_obj)
                            && let Some(pol) = root::polish_root_runner_dual_bound(
                                spec,
                                st,
                                runner,
                                Some(&sb),
                                cancel_atomic,
                            )
                            && pol > sb
                        {
                            sb = pol;
                            root_node.bound.lower =
                                root_node.bound.lower.clone().max(Some(sb.clone()));
                            st.shared
                                .state
                                .metrics
                                .update_bounds(Some(sb.clone()), None);
                        }
                        if st
                            .shared
                            .state
                            .incumbent_objective()
                            .is_some_and(|inc_obj| {
                                level_state::bound_closes_incumbent(&st.shared.ctx, &sb, inc_obj)
                            })
                        {
                            let out = runner.flush_main_slot();
                            st.shared
                                .state
                                .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
                            let mut res = root::build_optimal_root_result(st);
                            if res.witnesses.dual_bound.is_none() {
                                res.witnesses.dual_bound = Some(sb);
                            }
                            return Ok(Some(res));
                        }
                    }
                }
                if st
                    .shared
                    .state
                    .incumbent_objective()
                    .is_some_and(|inc_obj| {
                        level_state::bound_closes_incumbent(&st.shared.ctx, &sb, inc_obj)
                    })
                {
                    break;
                }
                let applied_len = step.round_out.as_ref().map_or(0, |r| r.applied_refs.len());
                if !improved
                    && (stall_rounds >= ROOT_CUT_STALL_LIMIT
                        || applied_len < ROOT_CUT_STALL_MIN_APPLIED
                        || lp_resolve_total >= resolve_stall_cap)
                {
                    break;
                }
            }
            _ => break,
        }
    }

    if root_cuts_applied {
        st.shared
            .cache
            .refresh_cuts(&st.shared.state, st.shared.ctx.objective.active_level);
    }

    Ok(None)
}

pub(crate) fn cut_contradicts_exact_trail(
    terms: &[(column::Id, i64)],
    upper: i64,
    trail: &trail::DomainTrail,
) -> bool {
    let mut min_act = 0_i128;
    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(bounds) = trail.bounds(col) else {
            return false;
        };
        let Some(origin) = trail.origin(col) else {
            return false;
        };
        let contrib = if coeff > 0 {
            if origin.lower != trail::BoundOrigin::Exact {
                return false;
            }
            i128::from(coeff).checked_mul(i128::from(bounds.lower()))
        } else {
            if origin.upper != trail::BoundOrigin::Exact {
                return false;
            }
            i128::from(coeff).checked_mul(i128::from(bounds.upper()))
        };
        let Some(c) = contrib else {
            return false;
        };
        let Some(next) = min_act.checked_add(c) else {
            return false;
        };
        min_act = next;
    }

    min_act > i128::from(upper)
}

pub(crate) enum RootRayCheck {
    Infeasible,
    Ray(certificate::Ray),
}

pub(crate) fn check_root_relaxation_ray(
    problem: &problem::MipProblem,
    active_level: level::Id,
    weights: clock::FamilyWeights,
    remaining_work: Option<u64>,
    cancel: Option<&AtomicBool>,
) -> Result<(Option<RootRayCheck>, u64), solve::SolveError> {
    if problem.boxed() || remaining_work == Some(0) {
        return Ok((None, 0));
    }
    let Some(lvl) = problem.objectives().level(active_level) else {
        return Ok((None, 0));
    };
    let Some(obj) = problem.objectives().objective(lvl.objective()) else {
        return Ok((None, 0));
    };
    let mut builder = lp_solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(problem.columns().len());
    for (_, col_def) in problem.columns().iter() {
        let lo = match col_def.lower() {
            column::Side::Finite(v) => domain::Endpoint::Finite(v),
            column::Side::Free => domain::Endpoint::Free,
        };
        let hi = match col_def.upper() {
            column::Side::Finite(v) => domain::Endpoint::Finite(v),
            column::Side::Free => domain::Endpoint::Free,
        };
        vars.push(builder.add_var(lo, hi)?);
    }
    for (_, row_def) in problem.rows().iter() {
        let terms: Vec<(lp_solver::Var, i64)> = row_def
            .terms()
            .iter()
            .filter(|&&(_, c)| c != 0)
            .filter_map(|&(c, coeff)| vars.get(c.slot()).copied().map(|v| (v, coeff)))
            .collect();
        if terms.is_empty() {
            continue;
        }
        builder.add_row(terms, row_def.domain_range())?;
    }
    let obj_terms: Vec<(lp_solver::Var, i64)> = obj
        .terms()
        .iter()
        .filter(|&&(_, c)| c != 0)
        .filter_map(|&(c, coeff)| vars.get(c.slot()).copied().map(|v| (v, coeff)))
        .collect();
    builder.set_objective(raw::RawSense::Minimize, obj_terms)?;
    let mut lp = builder.build_with_options(lp_solver::LpOptions::default())?;
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, weights);
    let mut ray_frame = clk.push_frame(remaining_work.unwrap_or(u64::MAX / 2));
    let mut piv_rem = RAY_CHECK_MAX_PIVOTS;
    let out = loop {
        let ask = piv_rem.clamp(1, 512);
        let step = lp.solve_with_cancel(ask, ray_frame.clock_mut(), cancel)?;
        piv_rem = piv_rem.saturating_sub(ask);
        let keep_going = matches!(step.verdict(), lp_solver::LpVerdict::PivotLimit)
            && piv_rem > 0
            && !ray_frame.is_expired()
            && !clock::CancelToken::flag_cancelled(cancel);
        if !keep_going {
            break step;
        }
    };
    let ray_spent = ray_frame.finish();
    match out.verdict() {
        lp_solver::LpVerdict::Infeasible => Ok((Some(RootRayCheck::Infeasible), ray_spent)),
        lp_solver::LpVerdict::Unbounded => {
            let Some(lp_ray) = out.ray() else {
                return Ok((None, ray_spent));
            };
            let mut raw_entries: BTreeMap<column::Id, num_rational::BigRational> = BTreeMap::new();
            let mut lcm = BigInt::one();
            for (var, rat) in lp_ray.iter() {
                let col_id = column::Id::new(var.slot());
                let big = rat.to_big_rational();
                if big.is_zero() {
                    continue;
                }
                let den = big.denom().clone();
                lcm = integer::lcm_bigint(&lcm, &den);
                raw_entries.insert(col_id, big);
            }
            if raw_entries.is_empty() {
                return Ok((None, ray_spent));
            }
            let lcm_rat = num_rational::BigRational::from_integer(lcm);
            let mut entries = Vec::with_capacity(raw_entries.len());
            for (cid, big) in raw_entries {
                if let Some(step) = (big * &lcm_rat).to_integer().to_i128()
                    && step != 0
                {
                    entries.push((cid, step));
                }
            }
            let ray = certificate::Ray::new(entries);
            let fams: Vec<&dyn lazy::LazyFamily> = problem.families().listed();
            if ray.check(problem, active_level, &[], &fams).is_ok() {
                Ok((Some(RootRayCheck::Ray(ray)), ray_spent))
            } else {
                Ok((None, ray_spent))
            }
        }
        _ => Ok((None, ray_spent)),
    }
}
