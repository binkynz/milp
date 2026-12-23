//! Multi-order lock-, degree-, tight-row-, and objective-guided constraint
//! propagation fixing with chronological backtracking.
//!
//! Seeds and repairs initial domains via [`interval_sweep::sweep_in_place`],
//! then sequentially fixes integer columns along lock, degree, objective, and
//! tight-row priority orders using incremental [`propagation::Propagation`]
//! and bounded `PropFrame` chronological backtracking before final sweep and
//! exact continuous completion.
//! Each order draws at most one priced fixing pass
//! ([`propagation::Propagation::fixing_pass_ops_for`]) from the remaining job budget; after a
//! backtrack it stops once its cost per fixed integer projects past that pass, leaving the rest
//! to later orders.

use std::sync::Arc;

use milp_core::{clock, domain, problem, util};
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::policy;

use crate::adapter_budget;
use crate::{self as heur, interval_sweep, row_eval, verify};

mod corners;
mod guard_cover;
mod order_loop;
mod ranking;
mod sweep_pass;

#[cfg(test)]
mod tests;

pub(crate) struct LockFixingSuiteOpts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) frame_budget_sub_ticks: Option<u64>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

trait LockFixingObserver {
    fn on_order_start(&mut self, _ranked_len: usize, _backtrack_budget_sub_ticks: u64) {}
    fn on_swap(&mut self, _a: usize, _b: usize) {}
    fn on_attempted(&mut self, _pos: usize) {}
    fn on_revisit_step(&mut self) {}
    fn on_revisit_flip_step(&mut self) {}
    fn on_backtrack_budget_hit(&mut self) {}
    fn on_snapshot_deepest(&mut self) {}
    fn on_unwind_from(&mut self, _pos: usize) {}
    fn on_order_finish(
        &mut self,
        _backtracks: usize,
        _backtrack_spent_sub_ticks: u64,
        _use_deepest: bool,
        _deepest_pos: usize,
        _pos: usize,
    ) {
    }
}

struct NoopObserver;

impl LockFixingObserver for NoopObserver {}

#[derive(Clone, Debug, Default)]
pub(crate) struct LockFixingSuiteResult {
    pub(crate) candidate: Option<heur::PrimalCandidate>,
    pub(crate) skeletons: Vec<verify::PendingSkeleton>,
    pub(crate) partial: Option<Vec<i64>>,
    pub(crate) fixed: Vec<(problem::column::Id, i64)>,
    pub(crate) free_integers: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FixingOrder {
    LockScore,
    CoupledSlack,
    DegreeFirst,
    ObjectiveWeighted,
    TightRowDegree,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum PrefRule {
    LocksThenCost,
    PullThenLocks,
    CostEnd,
    LocksThenPull,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct OrderConfig {
    pub(super) order: FixingOrder,
    pub(super) pref: PrefRule,
}

pub(super) const ORDER_CONFIGS: [OrderConfig; 5] = [
    OrderConfig {
        order: FixingOrder::LockScore,
        pref: PrefRule::LocksThenCost,
    },
    OrderConfig {
        order: FixingOrder::CoupledSlack,
        pref: PrefRule::PullThenLocks,
    },
    OrderConfig {
        order: FixingOrder::DegreeFirst,
        pref: PrefRule::CostEnd,
    },
    OrderConfig {
        order: FixingOrder::ObjectiveWeighted,
        pref: PrefRule::CostEnd,
    },
    OrderConfig {
        order: FixingOrder::TightRowDegree,
        pref: PrefRule::LocksThenPull,
    },
];

pub(super) struct PropFrame {
    pub(super) pos: usize,
    pub(super) fixed_before: usize,
    pub(super) col: problem::column::Id,
    pub(super) side: domain::Side,
    pub(super) val: i64,
    pub(super) trail_mark: trail::TrailMark,
    pub(super) prop_mark: propagation::Checkpoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PushOutcome {
    Ok,
    Conflict,
    BudgetExpired,
}

pub(super) struct OrderMetrics {
    pub(super) obj_coeffs: Vec<i64>,
    pub(super) unweighted_deg: Vec<u64>,
    pub(super) row_deg: Vec<u64>,
    pub(super) coupling_deg: Vec<u64>,
    pub(super) slack_score: Vec<u64>,
    pub(super) span_score: Vec<u64>,
    pub(super) pull: Vec<i128>,
    pub(super) has_nonzero_int_cost: bool,
}

pub(crate) fn run_lock_fixing_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    lp_policy: &policy::LpBridgePolicy,
    opts: LockFixingSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<LockFixingSuiteResult, heur::HeurError> {
    run_lock_fixing_observed(
        km,
        st_opt,
        lp_policy,
        opts,
        cancel,
        clock,
        &mut NoopObserver,
    )
}

fn run_lock_fixing_observed(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    lp_policy: &policy::LpBridgePolicy,
    opts: LockFixingSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
    obs: &mut impl LockFixingObserver,
) -> Result<LockFixingSuiteResult, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(LockFixingSuiteResult::default());
    }

    let frame_start = clock.spent_sub_ticks();
    let frame_budget_sub_ticks = opts.frame_budget_sub_ticks;
    let mixed_split = (!opts.defer_completion)
        .then(|| {
            adapter_budget::split_mixed_integer_frame_budget(km, lp_policy, frame_budget_sub_ticks)
        })
        .flatten();
    let rule = Some(heur::RuleFamily::LockFixing);
    let target = verify::completion_stage::CompletionTarget::new(
        heur::CandidateSource::Rounding,
        rule,
        opts.defer_completion,
        opts.active_slot,
    );
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(LockFixingSuiteResult::default());
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(LockFixingSuiteResult::default());
    }

    let metrics = ranking::compute_order_metrics(km, opts.active_slot, clock);
    if clock.is_frame_expired() {
        return Ok(LockFixingSuiteResult::default());
    }
    let level_id = km
        .levels()
        .get(opts.active_slot)
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let (base_prop, base_trail, initial_prop_ok) = if let Some((cloned_prop, cloned_trail)) =
        verify::completion_stage::setup::try_clone_root_propagation(
            opts.root_prop,
            km,
            opts.local_boxes,
            opts.active_slot,
            clock,
        ) {
        (cloned_prop, cloned_trail, true)
    } else {
        if !verify::completion_stage::setup::setup_fits_frame(
            clock,
            verify::completion_stage::setup::propagation_setup_ops(
                km,
                opts.shared_model,
                opts.local_boxes,
            ),
        ) {
            return Ok(LockFixingSuiteResult::default());
        }
        let km_arc =
            verify::completion_stage::setup::shared_or_cloned_model(km, opts.shared_model, clock);
        let mut fresh_prop = propagation::Propagation::new(Arc::clone(&km_arc));
        clock.record(clock::CounterFamily::Scan, fresh_prop.setup_ops());
        let Some(mut fresh_trail) =
            verify::completion_stage::setup::trail_from_model_and_boxes(km, opts.local_boxes)?
        else {
            return Ok(LockFixingSuiteResult::default());
        };
        clock.record(
            clock::CounterFamily::Scan,
            verify::trail_setup_ops(km, opts.local_boxes),
        );

        let init_prop_cap =
            verify::completion_stage::setup::initial_propagation_cap_sub_ticks(clock, km);
        let ok = {
            let mut pframe = clock.push_frame_sub_ticks(init_prop_cap.max(1));
            let out =
                fresh_prop.propagate(&mut fresh_trail, st, level_id, None, pframe.clock_mut());
            let _ = pframe.finish();
            match out {
                propagation::PropagateOutcome::Consistent { .. } => true,
                propagation::PropagateOutcome::BudgetExpired { .. } => {
                    let Some((rebuilt_prop, rebuilt_trail)) =
                        verify::completion_stage::setup::rebuild_fresh_propagation(
                            km,
                            &km_arc,
                            opts.local_boxes,
                            clock,
                        )?
                    else {
                        return Ok(LockFixingSuiteResult::default());
                    };
                    fresh_prop = rebuilt_prop;
                    fresh_trail = rebuilt_trail;
                    false
                }
                propagation::PropagateOutcome::Conflict { .. } => {
                    return Ok(LockFixingSuiteResult::default());
                }
                propagation::PropagateOutcome::Invariant(err) => return Err(err.into()),
            }
        };
        (fresh_prop, fresh_trail, ok)
    };

    struct PartialFixingSnapshot {
        viol_rank: usize,
        inv_fixed: usize,
        seed: Vec<i64>,
        fixed: Vec<(problem::column::Id, i64)>,
        free_integers: usize,
    }

    let mut best_partial: Option<(usize, Vec<i64>)> = None;
    let mut best_partial_fixing: Option<PartialFixingSnapshot> = None;
    let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();

    // Evaluate the 5 standard box corners (lower, upper, midpoint, obj-min, obj-max)
    // and run an unwidened exact interval sweep (plus widened completion check on mixed
    // models) before entering the 5 propagation fixing orders.
    let init_sweep_ctx = sweep_pass::InitSweepCtx {
        km,
        st,
        metrics: &metrics,
        base_boxes: base_trail.boxes(),
        lp_policy,
        target,
        frame_start,
        frame_budget_sub_ticks,
        mixed_split,
    };
    if let Some(early) = sweep_pass::run_initial_sweep_pass(
        &init_sweep_ctx,
        &mut best_partial,
        &mut skeletons,
        cancel,
        clock,
    )? {
        return Ok(early);
    }

    let mut prop = base_prop;
    let base_prop_mark = prop.mark();
    let mut best_cand: Option<heur::PrimalCandidate> = None;
    if !clock.is_frame_expired() {
        let mut guard_tracker = guard_cover::GuardCoverTracker::build(km, st, clock);
        // Priced cost of one complete fixing pass.
        let pass_cost =
            verify::completion_stage::setup::initial_propagation_cap_sub_ticks(clock, km);
        let mut fix_counter = ranking::FixCounter {
            stamp: vec![0; ncols],
            generation: 0,
        };
        clock.record(clock::CounterFamily::Scan, ranking::usize_ops(ncols));
        let active_orders = ORDER_CONFIGS.into_iter().filter(|cfg| {
            !matches!(cfg.order, FixingOrder::ObjectiveWeighted) || metrics.has_nonzero_int_cost
        });
        let total_search_cap = mixed_split.map(|(cap, _)| cap).or(frame_budget_sub_ticks);
        let mut pos_of_col: Vec<Option<usize>> = vec![None; ncols];
        let mut rank_keys: Vec<ranking::RankKey> = Vec::new();
        let mut ranked: Vec<usize> = Vec::new();

        for cfg in active_orders {
            let order_rem = total_search_cap
                .map(|cap| cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start)));
            if clock.is_frame_expired()
                || order_rem == Some(0)
                || clock::CancelToken::any_cancelled(cancel)
            {
                break;
            }

            ranking::rank_free_integers_into(
                km,
                st,
                &base_trail,
                &metrics,
                cfg.order,
                &mut rank_keys,
                &mut ranked,
                clock,
            );
            if ranked.is_empty() || clock.is_frame_expired() {
                continue;
            }
            pos_of_col.fill(None);
            for (idx, &c) in ranked.iter().enumerate() {
                if let Some(slot) = pos_of_col.get_mut(c) {
                    *slot = Some(idx);
                }
            }

            prop.rollback_to(base_prop_mark);
            // Undoing the previous order is stage work, not this order's propagation.
            prop.record_pending_work(clock);
            let mut cur_trail = base_trail.clone();
            let guard_ops = guard_tracker.reset_and_sync(&cur_trail);
            let order_cap = ranking::order_budget_cap(order_rem, pass_cost);
            let prop_budget_sub_ticks = order_cap;
            let backtrack_budget_sub_ticks = (prop_budget_sub_ticks / 16).max(1);
            obs.on_order_start(ranked.len(), backtrack_budget_sub_ticks);
            // Per-order setup: the dense position map (`ncols` fill plus one store per
            // ranked column), the trail copy, and the guard reset.
            let ncols_ops = util::sat_u64(ncols);
            clock.record(
                clock::CounterFamily::Scan,
                ncols_ops
                    .saturating_add(util::sat_u64(ranked.len()))
                    .saturating_add(verify::completion_stage::setup::trail_clone_ops(
                        &base_trail,
                    ))
                    .saturating_add(guard_ops),
            );

            let loop_env = order_loop::OrderLoopEnv {
                km,
                st,
                metrics: &metrics,
                level_id,
                cfg,
                order_cap,
                prop_budget_sub_ticks,
                backtrack_budget_sub_ticks,
                initial_prop_ok,
                ncols_ops,
            };
            let mut loop_state = order_loop::OrderLoopState {
                ranked: &mut ranked,
                pos_of_col: &mut pos_of_col,
                cur_trail: &mut cur_trail,
                prop: &mut prop,
                guard_tracker: &mut guard_tracker,
                fix_counter: &mut fix_counter,
            };
            let loop_res =
                order_loop::run_fixing_order_loop(&loop_env, &mut loop_state, obs, cancel, clock)?;

            let frame_stopped =
                clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel);
            obs.on_order_finish(
                loop_res.backtracks,
                loop_res.backtrack_spent_sub_ticks,
                loop_res.use_deepest,
                loop_res.deepest_pos,
                loop_res.pos,
            );
            let eval_boxes = match loop_res.deepest_boxes.as_deref() {
                Some(boxes) if loop_res.use_deepest => boxes,
                _ => cur_trail.boxes(),
            };
            let free_integers = ranked.len();
            let mut fixed_pairs = Vec::new();
            for &col in &ranked {
                if let Some(spec) = km.columns().get(col)
                    && let Some(cbox) = eval_boxes.get(col)
                    && let Some(val) = cbox.fixed_value()
                {
                    fixed_pairs.push((spec.id, val));
                }
            }
            let mut vals = corners::seed_vals_from_boxes(km, st, &metrics.obj_coeffs, eval_boxes);
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(
                    free_integers
                        .saturating_add(km.num_cols())
                        .div_ceil(8)
                        .max(1),
                )
                .unwrap_or(1),
            );

            let mut integer_ok = false;
            let mut sweep_viol: Option<usize> = None;
            let tail_sweep_rem = mixed_split.and_then(|(_, reserve)| {
                frame_budget_sub_ticks.map(|total| {
                    let rem =
                        total.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start));
                    if opts.defer_completion {
                        rem
                    } else {
                        rem.saturating_sub(reserve)
                    }
                })
            });
            if !frame_stopped && tail_sweep_rem != Some(0) {
                let mut frame = clock.push_frame_sub_ticks(tail_sweep_rem.unwrap_or(u64::MAX / 4));
                if let Some(mut inc) =
                    row_eval::IncrementalRows::from_model_widened_continuous(km, &vals, &mut frame)
                {
                    if !inc.is_all_satisfied() {
                        let _ = interval_sweep::sweep_in_place(
                            km,
                            eval_boxes,
                            &mut vals,
                            &mut inc,
                            &metrics.obj_coeffs,
                            2,
                            &mut frame,
                        );
                    }
                    let viol = inc.total_violated();
                    sweep_viol = Some(viol);
                    integer_ok = inc.is_all_satisfied();
                    let _ = frame.finish();

                    if viol > 0 && best_partial.as_ref().is_none_or(|(bv, _)| viol < *bv) {
                        best_partial = Some((viol, vals.clone()));
                    }
                } else {
                    let _ = frame.finish();
                }
            }

            if free_integers > 0 && fixed_pairs.len().saturating_mul(2) >= free_integers {
                let viol_rank = sweep_viol.unwrap_or(usize::MAX);
                let inv_fixed = usize::MAX.saturating_sub(fixed_pairs.len());
                let better = best_partial_fixing
                    .as_ref()
                    .is_none_or(|best| (viol_rank, inv_fixed) < (best.viol_rank, best.inv_fixed));
                if better {
                    best_partial_fixing = Some(PartialFixingSnapshot {
                        viol_rank,
                        inv_fixed,
                        seed: vals.clone(),
                        fixed: fixed_pairs,
                        free_integers,
                    });
                }
            }

            if frame_stopped {
                if !clock::CancelToken::any_cancelled(cancel) {
                    match verify::completion_stage::skeleton::complete_current_or_partial_i64(
                        km,
                        &vals,
                        best_partial.as_ref().map(|(_, p)| p.as_slice()),
                        lp_policy,
                        target,
                        cancel,
                        clock,
                    )? {
                        verify::completion_stage::RuleOutcome::Candidate(cand) => {
                            let better = best_cand
                                .as_ref()
                                .is_none_or(|prev| cand.objective < prev.objective);
                            if better {
                                best_cand = Some(cand);
                            }
                        }
                        verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                            for skel in list {
                                verify::completion_stage::skeleton::push_unique_skeleton(
                                    &mut skeletons,
                                    skel,
                                    clock,
                                );
                            }
                        }
                        verify::completion_stage::RuleOutcome::None => {}
                    }
                }
                break;
            }

            if !integer_ok
                && !clock.is_frame_expired()
                && verify::has_continuous_columns(km)
                && verify::pure_integer_rows_satisfied(km, &vals, clock)
            {
                integer_ok = true;
            }

            if integer_ok {
                match verify::completion_stage::skeleton::complete_or_defer_i64(
                    km, &vals, lp_policy, target, cancel, clock,
                )? {
                    verify::completion_stage::RuleOutcome::Candidate(cand) => {
                        let better = best_cand
                            .as_ref()
                            .is_none_or(|prev| cand.objective < prev.objective);
                        if better {
                            best_cand = Some(cand);
                            break;
                        }
                    }
                    verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                        for skel in list {
                            verify::completion_stage::skeleton::push_unique_skeleton(
                                &mut skeletons,
                                skel,
                                clock,
                            );
                        }
                    }
                    verify::completion_stage::RuleOutcome::None => {}
                }
            }
        }
    }

    if best_cand.is_none()
        && skeletons.is_empty()
        && !clock::CancelToken::any_cancelled(cancel)
        && let Some((_, ref partial_vals)) = best_partial
    {
        match verify::completion_stage::skeleton::complete_or_defer_i64(
            km,
            partial_vals,
            lp_policy,
            target,
            cancel,
            clock,
        )? {
            verify::completion_stage::RuleOutcome::Candidate(cand) => best_cand = Some(cand),
            verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                for skel in list {
                    verify::completion_stage::skeleton::push_unique_skeleton(
                        &mut skeletons,
                        skel,
                        clock,
                    );
                }
            }
            verify::completion_stage::RuleOutcome::None => {}
        }
    }

    let partial = best_partial
        .map(|(_, p)| p)
        .or_else(|| best_partial_fixing.as_ref().map(|best| best.seed.clone()));
    let (fixed, free_integers) =
        best_partial_fixing.map_or((Vec::new(), 0), |best| (best.fixed, best.free_integers));

    Ok(LockFixingSuiteResult {
        candidate: best_cand,
        skeletons,
        partial,
        fixed,
        free_integers,
    })
}
