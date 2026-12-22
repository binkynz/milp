//! Lock-, activity-, and propagation-guided LP and trivial pre-LP rounding
//! heuristics.
//!
//! Covers fast nearest/lock/objective rounding with domain propagation along
//! fractional integer coordinates, falling back to coordinate interval sweep
//! repair and continuous exact LP completion before accepting any candidate.

use std::sync::Arc;

use milp_core::{clock, domain, invariant, problem, space};
use milp_model::kernel::{model, propagation, structure, trail, trail_scope};
use milp_model::policy;

use crate as heur;
use crate::{adapter_budget, interval_sweep, row_eval, verify};

/// Number of deterministic rounding polarity strategies explored when budget holds.
pub const ROUNDING_MODES: usize = 3;

pub(crate) struct RoundingSuiteOpts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(crate) stage: heur::ExecutionStage,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) frame_budget_sub_ticks: Option<u64>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

pub(crate) fn run_rounding_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    opts: RoundingSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }
    let frame_start = clock.spent_sub_ticks();
    let stage = opts.stage;
    let source = if stage == heur::ExecutionStage::PreLp {
        heur::CandidateSource::PreLpTrivial
    } else {
        heur::CandidateSource::Rounding
    };
    let rule = Some(heur::RuleFamily::Rounding);
    let target = verify::completion_stage::CompletionTarget::new(
        source,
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
                return Ok(verify::completion_stage::RuleOutcome::None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    let obj_coeffs = verify::objective_coeffs_i64_at(km, opts.active_slot);
    let relaxed = verify::relaxation_values(km, relaxation);
    // Dense objective vector plus one relaxation lookup per column.
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, opts.active_slot)
            .saturating_add(u64::try_from(ncols).unwrap_or(u64::MAX)),
    );
    let mut best: Option<heur::PrimalCandidate> = None;
    let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();

    // Fast path: check already-integral LP relaxation directly before model propagation.
    if relaxation.is_some() {
        match try_direct_integral_lp(
            km,
            &relaxed,
            opts.local_boxes,
            lp_policy,
            target,
            cancel,
            clock,
        )? {
            verify::completion_stage::RuleOutcome::Candidate(cand) => {
                best = Some(cand);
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

    let level_id = km
        .levels()
        .get(opts.active_slot)
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let mixed_split = (!opts.defer_completion)
        .then(|| {
            adapter_budget::split_mixed_integer_frame_budget(
                km,
                lp_policy,
                opts.frame_budget_sub_ticks,
            )
        })
        .flatten();
    let search_budget = mixed_split
        .map(|(search_cap, _)| search_cap)
        .or(opts.frame_budget_sub_ticks);
    let nnz_u64 = u64::try_from(km.total_nnz().max(1)).unwrap_or(1);

    let (mut prop, root_trail, initial_prop_ok) = if let Some((cloned_prop, cloned_trail)) =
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
            return Ok(finish_rounding_outcome(best, skeletons));
        }
        let km_arc =
            verify::completion_stage::setup::shared_or_cloned_model(km, opts.shared_model, clock);
        let mut fresh_prop = propagation::Propagation::new(Arc::clone(&km_arc));
        clock.record(clock::CounterFamily::Scan, fresh_prop.setup_ops());
        let Some(mut fresh_trail) =
            verify::completion_stage::setup::trail_from_model_and_boxes(km, opts.local_boxes)?
        else {
            return Ok(finish_rounding_outcome(best, skeletons));
        };
        clock.record(
            clock::CounterFamily::Scan,
            verify::trail_setup_ops(km, opts.local_boxes),
        );

        let policy_init_cap = (lp_policy.node_work_cap.sub_ticks() / 8).max(1);
        let frame_init_cap = search_budget.map_or(policy_init_cap, |b| (b / 4).max(1));
        let init_prop_cap = clock::DetClock::work_units_to_sub_ticks(nnz_u64.saturating_mul(4))
            .max(clock::DetClock::work_units_to_sub_ticks(128))
            .min(policy_init_cap)
            .min(frame_init_cap)
            .max(1);
        let ok = {
            let mut pframe = clock.push_frame_sub_ticks(init_prop_cap.max(1));
            let out =
                fresh_prop.propagate(&mut fresh_trail, st, level_id, None, pframe.clock_mut());
            let _ = pframe.finish();
            match out {
                propagation::PropagateOutcome::Consistent { .. } => true,
                propagation::PropagateOutcome::BudgetExpired { .. } => {
                    let Some(fresh) = verify::completion_stage::setup::trail_from_model_and_boxes(
                        km,
                        opts.local_boxes,
                    )?
                    else {
                        return Ok(finish_rounding_outcome(best, skeletons));
                    };
                    clock.record(
                        clock::CounterFamily::Scan,
                        verify::trail_setup_ops(km, opts.local_boxes),
                    );
                    fresh_trail = fresh;
                    fresh_prop.sync_root_boxes_idle(&fresh_trail);
                    fresh_prop.record_pending_work(clock);
                    false
                }
                propagation::PropagateOutcome::Conflict { .. } => {
                    return Ok(finish_rounding_outcome(best, skeletons));
                }
                propagation::PropagateOutcome::Invariant(err) => return Err(err.into()),
            }
        };
        (fresh_prop, fresh_trail, ok)
    };

    // Order integer columns least-fractional first with stronger lock-imbalance tie-break.
    let mut order: Vec<(u64, usize)> = km
        .columns()
        .iter()
        .enumerate()
        .filter(|(_, s)| s.integrality == problem::column::Integrality::Integer)
        .map(|(col, spec)| {
            let rx = relaxed.get(col).copied().unwrap_or(0.0);
            let frac = if rx.is_finite() {
                (rx - rx.round()).abs()
            } else {
                0.5
            };
            let frac_q =
                ((frac.clamp(0.0, 1.0) * 1_000_000.0).round() as u64).min(u64::from(u32::MAX));
            let locks = st.locks.get(spec.id);
            let lock_diff = locks.up.abs_diff(locks.down);
            let key = (frac_q << 32) | u64::from(u32::MAX - lock_diff);
            (key, col)
        })
        .collect();
    order.sort_unstable();
    // One op per column filtered and keyed, plus `len * ceil(log2 len)` sort comparisons.
    let order_len = u64::try_from(order.len()).unwrap_or(u64::MAX);
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols).unwrap_or(u64::MAX).saturating_add(
            order_len.saturating_mul(u64::from(usize::BITS - order.len().leading_zeros())),
        ),
    );

    let policy_prop_cap = (lp_policy.node_work_cap.sub_ticks() / 3).max(1);
    let total_prop_budget_sub_ticks = rounding_prop_budget_sub_ticks(
        ncols,
        km.total_nnz(),
        search_budget,
        lp_policy.node_work_cap.sub_ticks(),
    )
    .min(policy_prop_cap);
    let mut total_prop_spent_sub_ticks = 0_u64;
    let root_prop_mark = prop.mark();

    for mode in 0..ROUNDING_MODES {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let search_rem = mixed_split.map(|(search_cap, _)| {
            search_cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start))
        });
        if search_rem == Some(0) {
            break;
        }
        let mut cur_trail = root_trail.clone();
        prop.rollback_to(root_prop_mark);
        prop.record_pending_work(clock);

        let mut vals = vec![0_i64; ncols];
        // Trail copy plus the dense value vector fill.
        clock.record(
            clock::CounterFamily::Scan,
            verify::completion_stage::setup::trail_clone_ops(&root_trail)
                .saturating_add(u64::try_from(ncols).unwrap_or(u64::MAX)),
        );
        let rem_prop_budget =
            total_prop_budget_sub_ticks.saturating_sub(total_prop_spent_sub_ticks);
        let mode_ctx = RoundingModeCtx {
            km,
            st,
            level_id,
            relaxed: &relaxed,
            obj_coeffs: &obj_coeffs,
            order: &order,
            mode,
            prop_budget_sub_ticks: rem_prop_budget,
            initial_prop_ok: initial_prop_ok && rem_prop_budget > 0,
        };
        let mut mode_frame = clock.push_frame_sub_ticks(search_rem.unwrap_or(u64::MAX / 4));
        let mode_clk = mode_frame.clock_mut();
        let before_mode_sub = mode_clk.view().spent_sub_ticks();
        let mode_ok = round_mode_columns(
            &mode_ctx,
            &mut cur_trail,
            &mut prop,
            &mut vals,
            cancel,
            mode_clk,
        )?;
        total_prop_spent_sub_ticks = total_prop_spent_sub_ticks.saturating_add(
            mode_clk
                .view()
                .spent_sub_ticks()
                .saturating_sub(before_mode_sub),
        );
        if !mode_ok {
            let mode_expired = mode_frame.is_expired();
            let _ = mode_frame.finish();
            if mode_expired {
                break;
            }
            continue;
        }

        // Apply coordinate interval sweep repair within a bounded sub-frame so one mode cannot
        // exhaust the rounding budget and block LP completion or subsequent rounding strategies.
        let policy_sweep_cap = (lp_policy.node_work_cap.sub_ticks() / 6).max(1);
        let frame_sweep_cap = search_budget.map_or(policy_sweep_cap, |b| (b / 3).max(1));
        let sweep_cap_sub = clock::DetClock::work_units_to_sub_ticks(nnz_u64.saturating_mul(2))
            .max(clock::DetClock::work_units_to_sub_ticks(512))
            .min(policy_sweep_cap)
            .min(frame_sweep_cap)
            .max(1);
        let mut sweep_frame = mode_clk.push_frame_sub_ticks(sweep_cap_sub);
        let all_satisfied = if let Some(mut inc) =
            row_eval::IncrementalRows::from_model_widened_continuous(km, &vals, &mut sweep_frame)
        {
            if !inc.is_all_satisfied() {
                let _ = interval_sweep::sweep_in_place(
                    km,
                    cur_trail.boxes(),
                    &mut vals,
                    &mut inc,
                    &obj_coeffs,
                    2,
                    &mut sweep_frame,
                );
            }
            inc.is_all_satisfied()
        } else {
            false
        };
        let _ = sweep_frame.finish();
        let mode_search_expired = mode_frame.is_expired();
        let _ = mode_frame.finish();

        let can_emit = !clock.is_frame_expired()
            || opts.defer_completion
            || !verify::has_continuous_columns(km);
        if can_emit
            && !clock::CancelToken::any_cancelled(cancel)
            && (all_satisfied
                || (verify::has_continuous_columns(km)
                    && verify::pure_integer_rows_satisfied(km, &vals, clock)))
        {
            match verify::completion_stage::skeleton::complete_or_defer_i64(
                km, &vals, lp_policy, target, cancel, clock,
            )? {
                verify::completion_stage::RuleOutcome::Candidate(cand) => {
                    let better = best
                        .as_ref()
                        .is_none_or(|prev| cand.objective < prev.objective);
                    if better {
                        best = Some(cand);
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
        if mode_search_expired || clock.is_frame_expired() {
            break;
        }
    }

    Ok(finish_rounding_outcome(best, skeletons))
}

fn finish_rounding_outcome(
    best: Option<heur::PrimalCandidate>,
    skeletons: Vec<verify::PendingSkeleton>,
) -> verify::completion_stage::RuleOutcome {
    if let Some(cand) = best {
        verify::completion_stage::RuleOutcome::Candidate(cand)
    } else if !skeletons.is_empty() {
        verify::completion_stage::RuleOutcome::PendingSkeletons(skeletons)
    } else {
        verify::completion_stage::RuleOutcome::None
    }
}

struct RoundingModeCtx<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    level_id: problem::objective::LevelId,
    relaxed: &'a [f64],
    obj_coeffs: &'a [i64],
    order: &'a [(u64, usize)],
    mode: usize,
    prop_budget_sub_ticks: u64,
    initial_prop_ok: bool,
}

fn round_mode_columns(
    ctx: &RoundingModeCtx<'_>,
    cur_trail: &mut trail::Trail,
    prop: &mut propagation::Propagation,
    vals: &mut [i64],
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, invariant::Error> {
    let mut prop_spent_sub_ticks = 0_u64;
    let mut prop_active = ctx.initial_prop_ok;
    clock.record(
        clock::CounterFamily::Polish,
        u64::try_from(ctx.order.len().div_ceil(16).max(1)).unwrap_or(1),
    );
    for (order_idx, &(_, col)) in ctx.order.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(false);
        }
        if clock.is_frame_expired() {
            for &(_, rem_col) in ctx.order.get(order_idx..).unwrap_or(&[]) {
                let Some(spec) = ctx.km.columns().get(rem_col) else {
                    continue;
                };
                let cbox = cur_trail.box_of(spec.id).unwrap_or(trail::ColBox {
                    lower: spec.lower,
                    upper: spec.upper,
                    integrality: spec.integrality,
                });
                let rx = ctx.relaxed.get(rem_col).copied().unwrap_or(0.0);
                let obj_c = ctx.obj_coeffs.get(rem_col).copied().unwrap_or(0);
                let locks = ctx.st.locks.get(spec.id);
                if let Some(target) = vals.get_mut(rem_col) {
                    *target = pick_rounding_target(&cbox, rx, obj_c, locks, ctx.mode);
                }
            }
            return Ok(true);
        }

        let Some(spec) = ctx.km.columns().get(col) else {
            continue;
        };
        let Some(cbox) = cur_trail.box_of(spec.id) else {
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        let rx = ctx.relaxed.get(col).copied().unwrap_or(0.0);
        let obj_c = ctx.obj_coeffs.get(col).copied().unwrap_or(0);
        let locks = ctx.st.locks.get(spec.id);

        let primary = pick_rounding_target(&cbox, rx, obj_c, locks, ctx.mode);
        if lo == hi {
            if let Some(target) = vals.get_mut(col) {
                *target = primary;
            }
            continue;
        }
        if !prop_active || prop_spent_sub_ticks >= ctx.prop_budget_sub_ticks {
            if let Some(target) = vals.get_mut(col) {
                *target = primary;
            }
            continue;
        }

        let floor_val = verify::round_f64_in_box(cbox.lower, cbox.upper, rx.floor());
        let ceil_val = if rx.is_finite() {
            verify::round_f64_in_box(cbox.lower, cbox.upper, rx.ceil()).max(floor_val)
        } else {
            floor_val
        };
        let alt = if primary == floor_val {
            ceil_val
        } else {
            floor_val
        };
        let mut assigned = false;
        for (try_idx, &try_val) in [primary, alt].iter().enumerate() {
            if try_idx == 1 && alt == primary {
                continue;
            }
            if try_val < lo || try_val > hi {
                continue;
            }
            let mut scope = trail_scope::PropagationScope::new(cur_trail, prop);
            let ok_lo = try_val == lo
                || verify::push_decision_checked(
                    scope.trail_mut(),
                    trail::Literal {
                        column: spec.id,
                        side: domain::Side::Lower,
                        value: try_val,
                    },
                    &"rounding::push_decision::lower",
                )?;
            let ok_hi = ok_lo
                && (try_val == hi
                    || verify::push_decision_checked(
                        scope.trail_mut(),
                        trail::Literal {
                            column: spec.id,
                            side: domain::Side::Upper,
                            value: try_val,
                        },
                        &"rounding::push_decision::upper",
                    )?);

            if ok_hi {
                let rem_prop = ctx
                    .prop_budget_sub_ticks
                    .saturating_sub(prop_spent_sub_ticks);
                let mut pframe = clock.push_frame_sub_ticks(rem_prop.max(1));
                let (tr_ref, prop_ref) = scope.parts();
                let prop_out =
                    prop_ref.propagate(tr_ref, ctx.st, ctx.level_id, None, pframe.clock_mut());
                let step_prop_spent = pframe.finish();
                prop_spent_sub_ticks = prop_spent_sub_ticks.saturating_add(step_prop_spent);
                match prop_out {
                    propagation::PropagateOutcome::Consistent { .. } => {
                        scope.commit();
                        if let Some(target) = vals.get_mut(col) {
                            *target = try_val;
                        }
                        assigned = true;
                        break;
                    }
                    propagation::PropagateOutcome::Conflict { .. } => {
                        scope.rollback_and_record(clock);
                    }
                    propagation::PropagateOutcome::BudgetExpired { .. } => {
                        scope.rollback_and_record(clock);
                        prop_active = false;
                        break;
                    }
                    propagation::PropagateOutcome::Invariant(err) => {
                        scope.rollback();
                        return Err(err);
                    }
                }
            } else {
                scope.rollback_and_record(clock);
            }
        }
        if !assigned && let Some(target) = vals.get_mut(col) {
            *target = primary;
        }
    }

    Ok(true)
}

fn rounding_prop_budget_sub_ticks(
    ncols: usize,
    nnz: usize,
    stage_budget_sub_ticks: Option<u64>,
    node_work_cap_sub_ticks: u64,
) -> u64 {
    let col_wu = u64::try_from(ncols.max(1)).unwrap_or(1).saturating_mul(16);
    let nnz_wu = u64::try_from(nnz.max(1)).unwrap_or(1);
    let target_wu = col_wu.max(nnz_wu).max(4_096);
    let target_sub = clock::DetClock::work_units_to_sub_ticks(target_wu);
    let budget_cap = stage_budget_sub_ticks
        .unwrap_or(node_work_cap_sub_ticks)
        .saturating_div(4)
        .max(1);

    target_sub.min(budget_cap).max(1)
}

fn try_direct_integral_lp(
    km: &model::Model,
    relaxed: &[f64],
    local_boxes: Option<&[trail::ColBox]>,
    lp_policy: &policy::LpBridgePolicy,
    target: verify::completion_stage::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    let mut vals = Vec::with_capacity(km.num_cols());
    for (col, spec) in km.columns().iter().enumerate() {
        let rx = relaxed.get(col).copied().unwrap_or(0.0);
        if spec.integrality == problem::column::Integrality::Integer {
            let rounded = rx.round();
            if (rx - rounded).abs() > 1e-7 {
                return Ok(verify::completion_stage::RuleOutcome::None);
            }
            let (lo, hi) = local_boxes
                .and_then(|boxes| boxes.get(col))
                .map_or((spec.lower, spec.upper), |b| (b.lower, b.upper));
            vals.push(verify::round_f64_in_box(lo, hi, rx));
        } else {
            vals.push(0);
        }
    }

    verify::completion_stage::skeleton::complete_or_defer_i64(
        km, &vals, lp_policy, target, cancel, clock,
    )
}

fn pick_rounding_target(
    cbox: &trail::ColBox,
    relaxed_val: f64,
    obj_coeff: i64,
    locks: structure::LockCounts,
    mode: usize,
) -> i64 {
    let frac = relaxed_val - relaxed_val.floor();
    let near = verify::round_f64_in_box(cbox.lower, cbox.upper, relaxed_val);
    if frac.abs() <= 1e-7 || (1.0 - frac).abs() <= 1e-7 {
        return near;
    }

    let fl = verify::round_f64_in_box(cbox.lower, cbox.upper, relaxed_val.floor());
    let ce = verify::round_f64_in_box(cbox.lower, cbox.upper, relaxed_val.ceil());
    match mode {
        0 => {
            if locks.down == 0 && locks.up > 0 {
                fl
            } else if locks.up == 0 && locks.down > 0 {
                ce
            } else if (frac - 0.5).abs() <= 1e-6 {
                if locks.down < locks.up {
                    fl
                } else if locks.up < locks.down {
                    ce
                } else if obj_coeff > 0 {
                    fl
                } else {
                    ce
                }
            } else {
                near
            }
        }
        1 => {
            if locks.down < locks.up {
                fl
            } else if locks.up < locks.down {
                ce
            } else {
                near
            }
        }
        _ => {
            if obj_coeff > 0 {
                fl
            } else if obj_coeff < 0 {
                ce
            } else {
                near
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem, space};
    use milp_exact::number;
    use milp_model::kernel::model;
    use milp_model::policy;

    use crate as heur;

    fn run_rounding(
        km: &model::Model,
        st_opt: Option<&milp_model::kernel::structure::Structure>,
        relaxation: Option<&space::Relaxed>,
        lp_policy: &policy::LpBridgePolicy,
        stage: heur::ExecutionStage,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
        let opts = super::RoundingSuiteOpts {
            shared_model: None,
            root_prop: None,
            stage,
            local_boxes: None,
            frame_budget_sub_ticks: None,
            defer_completion: false,
            active_slot: 0,
        };
        match super::run_rounding_in_suite(km, st_opt, relaxation, lp_policy, opts, cancel, clock)?
        {
            crate::verify::completion_stage::RuleOutcome::Candidate(c) => Ok(Some(c)),
            crate::verify::completion_stage::RuleOutcome::PendingSkeletons(_)
            | crate::verify::completion_stage::RuleOutcome::None => Ok(None),
        }
    }

    #[test]
    fn rounding_recovers_feasible_knapsack_from_fractional_lp() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (x2, 4_i64)],
            problem::scalar::LinearRange::ge(5_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 4_i64), (x1, 5_i64), (x2, 6_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let rel = space::Relaxed::new(vec![0.4, 0.7, 0.55]);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let res = run_rounding(
            &km,
            None,
            Some(&rel),
            &policy::LpBridgePolicy::default(),
            heur::ExecutionStage::Root,
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn rounding_advances_past_mode_zero_to_find_feasible_solution() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("both");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, -1_i64), (x1, -1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        // Both values below 0.5 cause nearest rounding in mode 0 to yield (0, 0), so mode 1/2
        // directional lock/objective rounding + repair must still recover (1, 1).
        let rel = space::Relaxed::new(vec![0.49, 0.49]);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let res = run_rounding(
            &km,
            None,
            Some(&rel),
            &policy::LpBridgePolicy::default(),
            heur::ExecutionStage::Root,
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn rounding_completes_column_loop_on_prop_budget_expired_for_epigraph_model() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let big_cap = wu(2_000_000);
        assert_eq!(
            super::rounding_prop_budget_sub_ticks(10, 20, Some(big_cap), big_cap),
            wu(4_096)
        );
        assert_eq!(
            super::rounding_prop_budget_sub_ticks(1_000, 2_000, Some(big_cap), big_cap),
            wu(16_000)
        );
        assert_eq!(
            super::rounding_prop_budget_sub_ticks(10_000, 200_000, Some(big_cap), big_cap),
            wu(200_000)
        );
        assert_eq!(
            super::rounding_prop_budget_sub_ticks(10_000, 500_000, Some(big_cap), big_cap),
            wu(500_000)
        );
        assert_eq!(
            super::rounding_prop_budget_sub_ticks(10_000, 500_000, Some(wu(40_000)), big_cap),
            wu(10_000)
        );

        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let z = b.add_continuous(0_i64, 100_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_linear(
            [(x0, 3_i64), (x1, 4_i64), (x2, 5_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
        let km_arc = std::sync::Arc::new(km.clone());
        let mut prop = milp_model::kernel::propagation::Propagation::new(km_arc);
        let mut cur_trail = milp_model::kernel::trail::Trail::from_model(&km);
        let relaxed = [0.8_f64, 0.9_f64, 0.1_f64, 0.0_f64];
        let obj_coeffs = [0_i64, 0_i64, 0_i64, 1_i64];
        let order = [(0_u64, 0_usize), (1, 1), (2, 2)];
        let mut vals = vec![0_i64; 4];

        // Force BudgetExpired on the first propagated column (prop_budget_sub_ticks = 1),
        // and verify the column loop STILL assigns all remaining columns to their primary
        // rounded values (x0=1, x1=1, x2=0) and completes the epigraph continuous variable.
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let ctx = super::RoundingModeCtx {
            km: &km,
            st: &st,
            level_id: problem::objective::LevelId::new(0),
            relaxed: &relaxed,
            obj_coeffs: &obj_coeffs,
            order: &order,
            mode: 0,
            prop_budget_sub_ticks: 1,
            initial_prop_ok: true,
        };
        let completed = super::round_mode_columns(
            &ctx,
            &mut cur_trail,
            &mut prop,
            &mut vals,
            None,
            frame.clock_mut(),
        )
        .expect("round_mode_columns ok");
        assert!(completed);
        assert_eq!(vals.get(0..3), Some(&[1_i64, 1_i64, 0_i64][..]));

        let cand = crate::verify::complete_and_verify_i64(
            &km,
            &vals,
            &policy::LpBridgePolicy::default(),
            heur::CandidateSource::Rounding,
            Some(heur::RuleFamily::Rounding),
            None,
            frame.clock_mut(),
        )
        .expect("verify ok");
        let _ = frame.finish();
        assert!(cand.is_some());
    }

    #[test]
    fn tree_rounding_reserves_budget_for_continuous_lp_completion_inside_tight_frame() {
        let mut b = problem::builder::Builder::new();
        let mut xs = Vec::new();
        for _ in 0..32 {
            xs.push(b.add_binary().expect("x"));
        }
        let z = b.add_continuous(0_i64, 1_000_i64).expect("z");
        let cover_terms: Vec<(problem::column::Id, i64)> = xs.iter().map(|&x| (x, 1_i64)).collect();
        b.add_linear(
            cover_terms,
            problem::scalar::LinearRange::ge(8_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        let mut epi_terms: Vec<(problem::column::Id, i64)> =
            xs.iter().map(|&x| (x, 2_i64)).collect();
        epi_terms.push((z, -1_i64));
        b.add_linear(
            epi_terms,
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut rel_vals = vec![0.45_f64; 32];
        rel_vals.push(0.0);
        let rel = space::Relaxed::new(rel_vals);

        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
        // Tight 12-tick Tree-stage frame (`first_call_min_surplus`): rounding must stop
        // propagation early and still complete the epigraph continuous column.
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(12));
        let cand = run_rounding(
            &km,
            Some(&st),
            Some(&rel),
            &policy::LpBridgePolicy::default(),
            heur::ExecutionStage::Tree,
            None,
            frame.clock_mut(),
        )
        .expect("ok")
        .expect("recovered candidate inside 12-tick tree frame");
        let _ = frame.finish();
        assert!(cand.objective >= number::Rational::from(16_i64));
    }

    #[test]
    fn rounding_mode_zero_respects_locks_and_emits_deferred_skeleton() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_linear(
            [(x0, 1_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let cbox = milp_model::kernel::trail::ColBox {
            lower: milp_core::domain::Endpoint::Finite(0),
            upper: milp_core::domain::Endpoint::Finite(1),
            integrality: problem::column::Integrality::Integer,
        };
        // Only down-locked (`down=1, up=0`): mode 0 must round up to 1 even at 0.3.
        let picked = super::pick_rounding_target(
            &cbox,
            0.3,
            1,
            milp_model::kernel::structure::LockCounts { down: 1, up: 0 },
            0,
        );
        assert_eq!(picked, 1);

        let rel = space::Relaxed::new(vec![0.4, 0.4, 0.4]);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let budget = clock::DetClock::work_units_to_sub_ticks(8_192);
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let out = super::run_rounding_in_suite(
            &km,
            None,
            Some(&rel),
            &policy::LpBridgePolicy::default(),
            super::RoundingSuiteOpts {
                shared_model: None,
                root_prop: None,
                stage: heur::ExecutionStage::Root,
                local_boxes: None,
                frame_budget_sub_ticks: Some(budget),
                defer_completion: true,
                active_slot: 0,
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(matches!(
            out,
            crate::verify::completion_stage::RuleOutcome::PendingSkeletons(_)
        ));
    }

    #[test]
    fn rounding_conflict_falls_back_to_opposite_fractional_neighbor() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 10).expect("x");
        let y = b.add_integer(0, 10).expect("y");
        // x + y >= 10 with y <= 5 forces x >= 5; rounding x=4.3 -> 4 conflicts and must
        // fall back to ceil(4.3) = 5 rather than collapsing to lo = 0.
        b.add_linear(
            [(x, 1_i64), (y, 1_i64)],
            problem::scalar::LinearRange::ge(10_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("ge10");
        b.add_linear(
            [(y, 1_i64)],
            problem::scalar::LinearRange::le(5_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("y_le5");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x, 1_i64), (y, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let rel = space::Relaxed::new(vec![4.3, 4.9]);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let cand = run_rounding(
            &km,
            None,
            Some(&rel),
            &policy::LpBridgePolicy::default(),
            heur::ExecutionStage::Root,
            None,
            frame.clock_mut(),
        )
        .expect("ok")
        .expect("rounding must recover x=5, y=5");
        let _ = frame.finish();
        assert_eq!(
            cand.values.first().cloned(),
            Some(number::Rational::from(5_i64))
        );
        assert_eq!(
            cand.values.get(1).cloned(),
            Some(number::Rational::from(5_i64))
        );
    }

    #[test]
    fn round_mode_columns_flushes_pending_rollback_work_on_conflict() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        let z = b.add_binary().expect("z");
        let u = b.add_binary().expect("u");
        let v = b.add_binary().expect("v");
        // x = 0 forces y = 1, z = 1 (violates y + z <= 1).
        b.add_linear(
            [(x, 1_i64), (y, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("xy");
        b.add_linear(
            [(x, 1_i64), (z, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("xz");
        b.add_linear(
            [(y, 1_i64), (z, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("yz");
        // x = 1 forces u = 0, v = 0 (violates u + v >= 1).
        b.add_linear(
            [(x, 1_i64), (u, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(3)),
        )
        .expect("xu");
        b.add_linear(
            [(x, 1_i64), (v, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(4)),
        )
        .expect("xv");
        b.add_linear(
            [(u, 1_i64), (v, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(5)),
        )
        .expect("uv");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
        let mut prop =
            milp_model::kernel::propagation::Propagation::new(std::sync::Arc::new(km.clone()));
        let mut cur_trail = milp_model::kernel::trail::Trail::from_model(&km);
        let _ = prop.propagate(
            &mut cur_trail,
            &st,
            problem::objective::LevelId::new(0),
            None,
            &mut clk,
        );
        for col in [x, y, z, u, v] {
            let cbox = cur_trail.box_of(col).expect("box");
            assert_eq!(cbox.lower, milp_core::domain::Endpoint::Finite(0));
            assert_eq!(cbox.upper, milp_core::domain::Endpoint::Finite(1));
        }
        let relaxed = [0.2_f64, 0.5_f64, 0.5_f64, 0.5_f64, 0.5_f64];
        let obj_coeffs = [1_i64, 0_i64, 0_i64, 0_i64, 0_i64];
        let order = [(0_u64, 0_usize)];
        let mut vals = vec![0_i64; 5];

        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(10_000));
        let prop_before = frame
            .clock_mut()
            .family_count(clock::CounterFamily::Propagation);
        let ctx = super::RoundingModeCtx {
            km: &km,
            st: &st,
            level_id: problem::objective::LevelId::new(0),
            relaxed: &relaxed,
            obj_coeffs: &obj_coeffs,
            order: &order,
            mode: 0,
            prop_budget_sub_ticks: clock::DetClock::work_units_to_sub_ticks(100_000),
            initial_prop_ok: true,
        };
        let completed = super::round_mode_columns(
            &ctx,
            &mut cur_trail,
            &mut prop,
            &mut vals,
            None,
            frame.clock_mut(),
        )
        .expect("round_mode_columns ok");
        assert!(completed);

        let prop_after = frame
            .clock_mut()
            .family_count(clock::CounterFamily::Propagation);
        assert!(
            prop_after > prop_before,
            "expected propagation conflict trials to run (before={prop_before}, after={prop_after})"
        );
        for col in [x, y, z, u, v] {
            let cbox = cur_trail.box_of(col).expect("rolled back box");
            assert_eq!(cbox.lower, milp_core::domain::Endpoint::Finite(0));
            assert_eq!(cbox.upper, milp_core::domain::Endpoint::Finite(1));
        }
        let scan_after = frame.clock_mut().family_count(clock::CounterFamily::Scan);
        prop.record_pending_work(frame.clock_mut());
        assert_eq!(
            frame
                .clock_mut()
                .family_count(clock::CounterFamily::Propagation),
            prop_after,
            "conflict rollback must not leave uncharged propagation ops pending"
        );
        assert_eq!(
            frame.clock_mut().family_count(clock::CounterFamily::Scan),
            scan_after,
            "conflict rollback must not leave uncharged scan ops pending"
        );
        let _ = frame.finish();
    }

    #[test]
    fn rounding_flushes_sync_root_boxes_idle_after_initial_budget_expired() {
        let mut b = problem::builder::Builder::new();
        let n = 16_usize;
        let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
        let mut tag = 0_u32;
        let mut mk = || {
            let out = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag));
            tag = tag.saturating_add(1);
            out
        };
        if let Some(&first) = xs.first() {
            b.add_linear(
                [(first, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                mk(),
            )
            .expect("seed");
        }
        for pair in xs.windows(2) {
            if let [a, c] = *pair {
                b.add_linear(
                    [(a, -1_i64), (c, 1_i64)],
                    problem::scalar::LinearRange::ge(0_i64),
                    mk(),
                )
                .expect("chain");
            }
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            xs.iter().map(|&c| (c, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let km_arc = std::sync::Arc::new(km.clone());
        let mut setup_clk = clock::DetClock::new(
            clock::WorkerId::new(0),
            clock::FamilyWeights::unit_sub_ticks(),
        );
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut setup_clk);

        // Compute exact non-sync scan ops through order sorting before entering the mode loop.
        let ncols_u64 = u64::try_from(km.num_cols()).unwrap_or(u64::MAX);
        let obj_ops = crate::verify::objective_coeffs_ops(&km, 0).saturating_add(ncols_u64);
        let prop_setup_ops = milp_model::kernel::propagation::Propagation::setup_ops_for(&km);
        let trail_setup_ops = crate::verify::trail_setup_ops(&km, None);
        let order_len = u64::try_from(km.num_cols()).unwrap_or(u64::MAX);
        let order_sort_ops = ncols_u64.saturating_add(
            order_len.saturating_mul(u64::from(usize::BITS - km.num_cols().leading_zeros())),
        );
        let pre_sync_setup_scan = obj_ops
            .saturating_add(prop_setup_ops)
            .saturating_add(trail_setup_ops);
        let non_sync_scan = pre_sync_setup_scan
            .saturating_add(trail_setup_ops)
            .saturating_add(order_sort_ops);

        // Give enough frame budget to pass setup_fits_frame, expire initial prop.propagate,
        // and guarantee the outer clock frame is expired before mode 0 reaches line 230.
        let budget = pre_sync_setup_scan.saturating_add(4);
        let mut clk = clock::DetClock::new(
            clock::WorkerId::new(0),
            clock::FamilyWeights::unit_sub_ticks(),
        );
        let mut frame = clk.push_frame_sub_ticks(budget);
        let out = super::run_rounding_in_suite(
            &km,
            Some(&st),
            None,
            &policy::LpBridgePolicy::default(),
            super::RoundingSuiteOpts {
                shared_model: Some(&km_arc),
                root_prop: None,
                stage: heur::ExecutionStage::Root,
                local_boxes: None,
                frame_budget_sub_ticks: Some(budget),
                defer_completion: true,
                active_slot: 0,
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        assert!(frame.is_expired());
        let _ = frame.finish();
        assert!(matches!(
            out,
            crate::verify::completion_stage::RuleOutcome::None
        ));
        let scan_total = clk.family_count(clock::CounterFamily::Scan);
        let expected_min = non_sync_scan.saturating_add(ncols_u64);
        assert!(
            scan_total >= expected_min,
            "sync_root_boxes_idle scan ops were dropped before mode loop exit: scan_total={scan_total}, expected>={expected_min}"
        );
    }
}
