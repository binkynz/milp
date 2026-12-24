//! Propagation-guided rounding and interval-sweep tail completion for dives.

use milp_core::{clock, invariant, problem, util};
use milp_model::kernel::{model, propagation, structure, trail, trail_scope};
use milp_model::policy;

use crate as heur;
use crate::{interval_sweep, row_eval, verify};

pub(super) struct TailCompleteInput<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) level_id: problem::objective::LevelId,
    pub(super) cur_trail: &'a trail::Trail,
    pub(super) prop: &'a mut propagation::Propagation,
    pub(super) primal: &'a [f64],
    pub(super) obj_i64: &'a [i64],
    pub(super) lp_policy: &'a policy::LpBridgePolicy,
    pub(super) target: verify::completion_stage::CompletionTarget,
    pub(super) sweep_cap: Option<u64>,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TailStepOutcome {
    Consistent,
    Conflict,
    BudgetExpired,
}

struct TailDecision {
    t_mark: trail::TrailMark,
    p_mark: propagation::Checkpoint,
    col: problem::column::Id,
    alt_val: i64,
    order_idx: usize,
}

struct TailPropCtx<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    level_id: problem::objective::LevelId,
    work_trail: &'a mut trail::Trail,
    prop: &'a mut propagation::Propagation,
}

fn try_fix_and_propagate_tail(
    ctx: &mut TailPropCtx<'_>,
    col_id: problem::column::Id,
    val: i64,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<TailStepOutcome, invariant::Error> {
    if !verify::push_decision_checked(
        ctx.work_trail,
        trail::Literal::lower(col_id, val),
        &"dive_tail::push_decision::lower",
    )? || !verify::propagate_literal_checked(
        ctx.work_trail,
        trail::Literal::upper(col_id, val),
        trail::TrailReason::Decision,
        &"dive_tail::propagate::upper",
    )? {
        return Ok(TailStepOutcome::Conflict);
    }

    Ok(
        match ctx.prop.propagate(
            ctx.work_trail,
            ctx.st,
            ctx.level_id,
            None,
            frame.clock_mut(),
        ) {
            propagation::PropagateOutcome::Consistent { .. } => TailStepOutcome::Consistent,
            propagation::PropagateOutcome::Conflict { .. } => TailStepOutcome::Conflict,
            propagation::PropagateOutcome::BudgetExpired { .. } => TailStepOutcome::BudgetExpired,
            propagation::PropagateOutcome::Invariant(err) => return Err(err),
        },
    )
}

/// Runs [`try_fix_and_propagate_tail`] in a scope that keeps its changes only when consistent, so
/// a conflict, an expired budget, or an error leaves trail and propagator as they were.
///
/// Also returns the marks captured before the attempt.
fn attempt_tail_fix(
    ctx: &mut TailPropCtx<'_>,
    col_id: problem::column::Id,
    val: i64,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<(TailStepOutcome, trail::TrailMark, propagation::Checkpoint), invariant::Error> {
    let mut scope = trail_scope::PropagationScope::new(ctx.work_trail, ctx.prop);
    let t_mark = scope.mark();
    let p_mark = scope.prop_mark();
    let (work_trail, prop) = scope.parts();
    let mut step_ctx = TailPropCtx {
        km: ctx.km,
        st: ctx.st,
        level_id: ctx.level_id,
        work_trail,
        prop,
    };
    let step = try_fix_and_propagate_tail(&mut step_ctx, col_id, val, frame)?;
    if step == TailStepOutcome::Consistent {
        scope.commit();
    }
    Ok((step, t_mark, p_mark))
}

fn backtrack_tail_decisions(
    ctx: &mut TailPropCtx<'_>,
    decisions: &mut Vec<TailDecision>,
    pframe: &mut clock::ClockFrame<'_>,
) -> Result<Option<usize>, invariant::Error> {
    while !pframe.is_expired() {
        let Some(prev) = decisions.pop() else {
            return Ok(None);
        };
        ctx.work_trail.rollback_to(prev.t_mark);
        ctx.prop.rollback_to(prev.p_mark);
        let (step, ..) = attempt_tail_fix(ctx, prev.col, prev.alt_val, pframe)?;
        match step {
            TailStepOutcome::Consistent => {
                return Ok(Some(prev.order_idx.saturating_add(1)));
            }
            TailStepOutcome::BudgetExpired => return Ok(None),
            TailStepOutcome::Conflict => {}
        }
    }

    Ok(None)
}

fn tail_propagated_round(
    ctx: &mut TailPropCtx<'_>,
    primal: &[f64],
    avail_sub_ticks: u64,
    cancel: Option<&clock::CancelToken>,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<(), invariant::Error> {
    let ncols = ctx.km.num_cols();
    let mut order: Vec<(f64, usize)> = Vec::new();
    for (c, spec) in ctx.km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        let Some(cbox) = ctx.work_trail.box_of(spec.id) else {
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        if lo >= hi {
            continue;
        }
        let rx = primal.get(c).copied().unwrap_or(0.0);
        let rounded = verify::round_f64_in_box(cbox.lower, cbox.upper, rx);
        let frac = if rx.is_finite() {
            (rx - (rounded as f64)).abs()
        } else {
            0.5
        };
        order.push((frac, c));
    }
    // One op per column inspected plus one per candidate pushed.
    frame.record(
        clock::CounterFamily::Scan,
        util::sat_u64(ncols.saturating_add(order.len()).max(1)),
    );
    if order.is_empty() {
        return Ok(());
    }
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    // Comparison sort: `len * ceil(log2 len)` comparisons.
    let order_len = util::sat_u64(order.len());
    frame.record(
        clock::CounterFamily::Scan,
        order_len.saturating_mul(u64::from(usize::BITS - order.len().leading_zeros())),
    );

    let nnz = u64::try_from(ctx.km.total_nnz().max(1)).unwrap_or(1);
    let max_sub = clock::DetClock::work_units_to_sub_ticks(262_144);
    let nnz_sub = clock::DetClock::work_units_to_sub_ticks((nnz / 2).clamp(1_024, 262_144));
    let rem_cap = (avail_sub_ticks / 4).min(max_sub).max(1);
    let prop_cap = nnz_sub.min(rem_cap).max(1);
    let mut pframe = frame.push_frame_sub_ticks(prop_cap);

    let mut decisions: Vec<TailDecision> = Vec::new();
    let mut idx = 0_usize;

    while idx < order.len() {
        if pframe.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let Some(&(_, c)) = order.get(idx) else {
            break;
        };
        let Some(spec) = ctx.km.columns().get(c) else {
            idx = idx.saturating_add(1);
            continue;
        };
        let Some(cbox) = ctx.work_trail.box_of(spec.id) else {
            idx = idx.saturating_add(1);
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        if lo > hi {
            if let Some(next_idx) = backtrack_tail_decisions(ctx, &mut decisions, &mut pframe)? {
                idx = next_idx;
                continue;
            }
            break;
        }
        if lo == hi {
            idx = idx.saturating_add(1);
            continue;
        }

        let rx = primal.get(c).copied().unwrap_or(0.0);
        let primary = verify::round_f64_in_box(cbox.lower, cbox.upper, rx).clamp(lo, hi);
        let alt_raw = if rx >= primary as f64 {
            primary.saturating_add(1)
        } else {
            primary.saturating_sub(1)
        }
        .clamp(lo, hi);
        let alt = if alt_raw == primary {
            if primary > lo {
                primary.saturating_sub(1)
            } else {
                primary.saturating_add(1)
            }
            .clamp(lo, hi)
        } else {
            alt_raw
        };

        let (step, t_mark, p_mark) = attempt_tail_fix(ctx, spec.id, primary, &mut pframe)?;
        match step {
            TailStepOutcome::Consistent => {
                if alt != primary {
                    decisions.push(TailDecision {
                        t_mark,
                        p_mark,
                        col: spec.id,
                        alt_val: alt,
                        order_idx: idx,
                    });
                }
                idx = idx.saturating_add(1);
            }
            TailStepOutcome::BudgetExpired => break,
            TailStepOutcome::Conflict => {
                if pframe.is_expired() {
                    break;
                }
                if alt != primary {
                    let (alt_step, ..) = attempt_tail_fix(ctx, spec.id, alt, &mut pframe)?;
                    match alt_step {
                        TailStepOutcome::Consistent => {
                            idx = idx.saturating_add(1);
                            continue;
                        }
                        TailStepOutcome::BudgetExpired => break,
                        TailStepOutcome::Conflict => {}
                    }
                }
                if let Some(next_idx) = backtrack_tail_decisions(ctx, &mut decisions, &mut pframe)?
                {
                    idx = next_idx;
                    continue;
                }
                break;
            }
        }
    }

    let _ = pframe.finish();
    Ok(())
}

fn round_values_from_trail(
    km: &model::Model,
    trail_state: &trail::Trail,
    primal: &[f64],
    clock: &mut clock::DetClock,
) -> Vec<i64> {
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(8).max(1)).unwrap_or(1),
    );
    km.columns()
        .iter()
        .enumerate()
        .map(|(c, spec)| {
            let cbox = trail_state.box_of(spec.id).unwrap_or(trail::ColBox {
                lower: spec.lower,
                upper: spec.upper,
                integrality: spec.integrality,
            });
            if let Some(fv) = cbox.fixed_value() {
                fv
            } else {
                let rx = primal.get(c).copied().unwrap_or(0.0);
                verify::round_f64_in_box(cbox.lower, cbox.upper, rx)
            }
        })
        .collect()
}

pub(super) fn tail_complete(
    inp: &mut TailCompleteInput<'_>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    // An expired frame must not start an LP; certifying a pure-integer point starts none.
    let needs_budget = verify::has_continuous_columns(inp.km) && !inp.target.defer_completion;
    let vals = if inp.sweep_cap != Some(0) {
        let mut frame = clock.push_frame_sub_ticks(inp.sweep_cap.unwrap_or(u64::MAX / 4));
        let mut work_trail = inp.cur_trail.clone();
        let mut scope = trail_scope::PropagationScope::new(&mut work_trail, inp.prop);
        let avail_sub_ticks = inp
            .sweep_cap
            .unwrap_or_else(|| inp.lp_policy.node_work_cap.sub_ticks());
        let (round_trail, round_prop) = scope.parts();
        tail_propagated_round(
            &mut TailPropCtx {
                km: inp.km,
                st: inp.st,
                level_id: inp.level_id,
                work_trail: round_trail,
                prop: round_prop,
            },
            inp.primal,
            avail_sub_ticks,
            inp.cancel,
            &mut frame,
        )?;
        let mut rounded =
            round_values_from_trail(inp.km, scope.trail(), inp.primal, frame.clock_mut());
        scope.rollback_and_record(frame.clock_mut());
        if !frame.is_expired()
            && let Some(mut inc) = row_eval::IncrementalRows::from_model_widened_continuous(
                inp.km, &rounded, &mut frame,
            )
            && !inc.is_all_satisfied()
        {
            let _ = interval_sweep::sweep_in_place(
                inp.km,
                inp.cur_trail.boxes(),
                &mut rounded,
                &mut inc,
                inp.obj_i64,
                2,
                &mut frame,
            );
        }
        let expired = frame.is_expired();
        let _ = frame.finish();
        if expired && inp.sweep_cap.is_none() && needs_budget {
            return Ok(verify::completion_stage::RuleOutcome::None);
        }
        rounded
    } else {
        round_values_from_trail(inp.km, inp.cur_trail, inp.primal, clock)
    };

    if clock.is_frame_expired() && needs_budget {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    verify::completion_stage::skeleton::complete_or_defer_i64(
        inp.km,
        &vals,
        inp.lp_policy,
        inp.target,
        inp.cancel,
        clock,
    )
}

pub(super) fn try_tail_on_unsolved(
    inp: &mut TailCompleteInput<'_>,
    clock: &mut clock::DetClock,
) -> Result<Option<verify::completion_stage::RuleOutcome>, heur::HeurError> {
    match tail_complete(inp, clock)? {
        verify::completion_stage::RuleOutcome::Candidate(cand) => {
            Ok(Some(verify::completion_stage::RuleOutcome::Candidate(cand)))
        }
        verify::completion_stage::RuleOutcome::PendingSkeletons(list) if !list.is_empty() => {
            Ok(Some(
                verify::completion_stage::RuleOutcome::PendingSkeletons(list),
            ))
        }
        verify::completion_stage::RuleOutcome::PendingSkeletons(_)
        | verify::completion_stage::RuleOutcome::None => Ok(None),
    }
}

pub(super) fn try_unsolved_step_tail(
    inp: &mut TailCompleteInput<'_>,
    lp_cost_hint_sub_ticks: Option<u64>,
    lp_cutoff: Option<i64>,
    cur_obj: f64,
    clock: &mut clock::DetClock,
) -> Result<Option<verify::completion_stage::RuleOutcome>, heur::HeurError> {
    if clock.is_frame_expired()
        || clock::CancelToken::any_cancelled(inp.cancel)
        || lp_cutoff.is_some_and(|cut| cur_obj > (cut as f64) + 1e-6)
    {
        return Ok(None);
    }

    let min_cap = clock::DetClock::work_units_to_sub_ticks(8_192);
    let max_cap = clock::DetClock::work_units_to_sub_ticks(262_144);
    let nnz_u64 = u64::try_from(inp.km.total_nnz().max(1)).unwrap_or(1);
    let nnz_cap = clock::DetClock::work_units_to_sub_ticks(nnz_u64.saturating_mul(8));
    let hint_cap = lp_cost_hint_sub_ticks.map_or(0, |h| h.saturating_mul(4));
    let tail_cap = nnz_cap.max(hint_cap).clamp(min_cap, max_cap);
    inp.sweep_cap = Some(tail_cap);

    try_tail_on_unsolved(inp, clock)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};
    use milp_model::kernel::{model, propagation, structure, trail};
    use milp_model::policy;

    use crate::verify;

    #[test]
    fn tail_complete_records_pending_rollback_work() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        b.add_linear(
            [(x0, 1_i64), (x1, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("r0");
        b.add_linear(
            [(x1, 1_i64), (x2, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("r1");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let cur_trail = trail::Trail::from_model(&km);
        let level_id = km
            .levels()
            .first()
            .map_or(problem::objective::LevelId::new(0), |l| l.id);
        let mut prop = propagation::Propagation::new(std::sync::Arc::new(km.clone()));
        let lp_policy = policy::LpBridgePolicy::default();
        let obj_i64 = vec![1_i64, 1_i64, 1_i64];
        let primal = vec![0.9_f64, 0.1_f64, 0.1_f64];
        let mut inp = super::TailCompleteInput {
            km: &km,
            st: &st,
            level_id,
            cur_trail: &cur_trail,
            prop: &mut prop,
            primal: &primal,
            obj_i64: &obj_i64,
            lp_policy: &lp_policy,
            target: verify::completion_stage::CompletionTarget {
                source: crate::CandidateSource::Diving,
                rule: Some(crate::RuleFamily::Dive(
                    milp_model::kernel::dive::DiveArm::Fractional,
                )),
                active_slot: 0,
                defer_completion: true,
                work_cap_override_sub_ticks: None,
            },
            sweep_cap: Some(1_000_000),
            cancel: None,
        };

        let mut frame = clk.push_frame_sub_ticks(1_000_000);
        let _ = super::tail_complete(&mut inp, frame.clock_mut()).expect("tail ok");
        let _ = frame.finish();

        // Any rollback work left unrecorded in `prop` would be charged here.
        let mut probe_clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        inp.prop.record_pending_work(&mut probe_clk);
        assert_eq!(probe_clk.spent_sub_ticks(), 0);
    }

    #[test]
    fn tail_certifies_rounded_pure_integer_point_on_expired_frame_but_starts_no_lp() {
        for mixed in [false, true] {
            let mut b = problem::builder::Builder::new();
            let x0 = b.add_binary().expect("x0");
            let x1 = b.add_binary().expect("x1");
            if mixed {
                b.add_continuous(0_i64, 4_i64).expect("z");
            }
            b.add_linear(
                [(x0, 1_i64), (x1, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("cover");
            let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut clk);
            let cur_trail = trail::Trail::from_model(&km);
            let mut prop = propagation::Propagation::new(std::sync::Arc::new(km.clone()));
            let primal = vec![0.9_f64; km.num_cols()];
            let obj_i64 = vec![0_i64; km.num_cols()];
            for sweep_cap in [None, Some(1_000_000)] {
                let mut inp = super::TailCompleteInput {
                    km: &km,
                    st: &st,
                    level_id: problem::objective::LevelId::new(0),
                    cur_trail: &cur_trail,
                    prop: &mut prop,
                    primal: &primal,
                    obj_i64: &obj_i64,
                    lp_policy: &policy::LpBridgePolicy::default(),
                    target: verify::completion_stage::CompletionTarget::new(
                        crate::CandidateSource::Diving,
                        None,
                        false,
                        0,
                    ),
                    sweep_cap,
                    cancel: None,
                };
                let mut frame = clk.push_frame_sub_ticks(1);
                frame.record(clock::CounterFamily::Scan, 1);
                assert!(frame.is_expired());
                let out = super::tail_complete(&mut inp, frame.clock_mut()).expect("tail ok");
                let _ = frame.finish();
                assert_eq!(
                    matches!(out, verify::completion_stage::RuleOutcome::Candidate(_)),
                    !mixed,
                    "mixed={mixed} sweep_cap={sweep_cap:?}: {out:?}"
                );
            }
            assert_eq!(clk.family_count(clock::CounterFamily::Engine), 0);
        }
    }

    #[test]
    fn try_fix_and_propagate_tail_propagates_invalid_column_error() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut work_trail = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(std::sync::Arc::new(km.clone()));
        let before = work_trail.entries().len();
        let mut ctx = super::TailPropCtx {
            km: &km,
            st: &st,
            level_id: problem::objective::LevelId::new(0),
            work_trail: &mut work_trail,
            prop: &mut prop,
        };
        let mut frame = clk.push_frame_sub_ticks(10_000);
        assert!(
            super::try_fix_and_propagate_tail(
                &mut ctx,
                problem::column::Id::new(99),
                1,
                &mut frame
            )
            .is_err()
        );
        let _ = frame.finish();
        assert_eq!(ctx.work_trail.entries().len(), before);
    }

    #[test]
    fn attempt_tail_fix_restores_trail_and_propagator_on_error() {
        let two_binaries = || {
            let mut b = problem::builder::Builder::new();
            let x0 = b.add_binary().expect("x0");
            let x1 = b.add_binary().expect("x1");
            (b, x0, x1)
        };
        let (b, x0, _) = two_binaries();
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        // The propagator also knows `x0 <= x2`, so fixing `x0` implies a bound on a column the
        // trail lacks: propagation fails after the decision is on the trail.
        let (mut wide, _, _) = two_binaries();
        let x2 = wide.add_binary().expect("x2");
        wide.add_linear(
            [(x0, 1_i64), (x2, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        let wide_km = model::Model::from_problem(&wide.build().expect("prob")).expect("km");

        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut work_trail = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(std::sync::Arc::new(wide_km));
        let before = (work_trail.mark(), prop.mark());
        let mut ctx = super::TailPropCtx {
            km: &km,
            st: &st,
            level_id: problem::objective::LevelId::new(0),
            work_trail: &mut work_trail,
            prop: &mut prop,
        };
        let mut frame = clk.push_frame_sub_ticks(1_000_000);
        assert!(super::attempt_tail_fix(&mut ctx, x0, 1, &mut frame).is_err());
        let _ = frame.finish();

        assert_eq!((work_trail.mark(), prop.mark()), before);
        assert!(work_trail.entries().is_empty());
        assert_eq!(
            work_trail.box_of(x0),
            trail::Trail::from_model(&km).box_of(x0)
        );
    }
}
