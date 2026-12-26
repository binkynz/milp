//! Depth-bounded discrepancy propagation-fixing pass for shift-and-propagate.

use milp_core::{clock, invariant, problem, util};
use milp_model::kernel::{model, propagation, structure, trail, trail_scope};

use crate::verify;

pub(super) struct ShiftPropCtx<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) level_id: problem::objective::LevelId,
    pub(super) obj_coeffs: &'a [i64],
    pub(super) relaxed: &'a [f64],
    pub(super) confidence_order: bool,
}

struct ShiftBacktrackFrame {
    pos: usize,
    col_id: problem::column::Id,
    col_slot: usize,
    trail_mark: trail::TrailMark,
    prop_mark: propagation::Checkpoint,
    undo_len: usize,
    rem_start: usize,
}

#[derive(Default)]
pub(super) struct PropPassScratch {
    ordered: Vec<(u64, u128, usize)>,
    col_order: Vec<usize>,
    undo_log: Vec<(usize, i64)>,
    stack: Vec<ShiftBacktrackFrame>,
    candidates: Vec<i64>,
    rem_buf: Vec<i64>,
    deepest_vals: Vec<i64>,
}

/// Outcome of fixing one column to one value inside a fixing pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FixStep {
    /// The value holds (propagation reached a fixpoint, or paused with its queue kept for the
    /// next step).
    Holds,
    /// Propagation proved the value infeasible.
    Conflict,
    /// The start's slice is spent.
    Expired,
}

/// Mutable walk state shared by every fixing step of one pass.
struct FixWalk<'a, 'f> {
    work_vals: &'a mut Vec<i64>,
    frame: &'a mut clock::ClockFrame<'f>,
    scratch: &'a mut PropPassScratch,
}

fn apply_shift_val(
    work_vals: &mut [i64],
    undo_log: &mut Vec<(usize, i64)>,
    slot: usize,
    next: i64,
) {
    if let Some(cell) = work_vals.get_mut(slot)
        && *cell != next
    {
        undo_log.push((slot, *cell));
        *cell = next;
    }
}

fn rollback_shift_vals(work_vals: &mut [i64], undo_log: &mut Vec<(usize, i64)>, target_len: usize) {
    while undo_log.len() > target_len {
        if let Some((slot, old)) = undo_log.pop()
            && let Some(cell) = work_vals.get_mut(slot)
        {
            *cell = old;
        }
    }
}

/// Fixes `col_slot` to `val` and propagates to a fixpoint inside the start's slice. A
/// propagation pass that pauses without exhausting the slice keeps the decision and leaves
/// its queue for the next step; an exhausted slice ends the start.
fn try_fix_shift_col(
    ctx: &ShiftPropCtx<'_>,
    (col_id, col_slot, val): (problem::column::Id, usize, i64),
    cur_trail: &mut trail::Trail,
    prop: &mut propagation::Propagation,
    walk: &mut FixWalk<'_, '_>,
) -> Result<FixStep, invariant::Error> {
    let prev_entries = cur_trail.entries().len();
    let ok_lo = verify::push_decision_checked(
        cur_trail,
        trail::Literal::lower(col_id, val),
        &"shift::push_decision::lower",
    )?;
    let ok_hi = ok_lo
        && verify::propagate_literal_checked(
            cur_trail,
            trail::Literal::upper(col_id, val),
            trail::TrailReason::Decision,
            &"shift::propagate::upper",
        )?;
    if !ok_hi {
        return Ok(FixStep::Conflict);
    }
    apply_shift_val(walk.work_vals, &mut walk.scratch.undo_log, col_slot, val);
    let out = prop.propagate(
        cur_trail,
        ctx.st,
        ctx.level_id,
        None,
        walk.frame.clock_mut(),
    );
    Ok(match out {
        propagation::PropagateOutcome::Conflict { .. } => FixStep::Conflict,
        propagation::PropagateOutcome::BudgetExpired { .. } if walk.frame.is_expired() => {
            FixStep::Expired
        }
        propagation::PropagateOutcome::Consistent { .. }
        | propagation::PropagateOutcome::BudgetExpired { .. } => {
            for entry in cur_trail.entries().get(prev_entries..).unwrap_or(&[]) {
                let eslot = entry.column.slot();
                if let Some(nb) = cur_trail.box_of(entry.column)
                    && let Some(&cur_v) = walk.work_vals.get(eslot)
                {
                    let clamped = verify::clamp_i64_to_box(nb.lower, nb.upper, cur_v);
                    apply_shift_val(walk.work_vals, &mut walk.scratch.undo_log, eslot, clamped);
                }
            }
            FixStep::Holds
        }
        propagation::PropagateOutcome::Invariant(err) => return Err(err),
    })
}

/// Candidate values for `col` ordered by distance from the current value, then objective
/// change, then value.
fn shift_candidates(
    ctx: &ShiftPropCtx<'_>,
    col: usize,
    cbox: &trail::ColBox,
    cur: i64,
    out: &mut Vec<i64>,
) {
    let (lo, hi) = verify::box_bounds_i64(cbox);
    let lp_val = ctx.relaxed.get(col).copied().unwrap_or(cur as f64);
    out.clear();
    out.push(cur);
    if lp_val.is_finite() {
        out.push(verify::round_f64_in_box(
            cbox.lower,
            cbox.upper,
            lp_val.floor(),
        ));
        out.push(verify::round_f64_in_box(
            cbox.lower,
            cbox.upper,
            lp_val.ceil(),
        ));
    }
    out.push(lo);
    out.push(hi);
    let col_cost = i128::from(ctx.obj_coeffs.get(col).copied().unwrap_or(0));
    out.sort_by(|&a, &b| {
        let da = a.abs_diff(cur);
        let db = b.abs_diff(cur);
        let ca = col_cost.saturating_mul(i128::from(a) - i128::from(cur));
        let cb = col_cost.saturating_mul(i128::from(b) - i128::from(cur));
        da.cmp(&db)
            .then_with(|| ca.cmp(&cb))
            .then_with(|| a.cmp(&b))
    });
    out.dedup();
}

/// Column order of one fixing pass: LP fractionality first (least fractional first in
/// confidence order, most fractional first otherwise), then the smallest domain first
/// (Haralick and Elliott's first-fail principle), then column index.
fn fixing_order_into(
    ctx: &ShiftPropCtx<'_>,
    cur_trail: &trail::Trail,
    ordered: &mut Vec<(u64, u128, usize)>,
    out: &mut Vec<usize>,
    frame: &mut clock::ClockFrame<'_>,
) {
    ordered.clear();
    out.clear();
    for (c, spec) in ctx.km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        let Some(cbox) = cur_trail.box_of(spec.id) else {
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        if lo >= hi {
            continue;
        }
        let rx = ctx.relaxed.get(c).copied().unwrap_or(0.0);
        let frac = if rx.is_finite() {
            (rx - rx.round()).abs()
        } else {
            0.5
        };
        let frac_q = ((frac.clamp(0.0, 1.0) * 1_000_000.0).round() as u64).min(1_000_000);
        ordered.push((frac_q, u128::from(hi.abs_diff(lo)), c));
    }
    let sort_log = usize::BITS
        .saturating_sub(ordered.len().max(1).leading_zeros())
        .max(1) as usize;
    let ops = ctx
        .km
        .num_cols()
        .saturating_add(ordered.len().saturating_mul(sort_log).div_ceil(8))
        .max(1);
    frame.record(clock::CounterFamily::Scan, util::sat_u64(ops));
    let confidence = ctx.confidence_order;
    ordered.sort_unstable_by(|a, b| {
        let by_frac = if confidence {
            a.0.cmp(&b.0)
        } else {
            b.0.cmp(&a.0)
        };
        by_frac
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    out.extend(ordered.iter().map(|&(_, _, c)| c));
}

/// How one descent of a fixing pass ended.
enum Descent {
    /// Every integer column is fixed consistently.
    Complete,
    /// The slice is spent or the run was cancelled.
    Stopped,
    /// Every branch within the discrepancy depth hit a dead end; `deeper` reports whether a
    /// choice point with untried values lay below that depth.
    Exhausted { deeper: bool },
}

/// Fix-and-propagate with depth-bounded discrepancy search: descent `d` may revise only the
/// first `d` choice points and follows the value order below them, and `d` grows by one after
/// each exhausted descent until the start's slice is spent. Revising early decisions first
/// avoids the thrashing of unbounded chronological backtracking deep in the order. Walsh
/// (1997). Depth-bounded discrepancy search. IJCAI.
pub(super) fn run_prop_fixing_pass(
    ctx: &mut ShiftPropCtx<'_>,
    cur_trail: &mut trail::Trail,
    prop: &mut propagation::Propagation,
    work_vals: &mut Vec<i64>,
    scratch: &mut PropPassScratch,
    cancel: Option<&clock::CancelToken>,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<bool, invariant::Error> {
    fixing_order_into(
        ctx,
        cur_trail,
        &mut scratch.ordered,
        &mut scratch.col_order,
        frame,
    );
    if scratch.col_order.is_empty() {
        return Ok(true);
    }
    scratch.undo_log.clear();
    scratch.deepest_vals.clear();
    let mut walk = FixWalk {
        work_vals,
        frame,
        scratch,
    };
    let mut deepest_pos = 0_usize;
    let mut depth_limit = 0_usize;
    loop {
        // An error drops the scope, which returns trail and propagator to the pass's start.
        let mut scope = trail_scope::PropagationScope::new(cur_trail, prop);
        let descent = run_fixing_descent(
            ctx,
            depth_limit,
            scope.parts(),
            &mut walk,
            &mut deepest_pos,
            cancel,
        )?;
        match descent {
            Descent::Complete => {
                scope.commit();
                return Ok(true);
            }
            Descent::Stopped | Descent::Exhausted { deeper: false } => {
                scope.commit();
                break;
            }
            Descent::Exhausted { deeper: true } => {
                scope.rollback_and_record(walk.frame.clock_mut());
                rollback_shift_vals(walk.work_vals, &mut walk.scratch.undo_log, 0);
                depth_limit = depth_limit.saturating_add(1);
            }
        }
    }
    if deepest_pos > 0 && !walk.scratch.deepest_vals.is_empty() {
        walk.work_vals.clone_from(&walk.scratch.deepest_vals);
    }

    Ok(false)
}

fn attempt_fix_scoped(
    ctx: &ShiftPropCtx<'_>,
    decision: (problem::column::Id, usize, i64),
    (cur_trail, prop): (&mut trail::Trail, &mut propagation::Propagation),
    walk: &mut FixWalk<'_, '_>,
) -> Result<(FixStep, trail::TrailMark, propagation::Checkpoint, usize), invariant::Error> {
    let mut scope = trail_scope::PropagationScope::new(cur_trail, prop);
    let t_mark = scope.mark();
    let p_mark = scope.prop_mark();
    let undo_len = walk.scratch.undo_log.len();
    let (tr_ref, prop_ref) = scope.parts();
    let step = try_fix_shift_col(ctx, decision, tr_ref, prop_ref, walk)?;
    if step == FixStep::Holds {
        scope.commit();
    } else {
        scope.rollback_and_record(walk.frame.clock_mut());
        rollback_shift_vals(walk.work_vals, &mut walk.scratch.undo_log, undo_len);
    }
    Ok((step, t_mark, p_mark, undo_len))
}

/// How trying the values of one column ended.
enum ColumnEnd {
    /// A value holds; `untried` when others were left that the depth limit keeps from the stack.
    Fixed {
        untried: bool,
    },
    Refuted,
    Expired,
}

/// Fixes the column at order position `pos` to the first of [`PropPassScratch::candidates`] that
/// holds, stacking the rest while fewer than `depth_limit` columns are stacked.
fn fix_column(
    ctx: &ShiftPropCtx<'_>,
    (pos, col_id, col_slot): (usize, problem::column::Id, usize),
    depth_limit: usize,
    (cur_trail, prop): (&mut trail::Trail, &mut propagation::Propagation),
    walk: &mut FixWalk<'_, '_>,
) -> Result<ColumnEnd, invariant::Error> {
    let mut idx = 0_usize;
    while let Some(&val) = walk.scratch.candidates.get(idx) {
        idx = idx.saturating_add(1);
        let (step, trail_mark, prop_mark, undo_len) =
            attempt_fix_scoped(ctx, (col_id, col_slot, val), (cur_trail, prop), walk)?;
        match step {
            FixStep::Holds => {}
            FixStep::Conflict => continue,
            FixStep::Expired => return Ok(ColumnEnd::Expired),
        }
        let tail = walk.scratch.candidates.get(idx..).unwrap_or(&[]);
        let stacked = walk.scratch.stack.len() < depth_limit;
        if !tail.is_empty() && stacked {
            let rem_start = walk.scratch.rem_buf.len();
            walk.scratch.rem_buf.extend(tail.iter().rev());
            walk.scratch.stack.push(ShiftBacktrackFrame {
                pos,
                col_id,
                col_slot,
                trail_mark,
                prop_mark,
                undo_len,
                rem_start,
            });
        }
        return Ok(ColumnEnd::Fixed {
            untried: !tail.is_empty() && !stacked,
        });
    }

    Ok(ColumnEnd::Refuted)
}

/// Where a descent continues after a refuted column.
enum Resume {
    /// Order position after a stacked column that took another value.
    At(usize),
    Exhausted,
    Stopped,
}

/// Unwinds to the deepest stacked column with a value that still holds.
fn resume_from_stack(
    ctx: &ShiftPropCtx<'_>,
    (cur_trail, prop): (&mut trail::Trail, &mut propagation::Propagation),
    walk: &mut FixWalk<'_, '_>,
    cancel: Option<&clock::CancelToken>,
) -> Result<Resume, invariant::Error> {
    while let Some(top) = walk.scratch.stack.pop() {
        if walk.frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            return Ok(Resume::Stopped);
        }
        cur_trail.rollback_to(top.trail_mark);
        prop.rollback_to(top.prop_mark);
        prop.record_pending_work(walk.frame.clock_mut());
        rollback_shift_vals(walk.work_vals, &mut walk.scratch.undo_log, top.undo_len);
        while walk.scratch.rem_buf.len() > top.rem_start {
            let Some(next_val) = walk.scratch.rem_buf.pop() else {
                break;
            };
            let (step, t_mark, p_mark, undo_len) = attempt_fix_scoped(
                ctx,
                (top.col_id, top.col_slot, next_val),
                (cur_trail, prop),
                walk,
            )?;
            match step {
                FixStep::Holds => {}
                FixStep::Conflict => continue,
                FixStep::Expired => return Ok(Resume::Stopped),
            }
            if walk.scratch.rem_buf.len() > top.rem_start {
                walk.scratch.stack.push(ShiftBacktrackFrame {
                    trail_mark: t_mark,
                    prop_mark: p_mark,
                    undo_len,
                    ..top
                });
            }
            return Ok(Resume::At(top.pos.saturating_add(1)));
        }
    }

    Ok(Resume::Exhausted)
}
fn run_fixing_descent(
    ctx: &ShiftPropCtx<'_>,
    depth_limit: usize,
    (cur_trail, prop): (&mut trail::Trail, &mut propagation::Propagation),
    walk: &mut FixWalk<'_, '_>,
    deepest_pos: &mut usize,
    cancel: Option<&clock::CancelToken>,
) -> Result<Descent, invariant::Error> {
    walk.scratch.stack.clear();
    walk.scratch.rem_buf.clear();
    let mut deeper = false;
    let mut pos = 0_usize;
    while pos < walk.scratch.col_order.len() {
        if walk.frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            return Ok(Descent::Stopped);
        }
        let Some(&col) = walk.scratch.col_order.get(pos) else {
            break;
        };
        walk.frame.record(clock::CounterFamily::Scan, 1);
        let Some(spec) = ctx.km.columns().get(col) else {
            pos = pos.saturating_add(1);
            continue;
        };
        let Some(cbox) = cur_trail.box_of(spec.id) else {
            pos = pos.saturating_add(1);
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        if lo > hi {
            return Ok(Descent::Stopped);
        }
        if lo == hi {
            apply_shift_val(walk.work_vals, &mut walk.scratch.undo_log, col, lo);
            pos = pos.saturating_add(1);
            continue;
        }

        let cur = walk.work_vals.get(col).copied().unwrap_or(lo).clamp(lo, hi);
        shift_candidates(ctx, col, &cbox, cur, &mut walk.scratch.candidates);
        match fix_column(
            ctx,
            (pos, spec.id, col),
            depth_limit,
            (cur_trail, prop),
            walk,
        )? {
            ColumnEnd::Fixed { untried } => {
                deeper |= untried;
                pos = pos.saturating_add(1);
                continue;
            }
            ColumnEnd::Refuted => {}
            ColumnEnd::Expired => return Ok(Descent::Stopped),
        }

        if pos > *deepest_pos {
            *deepest_pos = pos;
            walk.scratch.deepest_vals.clone_from(walk.work_vals);
            walk.frame.record(
                clock::CounterFamily::Scan,
                util::sat_u64(walk.scratch.deepest_vals.len().max(1)),
            );
        }
        match resume_from_stack(ctx, (cur_trail, prop), walk, cancel)? {
            Resume::At(next_pos) => pos = next_pos,
            Resume::Exhausted => return Ok(Descent::Exhausted { deeper }),
            Resume::Stopped => return Ok(Descent::Stopped),
        }
    }

    Ok(Descent::Complete)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, problem};
    use milp_model::kernel::{model, propagation, structure, trail};

    #[test]
    fn fixing_pass_restores_trail_and_propagator_on_error() {
        // Columns `x0..x3`; the propagator's model adds `x4` and `x1 <= x4`, which the trail
        // lacks. `x0` is fixed first, so the error arrives with a committed decision below it.
        let build = |extra: bool| {
            let mut b = problem::builder::Builder::new();
            let cols: Vec<_> = (0..4).map(|_| b.add_binary().expect("binary")).collect();
            if extra {
                let x4 = b.add_binary().expect("x4");
                b.add_linear(
                    [(*cols.get(1).expect("x1"), 1_i64), (x4, -1_i64)],
                    problem::scalar::LinearRange::le(0_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                )
                .expect("row");
            }
            model::Model::from_problem(&b.build().expect("prob")).expect("km")
        };
        let km = build(false);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut cur_trail = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::new(build(true)));
        let before = (cur_trail.mark(), prop.mark());
        let mut frame = clk.push_frame_sub_ticks(1_000_000);
        let res = super::run_prop_fixing_pass(
            &mut super::ShiftPropCtx {
                km: &km,
                st: &st,
                level_id: problem::objective::LevelId::new(0),
                obj_coeffs: &[0; 4],
                relaxed: &[1.0; 4],
                confidence_order: true,
            },
            &mut cur_trail,
            &mut prop,
            &mut vec![1; 4],
            &mut super::PropPassScratch::default(),
            None,
            &mut frame,
        );
        let _ = frame.finish();

        assert!(res.is_err());
        assert_eq!((cur_trail.mark(), prop.mark()), before);
        assert!(cur_trail.entries().is_empty());
    }
}
