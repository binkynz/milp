//! Branch propagation kernel shared by [`super::SparseBranchEngine`] and
//! [`crate::cover::prober::SwitchProber`].
//!
//! Both probers drain the same column queue through the same implication, row, indicator, and
//! cardinality steps. A [`RowSchedule`] supplies what differs: where base row spans come from, and
//! whether a changed row propagates at once or after the current wave of columns.

use milp_core::{clock, domain, problem};
use milp_model::kernel;

use super::stamp;
use crate::{disjunctive_eval, math, pacer, working};

/// Reason a branch stopped before its propagation fixpoint.
pub(crate) enum BranchStop {
    /// A conflict proved the branch infeasible, with its witness constraint when one is known.
    Infeasible(Option<problem::constraint::Id>),
    /// The budget frame expired or a cancellation token fired.
    Interrupted,
}

/// Outcome of one propagation step.
pub(crate) type Step = Result<(), BranchStop>;

/// Read-only inputs of one branch propagation run.
#[derive(Clone, Copy)]
pub(crate) struct ProbeContext<'a> {
    pub(crate) ws: &'a working::Working,
    pub(crate) implications: &'a kernel::structure::ImplicationTable,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

impl ProbeContext<'_> {
    /// Stops the branch once the budget frame expires or a cancellation token fires.
    pub(crate) fn poll(&self, clock: &clock::DetClock) -> Step {
        if pacer::interrupted(self.cancel, clock) {
            return Err(BranchStop::Interrupted);
        }
        Ok(())
    }
}

/// Buffers reused across propagation steps to avoid per-row allocation.
#[derive(Default)]
pub(crate) struct StepBuffers {
    implied: Vec<(u32, domain::Side, i64)>,
    free_cols: Vec<u32>,
}

/// Mutable branch state every [`RowSchedule`] owns.
pub(crate) struct BranchParts<'a> {
    pub(crate) cols: &'a mut stamp::StampedColBounds,
    pub(crate) rows: &'a mut stamp::StampedRowSpans,
    pub(crate) buffers: &'a mut StepBuffers,
}

/// Row span source and row propagation order of a branch prober.
pub(crate) trait RowSchedule {
    /// Resets stamped branch state for a new branch.
    fn begin_branch(&mut self);

    /// Borrows the stamped column bounds, row spans, and scratch buffers.
    fn parts(&mut self) -> BranchParts<'_>;

    /// Returns the residual span of row `r_idx` in the current branch, or `None` when it is
    /// unavailable or overflowed.
    fn row_span(
        &mut self,
        ws: &working::Working,
        r_idx: usize,
        clock: &mut clock::DetClock,
    ) -> Option<math::Span>;

    /// Starts a wave covering every column queued so far.
    fn begin_wave(&mut self) {}

    /// Handles row `r_idx` after its span changed to the feasible `span`.
    fn row_changed(
        &mut self,
        ctx: ProbeContext<'_>,
        r_idx: usize,
        span: math::Span,
        clock: &mut clock::DetClock,
    ) -> Step;

    /// Finishes the current wave after all of its columns were flushed.
    fn end_wave(&mut self, _ctx: ProbeContext<'_>, _clock: &mut clock::DetClock) -> Step {
        Ok(())
    }
}

/// Probes the tentative assumption `col = val` to its propagation fixpoint across linear rows of
/// any length, native indicators, native cardinalities, and implication edges.
pub(crate) fn probe_branch<S: RowSchedule>(
    state: &mut S,
    ctx: ProbeContext<'_>,
    col: u32,
    val: i64,
    clock: &mut clock::DetClock,
) -> super::BranchOutcome {
    match run_branch(state, ctx, col, val, clock) {
        Ok(()) => super::BranchOutcome::Feasible {
            changes: branch_changes(state.parts().cols, ctx.ws),
        },
        Err(BranchStop::Infeasible(witness)) => super::BranchOutcome::Infeasible { witness },
        Err(BranchStop::Interrupted) => super::BranchOutcome::Interrupted,
    }
}

fn run_branch<S: RowSchedule>(
    state: &mut S,
    ctx: ProbeContext<'_>,
    col: u32,
    val: i64,
    clock: &mut clock::DetClock,
) -> Step {
    state.begin_branch();
    fix(state, ctx.ws, col, val, None)?;

    let mut head = 0_usize;
    loop {
        let wave_end = state.parts().cols.queue.len();
        if head >= wave_end {
            return Ok(());
        }
        state.begin_wave();
        while head < wave_end {
            let Some(&c_slot) = state.parts().cols.queue.get(head) else {
                break;
            };
            head = head.saturating_add(1);
            ctx.poll(clock)?;
            propagate_col(state, ctx, c_slot, clock)?;
        }
        state.end_wave(ctx, clock)?;
    }
}

/// Collects every finite column box tightened during the current branch.
fn branch_changes(
    cols: &stamp::StampedColBounds,
    ws: &working::Working,
) -> Vec<super::BranchChange> {
    cols.touched_cols
        .iter()
        .filter_map(|&slot| {
            let (lo, hi, false, false) = cols.cur_box(ws, slot)? else {
                return None;
            };
            Some(super::BranchChange {
                col: slot,
                lower: lo,
                upper: hi,
            })
        })
        .collect()
}

/// Tightens one side of `col`, reporting `witness` when its domain empties.
fn tighten<S: RowSchedule>(
    state: &mut S,
    ws: &working::Working,
    (col, side, val): (u32, domain::Side, i64),
    witness: Option<problem::constraint::Id>,
) -> Step {
    match state.parts().cols.tighten_branch_col(ws, col, side, val) {
        Some(_) => Ok(()),
        None => Err(BranchStop::Infeasible(witness)),
    }
}

/// Fixes `col = val`, reporting `witness` when its domain empties.
fn fix<S: RowSchedule>(
    state: &mut S,
    ws: &working::Working,
    col: u32,
    val: i64,
    witness: Option<problem::constraint::Id>,
) -> Step {
    tighten(state, ws, (col, domain::Side::Lower, val), witness)?;
    tighten(state, ws, (col, domain::Side::Upper, val), witness)
}

/// Flushes the queued bounds of `c_slot` and propagates them through every incident structure.
fn propagate_col<S: RowSchedule>(
    state: &mut S,
    ctx: ProbeContext<'_>,
    c_slot: u32,
    clock: &mut clock::DetClock,
) -> Step {
    let Some((old_box, new_box)) = state.parts().cols.flush_col(ctx.ws, c_slot) else {
        return Ok(());
    };
    let (lo, hi, lo_open, hi_open) = new_box.as_tuple();
    let fixed = (!lo_open && !hi_open && lo == hi).then_some(lo);

    if let Some(value) = fixed {
        propagate_implications(state, ctx, c_slot, value, clock)?;
    }
    propagate_rows(state, ctx, c_slot, (old_box, new_box), clock)?;
    if let Some(value) = fixed {
        propagate_triggers(state, ctx, c_slot, value, clock)?;
    }
    propagate_payloads(state, ctx, c_slot, clock)?;
    propagate_cardinalities(state, ctx, c_slot, clock)
}

/// Follows the binary implication edges triggered by `c_slot = value`.
fn propagate_implications<S: RowSchedule>(
    state: &mut S,
    ctx: ProbeContext<'_>,
    c_slot: u32,
    value: i64,
    clock: &mut clock::DetClock,
) -> Step {
    for &edge_idx in ctx.implications.edges_of(problem::column::Id::new(c_slot)) {
        ctx.poll(clock)?;
        let Some(edge) = ctx.implications.edges().get(edge_idx) else {
            continue;
        };
        if edge.trigger.value == value {
            clock.record(clock::CounterFamily::Propagation, 1);
            let implied = &edge.implied;
            let bound = (implied.column.get(), implied.side, implied.value);
            tighten(state, ctx.ws, bound, edge.support)?;
        }
    }
    Ok(())
}

/// Applies the bound change of `c_slot` to the residual span of each incident linear row.
fn propagate_rows<S: RowSchedule>(
    state: &mut S,
    ctx: ProbeContext<'_>,
    c_slot: u32,
    (old_box, new_box): (stamp::TentativeBound, stamp::TentativeBound),
    clock: &mut clock::DetClock,
) -> Step {
    let Some(inc_rows) = ctx.ws.inc.row_inc.get(c_slot as usize) else {
        return Ok(());
    };
    for &r_idx in inc_rows {
        ctx.poll(clock)?;
        let Some(row) = ctx.ws.form.rows.get(r_idx).filter(|row| row.live) else {
            continue;
        };
        let Some(coeff) = row
            .terms
            .binary_search_by_key(&c_slot, |&(s, _)| s)
            .ok()
            .and_then(|pos| row.terms.get(pos))
            .map(|&(_, a)| a)
        else {
            continue;
        };
        let Some(mut span) = state.row_span(ctx.ws, r_idx, clock) else {
            continue;
        };
        match disjunctive_eval::apply_coeff_delta(
            &mut span,
            coeff,
            old_box.as_tuple(),
            new_box.as_tuple(),
        ) {
            disjunctive_eval::DeltaOutcome::Updated => {}
            disjunctive_eval::DeltaOutcome::Unchanged => continue,
            disjunctive_eval::DeltaOutcome::Overflow => {
                // Skip eager recomputation here because `boxes_view` includes queued, unflushed
                // overrides whose deltas would be applied a second time when popped later in
                // this branch.
                state.parts().rows.mark_overflowed(r_idx);
                continue;
            }
        }
        state.parts().rows.update(r_idx, span);
        clock.record(clock::CounterFamily::Propagation, 1);
        if span.is_infeasible(row.lower, row.upper) {
            return Err(BranchStop::Infeasible(row.orig_id));
        }
        state.row_changed(ctx, r_idx, span, clock)?;
    }
    Ok(())
}

/// Propagates native indicators whose literal `c_slot` was just fixed to `value`.
fn propagate_triggers<S: RowSchedule>(
    state: &mut S,
    ctx: ProbeContext<'_>,
    c_slot: u32,
    value: i64,
    clock: &mut clock::DetClock,
) -> Step {
    let Some(lit_inds) = ctx.ws.inc.ind_lit_inc.get(c_slot as usize) else {
        return Ok(());
    };
    for &i_idx in lit_inds {
        ctx.poll(clock)?;
        let Some(ind) = ctx.ws.form.indicators.get(i_idx).filter(|ind| ind.live) else {
            continue;
        };
        let active = ind.active_on.matches_i64(value);
        let relevant = if active {
            ind.mode.includes_if()
        } else {
            ind.mode.includes_only_if()
        };
        if !relevant {
            continue;
        }
        let cols = state.parts().cols;
        let Some(span) = cols.boxes_view(ctx.ws).compute_branch_span(&ind.terms) else {
            continue;
        };
        if active {
            clock.record(
                clock::CounterFamily::Propagation,
                pacer::scan_units(ind.terms.len()),
            );
            activate_indicator(state, ctx, ind, span, clock)?;
        } else if span.always_satisfied(ind.lower, ind.upper) {
            return Err(BranchStop::Infeasible(ind.orig_id));
        }
    }
    Ok(())
}

/// Propagates indicators whose payload contains `c_slot`: an impossible payload forces the
/// literal off, a satisfied one forces it on, and an active one propagates like a row.
fn propagate_payloads<S: RowSchedule>(
    state: &mut S,
    ctx: ProbeContext<'_>,
    c_slot: u32,
    clock: &mut clock::DetClock,
) -> Step {
    let Some(pay_inds) = ctx.ws.inc.ind_pay_inc.get(c_slot as usize) else {
        return Ok(());
    };
    for &i_idx in pay_inds {
        ctx.poll(clock)?;
        let Some(ind) = ctx.ws.form.indicators.get(i_idx).filter(|ind| ind.live) else {
            continue;
        };
        let cols = state.parts().cols;
        let Some(span) = cols.boxes_view(ctx.ws).compute_branch_span(&ind.terms) else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Propagation,
            pacer::scan_units(ind.terms.len()),
        );
        if span.is_infeasible(ind.lower, ind.upper) && ind.mode.includes_if() {
            let off = ind.active_on.other().value();
            fix(state, ctx.ws, ind.literal, off, ind.orig_id)?;
        } else if span.always_satisfied(ind.lower, ind.upper) && ind.mode.includes_only_if() {
            let on = ind.active_on.value();
            fix(state, ctx.ws, ind.literal, on, ind.orig_id)?;
        } else if let Some((lit_lo, lit_hi, false, false)) =
            state.parts().cols.cur_box(ctx.ws, ind.literal)
            && lit_lo == lit_hi
            && ind.active_on.matches_i64(lit_lo)
            && ind.mode.includes_if()
        {
            activate_indicator(state, ctx, ind, span, clock)?;
        }
    }
    Ok(())
}

/// Propagates the payload of an active indicator and checks it against rows sharing a column.
fn activate_indicator<S: RowSchedule>(
    state: &mut S,
    ctx: ProbeContext<'_>,
    ind: &working::WorkingIndicator,
    span: math::Span,
    clock: &mut clock::DetClock,
) -> Step {
    let payload = disjunctive_eval::RowSpec {
        terms: &ind.terms,
        lower: ind.lower,
        upper: ind.upper,
    };
    let feasible = !span.is_infeasible(ind.lower, ind.upper)
        && queue_row_implied(state, ctx.ws, None, payload, span, clock)
        && disjunctive_eval::check_activated_indicator_against_rows(
            state.parts().cols.boxes_view(ctx.ws),
            payload,
            ctx.cancel,
            clock,
        );
    if feasible {
        Ok(())
    } else {
        Err(BranchStop::Infeasible(ind.orig_id))
    }
}

/// Propagates native cardinality constraints (`AtMost`, `AtLeast`, `Equal`) containing `c_slot`.
fn propagate_cardinalities<S: RowSchedule>(
    state: &mut S,
    ctx: ProbeContext<'_>,
    c_slot: u32,
    clock: &mut clock::DetClock,
) -> Step {
    let Some(cards) = ctx.ws.inc.card_inc.get(c_slot as usize) else {
        return Ok(());
    };
    for &k_idx in cards {
        ctx.poll(clock)?;
        let Some(card) = ctx.ws.form.cardinalities.get(k_idx).filter(|c| c.live) else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Propagation,
            pacer::scan_units(card.columns.len()),
        );
        let mut free_cols = std::mem::take(&mut state.parts().buffers.free_cols);
        let step = propagate_cardinality(state, ctx.ws, card, &mut free_cols);
        state.parts().buffers.free_cols = free_cols;
        step?;
    }
    Ok(())
}

fn propagate_cardinality<S: RowSchedule>(
    state: &mut S,
    ws: &working::Working,
    card: &working::WorkingCardinality,
    free_cols: &mut Vec<u32>,
) -> Step {
    free_cols.clear();
    let mut ones = 0_u32;
    for &member in &card.columns {
        match state.parts().cols.cur_box(ws, member) {
            Some((1, 1, false, false)) => ones = ones.saturating_add(1),
            Some((0, 1, false, false)) => free_cols.push(member),
            _ => {}
        }
    }
    let reachable = ones.saturating_add(u32::try_from(free_cols.len()).unwrap_or(u32::MAX));
    let (capped, floored) = match card.sense {
        problem::constraint::CardinalitySense::AtMost => (true, false),
        problem::constraint::CardinalitySense::AtLeast => (false, true),
        problem::constraint::CardinalitySense::Equal => (true, true),
    };
    if (capped && ones > card.rhs) || (floored && reachable < card.rhs) {
        return Err(BranchStop::Infeasible(card.orig_id));
    }
    let (side, val) = if capped && ones == card.rhs {
        (domain::Side::Upper, 0)
    } else if floored && reachable == card.rhs {
        (domain::Side::Lower, 1)
    } else {
        return Ok(());
    };
    for &member in free_cols.iter() {
        tighten(state, ws, (member, side, val), card.orig_id)?;
    }
    Ok(())
}

/// Queues bounds implied by `row`, skipping the term scan when the step bound kept for
/// `linear_row` shows that no term can tighten. Returns `false` when a column domain empties.
pub(crate) fn queue_row_implied<S: RowSchedule>(
    state: &mut S,
    ws: &working::Working,
    linear_row: Option<usize>,
    row: disjunctive_eval::RowSpec<'_>,
    span: math::Span,
    clock: &mut clock::DetClock,
) -> bool {
    let BranchParts {
        cols,
        rows,
        buffers,
    } = state.parts();
    if linear_row.is_some_and(|r| row.slack_covers(span, rows.max_step(r))) {
        return true;
    }
    let max_step = disjunctive_eval::collect_row_implied(
        cols.boxes_view(ws),
        row,
        span,
        &mut buffers.implied,
        clock,
    );
    if let Some(r) = linear_row {
        rows.set_max_step(r, max_step);
    }
    buffers
        .implied
        .iter()
        .all(|&(col, side, val)| cols.tighten_branch_col(ws, col, side, val).is_some())
}

impl RowSchedule for super::SparseBranchEngine {
    fn begin_branch(&mut self) {
        Self::begin_branch(self);
    }

    fn parts(&mut self) -> BranchParts<'_> {
        BranchParts {
            cols: &mut self.cols,
            rows: &mut self.rows,
            buffers: &mut self.buffers,
        }
    }

    fn row_span(
        &mut self,
        _ws: &working::Working,
        r_idx: usize,
        _clock: &mut clock::DetClock,
    ) -> Option<math::Span> {
        self.ensure_row_span(r_idx)
    }

    /// Propagates the row at once, so its implied bounds join the current queue in FIFO order.
    fn row_changed(
        &mut self,
        ctx: ProbeContext<'_>,
        r_idx: usize,
        span: math::Span,
        clock: &mut clock::DetClock,
    ) -> Step {
        let Some(row) = ctx.ws.form.rows.get(r_idx) else {
            return Ok(());
        };
        let spec = disjunctive_eval::RowSpec {
            terms: &row.terms,
            lower: row.lower,
            upper: row.upper,
        };
        if queue_row_implied(self, ctx.ws, Some(r_idx), spec, span, clock) {
            Ok(())
        } else {
            Err(BranchStop::Infeasible(row.orig_id))
        }
    }
}

impl super::SparseBranchEngine {
    /// Probes tentative assumption `col = val` using `O(deg)` watched/residual propagation
    /// across linear rows (arbitrary length), native indicators, native cardinalities, and
    /// implication edges.
    pub fn probe_branch(
        &mut self,
        ws: &working::Working,
        implications: &kernel::structure::ImplicationTable,
        col: u32,
        val: i64,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> super::BranchOutcome {
        let ctx = ProbeContext {
            ws,
            implications,
            cancel,
        };
        probe_branch(self, ctx, col, val, clock)
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};
    use milp_model::kernel;

    use crate::{disjunctive, working};

    #[test]
    fn probe_branch_marks_row_overflowed_when_delta_and_recompute_overflow() {
        const COEFF: i64 = 9_000_000_000_000_000_000;
        const B: i64 = domain::BOUND_LIMIT;
        const N_FIXED: usize = 2_098;
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let y = b.add_binary().expect("y");
        let x1 = b
            .sided(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Finite(-B),
                    problem::column::Integrality::Continuous,
                )
                .expect("x1"),
            )
            .expect("add x1");
        let mut terms = Vec::with_capacity(N_FIXED + 2);
        terms.push((x1, 1_i64));
        for _ in 0..N_FIXED {
            let z = b.add_continuous(B, B).expect("z");
            terms.push((z, 1_i64));
        }
        let x0 = b.add_continuous(0, B).expect("x0");
        terms.push((x0, 1_i64));
        b.add_linear(
            terms,
            problem::scalar::LinearRange::le(i64::MAX),
            problem::constraint::Origin::Model(tag),
        )
        .expect("r0");
        b.add_linear(
            [(x0, 1_i64), (y, -1_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("r1");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(y, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        // Set large i64 coefficients so initial span fits while forcing x0 >= B overflows i128.
        if let Some(r0) = ws.form.rows.get_mut(0) {
            for (_, coeff) in &mut r0.terms {
                *coeff = COEFF;
            }
        }
        let y_slot = u32::try_from(y.slot()).expect("y_slot");
        if let Some(r1) = ws.form.rows.get_mut(1) {
            for (slot, coeff) in &mut r1.terms {
                if *slot == y_slot {
                    *coeff = -B;
                }
            }
        }

        let imp = kernel::structure::ImplicationTable::new();
        let mut eng = disjunctive::SparseBranchEngine::new(&ws, &mut clk);
        assert!(eng.base_row_spans.first().copied().flatten().is_some());

        let out = eng.probe_branch(&ws, &imp, y_slot, 1, None, &mut clk);
        assert!(matches!(out, disjunctive::BranchOutcome::Feasible { .. }));
        assert!(eng.rows.is_overflowed(0));
        assert!(eng.ensure_row_span(0).is_none());

        eng.begin_branch();
        assert!(!eng.rows.is_overflowed(0));
    }

    #[test]
    fn probe_branch_queued_override_overflow_avoids_false_infeasibility() {
        const COEFF: i64 = 9_000_000_000_000_000_000;
        const B: i64 = domain::BOUND_LIMIT;
        const N_FIXED: usize = 2_098;
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let y = b.add_binary().expect("y");
        let x0 = b.add_continuous(0, B).expect("x0");
        let x1 = b
            .sided(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Finite(-B),
                    problem::column::Integrality::Continuous,
                )
                .expect("x1"),
            )
            .expect("add x1");
        let x2 = b
            .sided(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Finite(0),
                    problem::column::Integrality::Continuous,
                )
                .expect("x2"),
            )
            .expect("add x2");
        let mut terms = Vec::with_capacity(N_FIXED + 3);
        terms.push((x0, 1_i64));
        terms.push((x1, 1_i64));
        terms.push((x2, 1_i64));
        for _ in 0..N_FIXED {
            let z = b.add_continuous(B, B).expect("z");
            terms.push((z, 1_i64));
        }
        b.add_linear(
            terms,
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("r0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(y, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let x2_slot = u32::try_from(x2.slot()).expect("x2_slot");
        if let Some(r0) = ws.form.rows.get_mut(0) {
            for (slot, coeff) in &mut r0.terms {
                if *slot != x2_slot {
                    *coeff = COEFF;
                }
            }
        }

        // Queue x0 (overflows apply_coeff_delta) before x1 (closes open lower bound)
        // while x2 remains open below so r0 stays feasible.
        let mut imp = kernel::structure::ImplicationTable::new();
        let validity = kernel::structure::global_validity();
        imp.insert(kernel::structure::ImplicationEdge {
            trigger: kernel::trail::Literal::lower(y, 1),
            implied: kernel::trail::Literal::lower(x0, B),
            support: None,
            validity,
        });
        imp.insert(kernel::structure::ImplicationEdge {
            trigger: kernel::trail::Literal::lower(y, 1),
            implied: kernel::trail::Literal::lower(x1, -B),
            support: None,
            validity,
        });

        let y_slot = u32::try_from(y.slot()).expect("y_slot");
        let mut eng = disjunctive::SparseBranchEngine::new(&ws, &mut clk);
        assert!(eng.base_row_spans.first().copied().flatten().is_some());

        let out = eng.probe_branch(&ws, &imp, y_slot, 1, None, &mut clk);
        assert!(matches!(out, disjunctive::BranchOutcome::Feasible { .. }));
        assert!(eng.rows.is_overflowed(0));
        assert!(eng.ensure_row_span(0).is_none());
    }
}
