//! Isolated confirmation probes run on cloned replay workspaces.

use milp_core::{clock, space};

use crate::{clique, component, cover, indicator, math, record, reduce, working};

pub(super) fn clone_working(ws: &working::Working) -> working::Working {
    working::Working {
        cols: ws.cols.clone(),
        inc: ws.inc.clone(),
        form: ws.form.clone(),
        xform: ws.xform.clone(),
        log: ws.log.clone(),
        dirty: ws.dirty.clone(),
        cliques: ws.cliques.clone(),
    }
}

/// Whether a live row named `row`, or the big-M shadow of indicator `row`, alone admits no point:
/// its activity range misses its sides, or its integer coefficients share a divisor no value
/// between its sides has.
pub(super) fn row_directly_infeasible(ws: &working::Working, row: record::RowRef) -> bool {
    ws.form
        .rows
        .iter()
        .enumerate()
        .any(|(r_idx, rw)| rw.live && ws.row_ref(r_idx) == Some(row) && admits_no_activity(ws, rw))
}

/// Whether some live row alone admits no point, which refutes every branch from `ws`.
pub(super) fn any_row_infeasible(ws: &working::Working) -> bool {
    ws.form
        .rows
        .iter()
        .any(|rw| rw.live && admits_no_activity(ws, rw))
}

/// Whether indicator `row`, whose trigger is fixed, alone admits no point.
pub(super) fn settled_indicator_infeasible(ws: &working::Working, row: record::RowRef) -> bool {
    let settled = ws.form.indicators.iter().enumerate().find_map(|(i, ind)| {
        (ind.live && ind.orig_id.map(record::RowRef::Original) == Some(row))
            .then(|| Some((i, ws.fixed_value(ind.literal)?)))
            .flatten()
    });
    let Some((i_idx, trigger)) = settled else {
        return false;
    };
    let mut snap = clone_working(ws);
    match indicator::apply_fixed_trigger_indicator(
        &mut snap,
        i_idx,
        trigger,
        working::RecordLog::Suppress,
    ) {
        Err(record::Contradiction::Row { row: named, .. }) => named == row,
        Err(_) => false,
        Ok(_) => row_directly_infeasible(&snap, row),
    }
}

fn admits_no_activity(ws: &working::Working, rw: &working::WorkingRow) -> bool {
    math::Span::over(&rw.terms, &ws.cols.boxes, &ws.cols.opens)
        .is_some_and(|span| span.is_infeasible(rw.lower, rw.upper))
        || matches!(
            math::RowMath::scale_row(
                &rw.terms,
                rw.lower,
                rw.upper,
                &ws.cols.boxes,
                &ws.cols.opens,
                &ws.cols.kinds,
            ),
            math::ScaleResult::Infeasible
        )
}

/// `blocks` without the constraints whose columns are all fixed.
pub(super) fn without_settled_constraints(
    ws: &working::Working,
    blocks: &component::Decomposition,
) -> component::Decomposition {
    let free = |slot: u32| ws.fixed_value(slot).is_none();
    let free_term = |terms: &[(u32, i64)]| terms.iter().any(|&(s, c)| c != 0 && free(s));
    let mut out = blocks.clone();
    for block in &mut out.components {
        block
            .rows
            .retain(|&r| ws.form.rows.get(r).is_some_and(|rw| free_term(&rw.terms)));
        block.indicators.retain(|&i| {
            ws.form
                .indicators
                .get(i)
                .is_some_and(|ind| free(ind.literal) || free_term(&ind.terms))
        });
        block.cardinalities.retain(|&k| {
            ws.form
                .cardinalities
                .get(k)
                .is_some_and(|card| card.columns.iter().any(|&s| free(s)))
        });
    }
    out
}

pub(super) fn has_unfolded_live_row(ws: &working::Working, clock: &mut clock::DetClock) -> bool {
    for rw in &ws.form.rows {
        if !rw.live {
            continue;
        }
        clock.record_scan(rw.terms.len().max(1));
        if rw
            .terms
            .iter()
            .any(|&(slot, coeff)| coeff == 0 || ws.fixed_value(slot).is_some())
        {
            return true;
        }
    }
    false
}

pub(super) fn fold_live_rows(ws: &mut working::Working, clock: &mut clock::DetClock) -> bool {
    let live_rows = ws.form.rows.len();
    let mut folded = false;
    for r_idx in 0..live_rows {
        let Some(terms_len) = ws
            .form
            .rows
            .get(r_idx)
            .filter(|rw| rw.live)
            .map(|rw| rw.terms.len())
        else {
            continue;
        };
        clock.record_scan(terms_len.max(1));
        if matches!(
            ws.fold_linear_row_in_place(r_idx),
            Some(working::BoundUpdate::Updated)
        ) {
            folded = true;
        }
    }
    folded
}

/// Clone of `ws` with fixed columns folded out of its live rows, when any row holds one.
pub(super) fn folded_clone(
    ws: &working::Working,
    clock: &mut clock::DetClock,
) -> Option<working::Working> {
    if !has_unfolded_live_row(ws, clock) {
        return None;
    }
    let mut snap = clone_working(ws);
    fold_live_rows(&mut snap, clock).then_some(snap)
}

pub(super) fn probe_fold_and_merge_row(
    ws: &working::Working,
    row: record::RowRef,
    clock: &mut clock::DetClock,
) -> bool {
    {
        let mut unfolded = clone_working(ws);
        if matches!(
            reduce::parallel_rows::merge_parallel_rows(&mut unfolded, None, clock),
            Err(record::Contradiction::Row { row: d_row, .. }) if d_row == row
        ) {
            return true;
        }
    }
    let mut snap = clone_working(ws);
    if !fold_live_rows(&mut snap, clock) {
        return false;
    }
    matches!(
        reduce::parallel_rows::merge_parallel_rows(&mut snap, None, clock),
        Err(record::Contradiction::Row { row: d_row, .. }) if d_row == row
    )
}

/// Confirms `witness` from `entry`, the replayed state in which the last clique pass started.
///
/// That pass, and implication closures after it, work on cliques and implications extracted from
/// `entry`, which the final state `ws` may no longer yield. Every state replayed from a prefix of
/// the log is feasible whenever the original problem is, so a conflict deduced from `entry` refutes
/// it just as one deduced from the final state does.
pub(super) fn confirm_from_clique_pass_start(
    entry: &working::Working,
    ws: &working::Working,
    witness: &record::Contradiction,
    clock: &mut clock::DetClock,
) -> bool {
    let matches_witness = |deduced: &record::Contradiction| match (witness, deduced) {
        (record::Contradiction::Row { row, .. }, record::Contradiction::Row { row: d_row, .. }) => {
            row == d_row
        }
        _ => witness == deduced,
    };
    let mut snap = clone_working(entry);
    let mut analysis = match clique::run(&mut snap, space::Acceptance::Every, None, clock) {
        Ok(analysis) => analysis,
        Err(deduced) => return matches_witness(&deduced),
    };
    // Presolve may have skipped this step, so another conflict here says nothing about `witness`.
    if clique::link_gubs(&mut snap, &mut analysis, None, clock)
        .is_err_and(|deduced| matches_witness(&deduced))
    {
        return true;
    }
    match *witness {
        record::Contradiction::ProbeBothInfeasible { column, .. } => {
            return super::both_branches_refuted(ws, &analysis.implications, column, clock);
        }
        record::Contradiction::DisjunctiveCover { row, budget_k, .. } => {
            return cover::refute::verify_disjunctive_cover(
                ws,
                &analysis.implications,
                row,
                budget_k,
                clock,
            );
        }
        _ => {}
    }
    let mut last = clone_working(ws);
    clique::settle_scc(
        &mut last,
        &mut analysis,
        space::Acceptance::Every,
        None,
        clock,
    )
    .is_err_and(|deduced| matches_witness(&deduced))
}
