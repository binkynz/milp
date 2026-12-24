//! Isolated confirmation probes run on cloned replay workspaces.

use milp_core::{clock, space};

use crate::{clique, math, record, reduce, working};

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

/// Whether live row `row` alone admits no point: its activity range misses its sides, or its
/// integer coefficients share a divisor no value between its sides has.
pub(super) fn row_directly_infeasible(ws: &working::Working, row: record::RowRef) -> bool {
    let row_idx = match row {
        record::RowRef::Original(orig_id) => {
            ws.form.orig_row_map.get(orig_id.slot()).copied().flatten()
        }
        record::RowRef::Synthetic(syn_id) => {
            ws.form.synthetic_row_map.get(syn_id as usize).copied()
        }
    };
    let Some(r_idx) = row_idx else {
        return false;
    };
    let Some(rw) = ws.form.rows.get(r_idx) else {
        return false;
    };
    if !rw.live {
        return false;
    }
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

fn rerun_clique_passes(
    snap: &mut working::Working,
    witness: &record::Contradiction,
    max_runs: usize,
    clock: &mut clock::DetClock,
) -> bool {
    let matches_witness = |deduced: &record::Contradiction| match (witness, deduced) {
        (record::Contradiction::Row { row, .. }, record::Contradiction::Row { row: d_row, .. }) => {
            row == d_row
        }
        _ => witness == deduced,
    };
    for _ in 0..max_runs {
        let modified = match clique::run(snap, space::Acceptance::Every, None, clock) {
            Ok(mut analysis) => match clique::link_gubs(snap, &mut analysis, None, clock) {
                Ok(()) => analysis.modified,
                Err(deduced) => return matches_witness(&deduced),
            },
            Err(deduced) => return matches_witness(&deduced),
        };
        if !modified {
            break;
        }
    }
    false
}

/// Confirms `witness` by rerunning the clique passes from `entry`, the replayed state before
/// their first logged record.
///
/// A clique pass contradicts on cliques extracted when it started, but logs fixings and
/// equivalence rows before reaching the conflict. Those records change which cliques the final
/// state yields, so the conflict may only be reproducible from where the pass began. Every state
/// replayed from a prefix of the log is feasible whenever the original problem is, so a conflict
/// deduced from `entry` refutes it just as one deduced from the final state does.
pub(super) fn confirm_from_clique_pass_start(
    entry: &working::Working,
    witness: &record::Contradiction,
    max_runs: usize,
    clock: &mut clock::DetClock,
) -> bool {
    let mut snap = clone_working(entry);
    if rerun_clique_passes(&mut snap, witness, max_runs, clock) {
        return true;
    }
    let mut folded = clone_working(entry);
    fold_live_rows(&mut folded, clock) && rerun_clique_passes(&mut folded, witness, max_runs, clock)
}
