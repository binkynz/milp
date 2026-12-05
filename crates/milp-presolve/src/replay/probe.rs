use milp_core::model::{column, row};
use milp_core::{clock, domain};

use crate::clique;
use crate::clique::graph;
use crate::record;
use crate::scheduler;
use crate::working::{probe, row as working_row, strengthen};

pub(crate) fn live_row_slices<'a>(
    rows: &'a [working_row::Row],
) -> impl Iterator<Item = clique::RowSlice<'a>> {
    rows.iter()
        .enumerate()
        .filter(|&(_, r)| r.liveness() == working_row::Liveness::Live)
        .map(|(r_i, r)| clique::RowSlice {
            id: row::Id::new(u32::try_from(r_i).unwrap_or(u32::MAX)),
            terms: r.terms(),
            lower: r.lower(),
            upper: r.upper(),
            aside: r.guard() == working_row::Guard::Protected,
        })
}

pub(crate) fn verify_probed_tightened(
    rows: &[working_row::Row],
    by_column: &[Vec<(u32, i64)>],
    boxes: &mut [domain::Bounds],
    opens: &mut [working_row::Open],
    kinds: &[column::Integrality],
    (col_id, side, value, probe_id): (column::Id, domain::Side, i64, column::Id),
) -> bool {
    if !domain::Bounds::admits(i128::from(value)) {
        return false;
    }
    let Some(&cur) = boxes.get(col_id.slot()) else {
        return false;
    };
    let Some(&open) = opens.get(col_id.slot()) else {
        return false;
    };
    let strictly_narrower = match side {
        domain::Side::Lower => open.is_lower_open() || value > cur.lower(),
        domain::Side::Upper => open.is_upper_open() || value < cur.upper(),
    };
    if !strictly_narrower {
        return false;
    }
    let (next_lo, next_hi, next_o_lo, next_o_hi) = match side {
        domain::Side::Lower => (value, cur.upper(), false, open.is_upper_open()),
        domain::Side::Upper => (cur.lower(), value, open.is_lower_open(), false),
    };
    let Ok(next_bounds) = domain::Bounds::new(next_lo, next_hi) else {
        return false;
    };

    let mut work_clock =
        clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let mut dummy_sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
    let engine = probe::ProbeEngine::new(rows, by_column, boxes, opens, kinds);
    let Some(&probe_bounds) = boxes.get(probe_id.slot()) else {
        return false;
    };
    let Some(&probe_open) = opens.get(probe_id.slot()) else {
        return false;
    };
    if kinds.get(probe_id.slot()) != Some(&column::Integrality::Integer)
        || !probe_open.both_bounded()
        || probe_bounds.lower().checked_add(1) != Some(probe_bounds.upper())
    {
        return false;
    }
    for branch_val in [probe_bounds.lower(), probe_bounds.upper()] {
        let out = engine.probe_branch(probe_id.get(), branch_val, 1_024, &mut dummy_sched, None);
        let implied_ok = match out {
            probe::BranchOutcome::Infeasible { .. } => true,
            probe::BranchOutcome::Feasible { changes, .. } => changes.iter().any(|&(c, b, o)| {
                c == col_id.get()
                    && match side {
                        domain::Side::Lower => !o.is_lower_open() && b.lower() >= value,
                        domain::Side::Upper => !o.is_upper_open() && b.upper() <= value,
                    }
            }),
            probe::BranchOutcome::Interrupted => false,
        };
        if !implied_ok {
            return false;
        }
    }
    if let Some(slot) = boxes.get_mut(col_id.slot()) {
        *slot = next_bounds;
    }
    if let Some(slot) = opens.get_mut(col_id.slot()) {
        *slot = working_row::Open::new(next_o_lo, next_o_hi);
    }

    true
}

pub(crate) fn verify_probed_fix(
    rows: &[working_row::Row],
    by_column: &[Vec<(u32, i64)>],
    boxes: &[domain::Bounds],
    opens: &[working_row::Open],
    kinds: &[column::Integrality],
    col_id: column::Id,
    value: i64,
) -> bool {
    let idx = col_id.slot();
    if !strengthen::RowMath::is_unit_span_integer(idx, boxes, opens, kinds) {
        return false;
    }
    let Some(&bounds) = boxes.get(idx) else {
        return false;
    };
    let other_val = if value == bounds.lower() {
        bounds.upper()
    } else if value == bounds.upper() {
        bounds.lower()
    } else {
        return false;
    };
    let mut work_clock =
        clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let mut dummy_sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
    let engine = probe::ProbeEngine::new(rows, by_column, boxes, opens, kinds);
    if matches!(
        engine.probe_branch(col_id.get(), other_val, 1_024, &mut dummy_sched, None),
        probe::BranchOutcome::Infeasible { .. }
    ) {
        return true;
    }

    // Also allow SCC forced implied literal verification.
    let col_view = working_row::ColumnView::new(boxes, opens, kinds);
    let Some(cliques) =
        clique::CliqueTable::extract(live_row_slices(rows), col_view, 16_384, None, None)
    else {
        return false;
    };
    let mut impls = graph::ImplicationGraph::new(boxes.len());
    impls.populate_from(live_row_slices(rows), &cliques, col_view, None, None);
    let Some(scc) = impls.analyze(|_| true, None) else {
        return false;
    };
    let expected_pol = if value == bounds.upper() {
        clique::Polarity::Positive
    } else {
        clique::Polarity::Negated
    };

    scc.forced
        .iter()
        .any(|&(c, pol)| c == col_id.get() && pol == expected_pol)
}

pub(crate) fn verify_probed_substituted(
    rows: &[working_row::Row],
    boxes: &[domain::Bounds],
    opens: &[working_row::Open],
    kinds: &[column::Integrality],
    col_id: column::Id,
    target_id: column::Id,
    relation: record::Relation,
) -> bool {
    let col_view = working_row::ColumnView::new(boxes, opens, kinds);
    let Some(cliques) =
        clique::CliqueTable::extract(live_row_slices(rows), col_view, 16_384, None, None)
    else {
        return false;
    };
    let mut impls = graph::ImplicationGraph::new(boxes.len());
    impls.populate_from(live_row_slices(rows), &cliques, col_view, None, None);
    let Some(scc) = impls.analyze(|_| true, None) else {
        return false;
    };
    let expected_pol = match relation {
        record::Relation::Direct => clique::Polarity::Positive,
        record::Relation::Complemented => clique::Polarity::Negated,
    };

    scc.equivalences.iter().any(|&(c, rep, pol)| {
        (c == col_id.get() && rep == target_id.get() && pol == expected_pol)
            || (c == target_id.get() && rep == col_id.get() && pol == expected_pol)
    })
}
