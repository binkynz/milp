//! Independent exact verification helpers for probed presolve reductions during replay.

use std::cmp::Reverse;

use milp_core::model::{column, row};
use milp_core::{clock, domain};

use crate::clique;
use crate::clique::graph;
use crate::record;
use crate::scheduler;
use crate::working::{probe, row as working_row, strengthen};

pub(super) const REPLAY_CLIQUE_CAP: usize = clique::MAX_CLIQUES;
const REPLAY_MAX_PROBE_COLUMNS: usize = 512;
const REPLAY_PROBE_STEP_CAP: u64 = 512;

/// Lazy, dirty-tracked incremental clique table reused across replay verification steps.
#[derive(Clone, Debug)]
pub(crate) struct ReplayCliqueIndex {
    table: Option<clique::CliqueTable>,
    dirty_bits: Vec<u64>,
    dirty_queue: Vec<u32>,
}

impl ReplayCliqueIndex {
    pub(crate) fn new(num_rows: usize) -> Self {
        Self {
            table: None,
            dirty_bits: vec![0; num_rows.div_ceil(64)],
            dirty_queue: Vec::new(),
        }
    }

    pub(crate) fn mark_row(&mut self, row_slot: u32) {
        if self.table.is_none() {
            return;
        }
        let Ok(idx) = usize::try_from(row_slot) else {
            return;
        };
        let word = idx / 64;
        let mask = 1_u64 << (idx % 64);
        if word >= self.dirty_bits.len() {
            self.dirty_bits.resize(word.saturating_add(1), 0);
        }
        if let Some(slot) = self.dirty_bits.get_mut(word)
            && (*slot & mask) == 0
        {
            *slot |= mask;
            self.dirty_queue.push(row_slot);
        }
    }

    pub(crate) fn mark_column(&mut self, col_slot: usize, by_column: &[Vec<(u32, i64)>]) {
        if self.table.is_none() {
            return;
        }
        let Some(inc) = by_column.get(col_slot) else {
            return;
        };
        for &(row_slot, coeff) in inc {
            if coeff != 0 {
                self.mark_row(row_slot);
            }
        }
    }

    fn take_dirty_sorted(&mut self) -> Vec<u32> {
        let mut dirty = std::mem::take(&mut self.dirty_queue);
        for &r in &dirty {
            if let Ok(idx) = usize::try_from(r)
                && let Some(slot) = self.dirty_bits.get_mut(idx / 64)
            {
                *slot &= !(1_u64 << (idx % 64));
            }
        }
        dirty.sort_unstable();

        dirty
    }

    pub(crate) fn get_or_update(
        &mut self,
        rows: &[working_row::Row],
        col_view: working_row::ColumnView<'_>,
    ) -> Option<&clique::CliqueTable> {
        if self.table.is_none() {
            self.table = clique::CliqueTable::extract(
                live_row_slices(rows),
                col_view,
                REPLAY_CLIQUE_CAP,
                None,
                None,
            );
            return self.table.as_ref();
        }
        if !self.dirty_queue.is_empty() {
            let dirty = self.take_dirty_sorted();
            let refreshed = self
                .table
                .as_mut()
                .is_some_and(|table| table.refresh_rows(&dirty, rows, col_view, REPLAY_CLIQUE_CAP));
            if !refreshed {
                self.table = clique::CliqueTable::extract(
                    live_row_slices(rows),
                    col_view,
                    REPLAY_CLIQUE_CAP,
                    None,
                    None,
                );
            }
        }

        self.table.as_ref()
    }
}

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
            placement: if r.guard() == working_row::Guard::Protected {
                clique::RowPlacement::Aside
            } else {
                clique::RowPlacement::Active
            },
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
        *slot = working_row::Open::new(
            working_row::SideFreedom::from_open(next_o_lo),
            working_row::SideFreedom::from_open(next_o_hi),
        );
    }

    true
}

pub(crate) fn verify_probed_fix(
    rows: &[working_row::Row],
    by_column: &[Vec<(u32, i64)>],
    boxes: &[domain::Bounds],
    opens: &[working_row::Open],
    kinds: &[column::Integrality],
    cliques_idx: &mut ReplayCliqueIndex,
    (col_id, value): (column::Id, i64),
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

    // Also allow SCC forced implied literal verification (including `Witness::Probing` edges).
    let col_view = working_row::ColumnView::new(boxes, opens, kinds);
    let Some(cliques) = cliques_idx.get_or_update(rows, col_view) else {
        return false;
    };
    let mut impls = graph::ImplicationGraph::new(boxes.len());
    impls.populate_from(live_row_slices(rows), cliques, col_view, None, None);
    add_probing_edges(rows, by_column, col_view, &mut impls);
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
    by_column: &[Vec<(u32, i64)>],
    col_view: working_row::ColumnView<'_>,
    cliques_idx: &mut ReplayCliqueIndex,
    (col_id, target_id, relation): (column::Id, column::Id, record::Relation),
) -> bool {
    let (boxes, opens, kinds) = (col_view.boxes, col_view.opens, col_view.kinds);
    if col_id == target_id {
        return false;
    }
    if !strengthen::RowMath::is_unit_span_integer(col_id.slot(), boxes, opens, kinds)
        || !strengthen::RowMath::is_unit_span_integer(target_id.slot(), boxes, opens, kinds)
    {
        return false;
    }
    let (Some(&cb), Some(&rb)) = (boxes.get(col_id.slot()), boxes.get(target_id.slot())) else {
        return false;
    };
    if cb.is_fixed() || rb.is_fixed() {
        return false;
    }

    // Direct propagation verification: setting `target` to lower/upper forces `col` accordingly.
    let mut work_clock =
        clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let engine = probe::ProbeEngine::new(rows, by_column, boxes, opens, kinds);
    let (exp_on_lo, exp_on_hi) = match relation {
        record::Relation::Direct => (cb.lower(), cb.upper()),
        record::Relation::Complemented => (cb.upper(), cb.lower()),
    };
    let mut implies = |target_val: i64, expected_col: i64| -> bool {
        let mut sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
        match engine.probe_branch(
            target_id.get(),
            target_val,
            REPLAY_PROBE_STEP_CAP,
            &mut sched,
            None,
        ) {
            probe::BranchOutcome::Infeasible { .. } => true,
            probe::BranchOutcome::Feasible { changes, .. } => changes.iter().any(|&(c, b, o)| {
                c == col_id.get() && o.both_bounded() && b.is_fixed() && b.lower() == expected_col
            }),
            probe::BranchOutcome::Interrupted => false,
        }
    };
    if implies(rb.lower(), exp_on_lo) && implies(rb.upper(), exp_on_hi) {
        return true;
    }

    let col_view = working_row::ColumnView::new(boxes, opens, kinds);
    let Some(cliques) = cliques_idx.get_or_update(rows, col_view) else {
        return false;
    };
    let mut impls = graph::ImplicationGraph::new(boxes.len());
    impls.populate_from(live_row_slices(rows), cliques, col_view, None, None);
    add_probing_edges(rows, by_column, col_view, &mut impls);
    let Some(scc) = impls.analyze(|_| true, None) else {
        return false;
    };
    let expected_pol = match relation {
        record::Relation::Direct => clique::Polarity::Positive,
        record::Relation::Complemented => clique::Polarity::Negated,
    };

    scc.equivalences.iter().any(|equiv| {
        equiv.polarity == expected_pol
            && ((equiv.column == col_id.get() && equiv.representative == target_id.get())
                || (equiv.column == target_id.get() && equiv.representative == col_id.get()))
    })
}

fn add_probing_edges(
    rows: &[working_row::Row],
    by_column: &[Vec<(u32, i64)>],
    col_view: working_row::ColumnView<'_>,
    impls: &mut graph::ImplicationGraph,
) {
    let mut candidates: Vec<(Reverse<usize>, u32)> = Vec::new();
    for (col_idx, inc) in by_column.iter().enumerate() {
        let Ok(col_slot) = u32::try_from(col_idx) else {
            break;
        };
        if !strengthen::RowMath::is_unit_span_integer(
            col_idx,
            col_view.boxes,
            col_view.opens,
            col_view.kinds,
        ) {
            continue;
        }
        let deg = inc
            .iter()
            .filter(|&&(r, a)| {
                a != 0
                    && usize::try_from(r)
                        .ok()
                        .and_then(|ri| rows.get(ri))
                        .is_some_and(|listed| listed.liveness() == working_row::Liveness::Live)
            })
            .count();
        if deg >= 2 {
            candidates.push((Reverse(deg), col_slot));
        }
    }
    candidates.sort_unstable();
    candidates.truncate(REPLAY_MAX_PROBE_COLUMNS);

    let mut work_clock =
        clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let mut sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
    let engine = probe::ProbeEngine::new(
        rows,
        by_column,
        col_view.boxes,
        col_view.opens,
        col_view.kinds,
    );

    for (_, col_slot) in candidates {
        let Ok(col_idx) = usize::try_from(col_slot) else {
            continue;
        };
        let Some(&bounds) = col_view.boxes.get(col_idx) else {
            continue;
        };
        for branch_val in [bounds.lower(), bounds.upper()] {
            let probe::BranchOutcome::Feasible { changes, .. } = engine.probe_branch(
                col_slot,
                branch_val,
                REPLAY_PROBE_STEP_CAP,
                &mut sched,
                None,
            ) else {
                continue;
            };
            let Some(from_pol) = clique::unit_polarity(col_view, col_slot, branch_val) else {
                continue;
            };
            let Some(from_lit) = clique::Literal::new(col_slot, from_pol) else {
                continue;
            };
            for (other_slot, new_b, new_o) in changes {
                if other_slot == col_slot {
                    continue;
                }
                let Ok(o_idx) = usize::try_from(other_slot) else {
                    continue;
                };
                if new_o.both_bounded()
                    && new_b.is_fixed()
                    && strengthen::RowMath::is_unit_span_integer(
                        o_idx,
                        col_view.boxes,
                        col_view.opens,
                        col_view.kinds,
                    )
                    && let Some(to_pol) = clique::unit_polarity(col_view, other_slot, new_b.lower())
                    && let Some(to_lit) = clique::Literal::new(other_slot, to_pol)
                {
                    impls.add_implication(from_lit, to_lit, graph::Witness::Probing);
                }
            }
        }
    }
    impls.normalize();
}
