//! Contradiction witness verification helpers for reduction log replay.

mod probes;

use milp_core::{clock, domain, problem, space};
use milp_model::{kernel, policy};

use super::super::{
    clean, clique, component, cover, disjunctive, indicator, math, record, reduce, trivial, working,
};

/// Replayed state in which the last clique pass started.
pub(super) struct CliquePassStart {
    state: working::Working,
}

impl CliquePassStart {
    pub(super) fn capture(ws: &working::Working) -> Self {
        Self {
            state: probes::clone_working(ws),
        }
    }

    /// Confirms `c` by rerunning that pass, or by closing its implications over the final `ws`.
    pub(super) fn confirm(
        &self,
        ws: &working::Working,
        c: &record::Contradiction,
        clock: &mut clock::DetClock,
    ) -> bool {
        probes::confirm_from_clique_pass_start(&self.state, ws, c, clock)
    }
}

pub(super) fn confirm_contradiction(
    ws: &mut working::Working,
    orig_problem: &problem::Problem,
    c: &record::Contradiction,
    big_m_limit: Option<u64>,
    clock: &mut clock::DetClock,
) -> bool {
    // Run confirmation on an unframed clock preserving worker/weights so an expired outer
    // frame cannot silently turn a valid witness into a false rejection.
    let mut local_clock = clock::DetClock::new(clock.worker(), clock.weights());
    let confirmed = confirm_contradiction_inner(ws, orig_problem, c, big_m_limit, &mut local_clock);
    clock.charge_sub_ticks(local_clock.spent_sub_ticks());
    confirmed
}

/// Working row of original constraint `id`.
fn original_row(ws: &working::Working, id: problem::constraint::Id) -> Option<usize> {
    ws.form.orig_row_map.get(id.slot()).copied().flatten()
}
fn column_touches_constraint(
    ws: &working::Working,
    constraint: problem::constraint::Id,
    col_slot: usize,
) -> bool {
    if let Some(Some(r_idx)) = ws.form.orig_row_map.get(constraint.slot()).copied()
        && row_holds_column(ws, r_idx, col_slot)
    {
        return true;
    }
    if ws.form.indicators.iter().any(|ind| {
        ind.live
            && ind.orig_id == Some(constraint)
            && (ind.literal as usize == col_slot
                || ind
                    .terms
                    .iter()
                    .any(|&(s, c)| s as usize == col_slot && c != 0))
    }) {
        return true;
    }
    ws.form.cardinalities.iter().any(|card| {
        card.live
            && card.orig_id == Some(constraint)
            && card.columns.iter().any(|&s| s as usize == col_slot)
    })
}

fn row_holds_column(ws: &working::Working, r_idx: usize, col_idx: usize) -> bool {
    ws.form.rows.get(r_idx).is_some_and(|rw| {
        rw.live
            && rw
                .terms
                .iter()
                .any(|&(s, c)| s as usize == col_idx && c != 0)
    })
}

fn single_row_contradicts_column(ws: &working::Working, r_idx: usize, col_idx: usize) -> bool {
    let (Some(rw), Some(b), Some(o)) = (
        ws.form.rows.get(r_idx),
        ws.cols.boxes.get(col_idx),
        ws.cols.opens.get(col_idx),
    ) else {
        return false;
    };
    if !rw.live {
        return false;
    }
    let Some(span) = math::Span::over(&rw.terms, &ws.cols.boxes, &ws.cols.opens) else {
        return false;
    };
    if span.is_infeasible(rw.lower, rw.upper) {
        return true;
    }
    let mut unfixed_target = false;
    let mut other_unfixed = false;
    for &(slot, coeff) in &rw.terms {
        if coeff == 0 || ws.fixed_value(slot).is_some() {
            continue;
        }
        if slot as usize == col_idx {
            unfixed_target = true;
        } else {
            other_unfixed = true;
        }
    }
    if unfixed_target
        && !other_unfixed
        && matches!(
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
    {
        return true;
    }
    let mut implied = Vec::new();
    math::RowMath::collect_implied_bounds(
        &rw.terms,
        rw.lower,
        rw.upper,
        span,
        math::ColumnDomains {
            boxes: &ws.cols.boxes,
            opens: &ws.cols.opens,
            kinds: &ws.cols.kinds,
        },
        &mut implied,
    );
    let mut imp_lo = (!o.lower_open).then_some(b.lower());
    let mut imp_hi = (!o.upper_open).then_some(b.upper());
    for ib in implied {
        if ib.col as usize != col_idx {
            continue;
        }
        match ib.side {
            domain::Side::Lower => {
                imp_lo = Some(imp_lo.map_or(ib.value, |cur| cur.max(ib.value)));
            }
            domain::Side::Upper => {
                imp_hi = Some(imp_hi.map_or(ib.value, |cur| cur.min(ib.value)));
            }
        }
    }
    matches!((imp_lo, imp_hi), (Some(lo), Some(hi)) if lo > hi)
}

fn clean_pass(
    ws: &mut working::Working,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    clean::run(ws, space::Acceptance::Every, None, clock)
}

fn clique_pass(
    ws: &mut working::Working,
    clock: &mut clock::DetClock,
) -> Result<clique::CliqueAnalysis, record::Contradiction> {
    clique::run(ws, space::Acceptance::Every, None, clock)
}

/// Inputs of the passes that need more than the working copy.
struct Passes<'a> {
    orig_problem: &'a problem::Problem,
    big_m_limit: Option<u64>,
}

impl Passes<'_> {
    fn indicator(
        &self,
        ws: &mut working::Working,
        clock: &mut clock::DetClock,
    ) -> Result<bool, record::Contradiction> {
        indicator::run(
            ws,
            self.orig_problem,
            policy::IndicatorPresolveMode::SixPhase,
            self.big_m_limit,
            space::Acceptance::Every,
            None,
            clock,
        )
    }

    fn solve_blocks(
        &self,
        ws: &mut working::Working,
        blocks: &component::Decomposition,
        clock: &mut clock::DetClock,
    ) -> Result<record::ComponentReport, record::Contradiction> {
        trivial::solve_trivial_components(
            ws,
            self.orig_problem,
            blocks,
            space::Acceptance::Every,
            None,
            clock,
        )
    }

    /// Runs one round of the passes, with parallel row merging when `merge` is set, and returns
    /// whether it changed `ws`.
    fn round(
        &self,
        ws: &mut working::Working,
        merge: bool,
        clock: &mut clock::DetClock,
    ) -> Result<bool, record::Contradiction> {
        let mut changed = self.indicator(ws, clock)?;
        changed |= clean_pass(ws, clock)?;
        changed |= merge && reduce::parallel_rows::merge_parallel_rows(ws, None, clock)?;
        changed |= clique_pass(ws, clock)?.modified;
        Ok(changed)
    }
}

fn confirm_contradiction_inner(
    ws: &mut working::Working,
    orig_problem: &problem::Problem,
    c: &record::Contradiction,
    big_m_limit: Option<u64>,
    clock: &mut clock::DetClock,
) -> bool {
    let passes = Passes {
        orig_problem,
        big_m_limit,
    };
    match *c {
        record::Contradiction::Column { column, row } => {
            let witness = ColumnWitness {
                column,
                row,
                touches_row: row.is_some_and(|w| column_touches_constraint(ws, w, column.slot())),
            };
            witness.confirm(ws, &passes, clock)
        }
        record::Contradiction::Row { row, .. } => confirm_row(ws, &passes, row, clock),
        record::Contradiction::Cardinality {
            constraint,
            min_sum,
            max_sum,
            rhs,
        } => ws
            .form
            .cardinalities
            .iter()
            .filter(|card| card.live && card.orig_id == Some(constraint))
            .any(|card| {
                let mut fixed_ones = 0_u32;
                let mut max_ones = 0_u32;
                for &s in &card.columns {
                    match ws.fixed_value(s) {
                        Some(1) => {
                            fixed_ones = fixed_ones.saturating_add(1);
                            max_ones = max_ones.saturating_add(1);
                        }
                        Some(0) => {}
                        _ => max_ones = max_ones.saturating_add(1),
                    }
                }
                card.is_violated(fixed_ones, max_ones)
                    && fixed_ones == min_sum
                    && max_ones == max_sum
                    && card.rhs == rhs
            }),
        record::Contradiction::ProbeBothInfeasible { column, .. } => {
            confirm_probe_both_infeasible(ws, column, clock)
        }
        record::Contradiction::DisjunctiveCover { row, budget_k, .. } => {
            confirm_disjunctive_cover(ws, row, budget_k, clock)
        }
    }
}

/// Witnessed conflict on a column, blamed on `row` when a constraint is known.
struct ColumnWitness {
    column: problem::column::Id,
    row: Option<problem::constraint::Id>,
    /// Whether `row` holds the column in the replayed state.
    touches_row: bool,
}

impl ColumnWitness {
    fn confirm(
        &self,
        ws: &mut working::Working,
        passes: &Passes<'_>,
        clock: &mut clock::DetClock,
    ) -> bool {
        if self.holds_directly(ws) || self.deduced_by_isolated_pass(ws, passes, clock) {
            return true;
        }
        for _ in 0..2 {
            match passes.round(ws, false, clock) {
                Err(deduced) => return self.matches(ws, &deduced),
                Ok(_) if self.row_infeasible(ws) => return true,
                Ok(true) => {}
                Ok(false) => break,
            }
        }
        false
    }

    /// Whether the column's box is empty, or one row alone empties it.
    fn holds_directly(&self, ws: &working::Working) -> bool {
        let idx = self.column.slot();
        if let (Some(b), Some(o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx))
            && !o.lower_open
            && !o.upper_open
            && b.lower() > b.upper()
        {
            return true;
        }
        if let Some(w) = self.row {
            return self.touches_row
                && original_row(ws, w).is_some_and(|r| single_row_contradicts_column(ws, r, idx));
        }
        // A conflict on a synthesized or shadow row has no original constraint to name.
        ws.inc.row_inc.get(idx).is_some_and(|inc| {
            inc.iter().any(|&r_idx| {
                ws.form
                    .rows
                    .get(r_idx)
                    .is_some_and(|rw| rw.orig_id.is_none())
                    && row_holds_column(ws, r_idx, idx)
                    && single_row_contradicts_column(ws, r_idx, idx)
            })
        })
    }

    /// Whether the witnessed row still holds the column and its activity misses its sides.
    fn row_infeasible(&self, ws: &working::Working) -> bool {
        self.row.is_some_and(|w| {
            column_touches_constraint(ws, w, self.column.slot())
                && original_row(ws, w)
                    .and_then(|r_idx| ws.form.rows.get(r_idx))
                    .filter(|rw| rw.live)
                    .is_some_and(|rw| {
                        math::Span::over(&rw.terms, &ws.cols.boxes, &ws.cols.opens)
                            .is_some_and(|span| span.is_infeasible(rw.lower, rw.upper))
                    })
        })
    }

    /// Whether `deduced`, found on `ws`, is the witnessed conflict.
    fn matches(&self, ws: &working::Working, deduced: &record::Contradiction) -> bool {
        match *deduced {
            record::Contradiction::Column { column, row } => match self.row {
                Some(w) => row == Some(w) && (column == self.column || self.touches_row),
                None => column == self.column,
            },
            record::Contradiction::Row {
                row: record::RowRef::Original(row),
                ..
            } => match self.row {
                Some(w) => w == row && self.touches_row,
                None => ws.form.indicators.iter().any(|ind| {
                    ind.orig_id == Some(row) && ind.literal as usize == self.column.slot()
                }),
            },
            _ => false,
        }
    }

    /// Probes passes on cloned workspaces, so that an unrelated contradiction found earlier by
    /// another pass cannot preempt confirming the witnessed conflict.
    fn deduced_by_isolated_pass(
        &self,
        ws: &working::Working,
        passes: &Passes<'_>,
        clock: &mut clock::DetClock,
    ) -> bool {
        let mut snap = probes::clone_working(ws);
        if clique_pass(&mut snap, clock).is_err_and(|c| self.matches(&snap, &c)) {
            return true;
        }
        // `clean::run` may silently fold fixed columns out of live rows before `clique::run`
        // extracts binary conflicts; replay folds those rows on a clone so an earlier
        // unrelated row contradiction inside `clean::run` does not preempt `clique::run`.
        if let Some(mut snap) = probes::folded_clone(ws, clock)
            && clique_pass(&mut snap, clock).is_err_and(|c| self.matches(&snap, &c))
        {
            return true;
        }
        let mut snap = probes::clone_working(ws);
        if clean_pass(&mut snap, clock).is_err_and(|c| self.matches(&snap, &c)) {
            return true;
        }
        let mut snap = probes::clone_working(ws);
        if let Err(c) = passes.indicator(&mut snap, clock) {
            return self.matches(&snap, &c);
        }
        if let Err(c) = clique_pass(&mut snap, clock) {
            return self.matches(&snap, &c);
        }
        probes::has_unfolded_live_row(&snap, clock)
            && probes::fold_live_rows(&mut snap, clock)
            && clique_pass(&mut snap, clock).is_err_and(|c| self.matches(&snap, &c))
    }
}

fn names_row(c: &record::Contradiction, row: record::RowRef) -> bool {
    matches!(c, record::Contradiction::Row { row: named, .. } if *named == row)
}

/// Blocks of `ws` holding a constraint named `row`.
fn blocks_with_row(
    ws: &working::Working,
    row: record::RowRef,
    clock: &mut clock::DetClock,
) -> component::Decomposition {
    let named = |orig_id: Option<problem::constraint::Id>| {
        orig_id.map(record::RowRef::Original) == Some(row)
    };
    let mut blocks = component::decompose(ws, clock);
    blocks.components.retain(|comp| {
        comp.rows.iter().any(|&r| ws.row_ref(r) == Some(row))
            || comp.indicators.iter().any(|&i| {
                ws.form
                    .indicators
                    .get(i)
                    .is_some_and(|ind| named(ind.orig_id))
            })
            || comp.cardinalities.iter().any(|&k| {
                ws.form
                    .cardinalities
                    .get(k)
                    .is_some_and(|card| named(card.orig_id))
            })
    });
    blocks
}

fn confirm_row(
    ws: &mut working::Working,
    passes: &Passes<'_>,
    row: record::RowRef,
    clock: &mut clock::DetClock,
) -> bool {
    let matches = |deduced: &record::Contradiction| names_row(deduced, row);
    if probes::row_directly_infeasible(ws, row)
        || probes::settled_indicator_infeasible(ws, row)
        || row_deduced_by_isolated_pass(ws, passes, row, clock)
    {
        return true;
    }
    let max_iters = ws
        .cols
        .boxes
        .len()
        .saturating_add(ws.form.indicators.len())
        .saturating_add(4);
    for _ in 0..max_iters {
        match passes.round(ws, true, clock) {
            Err(deduced) => return matches(&deduced),
            Ok(true) => {}
            Ok(false) => break,
        }
    }
    let blocks = component::decompose(ws, clock);
    passes
        .solve_blocks(ws, &blocks, clock)
        .is_err_and(|deduced| matches(&deduced))
}

/// Probes passes on cloned workspaces, so that an unrelated contradiction found earlier by
/// another pass cannot preempt confirming the conflict on `row`.
fn row_deduced_by_isolated_pass(
    ws: &working::Working,
    passes: &Passes<'_>,
    row: record::RowRef,
    clock: &mut clock::DetClock,
) -> bool {
    let matches = |deduced: &record::Contradiction| names_row(deduced, row);
    let clique_refutes = |mut snap: working::Working, clock: &mut clock::DetClock| match clique_pass(
        &mut snap, clock,
    ) {
        Err(deduced) => matches(&deduced),
        Ok(_) => probes::row_directly_infeasible(&snap, row),
    };
    let target_only = blocks_with_row(ws, row, clock);
    if clean_pass(&mut probes::clone_working(ws), clock).is_err_and(|c| matches(&c))
        || probes::probe_fold_and_merge_row(ws, row, clock)
        || clique_refutes(probes::clone_working(ws), clock)
        || probes::folded_clone(ws, clock).is_some_and(|snap| clique_refutes(snap, clock))
    {
        return true;
    }
    // The block solver names the first row of a block without a point. A block it solved
    // before retired its rows unlogged; here those rows stay live with no free column.
    let free_only = probes::without_settled_constraints(ws, &target_only);
    [target_only, free_only].iter().any(|blocks| {
        passes
            .solve_blocks(&mut probes::clone_working(ws), blocks, clock)
            .is_err_and(|c| matches(&c))
    })
}

fn branch_refuted(
    ws: &working::Working,
    engine: &mut disjunctive::SparseBranchEngine,
    implications: &kernel::structure::ImplicationTable,
    col_slot: u32,
    val: i64,
    clock: &mut clock::DetClock,
) -> bool {
    match engine.probe_branch(ws, implications, col_slot, val, None, clock) {
        disjunctive::BranchOutcome::Infeasible { .. } => true,
        disjunctive::BranchOutcome::Feasible { changes } => {
            cover::conditional::check_conditional_covering_refutation(
                ws,
                engine,
                implications,
                cover::conditional::ProbeRefutationContext {
                    probe_col: col_slot,
                    probe_val: val,
                    changes: &changes,
                },
                None,
                clock,
            )
            .ok()
            .flatten()
            .is_some()
        }
        disjunctive::BranchOutcome::Interrupted => false,
    }
}

/// Whether `implications` and propagation from `ws` refute both values of binary `column`.
fn both_branches_refuted(
    ws: &working::Working,
    implications: &kernel::structure::ImplicationTable,
    column: problem::column::Id,
    clock: &mut clock::DetClock,
) -> bool {
    let Some(col_slot) = binary_slot(ws, column) else {
        return false;
    };
    let mut engine = disjunctive::SparseBranchEngine::new(ws, clock);
    branch_refuted(ws, &mut engine, implications, col_slot, 0, clock)
        && branch_refuted(ws, &mut engine, implications, col_slot, 1, clock)
}

/// Slot of `column` when it is an integer column within `[0, 1]`.
fn binary_slot(ws: &working::Working, column: problem::column::Id) -> Option<u32> {
    let slot = u32::try_from(column.slot()).ok()?;
    let integer =
        ws.cols.kinds.get(column.slot()).copied() == Some(problem::column::Integrality::Integer);
    let binary = ws.is_binary(slot) || ws.fixed_value(slot).is_some_and(|v| v == 0 || v == 1);
    (integer && binary).then_some(slot)
}

/// Whether `refutes` accepts `ws` with the implications a clique pass extracts from it, either
/// as is or with fixed columns folded out of its rows.
fn refuted_by_extraction(
    ws: &working::Working,
    clock: &mut clock::DetClock,
    refutes: impl Fn(
        &working::Working,
        &kernel::structure::ImplicationTable,
        &mut clock::DetClock,
    ) -> bool,
) -> bool {
    let extract_and_refute = |mut snap: working::Working, clock: &mut clock::DetClock| {
        clique_pass(&mut snap, clock).is_ok_and(|ca| {
            (!ca.implications.edges().is_empty() || ca.modified)
                && refutes(&snap, &ca.implications, clock)
        })
    };
    extract_and_refute(probes::clone_working(ws), clock)
        || probes::folded_clone(ws, clock).is_some_and(|snap| extract_and_refute(snap, clock))
}

fn confirm_probe_both_infeasible(
    ws: &working::Working,
    column: problem::column::Id,
    clock: &mut clock::DetClock,
) -> bool {
    let empty_imp = kernel::structure::ImplicationTable::new();
    if (binary_slot(ws, column).is_some() && probes::any_row_infeasible(ws))
        || both_branches_refuted(ws, &empty_imp, column, clock)
    {
        return true;
    }
    refuted_by_extraction(ws, clock, |snap, implications, clock| {
        both_branches_refuted(snap, implications, column, clock)
    })
}

fn has_disjunctive_cover_target(
    ws: &working::Working,
    target_row: problem::constraint::Id,
) -> bool {
    ws.form.rows.iter().any(|r| {
        r.live && r.orig_id == Some(target_row) && (r.lower.is_some() || r.upper.is_some())
    }) || ws
        .form
        .cardinalities
        .iter()
        .any(|c| c.live && c.orig_id == Some(target_row))
}

/// Confirms the covering conflict on `row` under switch budget `budget_k`.
fn confirm_disjunctive_cover(
    ws: &working::Working,
    row: problem::constraint::Id,
    budget_k: u32,
    clock: &mut clock::DetClock,
) -> bool {
    // Fixings logged while the group was probed can leave no switch that moves `row`; then
    // the row fails on its own.
    if probes::row_directly_infeasible(ws, record::RowRef::Original(row)) {
        return true;
    }
    if !has_disjunctive_cover_target(ws, row) {
        return false;
    }
    let empty_imp = kernel::structure::ImplicationTable::new();
    cover::refute::verify_disjunctive_cover(ws, &empty_imp, row, budget_k, clock)
        || refuted_by_extraction(ws, clock, |snap, implications, clock| {
            cover::refute::verify_disjunctive_cover(snap, implications, row, budget_k, clock)
        })
}

pub(super) fn is_same_contradiction_column(
    c: &record::Contradiction,
    col: problem::column::Id,
) -> bool {
    match c {
        record::Contradiction::Column { column, .. } => column.slot() == col.slot(),
        _ => false,
    }
}

#[cfg(test)]
mod tests;
