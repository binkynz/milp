//! Direct extraction of [`milp_lp::structure::Structure`] tables and graphs tagged with
//! [`milp_core::space::validity::Validity`].

pub(crate) mod classify;

use std::collections::BTreeSet;

use milp_core::domain;
use milp_core::model::{column, problem, row};
use milp_lp::structure;
use milp_lp::structure::{graph, tables};

use crate::clique;
use crate::clique::graph as clique_graph;
use crate::pass::probe as pass_probe;
use crate::postsolve;
use crate::scheduler;
use crate::settings;
use crate::working::row as working_row;

/// Populates a [`structure::Structure`] over `problem` honoring `mode` and cooperative
/// cancellation/work gating via `scheduler`, remapping probing history through `postsolve`.
///
/// Returns `None` if stopped by cooperative cancellation or scheduler work cap.
pub(crate) fn extract(
    problem: &problem::MipProblem,
    probe_observations: &[pass_probe::ProbeObservation],
    postsolve: &postsolve::Postsolve,
    mode: settings::StructureMode,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) -> Option<structure::Structure> {
    if mode == settings::StructureMode::Off {
        return Some(structure::Structure::new());
    }
    let validity = problem.validity();
    let boxes: Vec<domain::Bounds> = problem
        .columns()
        .iter()
        .map(|(_, c)| c.domain_bounds())
        .collect();
    let opens: Vec<working_row::Open> = problem
        .columns()
        .iter()
        .map(|(_, c)| working_row::Open::from_column(c))
        .collect();
    let kinds: Vec<column::Integrality> = problem
        .columns()
        .iter()
        .map(|(_, c)| c.integrality())
        .collect();
    let indicator_rows: BTreeSet<u32> = problem
        .indicators()
        .records()
        .iter()
        .map(|ind| ind.row().get())
        .collect();

    let owned_rows: Vec<(row::Id, Vec<(u32, i64)>, Option<i128>, Option<i128>, bool)> = problem
        .rows()
        .iter()
        .map(|(r_id, listed)| {
            let mut terms: Vec<(u32, i64)> =
                listed.terms().iter().map(|&(c, a)| (c.get(), a)).collect();
            terms.sort_unstable_by_key(|&(c, _)| c);
            let (lo, hi) = listed.domain_range().bounds();
            let aside = !matches!(listed.origin(), row::Origin::Model(_))
                || indicator_rows.contains(&r_id.get());

            (r_id, terms, lo.map(i128::from), hi.map(i128::from), aside)
        })
        .collect();

    let col_view = working_row::ColumnView::new(&boxes, &opens, &kinds);
    let slices = || {
        owned_rows
            .iter()
            .map(|(id, terms, lo, hi, aside)| clique::RowSlice {
                id: *id,
                terms,
                lower: *lo,
                upper: *hi,
                aside: *aside,
            })
    };
    let cancel = scheduler.cancel_token();
    let clique_table =
        clique::CliqueTable::extract(slices(), col_view, 32_768, Some(scheduler), cancel)?;
    let mut impl_graph = clique_graph::ImplicationGraph::new(boxes.len());
    if !impl_graph.populate_from(slices(), &clique_table, col_view, Some(scheduler), cancel) {
        return None;
    }

    let mut out = structure::Structure::new();
    for c in clique_table.cliques() {
        if !scheduler.step_detection(1).is_continue() {
            return None;
        }
        let members = c
            .literals
            .iter()
            .map(|lit| {
                let pol = match lit.polarity() {
                    clique::Polarity::Positive => graph::LiteralPolarity::Positive,
                    clique::Polarity::Negated => graph::LiteralPolarity::Negative,
                };
                graph::BinaryLiteral::new(column::Id::new(lit.column()), pol)
            })
            .collect();
        let sense = match c.kind {
            clique::CliqueKind::AtMostOne => graph::CliqueSense::AtMostOne,
            clique::CliqueKind::ExactlyOne => graph::CliqueSense::ExactlyOne,
        };
        out.cliques.insert(graph::CliqueRecord::new(
            members,
            sense,
            Some(c.row),
            validity,
        ));
    }

    // Export binary-literal and VUB implications from `ImplicationGraph`.
    for col_idx in 0..boxes.len() {
        if !scheduler.step_detection(1).is_continue() {
            return None;
        }
        let Ok(col_slot) = u32::try_from(col_idx) else {
            break;
        };
        let Some(&col_b) = boxes.get(col_idx) else {
            continue;
        };
        let Some(&col_o) = opens.get(col_idx) else {
            continue;
        };
        let Some(&col_k) = kinds.get(col_idx) else {
            continue;
        };
        if col_k != column::Integrality::Integer
            || !col_o.both_bounded()
            || col_b.lower() != 0
            || col_b.upper() != 1
        {
            continue;
        }
        let col_id = column::Id::new(col_slot);
        let zero_lit = clique::Literal::new(col_slot, clique::Polarity::Negated);
        let one_lit = clique::Literal::new(col_slot, clique::Polarity::Positive);
        let zero_conseqs = zero_lit
            .map(|l| collect_consequences(&impl_graph, l, &boxes))
            .unwrap_or_default();
        let one_conseqs = one_lit
            .map(|l| collect_consequences(&impl_graph, l, &boxes))
            .unwrap_or_default();
        let pairs = zero_conseqs.len().max(one_conseqs.len());
        for i in 0..pairs {
            let z = zero_conseqs.get(i).copied();
            let o = one_conseqs.get(i).copied();
            let bound_z = z.map(|(b, _)| b);
            let bound_o = o.map(|(b, _)| b);
            let wit = z.and_then(|(_, w)| w).or_else(|| o.and_then(|(_, w)| w));
            out.implications.insert(graph::ImplicationRecord::new(
                col_id, bound_z, bound_o, wit, validity,
            ));
        }
    }

    // Extract VUB records `variable <= factor * binary + offset` from 2-var rows.
    for &(_, ref terms, lo_opt, hi_opt, aside) in &owned_rows {
        if aside {
            continue;
        }
        if !scheduler.step_detection(1).is_continue() {
            return None;
        }
        if terms.len() != 2 {
            continue;
        }
        let [(c0, a0), (c1, a1)] = terms.as_slice() else {
            continue;
        };
        if *a0 == 0 || *a1 == 0 {
            continue;
        }
        let (Some(i0), Some(i1)) = (usize::try_from(*c0).ok(), usize::try_from(*c1).ok()) else {
            continue;
        };
        let is_bin = |idx: usize| -> bool {
            kinds.get(idx).copied() == Some(column::Integrality::Integer)
                && opens.get(idx).is_some_and(|o| o.both_bounded())
                && boxes
                    .get(idx)
                    .is_some_and(|b| b.lower() == 0 && b.upper() == 1)
        };
        let b0 = is_bin(i0);
        let b1 = is_bin(i1);
        if b0 == b1 {
            continue;
        }
        let ((bin_slot, a_bin), (var_slot, a_var)) = if b0 {
            ((*c0, i128::from(*a0)), (*c1, i128::from(*a1)))
        } else {
            ((*c1, i128::from(*a1)), (*c0, i128::from(*a0)))
        };
        let bin_id = column::Id::new(bin_slot);
        let var_id = column::Id::new(var_slot);
        // Only an upper bound on `var` (`a_var * var + a_bin * bin <= hi` with `a_var > 0`, or
        // `a_var * var + a_bin * bin >= lo` with `a_var < 0`) produces `var <= factor * bin + offset`.
        let upper_rhs = if a_var > 0 {
            hi_opt
        } else if a_var < 0 {
            lo_opt
        } else {
            None
        };
        if let Some(bound_rhs) = upper_rhs
            && bound_rhs % a_var == 0
            && a_bin % a_var == 0
            && let (Some(factor), Some(offset)) = (
                a_bin.checked_neg().and_then(|n| n.checked_div(a_var)),
                bound_rhs.checked_div(a_var),
            )
        {
            out.vubs.insert(tables::VubEntry::new(
                var_id, bin_id, factor, offset, validity,
            ));
        }
    }

    if !classify::classify_problem_rows(problem, &mut out.row_classes, scheduler) {
        return None;
    }

    // Export constraint locks per column.
    let mut locks = vec![working_row::Locks::default(); boxes.len()];
    for &(_, ref terms, lo_opt, hi_opt, _) in &owned_rows {
        let has_lo = lo_opt.is_some();
        let has_hi = hi_opt.is_some();
        for &(col_slot, coeff) in terms {
            if let Ok(idx) = usize::try_from(col_slot)
                && let Some(entry) = locks.get_mut(idx)
            {
                entry.add_term(coeff, has_lo, has_hi);
            }
        }
    }
    for (col_idx, lock) in locks.into_iter().enumerate() {
        if !scheduler.step_detection(1).is_continue() {
            return None;
        }
        if let Ok(col_slot) = u32::try_from(col_idx) {
            out.locks.insert(tables::LockEntry::new(
                column::Id::new(col_slot),
                tables::LockCounts::new(lock.down(), lock.up()),
                validity,
            ));
        }
    }

    // Export remapped probing deductions whose variables survived reduction.
    for obs in probe_observations {
        if !scheduler.step_detection(1).is_continue() {
            return None;
        }
        let orig_bin = column::Id::new(obs.column);
        let Some(postsolve::Fate::Kept(red_bin)) = postsolve.status(orig_bin) else {
            continue;
        };
        let implied: Vec<graph::BoundImplication> = obs
            .implied
            .iter()
            .filter_map(|&(orig_c, side, val)| {
                let Some(postsolve::Fate::Kept(red_c)) = postsolve.status(column::Id::new(orig_c))
                else {
                    return None;
                };
                Some(graph::BoundImplication::new(red_c, side, val))
            })
            .collect();
        let outcome = if obs.infeasible {
            graph::ProbingBranchOutcome::InfeasibleBranch
        } else {
            graph::ProbingBranchOutcome::Tightened
        };
        if obs.infeasible || !implied.is_empty() {
            out.probing.insert(graph::ProbingDeduction::new(
                red_bin, obs.value, outcome, implied, validity,
            ));
        }
    }

    Some(out)
}

fn collect_consequences(
    graph: &clique_graph::ImplicationGraph,
    lit: clique::Literal,
    boxes: &[domain::Bounds],
) -> Vec<(graph::BoundImplication, Option<row::Id>)> {
    let mut out = Vec::new();
    for &(dest, wit) in graph.edges_of(lit) {
        let Ok(c_idx) = usize::try_from(dest.column()) else {
            continue;
        };
        let Some(&b) = boxes.get(c_idx) else {
            continue;
        };
        let (side, val) = match dest.polarity() {
            clique::Polarity::Positive => (domain::Side::Lower, b.upper()),
            clique::Polarity::Negated => (domain::Side::Upper, b.lower()),
        };
        let row_wit = match wit {
            clique_graph::Witness::Row(r) => Some(r),
            clique_graph::Witness::Probing => None,
        };
        out.push((
            graph::BoundImplication::new(column::Id::new(dest.column()), side, val),
            row_wit,
        ));
    }
    for ib in graph.bounds_of(lit) {
        let row_wit = match ib.witness {
            clique_graph::Witness::Row(r) => Some(r),
            clique_graph::Witness::Probing => None,
        };
        out.push((
            graph::BoundImplication::new(column::Id::new(ib.column), ib.side, ib.value),
            row_wit,
        ));
    }

    out
}
