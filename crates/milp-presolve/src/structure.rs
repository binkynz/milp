//! Direct extraction of [`milp_lp::structure::Structure`] tables and graphs tagged with
//! [`validity::Validity`].

use std::cmp::Reverse;

use milp_core::domain;
use milp_core::model::{column, problem, row};
use milp_core::space::validity;
use milp_lp::structure;
use milp_lp::structure::{graph, tables};

use crate::clique;
use crate::clique::graph as clique_graph;
use crate::pass::probe as pass_probe;
use crate::postsolve;
use crate::scheduler;
use crate::settings;
use crate::working::{row as working_row, strengthen};

/// Maximum GUB link records extracted per reduced problem.
pub const MAX_GUB_LINKS: usize = 8_192;

/// Maximum linear row and governing clique length eligible for GUB link extraction.
pub const MAX_GUB_ROW_LEN: usize = 256;

struct OwnedRowSlice {
    id: row::Id,
    terms: Vec<(u32, i64)>,
    lower: Option<i128>,
    upper: Option<i128>,
    placement: clique::RowPlacement,
}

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
    let mut indicator_rows = vec![false; problem.rows().len()];
    for ind in problem.indicators().records() {
        if let Some(slot) = indicator_rows.get_mut(ind.row().slot()) {
            *slot = true;
        }
    }

    let owned_rows: Vec<OwnedRowSlice> = problem
        .rows()
        .iter()
        .map(|(r_id, listed)| {
            let mut terms: Vec<(u32, i64)> =
                listed.terms().iter().map(|&(c, a)| (c.get(), a)).collect();
            terms.sort_unstable_by_key(|&(c, _)| c);
            let (lo, hi) = listed.domain_range().bounds();
            let is_ind_row = indicator_rows.get(r_id.slot()).copied().unwrap_or(false);
            let placement = if !matches!(listed.origin(), row::Origin::Model(_)) || is_ind_row {
                clique::RowPlacement::Aside
            } else {
                clique::RowPlacement::Active
            };

            OwnedRowSlice {
                id: r_id,
                terms,
                lower: lo.map(i128::from),
                upper: hi.map(i128::from),
                placement,
            }
        })
        .collect();

    let col_view = working_row::ColumnView::new(&boxes, &opens, &kinds);
    let slices = || {
        owned_rows.iter().map(|slice| clique::RowSlice {
            id: slice.id,
            terms: &slice.terms,
            lower: slice.lower,
            upper: slice.upper,
            placement: slice.placement,
        })
    };
    let cancel = scheduler.cancel_token();
    let clique_table = clique::CliqueTable::extract(
        slices(),
        col_view,
        clique::MAX_CLIQUES,
        Some(scheduler),
        cancel,
    )?;
    let mut impl_graph = clique_graph::ImplicationGraph::new(boxes.len());
    if !impl_graph.populate_from_mode(
        slices(),
        &clique_table,
        col_view,
        clique_graph::CliquePopulation::RowsAndVubsOnly,
        Some(scheduler),
        cancel,
    ) {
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
    for slice in &owned_rows {
        let terms = &slice.terms;
        let lo_opt = slice.lower;
        let hi_opt = slice.upper;
        if slice.placement == clique::RowPlacement::Aside {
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

    if !classify_problem_rows(problem, &mut out.row_classes, scheduler) {
        return None;
    }
    if !extract_gub_links(&owned_rows, col_view, validity, &mut out, scheduler) {
        return None;
    }

    // Export constraint locks per column.
    let mut locks = vec![working_row::Locks::default(); boxes.len()];
    for slice in &owned_rows {
        let has_lo = working_row::SideBound::from_present(slice.lower.is_some());
        let has_hi = working_row::SideBound::from_present(slice.upper.is_some());
        for &(col_slot, coeff) in &slice.terms {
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
        if postsolve.stands(red_bin) {
            continue;
        }
        let implied: Vec<graph::BoundImplication> = obs
            .implied
            .iter()
            .filter_map(|imp| {
                let Some(postsolve::Fate::Kept(red_c)) =
                    postsolve.status(column::Id::new(imp.column))
                else {
                    return None;
                };
                if postsolve.stands(red_c) {
                    return None;
                }
                Some(graph::BoundImplication::new(red_c, imp.side, imp.value))
            })
            .collect();
        let is_infeasible = obs.verdict == pass_probe::ProbeBranchVerdict::Infeasible;
        let outcome = if is_infeasible {
            graph::ProbingBranchOutcome::InfeasibleBranch
        } else {
            graph::ProbingBranchOutcome::Tightened
        };
        if is_infeasible || !implied.is_empty() {
            out.probing.insert(graph::ProbingDeduction::new(
                red_bin, obs.value, outcome, implied, validity,
            ));
        }
    }

    Some(out)
}

fn extract_gub_links(
    owned_rows: &[OwnedRowSlice],
    col_view: working_row::ColumnView<'_>,
    validity: validity::Validity,
    out: &mut structure::Structure,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) -> bool {
    if out.cliques.records().is_empty() {
        return true;
    }
    let boxes = col_view.boxes;
    let opens = col_view.opens;
    let kinds = col_view.kinds;
    let is_binary_slot = |col_slot: u32| -> bool {
        let Ok(idx) = usize::try_from(col_slot) else {
            return false;
        };
        kinds.get(idx).copied() == Some(column::Integrality::Integer)
            && opens.get(idx).is_some_and(|o| o.both_bounded())
            && boxes
                .get(idx)
                .is_some_and(|b| b.lower() == 0 && b.upper() == 1)
    };
    let fixed_value = |col_slot: u32| -> Option<i64> {
        let idx = usize::try_from(col_slot).ok()?;
        let o = opens.get(idx)?;
        let b = boxes.get(idx)?;
        (o.both_bounded() && b.is_fixed()).then_some(b.lower())
    };

    for slice in owned_rows {
        if out.gub_links.records().len() >= MAX_GUB_LINKS {
            break;
        }
        if slice.placement == clique::RowPlacement::Aside
            || (slice.lower.is_none() && slice.upper.is_none())
        {
            continue;
        }

        let mut active_terms: Vec<(u32, i64)> = Vec::new();
        let mut fixed_shift = 0_i128;
        let mut fixed_ok = true;
        for &(col_slot, coeff) in &slice.terms {
            if coeff == 0 {
                continue;
            }
            if let Some(val) = fixed_value(col_slot) {
                if let Some(prod) = i128::from(coeff).checked_mul(i128::from(val))
                    && let Some(next) = fixed_shift.checked_add(prod)
                {
                    fixed_shift = next;
                } else {
                    fixed_ok = false;
                    break;
                }
            } else {
                active_terms.push((col_slot, coeff));
            }
        }
        if !fixed_ok || active_terms.len() < 3 || active_terms.len() > MAX_GUB_ROW_LEN {
            continue;
        }

        let mut non_bin: Vec<(u32, i64)> = Vec::new();
        let mut bin_terms: Vec<(u32, i64)> = Vec::new();
        for &(col_slot, coeff) in &active_terms {
            if is_binary_slot(col_slot) {
                bin_terms.push((col_slot, coeff));
            } else {
                non_bin.push((col_slot, coeff));
            }
        }
        if non_bin.len() > 1 {
            continue;
        }

        let matched = if let [(t_slot, a_x)] = non_bin.as_slice() {
            if bin_terms.len() < 2 {
                None
            } else {
                let mut sorted_cols = Vec::new();
                find_best_clique_for_terms(
                    slice.id,
                    *t_slot,
                    &bin_terms,
                    out,
                    validity,
                    &mut sorted_cols,
                )
                .map(|cid| GubTargetMatch {
                    target_slot: *t_slot,
                    target_coeff: *a_x,
                    rest_slice: bin_terms.as_slice(),
                    clique_idx: cid,
                })
            }
        } else {
            let any_non_unit = bin_terms.iter().any(|&(_, a)| a.unsigned_abs() != 1);
            if !any_non_unit {
                None
            } else {
                select_all_binary_target(slice.id, &bin_terms, out, validity)
            }
        };

        let Some(target_match) = matched else {
            continue;
        };
        let t_slot = target_match.target_slot;
        let a_x_i64 = target_match.target_coeff;
        let clique_idx = target_match.clique_idx;
        let rest_owned: Vec<(u32, i64)> = if non_bin.len() == 1 {
            Vec::new()
        } else {
            bin_terms
                .iter()
                .copied()
                .filter(|&(c, _)| c != t_slot)
                .collect()
        };
        let rest_terms = if non_bin.len() == 1 {
            target_match.rest_slice
        } else {
            &rest_owned
        };
        let Some(link) = build_gub_link(
            slice,
            fixed_shift,
            (t_slot, i128::from(a_x_i64)),
            rest_terms,
            clique_idx,
            out,
            validity,
        ) else {
            continue;
        };
        out.gub_links.insert(link);
        if !scheduler.step_detection(1).is_continue() {
            return false;
        }
    }

    true
}

#[derive(Clone, Copy)]
struct GubTargetMatch<'a> {
    target_slot: u32,
    target_coeff: i64,
    rest_slice: &'a [(u32, i64)],
    clique_idx: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CliqueMatchRank {
    exactly_one: bool,
    full_cover: bool,
    rev_len: Reverse<usize>,
    has_support: bool,
}

fn select_all_binary_target<'a>(
    row_id: row::Id,
    bin_terms: &'a [(u32, i64)],
    out: &structure::Structure,
    validity: validity::Validity,
) -> Option<GubTargetMatch<'a>> {
    let mut best: Option<(CliqueMatchRank, u64, u32, i64, usize)> = None;
    let mut rest: Vec<(u32, i64)> = Vec::with_capacity(bin_terms.len().saturating_sub(1));
    let mut sorted_cols: Vec<u32> = Vec::new();
    for (skip_idx, &(t_slot, a_x)) in bin_terms.iter().enumerate() {
        rest.clear();
        for (i, &pair) in bin_terms.iter().enumerate() {
            if i != skip_idx {
                rest.push(pair);
            }
        }
        if let Some(cid) =
            find_best_clique_for_terms(row_id, t_slot, &rest, out, validity, &mut sorted_cols)
            && let Some(rec) = out.cliques.records().get(cid)
        {
            let rank = CliqueMatchRank {
                exactly_one: rec.sense == graph::CliqueSense::ExactlyOne,
                full_cover: rec.members.len() == rest.len(),
                rev_len: Reverse(rec.members.len()),
                has_support: rec.support_row.is_some(),
            };
            let mag = a_x.unsigned_abs();
            let better = best
                .as_ref()
                .is_none_or(|&(best_rank, best_mag, _, _, best_cid)| {
                    (rank, mag) > (best_rank, best_mag)
                        || (rank == best_rank && mag == best_mag && cid < best_cid)
                });
            if better {
                best = Some((rank, mag, t_slot, a_x, cid));
            }
        }
    }

    best.map(
        |(_, _, target_slot, target_coeff, clique_idx)| GubTargetMatch {
            target_slot,
            target_coeff,
            rest_slice: bin_terms,
            clique_idx,
        },
    )
}

fn find_best_clique_for_terms(
    row_id: row::Id,
    target_slot: u32,
    rest_terms: &[(u32, i64)],
    out: &structure::Structure,
    validity: validity::Validity,
    sorted_cols: &mut Vec<u32>,
) -> Option<usize> {
    if rest_terms.len() < 2 || rest_terms.len() > MAX_GUB_ROW_LEN {
        return None;
    }
    let mut rarest: Option<(usize, usize)> = None;
    for (pos, &(col_slot, _)) in rest_terms.iter().enumerate() {
        let cnt = out
            .cliques
            .indices_for_column(column::Id::new(col_slot))
            .len();
        if cnt == 0 {
            return None;
        }
        if rarest.is_none_or(|(_, best_cnt)| cnt < best_cnt) {
            rarest = Some((pos, cnt));
        }
    }
    let (rarest_pos, _) = rarest?;
    let rarest_col = column::Id::new(rest_terms.get(rarest_pos)?.0);
    let target_col = column::Id::new(target_slot);

    let mut best: Option<(CliqueMatchRank, usize)> = None;
    for &cid in out.cliques.indices_for_column(rarest_col) {
        let Some(rec) = out.cliques.records().get(cid) else {
            continue;
        };
        if rec.validity != validity
            || rec.support_row == Some(row_id)
            || rec.members.len() < rest_terms.len()
            || rec.members.len() > MAX_GUB_ROW_LEN
        {
            continue;
        }
        let mut contains_target = false;
        let mut unique_cols = true;
        sorted_cols.clear();
        for m in &rec.members {
            if m.column == target_col {
                contains_target = true;
                break;
            }
            sorted_cols.push(m.column.get());
        }
        if contains_target {
            continue;
        }
        sorted_cols.sort_unstable();
        for pair in sorted_cols.windows(2) {
            if let [a, b] = pair
                && a == b
            {
                unique_cols = false;
                break;
            }
        }
        if !unique_cols {
            continue;
        }
        let all_covered = rest_terms
            .iter()
            .all(|&(c, _)| sorted_cols.binary_search(&c).is_ok());
        if !all_covered {
            continue;
        }
        let rank = CliqueMatchRank {
            exactly_one: rec.sense == graph::CliqueSense::ExactlyOne,
            full_cover: rec.members.len() == rest_terms.len(),
            rev_len: Reverse(rec.members.len()),
            has_support: rec.support_row.is_some(),
        };
        let better = best.as_ref().is_none_or(|&(best_rank, best_cid)| {
            rank > best_rank || (rank == best_rank && cid < best_cid)
        });
        if better {
            best = Some((rank, cid));
        }
    }

    best.map(|(_, cid)| cid)
}

fn build_gub_link(
    slice: &OwnedRowSlice,
    fixed_shift: i128,
    (target_slot, mut a_x): (u32, i128),
    rest_terms: &[(u32, i64)],
    clique_idx: usize,
    out: &structure::Structure,
    validity: validity::Validity,
) -> Option<tables::GubLink> {
    if a_x == 0 {
        return None;
    }
    let rec = out.cliques.records().get(clique_idx)?;
    let mut terms: Vec<tables::GubTerm> = Vec::with_capacity(rec.members.len());
    let mut lit_shift = 0_i128;

    for &lit in &rec.members {
        let coeff = rest_terms
            .iter()
            .find(|&&(c, _)| c == lit.column.get())
            .map_or(0_i128, |&(_, a)| i128::from(a));
        let (weight, delta_shift) = match lit.polarity {
            graph::LiteralPolarity::Positive => (coeff.checked_neg()?, 0_i128),
            graph::LiteralPolarity::Negative => (coeff, coeff),
            _ => return None,
        };
        lit_shift = lit_shift.checked_add(delta_shift)?;
        terms.push(tables::GubTerm::new(lit, weight));
    }
    terms.sort_by_key(|t| t.literal);

    let total_shift = fixed_shift.checked_add(lit_shift)?;
    let mut eff_lo = match slice.lower {
        Some(l) => Some(l.checked_sub(total_shift)?),
        None => None,
    };
    let mut eff_hi = match slice.upper {
        Some(u) => Some(u.checked_sub(total_shift)?),
        None => None,
    };

    let mut gcd = a_x.unsigned_abs();
    for term in &terms {
        gcd = strengthen::RowMath::gcd_u128(gcd, term.weight.unsigned_abs());
    }
    if gcd > 1
        && let Ok(g_i128) = i128::try_from(gcd)
        && eff_lo.is_none_or(|l| l % g_i128 == 0)
        && eff_hi.is_none_or(|u| u % g_i128 == 0)
    {
        a_x /= g_i128;
        for term in &mut terms {
            term.weight /= g_i128;
        }
        eff_lo = eff_lo.map(|l| l / g_i128);
        eff_hi = eff_hi.map(|u| u / g_i128);
    }

    let mut min_w = i128::MAX;
    let mut max_w = i128::MIN;
    for term in &terms {
        min_w = min_w.min(term.weight);
        max_w = max_w.max(term.weight);
    }
    if rec.sense == graph::CliqueSense::AtMostOne {
        min_w = min_w.min(0);
        max_w = max_w.max(0);
    }
    if let Some(lo) = eff_lo {
        let _ = lo.checked_add(min_w)?;
        let _ = lo.checked_add(max_w)?;
    }
    if let Some(hi) = eff_hi {
        let _ = hi.checked_add(min_w)?;
        let _ = hi.checked_add(max_w)?;
    }

    Some(tables::GubLink::new(
        (slice.id, rec.support_row),
        (column::Id::new(target_slot), a_x),
        (eff_lo, eff_hi),
        rec.sense,
        terms,
        validity,
    ))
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

fn classify_problem_rows(
    problem: &problem::MipProblem,
    out: &mut tables::RowClasses,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) -> bool {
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
    let validity = problem.validity();

    for (row_id, listed) in problem.rows().iter() {
        if !scheduler.step_detection(1).is_continue() {
            return false;
        }
        let terms: Vec<(u32, i64)> = listed.terms().iter().map(|&(c, a)| (c.get(), a)).collect();
        let mut length = 0_usize;
        let mut binaries = 0_usize;
        let mut integers = 0_usize;
        let mut all_unit = true;
        for &(col_slot, coeff) in &terms {
            if coeff == 0 {
                continue;
            }
            let Ok(idx) = usize::try_from(col_slot) else {
                continue;
            };
            let (Some(&b), Some(&o), Some(&k)) = (boxes.get(idx), opens.get(idx), kinds.get(idx))
            else {
                continue;
            };
            if o.both_bounded() && b.is_fixed() {
                continue;
            }
            length = length.saturating_add(1);
            if coeff.unsigned_abs() != 1 {
                all_unit = false;
            }
            if k == column::Integrality::Integer {
                integers = integers.saturating_add(1);
                if o.both_bounded() && b.lower() == 0 && b.upper() == 1 {
                    binaries = binaries.saturating_add(1);
                }
            }
        }

        let span = working_row::Span::over(&terms, &boxes, &opens);
        let (lo_opt, hi_opt) = listed.domain_range().bounds();
        for (side, bound_opt) in [(domain::Side::Lower, lo_opt), (domain::Side::Upper, hi_opt)] {
            let Some(rhs) = bound_opt else {
                continue;
            };
            let rhs_128 = i128::from(rhs);
            let (standing, unbounded_act) = match span {
                None => (tables::RowStanding::Unrepresentable, false),
                Some(s) => {
                    let (open_lo, open_hi) = s.open();
                    match side {
                        domain::Side::Lower => {
                            if open_hi == 0 && s.most() < rhs_128 {
                                (tables::RowStanding::Infeasible, false)
                            } else if open_lo == 0 && s.least() >= rhs_128 {
                                (tables::RowStanding::Redundant, false)
                            } else if length <= 1 {
                                (tables::RowStanding::Bound, open_hi > 0)
                            } else {
                                (tables::RowStanding::Candidate, open_hi > 0)
                            }
                        }
                        domain::Side::Upper => {
                            if open_lo == 0 && s.least() > rhs_128 {
                                (tables::RowStanding::Infeasible, false)
                            } else if open_hi == 0 && s.most() <= rhs_128 {
                                (tables::RowStanding::Redundant, false)
                            } else if length <= 1 {
                                (tables::RowStanding::Bound, open_lo > 0)
                            } else {
                                (tables::RowStanding::Candidate, open_lo > 0)
                            }
                        }
                    }
                }
            };
            let mut props = Vec::new();
            if length > 0 && binaries == length {
                props.push(tables::RowProperty::Binary);
                if all_unit {
                    props.push(tables::RowProperty::UnitBinary);
                }
                if length >= 2 {
                    props.push(tables::RowProperty::Knapsack);
                }
            } else if binaries > 0 && binaries < length {
                props.push(tables::RowProperty::MixedBinary);
                if length == 2 {
                    props.push(tables::RowProperty::VariableBound);
                }
            } else if integers == length && length >= 2 {
                props.push(tables::RowProperty::IntegerKnapsack);
            } else {
                props.push(tables::RowProperty::General);
            }
            if unbounded_act {
                props.push(tables::RowProperty::Unbounded);
            }
            out.insert(tables::RowClassRecord::new(
                row_id,
                side,
                standing,
                props,
                (length, binaries, integers),
                validity,
            ));
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::model::{builder, column, level, row};
    use milp_lp::structure as lp_structure;

    use crate::pass::probe as pass_probe;
    use crate::postsolve;
    use crate::postsolve::map;
    use crate::record;
    use crate::scheduler;
    use crate::settings;
    use crate::structure;

    #[test]
    fn extract_drops_probing_observations_referencing_merged_heads() {
        let mut orig_b = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let wide = domain::Bounds::new(0, 3).unwrap();
        let x0 = orig_b
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        let x1 = orig_b
            .column_domain(wide, column::Integrality::Integer)
            .unwrap();
        let x2 = orig_b
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        let x3 = orig_b
            .column_domain(wide, column::Integrality::Integer)
            .unwrap();
        let x4 = orig_b
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        let x5 = orig_b
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        let tag = row::Tag::new(0);
        orig_b
            .row_domain(
                vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1), (x5, 1)],
                domain::Range::AtLeast(1),
                row::Origin::Model(tag),
            )
            .unwrap();
        let _orig_prob = orig_b.build();

        // Reduced problem keeps x0 (merged head of x0+x2), x1 (merged head of x1+x3), x4, x5.
        let mut red_b = builder::Builder::new();
        let red_x0 = red_b
            .column_domain(
                domain::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let red_x1 = red_b
            .column_domain(
                domain::Bounds::new(0, 6).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let red_x4 = red_b
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        let red_x5 = red_b
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        red_b
            .row_domain(
                vec![(red_x0, 1), (red_x1, 1), (red_x4, 1), (red_x5, 1)],
                domain::Range::AtLeast(1),
                row::Origin::Model(tag),
            )
            .unwrap();
        let reduced = red_b.build();

        let post = postsolve::Postsolve::new(
            map::Map::new(
                vec![
                    postsolve::Fate::Kept(red_x0),
                    postsolve::Fate::Kept(red_x1),
                    postsolve::Fate::Merged {
                        into: red_x0,
                        upper: 1,
                    },
                    postsolve::Fate::Merged {
                        into: red_x1,
                        upper: 3,
                    },
                    postsolve::Fate::Kept(red_x4),
                    postsolve::Fate::Kept(red_x5),
                ],
                vec![postsolve::RowFate::Kept {
                    row: row::Id::new(0),
                    constant: 0,
                }],
                vec![
                    map::Run::new(
                        red_x0,
                        vec![
                            map::RunMember {
                                column: x0,
                                upper: 1,
                                tie: None,
                            },
                            map::RunMember {
                                column: x2,
                                upper: 1,
                                tie: None,
                            },
                        ],
                    ),
                    map::Run::new(
                        red_x1,
                        vec![
                            map::RunMember {
                                column: x1,
                                upper: 3,
                                tie: None,
                            },
                            map::RunMember {
                                column: x3,
                                upper: 3,
                                tie: None,
                            },
                        ],
                    ),
                ],
                Vec::new(),
            ),
            vec![record::Record::Merged {
                column: x2,
                into: x0,
                upper: 1,
            }],
        );
        assert!(post.stands(red_x0));
        assert!(post.stands(red_x1));
        assert!(!post.stands(red_x4));
        assert!(!post.stands(red_x5));

        let observations = vec![
            pass_probe::ProbeObservation {
                column: x0.get(),
                value: 1,
                verdict: pass_probe::ProbeBranchVerdict::Feasible,
                implied: vec![pass_probe::ProbeImplication {
                    column: x4.get(),
                    side: domain::Side::Upper,
                    value: 0,
                }],
            },
            pass_probe::ProbeObservation {
                column: x0.get(),
                value: 0,
                verdict: pass_probe::ProbeBranchVerdict::Infeasible,
                implied: Vec::new(),
            },
            pass_probe::ProbeObservation {
                column: x4.get(),
                value: 1,
                verdict: pass_probe::ProbeBranchVerdict::Feasible,
                implied: vec![pass_probe::ProbeImplication {
                    column: x1.get(),
                    side: domain::Side::Upper,
                    value: 1,
                }],
            },
            pass_probe::ProbeObservation {
                column: x4.get(),
                value: 0,
                verdict: pass_probe::ProbeBranchVerdict::Feasible,
                implied: vec![
                    pass_probe::ProbeImplication {
                        column: x1.get(),
                        side: domain::Side::Upper,
                        value: 1,
                    },
                    pass_probe::ProbeImplication {
                        column: x5.get(),
                        side: domain::Side::Upper,
                        value: 0,
                    },
                ],
            },
        ];

        let mut work_clock =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
        let st = structure::extract(
            &reduced,
            &observations,
            &post,
            settings::StructureMode::Populate,
            &mut sched,
        )
        .unwrap();

        let recs = st.probing.records();
        assert_eq!(recs.len(), 1);
        let kept_rec = recs.first().unwrap();
        assert_eq!(kept_rec.binary, red_x4);
        assert_eq!(kept_rec.fixed_value, 0);
        assert_eq!(
            kept_rec.outcome,
            lp_structure::graph::ProbingBranchOutcome::Tightened
        );
        assert_eq!(
            kept_rec.implied,
            vec![lp_structure::graph::BoundImplication::new(
                red_x5,
                domain::Side::Upper,
                0
            )]
        );
        for rec in recs {
            assert!(!post.stands(rec.binary));
            assert!(rec.implied.iter().all(|imp| !post.stands(imp.column)));
        }
    }

    #[test]
    fn extracts_gub_links_for_epigraph_and_negated_clique_rows() {
        let mut pb = builder::Builder::new();
        let z = pb
            .add_column(column::Column::bounded(0, 1_000, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x0 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let x1 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let x2 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let y0 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let y1 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let cap = pb
            .add_column(column::Column::bounded(0, 100, column::Integrality::Integer).unwrap())
            .unwrap();

        let clique_eo = pb
            .add_row(row::Row::equal(
                vec![(x0, 1), (x1, 1), (x2, 1)],
                1,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        // Omitted x2 gets weight 0 under clique_eo.
        let epi_row = pb
            .add_row(row::Row::at_least(
                vec![(z, 1), (x0, -12), (x1, -18)],
                0,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
        // Negated clique: y0 + y1 >= 1 <=> (1 - y0) + (1 - y1) <= 1 (AtMostOne).
        pb.add_row(row::Row::at_least(
            vec![(y0, 1), (y1, 1)],
            1,
            row::Origin::Model(row::Tag::new(2)),
        ))
        .unwrap();
        let cap_row = pb
            .add_row(row::Row::equal(
                vec![(cap, 1), (y0, -5), (y1, -7)],
                0,
                row::Origin::Model(row::Tag::new(3)),
            ))
            .unwrap();

        let obj = pb.objective(vec![(z, 1), (cap, 1)]).unwrap();
        pb.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = pb.build();
        let post = postsolve::Postsolve::identity();
        let mut work_clock =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
        let st = structure::extract(
            &prob,
            &[],
            &post,
            settings::StructureMode::Populate,
            &mut sched,
        )
        .unwrap();

        let epi_link = st
            .gub_links
            .records()
            .iter()
            .find(|l| l.row == epi_row)
            .expect("expected epigraph GUB link");
        assert_eq!(epi_link.target, z);
        assert_eq!(epi_link.clique_row, Some(clique_eo));
        assert_eq!(
            epi_link.clique_sense,
            lp_structure::graph::CliqueSense::ExactlyOne
        );
        assert_eq!(epi_link.terms.len(), 3);
        let w2 = epi_link
            .terms
            .iter()
            .find(|t| t.literal.column == x2)
            .map(|t| t.weight);
        assert_eq!(w2, Some(0));

        let cap_link = st
            .gub_links
            .records()
            .iter()
            .find(|l| l.row == cap_row)
            .expect("expected negated clique GUB link");
        assert_eq!(cap_link.target, cap);
        assert_eq!(cap_link.lower, Some(12));
        assert_eq!(cap_link.upper, Some(12));
        assert_eq!(
            cap_link.clique_sense,
            lp_structure::graph::CliqueSense::AtMostOne
        );
    }
}
