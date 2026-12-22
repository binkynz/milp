//! Verification and redundant-side dropping using clique-partitioned row activity spans.

use milp_core::clock;

use super::super::tighten;
use crate::{math, working};

pub(super) fn compute_clique_row_span(
    ws: &working::Working,
    terms: &[(u32, i64)],
    term_group: &[Option<usize>],
    groups: &[tighten::CliqueRowGroup],
) -> Option<(i128, usize, i128, usize)> {
    let mut clique_least = 0_i128;
    let mut open_least = 0_usize;
    let mut clique_most = 0_i128;
    let mut open_most = 0_usize;

    let mut acc_term = |slot: u32, a: i64| -> Option<()> {
        let idx = slot as usize;
        let (Some(&b), Some(&o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
            return Some(());
        };
        let a_w = i128::from(a);
        if a > 0 {
            if o.lower_open {
                open_least = open_least.saturating_add(1);
            } else {
                let term = a_w.checked_mul(i128::from(b.lower()))?;
                clique_least = clique_least.checked_add(term)?;
            }
            if o.upper_open {
                open_most = open_most.saturating_add(1);
            } else {
                let term = a_w.checked_mul(i128::from(b.upper()))?;
                clique_most = clique_most.checked_add(term)?;
            }
        } else {
            if o.upper_open {
                open_least = open_least.saturating_add(1);
            } else {
                let term = a_w.checked_mul(i128::from(b.upper()))?;
                clique_least = clique_least.checked_add(term)?;
            }
            if o.lower_open {
                open_most = open_most.saturating_add(1);
            } else {
                let term = a_w.checked_mul(i128::from(b.lower()))?;
                clique_most = clique_most.checked_add(term)?;
            }
        }
        Some(())
    };

    if let Some(tg) = term_group.get(..terms.len()) {
        for (&(slot, a), grp_opt) in terms.iter().zip(tg.iter()) {
            if grp_opt.is_some() || a == 0 {
                continue;
            }
            acc_term(slot, a)?;
        }
    } else {
        for (t_idx, &(slot, a)) in terms.iter().enumerate() {
            if term_group.get(t_idx).copied().flatten().is_some() || a == 0 {
                continue;
            }
            acc_term(slot, a)?;
        }
    }

    for grp in groups {
        clique_least = clique_least.checked_add(grp.min_contrib)?;
        clique_most = clique_most.checked_add(grp.max_contrib)?;
    }

    Some((clique_least, open_least, clique_most, open_most))
}

/// Verifies whether clique-partitioned slack extracted from `ws` justifies tightening
/// `col_slot` on open linear `row` to `new_coeff`.
pub(super) fn verify_row_coeff_tighten_with_cliques(
    ws: &working::Working,
    row: &working::WorkingRow,
    col_slot: u32,
    new_coeff: i64,
    clock: &mut clock::DetClock,
) -> bool {
    if !row.live
        || !matches!(row.guard, working::Guard::Open)
        || row.shadow_of_indicator.is_some()
        || row.terms.len() < 2
        || row.lower.is_none() == row.upper.is_none()
    {
        return false;
    }
    let Some((pos, old_a)) = row
        .terms
        .iter()
        .enumerate()
        .find_map(|(i, &(s, a))| (s == col_slot && a != 0).then_some((i, a)))
    else {
        return false;
    };
    if old_a.unsigned_abs() <= 1
        || !math::RowMath::is_unit_span_integer(
            col_slot as usize,
            &ws.cols.boxes,
            &ws.cols.opens,
            &ws.cols.kinds,
        )
    {
        return false;
    }
    let Some(&bounds) = ws.cols.boxes.get(col_slot as usize) else {
        return false;
    };
    if row
        .terms
        .iter()
        .filter(|&&(s, a)| a != 0 && ws.is_binary(s))
        .count()
        < 2
    {
        return false;
    }

    let extracted = super::super::extract_dedup_cliques(ws, false, None, clock);
    if extracted.cliques.records().is_empty() {
        return false;
    }
    let Some((col_cliques, tighten::ColumnIndexCoverage::Indexed)) =
        tighten::index_clique_columns(ws.cols.boxes.len(), &extracted.cliques, None, clock)
    else {
        return false;
    };
    let Some(groups) = super::assign_row_clique_groups(
        ws,
        row.orig_id,
        &row.terms,
        &col_cliques,
        &extracted.cliques,
        None,
        clock,
    ) else {
        return false;
    };
    if groups.is_empty() {
        return false;
    }

    let mut term_group: Vec<Option<usize>> = vec![None; row.terms.len()];
    for (g_idx, grp) in groups.iter().enumerate() {
        for &(t_idx, _, _, _) in &grp.terms {
            if let Some(slot) = term_group.get_mut(t_idx) {
                *slot = Some(g_idx);
            }
        }
    }
    let Some((clique_least, open_least, clique_most, open_most)) =
        compute_clique_row_span(ws, &row.terms, &term_group, &groups)
    else {
        return false;
    };

    let upper_side = match (row.lower, row.upper) {
        (None, Some(_)) if open_most == 0 => true,
        (Some(_), None) if open_least == 0 => false,
        _ => return false,
    };
    let span_anchor = if upper_side {
        clique_most
    } else {
        clique_least
    };
    let Some(m_slack) = tighten::compute_clique_term_slack(
        pos,
        old_a,
        upper_side,
        &term_group,
        &groups,
        span_anchor,
    ) else {
        return false;
    };
    math::RowMath::try_step_unit_span_tighten_with_slack(
        (row.lower, row.upper),
        m_slack,
        bounds.lower(),
        old_a,
    )
    .is_some_and(|step| step.new_coeff == new_coeff)
}

/// Drops one side of a two-sided open linear row if proven redundant by either its
/// box span or clique-backed activity bounds (preserving backing-row guards).
pub(super) fn drop_redundant_row_side(
    ws: &mut working::Working,
    r_idx: usize,
    clock: &mut clock::DetClock,
) -> bool {
    let Some(row_ref) = ws.form.rows.get(r_idx) else {
        return false;
    };
    if !row_ref.live
        || !matches!(row_ref.guard, working::Guard::Open)
        || row_ref.shadow_of_indicator.is_some()
        || row_ref.lower.is_none()
        || row_ref.upper.is_none()
    {
        return false;
    }
    let (Some(lo), Some(hi)) = (row_ref.lower, row_ref.upper) else {
        return false;
    };
    let row_orig_id = row_ref.orig_id;
    let terms_len = row_ref.terms.len();
    if let Some(span) = math::Span::over(&row_ref.terms, &ws.cols.boxes, &ws.cols.opens) {
        let upper_red = span.open_most == 0 && span.most <= hi;
        let lower_red = span.open_least == 0 && span.least >= lo;
        if upper_red != lower_red
            && let Some(r_mut) = ws.form.rows.get_mut(r_idx)
        {
            if upper_red {
                r_mut.upper = None;
            } else {
                r_mut.lower = None;
            }
            ws.mark_row_dirty(r_idx);
            return true;
        }
    }
    if row_orig_id.is_none() || terms_len < 2 || ws.cliques.backing_rows.contains(&r_idx) {
        return false;
    }
    let extracted = super::super::extract_dedup_cliques(ws, false, None, clock);
    if extracted.cliques.records().is_empty() {
        return false;
    }
    let Some((col_cliques, tighten::ColumnIndexCoverage::Indexed)) =
        tighten::index_clique_columns(ws.cols.boxes.len(), &extracted.cliques, None, clock)
    else {
        return false;
    };
    let Some(row_terms_ref) = ws.form.rows.get(r_idx).map(|r| &r.terms) else {
        return false;
    };
    let Some(groups) = super::assign_row_clique_groups(
        ws,
        row_orig_id,
        row_terms_ref,
        &col_cliques,
        &extracted.cliques,
        None,
        clock,
    ) else {
        return false;
    };
    if groups.is_empty() {
        return false;
    }
    let Some(backing) = tighten::clique_backing_rows(ws, &extracted.cliques, &groups, row_orig_id)
    else {
        return false;
    };
    let mut term_group: Vec<Option<usize>> = vec![None; row_terms_ref.len()];
    for (g_idx, grp) in groups.iter().enumerate() {
        for &(t_idx, _, _, _) in &grp.terms {
            if let Some(slot) = term_group.get_mut(t_idx) {
                *slot = Some(g_idx);
            }
        }
    }
    let Some((clique_least, open_least, clique_most, open_most)) =
        compute_clique_row_span(ws, row_terms_ref, &term_group, &groups)
    else {
        return false;
    };
    let upper_red = open_most == 0 && clique_most <= hi;
    let lower_red = open_least == 0 && clique_least >= lo;
    if upper_red == lower_red {
        return false;
    }
    if let Some(r_mut) = ws.form.rows.get_mut(r_idx)
        && r_mut.live
    {
        if upper_red {
            r_mut.upper = None;
        } else {
            r_mut.lower = None;
        }
        ws.mark_row_dirty(r_idx);
        ws.cliques.weakened_rows.insert(r_idx);
        ws.cliques.backing_rows.extend(backing);
        return true;
    }
    false
}
