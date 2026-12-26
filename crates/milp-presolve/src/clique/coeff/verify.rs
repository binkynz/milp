//! Verification of coefficient tightening using clique-partitioned row activity spans.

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

/// Verifies whether the slack `row` keeps under `cliques` justifies tightening `col_slot` to
/// `new_coeff`.
pub(super) fn verify_row_coeff_tighten_with_cliques(
    ws: &working::Working,
    row: &working::WorkingRow,
    col_slot: u32,
    new_coeff: i64,
    cliques: &super::IndexedCliques,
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

    let Some(groups) = super::assign_row_clique_groups(
        ws,
        row.orig_id,
        &row.terms,
        &cliques.columns,
        &cliques.table,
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
