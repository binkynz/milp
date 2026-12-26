//! Unit-clique, two-variable VUB, and binary-implication extraction helpers.

use std::collections::BTreeSet;

use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_core::space::validity;
use milp_core::util;

use crate::kernel::{model, structure_vub, trail};

/// Trigger and implied literal of an implication as `(column, side, value)` triples.
pub(super) type ImplicationKey = (column::Id, domain::Side, i64, column::Id, domain::Side, i64);

pub(super) fn insert_unique_implication(
    table: &mut super::ImplicationTable,
    seen: &mut BTreeSet<ImplicationKey>,
    edge: super::ImplicationEdge,
) {
    if edge.trigger.column == edge.implied.column {
        return;
    }
    let key = (
        edge.trigger.column,
        edge.trigger.side,
        edge.trigger.value,
        edge.implied.column,
        edge.implied.side,
        edge.implied.value,
    );
    if seen.insert(key) {
        let _ = table.insert(edge);
    }
}

pub(super) fn try_extract_unit_clique(
    terms: &[model::CsrTerm],
    range: domain::Range,
    cols: &[model::ColumnSpec],
) -> Option<(super::CliqueSense, Vec<super::BinaryLiteral>)> {
    if terms.len() < 2 {
        return None;
    }

    // First scan all +/-1 binary coefficients before testing RHS against `1 - |N|` or `|P| - 1`.
    let mut pos_count = 0_i64;
    let mut neg_count = 0_i64;
    let mut members = Vec::with_capacity(terms.len());
    for term in terms {
        let spec = cols.get(term.column.slot())?;
        if !spec.binary {
            return None;
        }
        if term.coeff == 1 {
            pos_count = pos_count.checked_add(1)?;
            members.push(super::BinaryLiteral::new(
                term.column,
                super::BinaryPolarity::One,
            ));
        } else if term.coeff == -1 {
            neg_count = neg_count.checked_add(1)?;
            members.push(super::BinaryLiteral::new(
                term.column,
                super::BinaryPolarity::Zero,
            ));
        } else {
            return None;
        }
    }

    let (lo, hi) = range.bounds();
    // Upper-side clique: `sum_{i in P} x_i - sum_{j in N} x_j <= 1 - |N|`.
    if let Some(rhs_hi) = 1_i64.checked_sub(neg_count)
        && hi == Some(rhs_hi)
    {
        let sense = if lo == Some(rhs_hi) {
            super::CliqueSense::ExactlyOne
        } else {
            super::CliqueSense::AtMostOne
        };
        return Some((sense, members));
    }

    // Lower-side clique: `sum_{i in P} x_i - sum_{j in N} x_j >= |P| - 1`
    // <=> `sum_{i in P} (1 - x_i) + sum_{j in N} x_j <= 1`.
    if let Some(rhs_lo) = pos_count.checked_sub(1)
        && lo == Some(rhs_lo)
    {
        let sense = if hi == Some(rhs_lo) {
            super::CliqueSense::ExactlyOne
        } else {
            super::CliqueSense::AtMostOne
        };
        for m in &mut members {
            *m = m.negated();
        }
        return Some((sense, members));
    }

    None
}

pub(super) struct TwoVarRowContext<'a> {
    pub(super) terms: &'a [model::CsrTerm],
    pub(super) range: domain::Range,
    pub(super) row_id: constraint::Id,
    pub(super) cols: &'a [model::ColumnSpec],
    pub(super) is_unit_clique: bool,
    pub(super) validity: validity::Validity,
}

pub(super) fn extract_two_var_vubs_and_implications(
    ctx: TwoVarRowContext<'_>,
    out: &mut super::Structure,
    seen_imps: &mut BTreeSet<ImplicationKey>,
) {
    let (Some(t0), Some(t1)) = (ctx.terms.first(), ctx.terms.get(1)) else {
        return;
    };
    if t0.column == t1.column || t0.coeff == 0 || t1.coeff == 0 {
        return;
    }
    let b0 = ctx.cols.get(t0.column.slot()).is_some_and(|c| c.binary);
    let b1 = ctx.cols.get(t1.column.slot()).is_some_and(|c| c.binary);
    if !b0 && !b1 {
        return;
    }

    if ctx.is_unit_clique {
        // Unit cliques are already tracked in `out.cliques` and handled directly
        // by propagation without duplicating binary edges.
        return;
    }

    let pairs: [(model::CsrTerm, model::CsrTerm); 2] = if b0 && b1 {
        [(*t0, *t1), (*t1, *t0)]
    } else if b0 {
        [(*t0, *t1), (*t0, *t1)]
    } else {
        [(*t1, *t0), (*t1, *t0)]
    };
    let pair_count = if b0 && b1 { 2_usize } else { 1_usize };
    let (lo, hi) = ctx.range.bounds();

    for &(bin_term, var_term) in pairs.iter().take(pair_count) {
        let Some(var_spec) = ctx.cols.get(var_term.column.slot()) else {
            continue;
        };
        let is_int = var_spec.integrality == column::Integrality::Integer;

        let extracted_vub = if let Some(vub) =
            structure_vub::try_extract_vub_pair(bin_term, var_term, (lo, hi), is_int, ctx.validity)
        {
            out.vubs.insert(vub);
            true
        } else {
            false
        };
        if extracted_vub && (!b0 || !b1) {
            // Pure non-binary VUB rows are already stored in `out.vubs` and linear propagation;
            // skip emitting weaker `out.implications` copies that would double-count in cuts.
            continue;
        }

        // Emit VLB and non-unit binary-binary implication edges for `bin = 0` and `bin = 1`.
        let a_bin = i128::from(bin_term.coeff);
        let a_var = i128::from(var_term.coeff);
        for bin_val in [0_i64, 1_i64] {
            let Some(shift) = a_bin.checked_mul(i128::from(bin_val)) else {
                continue;
            };
            let rem_lo = lo.map(i128::from).and_then(|l| l.checked_sub(shift));
            let rem_hi = hi.map(i128::from).and_then(|h| h.checked_sub(shift));
            let trigger = if bin_val == 1 {
                trail::Literal::lower(bin_term.column, 1)
            } else {
                trail::Literal::upper(bin_term.column, 0)
            };

            let lb_num = if a_var > 0 { rem_lo } else { rem_hi };
            if let Some(num) = lb_num
                && let Some(raw_lb) = if is_int {
                    util::ceil_div_i128(num, a_var)
                } else {
                    util::floor_div_i128(num, a_var)
                }
                && domain::Bounds::admits(raw_lb)
                && let Ok(val) = i64::try_from(raw_lb)
                && var_spec.lower.finite().is_none_or(|cur_lo| val > cur_lo)
            {
                insert_unique_implication(
                    &mut out.implications,
                    seen_imps,
                    super::ImplicationEdge {
                        trigger,
                        implied: trail::Literal::lower(var_term.column, val),
                        support: Some(ctx.row_id),
                        validity: ctx.validity,
                    },
                );
            }

            let ub_num = if a_var > 0 { rem_hi } else { rem_lo };
            if let Some(num) = ub_num
                && let Some(raw_ub) = if is_int {
                    util::floor_div_i128(num, a_var)
                } else {
                    util::ceil_div_i128(num, a_var)
                }
                && domain::Bounds::admits(raw_ub)
                && let Ok(val) = i64::try_from(raw_ub)
                && var_spec.upper.finite().is_none_or(|cur_hi| val < cur_hi)
            {
                insert_unique_implication(
                    &mut out.implications,
                    seen_imps,
                    super::ImplicationEdge {
                        trigger,
                        implied: trail::Literal::upper(var_term.column, val),
                        support: Some(ctx.row_id),
                        validity: ctx.validity,
                    },
                );
            }
        }
    }
}
