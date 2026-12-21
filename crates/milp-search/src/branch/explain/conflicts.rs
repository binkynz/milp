//! Propagation conflict explanation translating linear, indicator, cardinality, implication,
//! and global all-levels clique witnesses into normalized conflict clauses.

use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_model::kernel::{model, propagation, structure, trail as kernel_trail};

use super::{
    TermAntecedent, compute_row_extrema, explain_linear_conflict, negate_residual_term,
    residual_bound_side,
};
use crate::branch::{trail, validity_guard};

/// Extracts an initial conflicting clause from an infeasible constraint or structural witness.
#[must_use]
pub fn explain_propagation_conflict(
    km: &model::Model,
    st: Option<&structure::Structure>,
    branch_trail: &trail::BranchTrail,
    constraint: Option<constraint::Id>,
    witness: Option<propagation::ConflictWitness>,
) -> Option<(Vec<kernel_trail::Literal>, bool)> {
    match witness {
        Some(propagation::ConflictWitness::Constraint { id }) => {
            explain_constraint_conflict(km, branch_trail, id)
        }
        Some(propagation::ConflictWitness::Implication { edge_index }) => {
            explain_implication_conflict(km, st?, branch_trail, edge_index)
        }
        Some(propagation::ConflictWitness::Clique { clique_index }) => {
            explain_clique_conflict(km, st?, branch_trail, clique_index)
        }
        None => explain_constraint_conflict(km, branch_trail, constraint?),
    }
}

fn explain_constraint_conflict(
    km: &model::Model,
    branch_trail: &trail::BranchTrail,
    cid: constraint::Id,
) -> Option<(Vec<kernel_trail::Literal>, bool)> {
    let level_scoped = validity_guard::constraint_is_level_scoped(km, cid);
    let (lits, tainted) = match km.constraint_slot(cid)? {
        model::ConstraintSlot::Linear(row_slot) => {
            explain_linear_conflict(km, branch_trail, row_slot)?
        }
        model::ConstraintSlot::Indicator(ind_slot) => {
            explain_indicator_conflict(km, branch_trail, ind_slot)?
        }
        model::ConstraintSlot::Cardinality(card_slot) => {
            explain_cardinality_conflict(km, branch_trail, card_slot)?
        }
    };
    Some((lits, tainted || level_scoped))
}

fn explain_indicator_conflict(
    km: &model::Model,
    branch_trail: &trail::BranchTrail,
    ind_slot: usize,
) -> Option<(Vec<kernel_trail::Literal>, bool)> {
    let ind = km.indicators().get(ind_slot)?;
    if !km
        .columns()
        .get(ind.literal.slot())
        .is_some_and(|c| c.binary)
    {
        return None;
    }
    let lit_box = branch_trail.box_of(ind.literal)?;
    let terms = km.indicator_terms(ind_slot);
    let (min_act, free_min, max_act, free_max) = compute_row_extrema(terms, branch_trail)?;
    let (lo, hi) = ind.range.bounds();

    let active_lit = kernel_trail::Literal::from_indicator(ind.literal, ind.active_on);
    let inactive_lit = kernel_trail::Literal::from_indicator(ind.literal, ind.active_on.other());

    if ind.mode.includes_if() && active_lit.holds_in(lit_box) {
        let lower_violated = lo.is_some_and(|l| free_max == 0 && max_act < i128::from(l));
        let upper_violated = hi.is_some_and(|h| free_min == 0 && min_act > i128::from(h));
        if lower_violated || upper_violated {
            let active_side = active_lit.side;
            if branch_trail.origin_of(ind.literal, active_side) == trail::BoxOrigin::Steered {
                return None;
            }
            let mut lits = Vec::with_capacity(terms.len().saturating_add(1));
            lits.push(inactive_lit);
            let mut tainted = branch_trail.is_sym_tainted(ind.literal, active_side);
            for &term in terms {
                if term.coeff == 0 {
                    continue;
                }
                let side_used = residual_bound_side(lower_violated, term.coeff);
                match negate_residual_term(km, branch_trail, term.column, side_used)? {
                    TermAntecedent::OmittedRootContinuous => {}
                    TermAntecedent::Literal { lit, tainted: t } => {
                        tainted |= t;
                        lits.push(lit);
                    }
                }
            }
            return Some((kernel_trail::normalize_disjunction(&lits), tainted));
        }
    }

    if ind.mode.includes_only_if() && inactive_lit.holds_in(lit_box) {
        let lower_guaranteed = lo.is_none_or(|l| free_min == 0 && min_act >= i128::from(l));
        let upper_guaranteed = hi.is_none_or(|h| free_max == 0 && max_act <= i128::from(h));
        if lower_guaranteed && upper_guaranteed {
            let inactive_side = inactive_lit.side;
            if branch_trail.origin_of(ind.literal, inactive_side) == trail::BoxOrigin::Steered {
                return None;
            }
            let mut lits = Vec::with_capacity(terms.len().saturating_mul(2).saturating_add(1));
            lits.push(active_lit);
            let mut tainted = branch_trail.is_sym_tainted(ind.literal, inactive_side);
            for &term in terms {
                if term.coeff == 0 {
                    continue;
                }
                if lo.is_some() {
                    let side_used = residual_bound_side(false, term.coeff);
                    match negate_residual_term(km, branch_trail, term.column, side_used)? {
                        TermAntecedent::OmittedRootContinuous => {}
                        TermAntecedent::Literal { lit, tainted: t } => {
                            tainted |= t;
                            lits.push(lit);
                        }
                    }
                }
                if hi.is_some() {
                    let side_used = residual_bound_side(true, term.coeff);
                    match negate_residual_term(km, branch_trail, term.column, side_used)? {
                        TermAntecedent::OmittedRootContinuous => {}
                        TermAntecedent::Literal { lit, tainted: t } => {
                            tainted |= t;
                            lits.push(lit);
                        }
                    }
                }
            }
            return Some((kernel_trail::normalize_disjunction(&lits), tainted));
        }
    }

    None
}

fn explain_cardinality_conflict(
    km: &model::Model,
    branch_trail: &trail::BranchTrail,
    card_slot: usize,
) -> Option<(Vec<kernel_trail::Literal>, bool)> {
    let card = km.cardinalities().get(card_slot)?;
    let cols = km.cardinality_columns(card_slot);
    let needs_at_most = matches!(
        card.sense,
        constraint::CardinalitySense::AtMost | constraint::CardinalitySense::Equal
    );
    let needs_at_least = matches!(
        card.sense,
        constraint::CardinalitySense::AtLeast | constraint::CardinalitySense::Equal
    );

    let mut fixed_ones = 0_u32;
    let mut max_possible_ones = 0_u32;
    for &col in cols {
        let col_spec = km.columns().get(col.slot())?;
        if col_spec.integrality != column::Integrality::Integer {
            return None;
        }
        let cbox = branch_trail.box_of(col)?;
        if matches!(cbox.lower, domain::Endpoint::Finite(v) if v >= 1) {
            fixed_ones = fixed_ones.saturating_add(1);
        }
        if !matches!(cbox.upper, domain::Endpoint::Finite(v) if v <= 0) {
            max_possible_ones = max_possible_ones.saturating_add(1);
        }
    }

    if needs_at_most && fixed_ones > card.rhs {
        let mut lits = Vec::with_capacity(cols.len());
        let mut tainted = false;
        for &col in cols {
            let cbox = branch_trail.box_of(col)?;
            if let Some(lo) = cbox.lower.finite()
                && lo >= 1
            {
                if branch_trail.origin_of(col, domain::Side::Lower) == trail::BoxOrigin::Steered {
                    return None;
                }
                tainted |= branch_trail.is_sym_tainted(col, domain::Side::Lower);
                lits.push(kernel_trail::Literal::upper(col, lo.checked_sub(1)?));
            }
        }
        return (!lits.is_empty()).then(|| (kernel_trail::normalize_disjunction(&lits), tainted));
    }

    if needs_at_least && max_possible_ones < card.rhs {
        let mut lits = Vec::with_capacity(cols.len());
        let mut tainted = false;
        for &col in cols {
            let cbox = branch_trail.box_of(col)?;
            if let Some(hi) = cbox.upper.finite()
                && hi <= 0
            {
                if branch_trail.origin_of(col, domain::Side::Upper) == trail::BoxOrigin::Steered {
                    return None;
                }
                tainted |= branch_trail.is_sym_tainted(col, domain::Side::Upper);
                lits.push(kernel_trail::Literal::lower(col, hi.checked_add(1)?));
            }
        }
        return (!lits.is_empty()).then(|| (kernel_trail::normalize_disjunction(&lits), tainted));
    }

    None
}

fn explain_implication_conflict(
    km: &model::Model,
    st: &structure::Structure,
    branch_trail: &trail::BranchTrail,
    edge_index: usize,
) -> Option<(Vec<kernel_trail::Literal>, bool)> {
    let edge = st.implications.edges().get(edge_index)?;
    if !validity_guard::is_global_all_levels(edge.validity) {
        return None;
    }
    let tbox = branch_trail.box_of(edge.trigger.column)?;
    if !edge.trigger.holds_in(tbox)
        || branch_trail.origin_of(edge.trigger.column, edge.trigger.side)
            == trail::BoxOrigin::Steered
    {
        return None;
    }
    let neg_trigger = edge.trigger.negated_integer(km.columns())?;

    let ibox = branch_trail.box_of(edge.implied.column)?;
    let implied_falsified_side = edge.implied.side.other();
    if !edge.implied.falsified_by(ibox)
        || branch_trail.origin_of(edge.implied.column, implied_falsified_side)
            == trail::BoxOrigin::Steered
    {
        return None;
    }

    let tainted = branch_trail.is_sym_tainted(edge.trigger.column, edge.trigger.side)
        | branch_trail.is_sym_tainted(edge.implied.column, implied_falsified_side);

    Some((
        kernel_trail::normalize_disjunction(&[neg_trigger, edge.implied]),
        tainted,
    ))
}

pub(super) fn explain_clique_conflict(
    km: &model::Model,
    st: &structure::Structure,
    branch_trail: &trail::BranchTrail,
    clique_index: usize,
) -> Option<(Vec<kernel_trail::Literal>, bool)> {
    let rec = st.cliques.records().get(clique_index)?;
    if !validity_guard::is_global_all_levels(rec.validity) {
        return None;
    }

    let mut true_members = Vec::new();
    let mut non_false_count = 0_usize;
    for &member in &rec.members {
        if !km
            .columns()
            .get(member.column.slot())
            .is_some_and(|c| c.binary)
        {
            return None;
        }
        let cbox = branch_trail.box_of(member.column)?;
        let lit = member.to_trail_literal();
        if lit.holds_in(cbox) {
            true_members.push(member);
        }
        if !lit.falsified_by(cbox) {
            non_false_count = non_false_count.saturating_add(1);
        }
    }

    if true_members.len() > 1 {
        let mut lits = Vec::with_capacity(2);
        let mut tainted = false;
        for member in true_members {
            let lit = member.to_trail_literal();
            if branch_trail.origin_of(member.column, lit.side) == trail::BoxOrigin::Steered {
                continue;
            }
            tainted |= branch_trail.is_sym_tainted(member.column, lit.side);
            lits.push(member.negated().to_trail_literal());
            if lits.len() == 2 {
                break;
            }
        }
        return (lits.len() == 2).then(|| (kernel_trail::normalize_disjunction(&lits), tainted));
    }

    if rec.sense == structure::CliqueSense::ExactlyOne && non_false_count == 0 {
        let mut lits = Vec::with_capacity(rec.members.len());
        let mut tainted = false;
        for &member in &rec.members {
            let lit = member.to_trail_literal();
            let falsified_side = lit.side.other();
            if branch_trail.origin_of(member.column, falsified_side) == trail::BoxOrigin::Steered {
                return None;
            }
            tainted |= branch_trail.is_sym_tainted(member.column, falsified_side);
            lits.push(lit);
        }
        return (!lits.is_empty()).then(|| (kernel_trail::normalize_disjunction(&lits), tainted));
    }

    None
}
