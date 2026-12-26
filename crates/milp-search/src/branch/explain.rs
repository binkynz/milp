//! Conflict antecedent reconstruction translating kernel trail propagation reasons into
//! normalized disjunctive conflict clauses for 1-UIP resolution.

use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_model::kernel::{model, structure, trail as kernel_trail};

use crate::branch::{trail, validity_guard};

mod conflicts;
mod context;
mod propagate;
pub use conflicts::explain_propagation_conflict;
pub use context::{PropagateBounds, PropagateEngine, PropagateOutput};
pub use propagate::{
    PropagateNodeState, propagate_remaining_fixpoints, tighten_and_propagate_node,
};

/// Extracts an initial conflicting clause from an infeasible linear constraint `row_slot`.
#[must_use]
pub fn explain_linear_conflict(
    km: &model::Model,
    branch_trail: &trail::BranchTrail,
    row_slot: usize,
) -> Option<(Vec<kernel_trail::Literal>, bool)> {
    let row = km.linear_rows().get(row_slot)?;
    let terms = km.linear_terms(row_slot);
    if terms.is_empty() {
        return None;
    }

    let (min_act, free_min, max_act, free_max) = compute_row_extrema(terms, branch_trail)?;
    let (lo, hi) = row.range.bounds();
    let lower_violated = lo.is_some_and(|l| free_max == 0 && max_act < i128::from(l));
    let upper_violated = hi.is_some_and(|h| free_min == 0 && min_act > i128::from(h));
    if !lower_violated && !upper_violated {
        return None;
    }

    let mut lits = Vec::with_capacity(terms.len());
    let mut tainted = false;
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

    if lits.is_empty() {
        None
    } else {
        Some((kernel_trail::normalize_disjunction(&lits), tainted))
    }
}

/// Result of explaining a single bound tightening on [`trail::BranchTrail`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExplainOutcome {
    /// Antecedent disjunction (`derived_literal \/ premises...`) reconstructed in full.
    Antecedent {
        /// Clause literals containing the derived literal plus all negated premise bounds.
        literals: Vec<kernel_trail::Literal>,
        /// Whether any premise depended on symmetry-tainted or steered bounds.
        tainted: bool,
    },
    /// Bound came from an unexplainable local/objective/tainted source that cannot be resolved
    /// backward into a universally valid clause.
    Unexplainable,
}

/// Explains why `derived_lit` (`(col, side, val)`) was implied under `reason` given active
/// trail bounds and canonical `km`/`st`.
#[must_use]
pub fn explain_trail_bound(
    km: &model::Model,
    st: Option<&structure::Structure>,
    branch_trail: &trail::BranchTrail,
    derived_lit: kernel_trail::Literal,
    reason: kernel_trail::TrailReason,
) -> ExplainOutcome {
    if branch_trail.origin_of(derived_lit.column, derived_lit.side) == trail::BoxOrigin::Steered {
        return ExplainOutcome::Unexplainable;
    }

    match reason {
        kernel_trail::TrailReason::Constraint { id } => {
            let level_scoped = validity_guard::constraint_is_level_scoped(km, id);
            let out = match km.constraint_slot(id) {
                Some(model::ConstraintSlot::Linear(row_slot)) => explain_linear_terms(
                    km,
                    branch_trail,
                    km.linear_terms(row_slot),
                    derived_lit,
                    None,
                ),
                Some(model::ConstraintSlot::Indicator(ind_slot)) => {
                    explain_indicator_bound(km, branch_trail, ind_slot, derived_lit)
                }
                Some(model::ConstraintSlot::Cardinality(card_slot)) => {
                    explain_cardinality(km, branch_trail, card_slot, derived_lit)
                }
                None => ExplainOutcome::Unexplainable,
            };
            match (out, level_scoped) {
                (
                    ExplainOutcome::Antecedent {
                        literals,
                        tainted: _,
                    },
                    true,
                ) => ExplainOutcome::Antecedent {
                    literals,
                    tainted: true,
                },
                (other, _) => other,
            }
        }
        kernel_trail::TrailReason::Implication { trigger } => {
            let Some(st) = st else {
                return ExplainOutcome::Unexplainable;
            };
            if !km.columns().get(trigger.slot()).is_some_and(|c| c.binary) {
                return ExplainOutcome::Unexplainable;
            }
            let Some(tbox) = branch_trail.box_of(trigger) else {
                return ExplainOutcome::Unexplainable;
            };
            let Some(tval) = tbox.fixed_value() else {
                return ExplainOutcome::Unexplainable;
            };
            let (trigger_side, neg_trigger) = match tval {
                0 => (
                    domain::Side::Upper,
                    kernel_trail::Literal::lower(trigger, 1),
                ),
                1 => (
                    domain::Side::Lower,
                    kernel_trail::Literal::upper(trigger, 0),
                ),
                _ => return ExplainOutcome::Unexplainable,
            };
            if branch_trail.origin_of(trigger, trigger_side) == trail::BoxOrigin::Steered {
                return ExplainOutcome::Unexplainable;
            }
            let Some(edge_validity) = validity_guard::matching_implication_validity(
                st,
                trigger,
                trigger_side,
                tval,
                derived_lit,
            ) else {
                return ExplainOutcome::Unexplainable;
            };
            let taint = branch_trail.is_sym_tainted(trigger, trigger_side)
                || !validity_guard::is_global_all_levels(edge_validity);

            ExplainOutcome::Antecedent {
                literals: vec![derived_lit, neg_trigger],
                tainted: taint,
            }
        }
        kernel_trail::TrailReason::Clique { index } => {
            let Some(st) = st else {
                return ExplainOutcome::Unexplainable;
            };
            explain_clique_bound(km, st, branch_trail, derived_lit, index)
        }
        kernel_trail::TrailReason::Decision
        | kernel_trail::TrailReason::Root
        | kernel_trail::TrailReason::Clause { .. }
        | kernel_trail::TrailReason::ObjectiveCutoff { .. }
        | kernel_trail::TrailReason::Symmetry => ExplainOutcome::Unexplainable,
    }
}

fn explain_indicator_bound(
    km: &model::Model,
    branch_trail: &trail::BranchTrail,
    ind_slot: usize,
    derived_lit: kernel_trail::Literal,
) -> ExplainOutcome {
    let Some(ind) = km.indicators().get(ind_slot) else {
        return ExplainOutcome::Unexplainable;
    };
    if derived_lit.column == ind.literal {
        return ExplainOutcome::Unexplainable;
    }
    let Some(lit_fixed) = branch_trail
        .box_of(ind.literal)
        .and_then(|b| b.fixed_value())
    else {
        return ExplainOutcome::Unexplainable;
    };
    let uses_active_trigger = match ind.mode {
        constraint::IndicatorMode::If if lit_fixed == ind.active_on.value() => true,
        constraint::IndicatorMode::OnlyIf if lit_fixed == ind.active_on.other().value() => false,
        constraint::IndicatorMode::Iff if lit_fixed == ind.active_on.value() => true,
        constraint::IndicatorMode::Iff if lit_fixed == ind.active_on.other().value() => false,
        _ => return ExplainOutcome::Unexplainable,
    };
    let terms = km.indicator_terms(ind_slot);
    let coeff_target = terms
        .iter()
        .filter(|t| t.column == derived_lit.column)
        .fold(0_i64, |a, t| a.saturating_add(t.coeff));
    if coeff_target == 0 {
        return ExplainOutcome::Unexplainable;
    }
    let uses_row_lower = match derived_lit.side {
        domain::Side::Lower => coeff_target > 0,
        domain::Side::Upper => coeff_target < 0,
    };
    let polarity_ok = if uses_active_trigger {
        let (lo, hi) = ind.range.bounds();
        if uses_row_lower {
            lo.is_some()
        } else {
            hi.is_some()
        }
    } else {
        let is_int = |c: column::Id| {
            km.columns()
                .get(c.slot())
                .is_some_and(|col| col.integrality == column::Integrality::Integer)
        };
        is_int(derived_lit.column)
            && terms.iter().all(|t| t.coeff == 0 || is_int(t.column))
            && if uses_row_lower {
                matches!(ind.range, domain::Range::AtMost(_))
            } else {
                matches!(ind.range, domain::Range::AtLeast(_))
            }
    };
    if !polarity_ok {
        return ExplainOutcome::Unexplainable;
    }
    let trigger_premise_side =
        if uses_active_trigger == (ind.active_on == constraint::ActiveOn::One) {
            domain::Side::Lower
        } else {
            domain::Side::Upper
        };
    if branch_trail.origin_of(ind.literal, trigger_premise_side) == trail::BoxOrigin::Steered {
        return ExplainOutcome::Unexplainable;
    }
    let trigger_tainted = branch_trail.is_sym_tainted(ind.literal, trigger_premise_side);
    let trigger_lit = match trigger_premise_side {
        domain::Side::Lower => kernel_trail::Literal::upper(ind.literal, 0),
        domain::Side::Upper => kernel_trail::Literal::lower(ind.literal, 1),
    };
    explain_linear_terms(
        km,
        branch_trail,
        terms,
        derived_lit,
        Some((trigger_lit, trigger_tainted)),
    )
}

enum TermAntecedent {
    OmittedRootContinuous,
    Literal {
        lit: kernel_trail::Literal,
        tainted: bool,
    },
}

fn residual_bound_side(uses_row_lower: bool, coeff: i64) -> domain::Side {
    if uses_row_lower == (coeff > 0) {
        domain::Side::Upper
    } else {
        domain::Side::Lower
    }
}

fn negate_residual_term(
    km: &model::Model,
    branch_trail: &trail::BranchTrail,
    col: column::Id,
    side_used: domain::Side,
) -> Option<TermAntecedent> {
    let col_spec = km.columns().get(col.slot())?;
    let cbox = branch_trail.box_of(col)?;
    let bound_val = match side_used {
        domain::Side::Lower => cbox.lower.finite()?,
        domain::Side::Upper => cbox.upper.finite()?,
    };
    if branch_trail.origin_of(col, side_used) == trail::BoxOrigin::Steered {
        return None;
    }
    if col_spec.integrality != column::Integrality::Integer {
        // Continuous bounds lack discrete negated literals `x >= v + 1` / `x <= v - 1`, so a
        // continuous variable can be omitted ONLY if its active bound equals its global
        // un-steered root model bound.
        let root_ep = match side_used {
            domain::Side::Lower => col_spec.lower,
            domain::Side::Upper => col_spec.upper,
        };
        if root_ep != domain::Endpoint::Finite(bound_val) {
            return None;
        }
        return Some(TermAntecedent::OmittedRootContinuous);
    }
    let neg_lit = match side_used {
        domain::Side::Upper => kernel_trail::Literal::lower(col, bound_val.checked_add(1)?),
        domain::Side::Lower => kernel_trail::Literal::upper(col, bound_val.checked_sub(1)?),
    };
    let tainted = branch_trail.is_sym_tainted(col, side_used);
    Some(TermAntecedent::Literal {
        lit: neg_lit,
        tainted,
    })
}

fn explain_clique_bound(
    km: &model::Model,
    st: &structure::Structure,
    branch_trail: &trail::BranchTrail,
    derived_lit: kernel_trail::Literal,
    clique_index: usize,
) -> ExplainOutcome {
    let Some(rec) = st.cliques.records().get(clique_index) else {
        return ExplainOutcome::Unexplainable;
    };
    let mut tainted = validity_guard::clique_is_non_global(st, clique_index);

    if let Some(derived_pos) = rec
        .members
        .iter()
        .position(|m| m.negated().to_trail_literal() == derived_lit)
    {
        let mut best_true: Option<(u32, bool, kernel_trail::Literal)> = None;
        for (pos, &member) in rec.members.iter().enumerate() {
            if pos == derived_pos || member.column == derived_lit.column {
                continue;
            }
            if !km
                .columns()
                .get(member.column.slot())
                .is_some_and(|c| c.binary)
            {
                continue;
            }
            let Some(mbox) = branch_trail.box_of(member.column) else {
                continue;
            };
            let lit = member.to_trail_literal();
            if !lit.holds_in(mbox)
                || branch_trail.origin_of(member.column, lit.side) == trail::BoxOrigin::Steered
            {
                continue;
            }
            let depth = branch_trail
                .kernel()
                .premise_depth(member.column, lit.side, lit.value);
            let m_tainted = branch_trail.is_sym_tainted(member.column, lit.side);
            let neg_true = member.negated().to_trail_literal();
            if best_true.is_none_or(|(best_d, _, _)| depth < best_d) {
                best_true = Some((depth, m_tainted, neg_true));
            }
        }
        if let Some((_, m_tainted, neg_true)) = best_true {
            return ExplainOutcome::Antecedent {
                literals: kernel_trail::normalize_disjunction(&[derived_lit, neg_true]),
                tainted: tainted | m_tainted,
            };
        }
    }

    if rec.sense == structure::CliqueSense::ExactlyOne
        && let Some(only_pos) = rec
            .members
            .iter()
            .position(|m| m.to_trail_literal() == derived_lit)
    {
        let mut lits = Vec::with_capacity(rec.members.len());
        lits.push(derived_lit);
        for (pos, &member) in rec.members.iter().enumerate() {
            if pos == only_pos {
                continue;
            }
            if !km
                .columns()
                .get(member.column.slot())
                .is_some_and(|c| c.binary)
            {
                return ExplainOutcome::Unexplainable;
            }
            let Some(mbox) = branch_trail.box_of(member.column) else {
                return ExplainOutcome::Unexplainable;
            };
            let lit = member.to_trail_literal();
            let falsified_side = lit.side.other();
            if !lit.falsified_by(mbox)
                || branch_trail.origin_of(member.column, falsified_side)
                    == trail::BoxOrigin::Steered
            {
                return ExplainOutcome::Unexplainable;
            }
            tainted |= branch_trail.is_sym_tainted(member.column, falsified_side);
            lits.push(lit);
        }
        return ExplainOutcome::Antecedent {
            literals: kernel_trail::normalize_disjunction(&lits),
            tainted,
        };
    }

    ExplainOutcome::Unexplainable
}

fn explain_linear_terms(
    km: &model::Model,
    branch_trail: &trail::BranchTrail,
    terms: &[model::CsrTerm],
    derived_lit: kernel_trail::Literal,
    extra_trigger_disjunct: Option<(kernel_trail::Literal, bool)>,
) -> ExplainOutcome {
    let mut coeff_target = 0_i64;
    for &t in terms {
        if t.column == derived_lit.column {
            coeff_target = coeff_target.saturating_add(t.coeff);
        }
    }
    if coeff_target == 0 {
        return ExplainOutcome::Unexplainable;
    }

    // Determine whether the implied bound uses a^T x <= U or a^T x >= L polarity.
    // Lower bound x_k >= b derives from a^T x >= L when a_k > 0, or a^T x <= U when a_k < 0.
    // Upper bound x_k <= b derives from a^T x <= U when a_k > 0, or a^T x >= L when a_k < 0.
    let uses_row_lower = match derived_lit.side {
        domain::Side::Lower => coeff_target > 0,
        domain::Side::Upper => coeff_target < 0,
    };

    let mut lits = Vec::with_capacity(terms.len().saturating_add(2));
    lits.push(derived_lit);
    let mut tainted = false;
    if let Some((extra, extra_tainted)) = extra_trigger_disjunct {
        lits.push(extra);
        tainted |= extra_tainted;
    }
    for &t in terms {
        if t.column == derived_lit.column || t.coeff == 0 {
            continue;
        }
        let side_used = residual_bound_side(uses_row_lower, t.coeff);
        let Some(ante) = negate_residual_term(km, branch_trail, t.column, side_used) else {
            return ExplainOutcome::Unexplainable;
        };
        match ante {
            TermAntecedent::OmittedRootContinuous => {}
            TermAntecedent::Literal { lit, tainted: t } => {
                tainted |= t;
                lits.push(lit);
            }
        }
    }

    ExplainOutcome::Antecedent {
        literals: kernel_trail::normalize_disjunction(&lits),
        tainted,
    }
}

fn explain_cardinality(
    km: &model::Model,
    branch_trail: &trail::BranchTrail,
    card_slot: usize,
    derived_lit: kernel_trail::Literal,
) -> ExplainOutcome {
    let cols = km.cardinality_columns(card_slot);
    let Some(card) = km.cardinalities().get(card_slot) else {
        return ExplainOutcome::Unexplainable;
    };
    let (sense_ok, val_ok) = match derived_lit.side {
        domain::Side::Upper => (
            matches!(
                card.sense,
                constraint::CardinalitySense::AtMost | constraint::CardinalitySense::Equal
            ),
            derived_lit.value == 0,
        ),
        domain::Side::Lower => (
            matches!(
                card.sense,
                constraint::CardinalitySense::AtLeast | constraint::CardinalitySense::Equal
            ),
            derived_lit.value == 1,
        ),
    };
    if !sense_ok || !val_ok || !cols.contains(&derived_lit.column) {
        return ExplainOutcome::Unexplainable;
    }
    let mut lits = vec![derived_lit];
    let mut tainted = false;
    let mut fixed_ones = 0_u32;
    let mut fixed_zeros = 0_u32;

    for &col in cols {
        if !km.columns().get(col.slot()).is_some_and(|c| c.binary) {
            return ExplainOutcome::Unexplainable;
        }
        if col == derived_lit.column {
            continue;
        }
        let Some(cbox) = branch_trail.box_of(col) else {
            return ExplainOutcome::Unexplainable;
        };
        match derived_lit.side {
            // Forced x_k == 0 (Upper 0) due to AtMost(k)/Equal(k) when k members are already 1:
            domain::Side::Upper => {
                if cbox.fixed_value() == Some(1) {
                    if branch_trail.origin_of(col, domain::Side::Lower) == trail::BoxOrigin::Steered
                    {
                        return ExplainOutcome::Unexplainable;
                    }
                    fixed_ones = fixed_ones.saturating_add(1);
                    tainted |= branch_trail.is_sym_tainted(col, domain::Side::Lower);
                    lits.push(kernel_trail::Literal::upper(col, 0));
                }
            }
            // Forced x_k == 1 (Lower 1) due to AtLeast(k)/Equal(k) when remaining members are fixed 0:
            domain::Side::Lower => {
                if cbox.fixed_value() == Some(0) {
                    if branch_trail.origin_of(col, domain::Side::Upper) == trail::BoxOrigin::Steered
                    {
                        return ExplainOutcome::Unexplainable;
                    }
                    fixed_zeros = fixed_zeros.saturating_add(1);
                    tainted |= branch_trail.is_sym_tainted(col, domain::Side::Upper);
                    lits.push(kernel_trail::Literal::lower(col, 1));
                }
            }
        }
    }

    let forced = match derived_lit.side {
        domain::Side::Upper => fixed_ones >= card.rhs,
        domain::Side::Lower => usize::try_from(fixed_zeros)
            .is_ok_and(|z| cols.len().saturating_sub(z) <= card.rhs as usize),
    };
    if !forced {
        return ExplainOutcome::Unexplainable;
    }

    ExplainOutcome::Antecedent {
        literals: kernel_trail::normalize_disjunction(&lits),
        tainted,
    }
}

fn compute_row_extrema(
    terms: &[model::CsrTerm],
    branch_trail: &trail::BranchTrail,
) -> Option<(i128, u32, i128, u32)> {
    let mut min_act = 0_i128;
    let mut max_act = 0_i128;
    let mut free_min = 0_u32;
    let mut free_max = 0_u32;

    for &term in terms {
        if term.coeff == 0 {
            continue;
        }
        let cbox = branch_trail.box_of(term.column)?;
        let a = i128::from(term.coeff);
        let lo_term = if term.coeff > 0 {
            cbox.lower
        } else {
            cbox.upper
        };
        let hi_term = if term.coeff > 0 {
            cbox.upper
        } else {
            cbox.lower
        };
        match lo_term.finite().and_then(|v| a.checked_mul(i128::from(v))) {
            Some(prod) => min_act = min_act.checked_add(prod)?,
            None => free_min = free_min.saturating_add(1),
        }
        match hi_term.finite().and_then(|v| a.checked_mul(i128::from(v))) {
            Some(prod) => max_act = max_act.checked_add(prod)?,
            None => free_max = free_max.saturating_add(1),
        }
    }

    Some((min_act, free_min, max_act, free_max))
}

#[cfg(test)]
mod tests;
