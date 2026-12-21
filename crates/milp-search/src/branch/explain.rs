//! Conflict antecedent reconstruction translating kernel trail propagation reasons into
//! normalized disjunctive conflict clauses for 1-UIP resolution.

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{self, column, constraint, objective};
use milp_core::space::validity;
use milp_model::kernel::{
    cert_policy, conflict, metrics, model, propagation, structure, trail as kernel_trail,
};
use milp_sym::propagate as sym_prop;

use crate::branch::{self, learn, state, store, trail, validity_guard};

mod conflicts;
mod context;
use conflicts::explain_clique_conflict;
pub use context::{PropagateBounds, PropagateEngine, PropagateOutput};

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
        | kernel_trail::TrailReason::ObjectiveCutoff { .. } => ExplainOutcome::Unexplainable,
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
    let mut lits = vec![derived_lit];
    let mut tainted = false;

    for &col in cols {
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
                    tainted |= branch_trail.is_sym_tainted(col, domain::Side::Upper);
                    lits.push(kernel_trail::Literal::lower(col, 1));
                }
            }
        }
    }

    let _ = card;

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

/// Finds the dense zero-based linear constraint index matching canonical constraint identifier `cid`.
#[must_use]
pub fn find_linear_row_slot(prob: &problem::Problem, cid: constraint::Id) -> Option<usize> {
    let mut slot = 0_usize;
    for (id, con) in prob.constraints().iter() {
        if con.as_linear().is_some() {
            if id == cid {
                return Some(slot);
            }
            slot = slot.saturating_add(1);
        }
    }

    None
}

/// Mutable worker handles borrowed during initial node tightening and propagation.
#[non_exhaustive]
pub struct PropagateNodeState<'a> {
    /// Active level context and structure tables.
    pub ctx: &'a state::LevelContext,
    /// Active search node record.
    pub node: &'a store::StoredNode,
    /// Active bounds, global fixings, policy, and explored node counter.
    pub bounds: PropagateBounds<'a>,
    /// Mutable trail, LP session, and propagators updated in place.
    pub engine: PropagateEngine<'a>,
    /// Mutable metrics, pseudocost, and learned-clause sinks.
    pub output: PropagateOutput<'a>,
}

fn propagation_work_units(depth: u32) -> (u64, u64, u64) {
    let prop_wu = if depth == 0 {
        12_288_u64
    } else {
        let d = u64::from(depth);
        256_u64.saturating_add(4_096_u64 / d.saturating_add(4))
    };
    let sym_wu = (prop_wu / 2).clamp(256, 4_096);
    let clause_wu = (prop_wu / 2).clamp(256, 4_096);

    (prop_wu, sym_wu, clause_wu)
}

fn run_kernel_propagation_pass(
    st: &mut PropagateNodeState<'_>,
    cap_sub_ticks: u64,
    clock: &mut clock::DetClock,
) -> Result<bool, branch::BranchError> {
    let prop_before = clock.spent_sub_ticks();
    let entries_before_prop = st.engine.trail.kernel().len();
    let outcome = {
        let mut pframe = clock.push_frame_sub_ticks(cap_sub_ticks);
        let out = st.engine.propagator.propagate(
            st.engine.trail.kernel_mut(),
            &st.ctx.problems.structure,
            st.ctx.objective.active_level,
            Some(&st.node.tree.lineage),
            pframe.clock_mut(),
        );
        let _ = pframe.finish();
        out
    };
    st.engine
        .trail
        .sync_propagated_entries_from(entries_before_prop, trail::BoxOrigin::Exact);
    st.output
        .metrics
        .record_phase_elapsed(metrics::Phase::PropagationConflict, prop_before, clock);

    if let propagation::PropagateOutcome::Conflict {
        constraint,
        witness,
    } = outcome
    {
        let learn_before = clock.spent_sub_ticks();
        if let Some(clauses) = st.engine.clauses.as_deref_mut()
            && let Some((conf_lits, tainted)) = explain_propagation_conflict(
                &st.ctx.problems.kernel_model,
                Some(&st.ctx.problems.structure),
                st.engine.trail,
                constraint,
                witness,
            )
        {
            let scope = tainted.then_some(validity::Validity::below(st.node.id));
            learn::ConflictAnalyzer::record_conflict_with_scope(
                (st.ctx, st.node, st.bounds.mip),
                &conf_lits,
                scope,
                st.engine.trail,
                clauses,
                learn::ConflictRecordingTargets {
                    metrics: st.output.metrics,
                    pseudocosts: st.output.pseudocosts,
                    learned_clauses: st.output.learned_clauses,
                },
                clock,
            );
        }
        st.output.metrics.record_phase_elapsed(
            metrics::Phase::PropagationConflict,
            learn_before,
            clock,
        );
        return Ok(false);
    }

    trail::sync_trail_entries_to_lp(
        st.engine.trail,
        entries_before_prop,
        st.engine.lp,
        &mut st.output.metrics.tightenings,
    )
}

/// Applies valid global fixings and node bound deltas before running kernel/symmetry/clause propagation.
pub fn tighten_and_propagate_node(
    st: &mut PropagateNodeState<'_>,
    clock: &mut clock::DetClock,
) -> Result<bool, branch::BranchError> {
    for fixing in st.bounds.global_fixings {
        if !fixing
            .validity
            .reach()
            .holds_at(st.ctx.objective.active_level)
            || fixing.validity.region() != validity::Region::Global
        {
            continue;
        }
        if !trail::tighten_trail_and_lp(
            st.engine.trail,
            st.engine.lp,
            &mut st.output.metrics.tightenings,
            (fixing.column, fixing.side, fixing.value),
            kernel_trail::TrailReason::ObjectiveCutoff {
                level: st.ctx.objective.active_level,
            },
            trail::BoxOrigin::Exact,
        )? {
            return Ok(false);
        }
    }

    let node_depth = st.node.tree.depth;
    let mut prev_depth = 0_u32;
    for (idx, &delta) in st.node.payload.deltas.iter().enumerate() {
        let target_depth = delta.resolved_depth(idx, prev_depth, node_depth);
        prev_depth = target_depth;
        if target_depth > st.engine.trail.depth() {
            let lit = kernel_trail::Literal::new(delta.column, delta.side, delta.value);
            let out = st
                .engine
                .trail
                .push_decision(lit, delta.origin)
                .map_err(|_| branch::BranchError::InvalidDomainBound {
                    col: delta.column,
                    lower: delta.value,
                    upper: delta.value,
                })?;
            if out == kernel_trail::TightenOutcome::Conflict {
                return Ok(false);
            }
            if out == kernel_trail::TightenOutcome::Tightened {
                st.output.metrics.tightenings = st.output.metrics.tightenings.saturating_add(1);
                if st
                    .engine
                    .lp
                    .column_bounds(delta.column)
                    .is_some_and(|cur| match delta.side {
                        domain::Side::Lower => delta.value > cur.upper(),
                        domain::Side::Upper => delta.value < cur.lower(),
                    })
                {
                    return Ok(false);
                }
                let _ = st
                    .engine
                    .lp
                    .tighten_column(delta.column, delta.side, delta.value)
                    .map_err(branch::BranchError::Session)?;
            }
        } else if !trail::tighten_trail_and_lp(
            st.engine.trail,
            st.engine.lp,
            &mut st.output.metrics.tightenings,
            (delta.column, delta.side, delta.value),
            kernel_trail::TrailReason::Decision,
            delta.origin,
        )? {
            return Ok(false);
        }
    }

    propagate_remaining_fixpoints(st, clock)
}

/// Propagates activity, symmetry, learned conflict clauses, and objective cutoffs from current
/// `trail` bounds to `lp`.
pub fn propagate_remaining_fixpoints(
    st: &mut PropagateNodeState<'_>,
    clock: &mut clock::DetClock,
) -> Result<bool, branch::BranchError> {
    let (prop_wu, sym_wu, clause_wu) = propagation_work_units(st.node.tree.depth);
    let prop_cap = clock::DetClock::work_units_to_sub_ticks(prop_wu);
    let sym_cap = clock::DetClock::work_units_to_sub_ticks(sym_wu);
    let clause_cap = clock::DetClock::work_units_to_sub_ticks(clause_wu);

    if !run_kernel_propagation_pass(st, prop_cap, clock)? {
        return Ok(false);
    }

    if cert_policy::CertificationPolicy::from_policy(st.bounds.mip.cert)
        .permits_symmetry(st.bounds.mip.symmetry.enabled)
        && let Some(sym_prop_local) = st.engine.sym_prop.as_deref_mut()
    {
        let sym_before = clock.spent_sub_ticks();
        let entries_before_sym = st.engine.trail.kernel().len();
        let branch_path = build_symmetry_branch_path(st.node, &st.ctx.problems.kernel_model);
        let sym_out = {
            let mut sframe = clock.push_frame_sub_ticks(sym_cap);
            let out = sym_prop_local.propagate_trail(
                &st.bounds.mip.symmetry,
                st.engine.trail.kernel_mut(),
                &branch_path,
                st.bounds.nodes_explored,
                None,
                sframe.clock_mut(),
            );
            let _ = sframe.finish();
            out
        };
        st.engine.trail.sync_propagated_entries_with_taint(
            entries_before_sym,
            trail::BoxOrigin::Exact,
            true,
        );
        st.output.metrics.record_phase_elapsed(
            metrics::Phase::PropagationConflict,
            sym_before,
            clock,
        );
        if matches!(sym_out, sym_prop::PropagationOutcome::Infeasible)
            || !trail::sync_trail_entries_to_lp(
                st.engine.trail,
                entries_before_sym,
                st.engine.lp,
                &mut st.output.metrics.tightenings,
            )?
        {
            return Ok(false);
        }
    }

    if st.bounds.mip.kernel.conflict_clauses.is_on()
        && let Some(clauses) = st.engine.clauses.as_deref_mut()
    {
        let clause_before = clock.spent_sub_ticks();
        let entries_before_cl = st.engine.trail.kernel().len();
        let c_out = {
            let mut cframe = clock.push_frame_sub_ticks(clause_cap);
            let out = clauses.propagate(
                st.engine.trail.kernel_mut(),
                st.ctx.objective.active_level,
                Some(&st.node.tree.lineage),
                cframe.clock_mut(),
            );
            let _ = cframe.finish();
            out
        };
        st.engine
            .trail
            .sync_propagated_entries_from(entries_before_cl, trail::BoxOrigin::Exact);
        st.output.metrics.record_phase_elapsed(
            metrics::Phase::PropagationConflict,
            clause_before,
            clock,
        );

        match c_out {
            conflict::ConflictPropOutcome::Conflict {
                clause_id,
                literals,
            } => {
                // Resolve 1-UIP clause and push into `learned_clauses` for delta sync.
                let learn_before = clock.spent_sub_ticks();
                if let Some(clause_val) = clauses.clause_validity(clause_id) {
                    learn::ConflictAnalyzer::record_conflict_with_scope(
                        (st.ctx, st.node, st.bounds.mip),
                        &literals,
                        Some(clause_val),
                        st.engine.trail,
                        clauses,
                        learn::ConflictRecordingTargets {
                            metrics: st.output.metrics,
                            pseudocosts: st.output.pseudocosts,
                            learned_clauses: st.output.learned_clauses,
                        },
                        clock,
                    );
                }
                st.output.metrics.record_phase_elapsed(
                    metrics::Phase::PropagationConflict,
                    learn_before,
                    clock,
                );
                return Ok(false);
            }
            conflict::ConflictPropOutcome::Consistent { applied }
                if applied > 0
                    && !trail::sync_trail_entries_to_lp(
                        st.engine.trail,
                        entries_before_cl,
                        st.engine.lp,
                        &mut st.output.metrics.tightenings,
                    )? =>
            {
                return Ok(false);
            }
            _ => {}
        }
    }

    if !cert_policy::CertificationPolicy::from_policy(st.bounds.mip.cert).emit_vipr_certificate
        && let Some(incumbent) = st.bounds.incumbent_bound
    {
        let prune_ties = st.ctx.objective.position == objective::Position::Last
            && st.ctx.problems.problem.tie().entries().is_empty();
        let follow_cap = clock::DetClock::work_units_to_sub_ticks((prop_wu / 2).max(8));
        let obj_loop_cap = follow_cap.saturating_mul(4);
        let mut obj_loop_frame = clock.push_frame_sub_ticks(obj_loop_cap);
        let mut first_round = true;

        loop {
            if obj_loop_frame.is_expired() {
                break;
            }
            if !first_round
                && st.engine.propagator.is_objective_cutoff_clean(
                    st.ctx.objective.active_slot,
                    incumbent,
                    prune_ties,
                )
            {
                break;
            }
            first_round = false;
            let obj_before = obj_loop_frame.clock_mut().spent_sub_ticks();
            let entries_before_obj = st.engine.trail.kernel().len();
            let obj_out = {
                let mut oframe = obj_loop_frame.push_frame_sub_ticks(follow_cap);
                let out = st.engine.propagator.propagate_objective_cutoff(
                    st.ctx.objective.active_slot,
                    incumbent,
                    prune_ties,
                    st.engine.trail.kernel_mut(),
                    oframe.clock_mut(),
                );
                let _ = oframe.finish();
                out
            };
            st.engine
                .trail
                .sync_propagated_entries_from(entries_before_obj, trail::BoxOrigin::Exact);
            st.output.metrics.record_phase_elapsed(
                metrics::Phase::PropagationConflict,
                obj_before,
                obj_loop_frame.clock_mut(),
            );

            match obj_out {
                propagation::PropagateOutcome::Conflict { .. } => return Ok(false),
                propagation::PropagateOutcome::Consistent { applied }
                | propagation::PropagateOutcome::BudgetExpired { applied } => {
                    if applied == 0 {
                        break;
                    }
                    if !trail::sync_trail_entries_to_lp(
                        st.engine.trail,
                        entries_before_obj,
                        st.engine.lp,
                        &mut st.output.metrics.tightenings,
                    )? {
                        return Ok(false);
                    }
                    if obj_loop_frame.is_expired() || !st.engine.propagator.has_pending_work() {
                        break;
                    }
                    if !run_kernel_propagation_pass(st, follow_cap, obj_loop_frame.clock_mut())? {
                        return Ok(false);
                    }
                }
            }
        }
        let _ = obj_loop_frame.finish();
    }

    Ok(true)
}

fn build_symmetry_branch_path(
    node: &store::StoredNode,
    km: &model::Model,
) -> Vec<sym_prop::BranchDecision> {
    let node_depth = node.tree.depth;
    let mut prev_depth = 0_u32;
    let mut path = Vec::new();
    for (idx, &delta) in node.payload.deltas.iter().enumerate() {
        let target_depth = delta.resolved_depth(idx, prev_depth, node_depth);
        let is_decision = target_depth > prev_depth;
        prev_depth = target_depth;
        if !is_decision {
            continue;
        }
        if !km
            .columns()
            .get(delta.column.slot())
            .is_some_and(|c| c.binary)
        {
            continue;
        }
        let branched_val = match delta.side {
            domain::Side::Upper if delta.value == 0 => 0,
            domain::Side::Lower if delta.value == 1 => 1,
            _ => continue,
        };
        let Ok(col_slot) = u32::try_from(delta.column.slot()) else {
            continue;
        };
        path.push(sym_prop::BranchDecision {
            column: col_slot,
            branched_val,
            sibling_explored: delta.sibling_explored,
        });
    }

    path
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_model::kernel::{model, trail as kernel_trail};

    use crate::branch::{explain, trail};

    #[test]
    fn explains_linear_row_forcing_and_conflict() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        // x0 + x1 + x2 <= 1
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let mut tr = trail::BranchTrail::from_model(&km, prob.validity());
        let _ = tr
            .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr
            .tighten(
                x1,
                domain::Side::Lower,
                1,
                kernel_trail::TrailReason::Decision,
                trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();

        let conf = explain::explain_linear_conflict(&km, &tr, 0);
        assert!(conf.is_some());
        let (lits, tainted) = conf.unwrap();
        assert!(!tainted);
        // Should derive x0 <= 0 OR x1 <= 0 OR x2 <= 0.
        assert_eq!(lits.len(), 3);
    }

    #[test]
    fn continuous_tightened_column_aborts_linear_conflict_clause_learning() {
        let mut mb = builder::Builder::new();
        let c1 = mb.add_continuous(0, 100).unwrap();
        let c2 = mb.add_continuous(0, 100).unwrap();
        let b = mb.add_binary().unwrap();
        // c1 - c2 + 60 b <= 44
        mb.add_linear_domain(
            vec![(c1, 1), (c2, -1), (b, 60)],
            domain::Range::AtMost(44),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(b, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let mut tr = trail::BranchTrail::from_model(&km, prob.validity());
        // Tighten c1 >= 39 and c2 <= 54 and decide b = 1 -> min activity 39 - 54 + 60 = 45 > 44.
        let _ = tr
            .push_decision(kernel_trail::Literal::lower(b, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr
            .tighten(
                c1,
                domain::Side::Lower,
                39,
                kernel_trail::TrailReason::Constraint {
                    id: constraint::Id::new(0),
                },
                trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();
        let _ = tr
            .tighten(
                c2,
                domain::Side::Upper,
                54,
                kernel_trail::TrailReason::Constraint {
                    id: constraint::Id::new(0),
                },
                trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();

        assert!(
            explain::explain_linear_conflict(&km, &tr, 0).is_none(),
            "must NOT omit tightened continuous bounds and emit false unit [b <= 0]"
        );

        // When c1 remains at its global root lower bound 0 and c2 keeps global upper bound 100,
        // wait: if row had c1 - c2 + 60 b <= 44, c1 >= 0 & c2 <= 54 wouldn't trigger unless c1=0,c2=0;
        // check c1=0 (root), c2<=0 (tightened? no, let's test unmodified root continuous var!):
        let mut mb2 = builder::Builder::new();
        let rc = mb2.add_continuous(10, 20).unwrap();
        let rb = mb2.add_binary().unwrap();
        // rc + 10 rb <= 15 (violated iff rb = 1 since root rc >= 10 holds globally)
        mb2.add_linear_domain(
            vec![(rc, 1), (rb, 10)],
            domain::Range::AtMost(15),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb2.add_level(
            objective::Sense::Minimize,
            vec![(rb, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob2 = mb2.build().unwrap();
        let km2 = model::Model::from_problem(&prob2).unwrap();
        let mut tr2 = trail::BranchTrail::from_model(&km2, prob2.validity());
        let _ = tr2
            .push_decision(kernel_trail::Literal::lower(rb, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let (lits2, _) =
            explain::explain_linear_conflict(&km2, &tr2, 0).expect("root continuous ok");
        assert_eq!(lits2, vec![kernel_trail::Literal::upper(rb, 0)]);
    }

    #[test]
    fn propagation_budgets_scale_smoothly_and_cap_sub_phases() {
        let (root_prop, root_sym, root_cl) = explain::propagation_work_units(0);
        assert_eq!(root_prop, 12_288);
        assert_eq!(root_sym, 4_096);
        assert_eq!(root_cl, 4_096);

        let (d1_prop, d1_sym, d1_cl) = explain::propagation_work_units(1);
        assert_eq!(d1_prop, 1_075);
        assert!(d1_sym < d1_prop && d1_sym >= 256);
        assert!(d1_cl < d1_prop && d1_cl >= 256);

        let (d8_prop, _, _) = explain::propagation_work_units(8);
        let (deep_prop, deep_sym, deep_cl) = explain::propagation_work_units(10_000);
        assert!(d1_prop >= d8_prop && d8_prop >= deep_prop);
        assert_eq!(deep_prop, 256);
        assert_eq!(deep_sym, 256);
        assert_eq!(deep_cl, 256);
    }

    #[test]
    fn tighten_and_propagate_node_advances_trail_depth_to_node_depth() {
        use std::sync::Arc;

        use milp_core::clock;
        use milp_core::space::node as space_node;
        use milp_model::kernel::{conflict, metrics, propagation};
        use milp_model::lp_bridge::session;
        use milp_model::policy;

        use crate::branch::{pseudocost, state, store};

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();

        let mut tr =
            trail::BranchTrail::from_model(&ctx.problems.kernel_model, ctx.objective.base_validity);
        let mut lp =
            session::LpSession::from_kernel_model(&ctx.problems.kernel_model, mip.lp_bridge)
                .unwrap();
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&ctx.problems.kernel_model));
        prop.sync_root_boxes_idle(tr.kernel());
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut metrics = metrics::MetricsDelta::default();
        let mut ps = pseudocost::PendingPseudocostUpdates::new();
        let mut learned = Vec::new();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        let nid = space_node::NodeId::new(0, 1);
        let node = store::StoredNode::new(
            nid,
            store::NodeTreeMeta {
                depth: 2,
                generation: 0,
                lineage: space_node::Lineage::root(nid),
                parent: None,
                last_branch_col: Some(x1),
            },
            store::NodeBoundMeta {
                lower: None,
                estimate: milp_exact::number::Rational::zero(),
                parent_lp_obj: None,
            },
            vec![
                trail::PendingBoundDelta::new(x0, domain::Side::Lower, 1, trail::BoxOrigin::Exact)
                    .with_depth(1),
                trail::PendingBoundDelta::new(x1, domain::Side::Upper, 0, trail::BoxOrigin::Exact)
                    .with_depth(2),
            ],
        );
        let mut st = explain::PropagateNodeState {
            ctx: &ctx,
            node: &node,
            bounds: explain::PropagateBounds {
                global_fixings: &[],
                incumbent_bound: None,
                mip,
                nodes_explored: 5,
            },
            engine: explain::PropagateEngine {
                trail: &mut tr,
                lp: &mut lp,
                propagator: &mut prop,
                sym_prop: None,
                clauses: Some(&mut clauses),
            },
            output: explain::PropagateOutput {
                metrics: &mut metrics,
                pseudocosts: &mut ps,
                learned_clauses: &mut learned,
            },
        };
        assert!(explain::tighten_and_propagate_node(&mut st, &mut clk).unwrap());
        assert_eq!(st.engine.trail.depth(), 2);
        let bp = explain::build_symmetry_branch_path(&node, &ctx.problems.kernel_model);
        assert_eq!(bp.len(), 2);
        assert_eq!(bp.first().unwrap().branched_val, 1);
        assert_eq!(bp.get(1).unwrap().branched_val, 0);
        assert!(!bp.first().unwrap().sibling_explored);
    }

    #[test]
    fn explains_inactive_only_if_and_iff_with_positive_trigger_disjunct() {
        for mode in [
            constraint::IndicatorMode::OnlyIf,
            constraint::IndicatorMode::Iff,
        ] {
            let mut mb = builder::Builder::new();
            let y = mb.add_binary().unwrap();
            let x1 = mb.add_integer(0, 5).unwrap();
            let x2 = mb.add_integer(0, 6).unwrap();
            // y == 1 [OnlyIf / Iff] (x1 + x2 <= 5): when y = 0, x1 + x2 >= 6 holds.
            mb.add_indicator_domain(
                y,
                constraint::ActiveOn::One,
                mode,
                vec![(x1, 1), (x2, 1)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            mb.add_level(
                objective::Sense::Minimize,
                vec![(y, -1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let km = model::Model::from_problem(&prob).unwrap();
            let mut tr = trail::BranchTrail::from_model(&km, prob.validity());
            let _ = tr
                .push_decision(kernel_trail::Literal::upper(y, 0), trail::BoxOrigin::Exact)
                .unwrap();
            let _ = tr
                .push_decision(kernel_trail::Literal::upper(x2, 3), trail::BoxOrigin::Exact)
                .unwrap();
            let ind_id = km.indicators().first().expect("indicator").id;
            let derived = kernel_trail::Literal::lower(x1, 3);
            let out = explain::explain_trail_bound(
                &km,
                None,
                &tr,
                derived,
                kernel_trail::TrailReason::Constraint { id: ind_id },
            );
            let explain::ExplainOutcome::Antecedent { literals, tainted } = out else {
                panic!("expected Antecedent for {mode:?}");
            };
            assert!(!tainted);
            // Must emit `y >= 1` (`Literal::lower(y, 1)`), NEVER `y <= 0` (`If` trigger polarity).
            assert!(literals.contains(&kernel_trail::Literal::lower(y, 1)));
            assert!(!literals.contains(&kernel_trail::Literal::upper(y, 0)));
            assert!(literals.contains(&kernel_trail::Literal::lower(x2, 4)));
            assert!(literals.contains(&derived));
        }
    }

    #[test]
    fn explain_linear_terms_omits_unsteered_root_continuous_and_rejects_tightened_or_steered() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 5).unwrap();
        let x1 = mb.add_integer(0, 5).unwrap();
        let c = mb.add_continuous(2, 8).unwrap();
        // 3*x0 + 2*x1 + c >= 10 -> with x1 <= 0 and root c <= 8, forces 3*x0 >= 2 => x0 >= 1.
        mb.add_linear_domain(
            vec![(x0, 3), (x1, 2), (c, 1)],
            domain::Range::AtLeast(10),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let row_id = km.linear_rows().first().expect("row").id;
        let derived = kernel_trail::Literal::lower(x0, 1);

        let mut tr = trail::BranchTrail::from_model(&km, prob.validity());
        let _ = tr
            .push_decision(kernel_trail::Literal::upper(x1, 0), trail::BoxOrigin::Exact)
            .unwrap();
        let out = explain::explain_trail_bound(
            &km,
            None,
            &tr,
            derived,
            kernel_trail::TrailReason::Constraint { id: row_id },
        );
        let explain::ExplainOutcome::Antecedent { literals, tainted } = out else {
            panic!("expected root continuous omission in explain_linear_terms");
        };
        assert!(!tainted);
        assert_eq!(literals, vec![derived, kernel_trail::Literal::lower(x1, 1)]);

        // Tightened continuous bound must NOT be omitted.
        let mut tr_tight = tr.clone();
        let _ = tr_tight
            .tighten(
                c,
                domain::Side::Upper,
                7,
                kernel_trail::TrailReason::Decision,
                trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();
        assert_eq!(
            explain::explain_trail_bound(
                &km,
                None,
                &tr_tight,
                derived,
                kernel_trail::TrailReason::Constraint { id: row_id },
            ),
            explain::ExplainOutcome::Unexplainable
        );

        // Steered continuous bound must abort even when bound value equals a finite integer.
        let mut mb_steered = builder::Builder::new();
        let sx0 = mb_steered.add_integer(0, 5).unwrap();
        let sx1 = mb_steered.add_integer(0, 5).unwrap();
        let sc = mb_steered.add_continuous(2, 9).unwrap();
        mb_steered
            .add_linear_domain(
                vec![(sx0, 3), (sx1, 2), (sc, 1)],
                domain::Range::AtLeast(10),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        mb_steered
            .add_level(
                objective::Sense::Minimize,
                vec![(sx0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob_steered = mb_steered.build().unwrap();
        let km_steered = model::Model::from_problem(&prob_steered).unwrap();
        let srow_id = km_steered.linear_rows().first().expect("row").id;
        let mut tr_steered = trail::BranchTrail::from_model(&km_steered, prob_steered.validity());
        let _ = tr_steered
            .push_decision(
                kernel_trail::Literal::upper(sx1, 0),
                trail::BoxOrigin::Exact,
            )
            .unwrap();
        let _ = tr_steered
            .tighten(
                sc,
                domain::Side::Upper,
                8,
                kernel_trail::TrailReason::Decision,
                trail::BoxOrigin::Steered,
                false,
            )
            .unwrap();
        assert_eq!(
            explain::explain_trail_bound(
                &km_steered,
                None,
                &tr_steered,
                kernel_trail::Literal::lower(sx0, 1),
                kernel_trail::TrailReason::Constraint { id: srow_id },
            ),
            explain::ExplainOutcome::Unexplainable
        );
    }

    #[test]
    fn clique_exactly_one_support_none_emits_clique_reason_and_explains_1uip_soundly() {
        use std::sync::Arc;

        use milp_core::clock;
        use milp_model::kernel::{conflict, propagation, structure};

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        // Linear row x2 + x3 <= 1 conflicts once x2 = 1 (from clique) and x3 = 1 (from x1 = 0).
        mb.add_linear_domain(
            vec![(x2, 1), (x3, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut st = structure::Structure::new();
        let c_idx = st.cliques.insert(structure::CliqueRecord {
            members: vec![
                structure::BinaryLiteral::new(x0, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(x1, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(x2, structure::BinaryPolarity::One),
            ],
            sense: structure::CliqueSense::ExactlyOne,
            support: None,
            validity: structure::global_validity(),
        });
        let _ = st.implications.insert(structure::ImplicationEdge {
            trigger: kernel_trail::Literal::upper(x1, 0),
            implied: kernel_trail::Literal::lower(x3, 1),
            support: None,
            validity: structure::global_validity(),
        });

        let mut tr = trail::BranchTrail::from_model(&km, prob.validity());
        let _ = tr
            .push_decision(kernel_trail::Literal::upper(x0, 0), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr
            .push_decision(kernel_trail::Literal::upper(x1, 0), trail::BoxOrigin::Exact)
            .unwrap();

        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = prop.propagate(
            tr.kernel_mut(),
            &st,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        tr.sync_propagated_entries_from(0, trail::BoxOrigin::Exact);
        let propagation::PropagateOutcome::Conflict {
            constraint,
            witness,
        } = out
        else {
            panic!("expected linear conflict after clique propagation");
        };
        assert_eq!(tr.box_of(x2).unwrap().fixed_value(), Some(1));
        assert_eq!(
            tr.kernel().current_reason(x2, domain::Side::Lower),
            kernel_trail::TrailReason::Clique { index: c_idx }
        );

        let (conf_lits, tainted) =
            explain::explain_propagation_conflict(&km, Some(&st), &tr, constraint, witness)
                .expect("conflict explained");
        assert!(!tainted);
        let store = conflict::ConflictStore::with_limits(64, 16);
        let mut ops = 0_u64;
        let learned = store
            .resolve_1uip(
                &conf_lits,
                &km,
                tr.kernel(),
                |col, side, applied, reason| {
                    let lit = kernel_trail::Literal::new(col, side, applied);
                    match explain::explain_trail_bound(&km, Some(&st), &tr, lit, reason) {
                        explain::ExplainOutcome::Antecedent { literals, .. } => Some(literals),
                        explain::ExplainOutcome::Unexplainable => None,
                    }
                },
                &mut ops,
            )
            .expect("1-UIP clause learned");

        // Must preserve BOTH x0 >= 1 (depth 1) and x1 >= 1 (depth 2, asserting).
        assert_eq!(
            kernel_trail::normalize_disjunction(&learned.literals),
            vec![
                kernel_trail::Literal::lower(x0, 1),
                kernel_trail::Literal::lower(x1, 1),
            ]
        );
        assert_eq!(learned.asserting, kernel_trail::Literal::lower(x1, 1));
        assert_eq!(learned.backtrack_level, 1);

        // Exhaustive semantic soundness check over all 2^4 assignments.
        for mask in 0_u8..16 {
            let v = [
                i64::from(mask & 1),
                i64::from((mask >> 1) & 1),
                i64::from((mask >> 2) & 1),
                i64::from((mask >> 3) & 1),
            ];
            if v[0] + v[1] + v[2] == 1 && (v[1] == 1 || v[3] == 1) && v[2] + v[3] <= 1 {
                let sat = learned.literals.iter().any(|lit| {
                    let val = *v.get(lit.column.slot()).unwrap();
                    match lit.side {
                        domain::Side::Lower => val >= lit.value,
                        domain::Side::Upper => val <= lit.value,
                    }
                });
                assert!(sat, "learned clause violated by feasible assignment {v:?}");
            }
        }
    }

    #[test]
    fn clique_at_most_one_propagation_and_clique_conflicts_explain_soundly() {
        use std::sync::Arc;

        use milp_core::clock;
        use milp_model::kernel::{propagation, structure};

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut st = structure::Structure::new();
        // x0 + (1 - x1) + x2 <= 1
        let amo_idx = st.cliques.insert(structure::CliqueRecord {
            members: vec![
                structure::BinaryLiteral::new(x0, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(x1, structure::BinaryPolarity::Zero),
                structure::BinaryLiteral::new(x2, structure::BinaryPolarity::One),
            ],
            sense: structure::CliqueSense::AtMostOne,
            support: None,
            validity: structure::global_validity(),
        });
        // ExactlyOne(x0, x1, x2)
        let eo_idx = st.cliques.insert(structure::CliqueRecord {
            members: vec![
                structure::BinaryLiteral::new(x0, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(x1, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(x2, structure::BinaryPolarity::One),
            ],
            sense: structure::CliqueSense::ExactlyOne,
            support: None,
            validity: structure::global_validity(),
        });

        // 1) AtMostOne propagation with support == None.
        let mut st_amo = structure::Structure::new();
        st_amo
            .cliques
            .insert(st.cliques.records().get(amo_idx).unwrap().clone());
        let mut tr1 = trail::BranchTrail::from_model(&km, prob.validity());
        let _ = tr1
            .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let mut prop1 = propagation::Propagation::new(Arc::clone(&km));
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out1 = prop1.propagate(
            tr1.kernel_mut(),
            &st_amo,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        tr1.sync_propagated_entries_from(0, trail::BoxOrigin::Exact);
        assert!(matches!(
            out1,
            propagation::PropagateOutcome::Consistent { applied: 2 }
        ));
        assert_eq!(
            tr1.kernel().current_reason(x1, domain::Side::Lower),
            kernel_trail::TrailReason::Clique { index: 0 }
        );
        let ante_x1 = explain::explain_trail_bound(
            &km,
            Some(&st_amo),
            &tr1,
            kernel_trail::Literal::lower(x1, 1),
            kernel_trail::TrailReason::Clique { index: 0 },
        );
        assert_eq!(
            ante_x1,
            explain::ExplainOutcome::Antecedent {
                literals: vec![
                    kernel_trail::Literal::upper(x0, 0),
                    kernel_trail::Literal::lower(x1, 1),
                ],
                tainted: false,
            }
        );

        // 2) AtMostOne true_count > 1 conflict.
        let mut tr2 = trail::BranchTrail::from_model(&km, prob.validity());
        let _ = tr2
            .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr2
            .push_decision(kernel_trail::Literal::lower(x2, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let mut prop2 = propagation::Propagation::new(Arc::clone(&km));
        let out2 = prop2.propagate(
            tr2.kernel_mut(),
            &st_amo,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        let propagation::PropagateOutcome::Conflict {
            constraint: None,
            witness: Some(w2),
        } = out2
        else {
            panic!("expected clique conflict");
        };
        let (lits2, tainted2) =
            explain::explain_propagation_conflict(&km, Some(&st_amo), &tr2, None, Some(w2))
                .expect("clique conflict explained");
        assert!(!tainted2);
        assert_eq!(
            lits2,
            vec![
                kernel_trail::Literal::upper(x0, 0),
                kernel_trail::Literal::upper(x2, 0),
            ]
        );

        // 3) ExactlyOne non_false == 0 conflict.
        let mut st_eo = structure::Structure::new();
        st_eo
            .cliques
            .insert(st.cliques.records().get(eo_idx).unwrap().clone());
        let mut tr3 = trail::BranchTrail::from_model(&km, prob.validity());
        let _ = tr3
            .push_decision(kernel_trail::Literal::upper(x0, 0), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr3
            .push_decision(kernel_trail::Literal::upper(x1, 0), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr3
            .push_decision(kernel_trail::Literal::upper(x2, 0), trail::BoxOrigin::Exact)
            .unwrap();
        let mut prop3 = propagation::Propagation::new(Arc::clone(&km));
        let out3 = prop3.propagate(
            tr3.kernel_mut(),
            &st_eo,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        let propagation::PropagateOutcome::Conflict {
            constraint: None,
            witness: Some(w3),
        } = out3
        else {
            panic!("expected ExactlyOne non_false==0 conflict");
        };
        let (lits3, tainted3) =
            explain::explain_propagation_conflict(&km, Some(&st_eo), &tr3, None, Some(w3))
                .expect("ExactlyOne conflict explained");
        assert!(!tainted3);
        assert_eq!(
            lits3,
            vec![
                kernel_trail::Literal::lower(x0, 1),
                kernel_trail::Literal::lower(x1, 1),
                kernel_trail::Literal::lower(x2, 1),
            ]
        );
    }

    #[test]
    fn non_linear_conflicts_cardinality_indicator_implication_and_clique_record_in_pass() {
        use std::sync::Arc;

        use milp_core::clock;
        use milp_core::space::node as space_node;
        use milp_model::kernel::{conflict, metrics, propagation, structure};
        use milp_model::lp_bridge::session;
        use milp_model::policy;

        use crate::branch::{pseudocost, state, store};

        fn assert_clause_sound_over_binaries(
            n: usize,
            lits: &[kernel_trail::Literal],
            feasible: impl Fn(&[i64]) -> bool,
        ) {
            for mask in 0_usize..(1_usize << n) {
                let vals: Vec<i64> = (0..n).map(|i| i64::from(((mask >> i) & 1) != 0)).collect();
                if feasible(&vals) {
                    let sat = lits.iter().any(|lit| {
                        let val = *vals.get(lit.column.slot()).unwrap();
                        match lit.side {
                            domain::Side::Lower => val >= lit.value,
                            domain::Side::Upper => val <= lit.value,
                        }
                    });
                    assert!(sat, "clause {lits:?} falsified by feasible {vals:?}");
                }
            }
        }

        // 1) Cardinality AtMost(1) conflict through tighten_and_propagate_node.
        {
            let mut mb = builder::Builder::new();
            let x0 = mb.add_binary().unwrap();
            let x1 = mb.add_binary().unwrap();
            let x2 = mb.add_binary().unwrap();
            mb.add_cardinality(
                vec![x0, x1, x2],
                constraint::CardinalitySense::AtMost,
                1,
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            mb.add_level(
                objective::Sense::Minimize,
                vec![(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = Arc::new(mb.build().unwrap());
            let bundle = state::ProblemBundle::unreduced(prob).unwrap();
            let ctx = state::LevelContext::new(bundle, 0, None);
            let mip = policy::MipPolicy::default();
            let mut tr = trail::BranchTrail::from_model(
                &ctx.problems.kernel_model,
                ctx.objective.base_validity,
            );
            let mut lp =
                session::LpSession::from_kernel_model(&ctx.problems.kernel_model, mip.lp_bridge)
                    .unwrap();
            let mut prop = propagation::Propagation::new(Arc::clone(&ctx.problems.kernel_model));
            let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
            let mut metrics = metrics::MetricsDelta::default();
            let mut ps = pseudocost::PendingPseudocostUpdates::new();
            let mut learned = Vec::new();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let nid = space_node::NodeId::new(0, 1);
            let node = store::StoredNode::new(
                nid,
                store::NodeTreeMeta {
                    depth: 2,
                    generation: 0,
                    lineage: space_node::Lineage::root(nid),
                    parent: None,
                    last_branch_col: Some(x1),
                },
                store::NodeBoundMeta {
                    lower: None,
                    estimate: milp_exact::number::Rational::zero(),
                    parent_lp_obj: None,
                },
                vec![
                    trail::PendingBoundDelta::new(
                        x0,
                        domain::Side::Lower,
                        1,
                        trail::BoxOrigin::Exact,
                    )
                    .with_depth(1),
                    trail::PendingBoundDelta::new(
                        x1,
                        domain::Side::Lower,
                        1,
                        trail::BoxOrigin::Exact,
                    )
                    .with_depth(2),
                ],
            );
            let mut st = explain::PropagateNodeState {
                ctx: &ctx,
                node: &node,
                bounds: explain::PropagateBounds {
                    global_fixings: &[],
                    incumbent_bound: None,
                    mip,
                    nodes_explored: 1,
                },
                engine: explain::PropagateEngine {
                    trail: &mut tr,
                    lp: &mut lp,
                    propagator: &mut prop,
                    sym_prop: None,
                    clauses: Some(&mut clauses),
                },
                output: explain::PropagateOutput {
                    metrics: &mut metrics,
                    pseudocosts: &mut ps,
                    learned_clauses: &mut learned,
                },
            };
            assert!(!explain::tighten_and_propagate_node(&mut st, &mut clk).unwrap());
            assert_eq!(metrics.clauses_learned, 1);
            assert_eq!(learned.len(), 1);
            let learned_rec = learned.first().unwrap();
            assert_clause_sound_over_binaries(3, &learned_rec.literals, |v| {
                v.first().unwrap() + v.get(1).unwrap() + v.get(2).unwrap() <= 1
            });
        }

        // 2) Cardinality AtLeast(2) conflict.
        {
            let mut mb = builder::Builder::new();
            let x0 = mb.add_binary().unwrap();
            let x1 = mb.add_binary().unwrap();
            let x2 = mb.add_binary().unwrap();
            mb.add_cardinality(
                vec![x0, x1, x2],
                constraint::CardinalitySense::AtLeast,
                2,
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            mb.add_level(
                objective::Sense::Minimize,
                vec![(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let km = Arc::new(model::Model::from_problem(&prob).unwrap());
            let mut tr = trail::BranchTrail::from_model(&km, prob.validity());
            let _ = tr
                .push_decision(kernel_trail::Literal::upper(x0, 0), trail::BoxOrigin::Exact)
                .unwrap();
            let _ = tr
                .push_decision(kernel_trail::Literal::upper(x2, 0), trail::BoxOrigin::Exact)
                .unwrap();
            let mut prop = propagation::Propagation::new(Arc::clone(&km));
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let st = structure::Structure::new();
            let out = prop.propagate(
                tr.kernel_mut(),
                &st,
                objective::LevelId::new(0),
                None,
                &mut clk,
            );
            let propagation::PropagateOutcome::Conflict {
                constraint,
                witness,
            } = out
            else {
                panic!("expected AtLeast cardinality conflict");
            };
            let (lits, tainted) =
                explain::explain_propagation_conflict(&km, Some(&st), &tr, constraint, witness)
                    .expect("cardinality conflict explained");
            assert!(!tainted);
            assert_eq!(
                lits,
                vec![
                    kernel_trail::Literal::lower(x0, 1),
                    kernel_trail::Literal::lower(x2, 1),
                ]
            );
            assert_clause_sound_over_binaries(3, &lits, |v| {
                v.first().unwrap() + v.get(1).unwrap() + v.get(2).unwrap() >= 2
            });
        }

        // 3) Indicator conflicts: If (with root continuous) and OnlyIf (Between range).
        {
            let mut mb = builder::Builder::new();
            let y = mb.add_binary().unwrap();
            let x = mb.add_integer(0, 5).unwrap();
            let c = mb.add_continuous(5, 20).unwrap();
            // y == 1 [If] (2*x + c <= 8): c >= 5 at root, so y=1 & x>=2 => 4+5=9 > 8.
            mb.add_indicator_domain(
                y,
                constraint::ActiveOn::One,
                constraint::IndicatorMode::If,
                vec![(x, 2), (c, 1)],
                domain::Range::AtMost(8),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            mb.add_level(
                objective::Sense::Minimize,
                vec![(y, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let km = Arc::new(model::Model::from_problem(&prob).unwrap());
            let mut tr = trail::BranchTrail::from_model(&km, prob.validity());
            let _ = tr
                .push_decision(kernel_trail::Literal::lower(y, 1), trail::BoxOrigin::Exact)
                .unwrap();
            let _ = tr
                .push_decision(kernel_trail::Literal::lower(x, 2), trail::BoxOrigin::Exact)
                .unwrap();
            let mut prop = propagation::Propagation::new(Arc::clone(&km));
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let st = structure::Structure::new();
            let out = prop.propagate(
                tr.kernel_mut(),
                &st,
                objective::LevelId::new(0),
                None,
                &mut clk,
            );
            let propagation::PropagateOutcome::Conflict {
                constraint,
                witness,
            } = out
            else {
                panic!("expected indicator If conflict");
            };
            let (lits, tainted) =
                explain::explain_propagation_conflict(&km, Some(&st), &tr, constraint, witness)
                    .expect("indicator If conflict explained");
            assert!(!tainted);
            assert_eq!(
                lits,
                vec![
                    kernel_trail::Literal::upper(y, 0),
                    kernel_trail::Literal::upper(x, 1),
                ]
            );

            // Inactive OnlyIf conflict with Between(1, 3) payload.
            let mut mb2 = builder::Builder::new();
            let y2 = mb2.add_binary().unwrap();
            let b0 = mb2.add_binary().unwrap();
            let b1 = mb2.add_binary().unwrap();
            mb2.add_indicator_domain(
                y2,
                constraint::ActiveOn::One,
                constraint::IndicatorMode::OnlyIf,
                vec![(b0, 1), (b1, 1)],
                domain::Range::between(1, 3).unwrap(),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            mb2.add_level(
                objective::Sense::Minimize,
                vec![(y2, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob2 = mb2.build().unwrap();
            let km2 = Arc::new(model::Model::from_problem(&prob2).unwrap());
            let mut tr2 = trail::BranchTrail::from_model(&km2, prob2.validity());
            let _ = tr2
                .push_decision(kernel_trail::Literal::upper(y2, 0), trail::BoxOrigin::Exact)
                .unwrap();
            let _ = tr2
                .push_decision(kernel_trail::Literal::lower(b0, 1), trail::BoxOrigin::Exact)
                .unwrap();
            let mut prop2 = propagation::Propagation::new(Arc::clone(&km2));
            let out2 = prop2.propagate(
                tr2.kernel_mut(),
                &st,
                objective::LevelId::new(0),
                None,
                &mut clk,
            );
            let propagation::PropagateOutcome::Conflict {
                constraint: c2,
                witness: w2,
            } = out2
            else {
                panic!("expected indicator OnlyIf conflict");
            };
            let (lits2, _) = explain::explain_propagation_conflict(&km2, Some(&st), &tr2, c2, w2)
                .expect("indicator OnlyIf conflict explained");
            assert_clause_sound_over_binaries(3, &lits2, |v| {
                let sum = v.get(1).unwrap() + v.get(2).unwrap();
                !(1..=3).contains(&sum) || *v.first().unwrap() == 1
            });
        }

        // 4) Implication conflict with support == None (including continuous implied column).
        {
            let mut mb = builder::Builder::new();
            let x0 = mb.add_binary().unwrap();
            let x1 = mb.add_binary().unwrap();
            let c = mb.add_continuous(5, 10).unwrap();
            mb.add_level(
                objective::Sense::Minimize,
                vec![(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let km = Arc::new(model::Model::from_problem(&prob).unwrap());
            let mut st = structure::Structure::new();
            let _ = st.implications.insert(structure::ImplicationEdge {
                trigger: kernel_trail::Literal::lower(x0, 1),
                implied: kernel_trail::Literal::upper(x1, 0),
                support: None,
                validity: structure::global_validity(),
            });
            let _ = st.implications.insert(structure::ImplicationEdge {
                trigger: kernel_trail::Literal::upper(x0, 0),
                implied: kernel_trail::Literal::upper(c, 4),
                support: None,
                validity: structure::global_validity(),
            });

            // Binary-binary implication conflict.
            let mut tr = trail::BranchTrail::from_model(&km, prob.validity());
            let _ = tr
                .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
                .unwrap();
            let _ = tr
                .push_decision(kernel_trail::Literal::lower(x1, 1), trail::BoxOrigin::Exact)
                .unwrap();
            let mut prop = propagation::Propagation::new(Arc::clone(&km));
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let out = prop.propagate(
                tr.kernel_mut(),
                &st,
                objective::LevelId::new(0),
                None,
                &mut clk,
            );
            let propagation::PropagateOutcome::Conflict {
                constraint: None,
                witness: Some(w),
            } = out
            else {
                panic!("expected binary implication conflict");
            };
            let (lits, tainted) =
                explain::explain_propagation_conflict(&km, Some(&st), &tr, None, Some(w))
                    .expect("implication conflict explained");
            assert!(!tainted);
            assert_eq!(
                lits,
                vec![
                    kernel_trail::Literal::upper(x0, 0),
                    kernel_trail::Literal::upper(x1, 0),
                ]
            );

            // Binary-to-continuous implication conflict (c >= 5 at root falsifies c <= 4).
            let mut tr_c = trail::BranchTrail::from_model(&km, prob.validity());
            let _ = tr_c
                .push_decision(kernel_trail::Literal::upper(x0, 0), trail::BoxOrigin::Exact)
                .unwrap();
            let mut prop_c = propagation::Propagation::new(Arc::clone(&km));
            let out_c = prop_c.propagate(
                tr_c.kernel_mut(),
                &st,
                objective::LevelId::new(0),
                None,
                &mut clk,
            );
            let propagation::PropagateOutcome::Conflict {
                constraint: None,
                witness: Some(wc),
            } = out_c
            else {
                panic!("expected continuous implication conflict");
            };
            let (lits_c, _) =
                explain::explain_propagation_conflict(&km, Some(&st), &tr_c, None, Some(wc))
                    .expect("continuous implication conflict explained");
            assert_eq!(
                lits_c,
                vec![
                    kernel_trail::Literal::lower(x0, 1),
                    kernel_trail::Literal::upper(c, 4),
                ]
            );
        }
    }

    #[test]
    fn sibling_explored_only_set_when_opposite_binary_sibling_closes() {
        use milp_core::space::node as space_node;

        use crate::branch::store;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let root_id = space_node::NodeId::new(0, 0);
        let root_lin = space_node::Lineage::root(root_id);
        let mk_child = |seq: u64, col, side, val| {
            let id = space_node::NodeId::new(0, seq);
            store::StoredNode::new(
                id,
                store::NodeTreeMeta {
                    depth: 1,
                    generation: 0,
                    lineage: root_lin.child(id),
                    parent: Some(root_id),
                    last_branch_col: Some(col),
                },
                store::NodeBoundMeta {
                    lower: None,
                    estimate: milp_exact::number::Rational::zero(),
                    parent_lp_obj: None,
                },
                vec![
                    trail::PendingBoundDelta::new(col, side, val, trail::BoxOrigin::Exact)
                        .with_depth(1),
                ],
            )
        };

        let left = mk_child(1, x0, domain::Side::Upper, 0);
        let mut right = mk_child(2, x0, domain::Side::Lower, 1);
        let mut other = mk_child(3, x1, domain::Side::Lower, 1);
        assert!(
            !explain::build_symmetry_branch_path(&left, &km)
                .first()
                .unwrap()
                .sibling_explored
        );
        assert!(
            !explain::build_symmetry_branch_path(&right, &km)
                .first()
                .unwrap()
                .sibling_explored
        );

        assert!(trail::mark_opposite_binary_sibling_explored(
            &left.payload.deltas,
            &mut right.payload.deltas,
            1,
        ));
        assert!(!trail::mark_opposite_binary_sibling_explored(
            &left.payload.deltas,
            &mut other.payload.deltas,
            1,
        ));
        assert!(
            explain::build_symmetry_branch_path(&right, &km)
                .first()
                .unwrap()
                .sibling_explored
        );
        assert!(
            !explain::build_symmetry_branch_path(&other, &km)
                .first()
                .unwrap()
                .sibling_explored
        );
    }

    #[test]
    fn explain_trail_bound_checks_implication_validity_and_level_origin_rows() {
        use milp_core::space::{node as space_node, validity};
        use milp_model::kernel::structure;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Level(objective::LevelId::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let mut st = structure::Structure::new();
        let node_id = space_node::NodeId::new(0, 7);
        let _ = st.implications.insert(structure::ImplicationEdge {
            trigger: kernel_trail::Literal::lower(x0, 1),
            implied: kernel_trail::Literal::upper(x1, 0),
            support: None,
            validity: validity::Validity::below(node_id),
        });
        let _ = st.implications.insert(structure::ImplicationEdge {
            trigger: kernel_trail::Literal::lower(x0, 1),
            implied: kernel_trail::Literal::upper(x2, 0),
            support: None,
            validity: objective::View::new(objective::LevelId::new(0), objective::Position::Last)
                .at_cutoff(),
        });

        let mut tr = trail::BranchTrail::from_model(&km, prob.validity());
        let _ = tr
            .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
            .unwrap();

        let local_imp = explain::explain_trail_bound(
            &km,
            Some(&st),
            &tr,
            kernel_trail::Literal::upper(x1, 0),
            kernel_trail::TrailReason::Implication { trigger: x0 },
        );
        assert!(matches!(
            local_imp,
            explain::ExplainOutcome::Antecedent { tainted: true, .. }
        ));

        let level_imp = explain::explain_trail_bound(
            &km,
            Some(&st),
            &tr,
            kernel_trail::Literal::upper(x2, 0),
            kernel_trail::TrailReason::Implication { trigger: x0 },
        );
        assert!(matches!(
            level_imp,
            explain::ExplainOutcome::Antecedent { tainted: true, .. }
        ));

        // Missing edge for (x0=1 -> x1>=1) must be Unexplainable.
        let missing = explain::explain_trail_bound(
            &km,
            Some(&st),
            &tr,
            kernel_trail::Literal::lower(x1, 1),
            kernel_trail::TrailReason::Implication { trigger: x0 },
        );
        assert_eq!(missing, explain::ExplainOutcome::Unexplainable);

        // Origin::Level linear constraint must be marked tainted.
        let lvl_row = explain::explain_trail_bound(
            &km,
            Some(&st),
            &tr,
            kernel_trail::Literal::upper(x1, 0),
            kernel_trail::TrailReason::Constraint {
                id: constraint::Id::new(0),
            },
        );
        assert!(matches!(
            lvl_row,
            explain::ExplainOutcome::Antecedent { tainted: true, .. }
        ));
    }
}
