//! Shared validity inspection helpers ensuring conflict explanation and nogood learning
//! never widen level-scoped, cutoff-dependent, or local implication/clique premises into global
//! clauses.

use milp_core::domain;
use milp_core::problem::{column, constraint, objective};
use milp_core::space::{node as space_node, validity};
use milp_model::kernel::{conflict, model, structure, trail as kernel_trail};

use crate::branch::trail;

/// Returns the tighter validity produced by joining `lhs` and `rhs` along `lineage` (when present).
#[must_use]
pub(super) fn join_validity(
    lhs: validity::Validity,
    rhs: validity::Validity,
    lineage: Option<&space_node::Lineage>,
) -> Option<validity::Validity> {
    match lineage {
        Some(lin) => lhs.join_along(rhs, lin),
        None => lhs.join(rhs),
    }
}

/// Evaluates conservative validity for a single [`kernel_trail::TrailReason`] entry during
/// infeasible-trail nogood extraction.
///
/// Returns `Ok(None)` when the premise is missing/unverifiable and must be treated as node-local
/// taint, `Ok(Some(v))` for its validity scope, or `Err(())` when learning must abort (e.g.
/// objective cutoff).
pub(super) fn trail_entry_validity(
    km: &model::Model,
    st: Option<&structure::Structure>,
    branch_trail: &trail::BranchTrail,
    store: &conflict::ConflictStore,
    base_validity: validity::Validity,
    active_level: objective::LevelId,
    entry: &kernel_trail::TrailEntry,
) -> Result<Option<validity::Validity>, ()> {
    match entry.reason {
        kernel_trail::TrailReason::ObjectiveCutoff { .. } => Err(()),
        kernel_trail::TrailReason::Clause { id } => Ok(store.clause_validity(id)),
        kernel_trail::TrailReason::Constraint { id } => {
            Ok(constraint_origin(km, id).map(|o| match o {
                constraint::Origin::Model(_) => base_validity,
                _ => origin_validity(o, base_validity, active_level),
            }))
        }
        kernel_trail::TrailReason::Implication { trigger } => {
            let derived = kernel_trail::Literal::new(entry.column, entry.side, entry.applied);
            Ok(st.and_then(|s| implication_validity_from_trail(s, branch_trail, trigger, derived)))
        }
        kernel_trail::TrailReason::Clique { index } => {
            Ok(st.and_then(|s| s.cliques.records().get(index).map(|r| r.validity)))
        }
        kernel_trail::TrailReason::Symmetry => Ok(None),
        _ => Ok(Some(base_validity)),
    }
}

/// Narrows `validity_scope` from the premise reason justifying `(col, side_used, threshold)` in
/// `branch_trail`.
pub(super) fn narrow_farkas_premise(
    km: &model::Model,
    st: Option<&structure::Structure>,
    branch_trail: &trail::BranchTrail,
    clauses: &conflict::ConflictStore,
    scope: (
        validity::Validity,
        objective::LevelId,
        objective::Position,
        Option<&space_node::Lineage>,
        space_node::NodeId,
    ),
    prem: (column::Id, domain::Side, i64),
    validity_scope: &mut validity::Validity,
) -> Option<()> {
    let (base_validity, active_level, active_position, lineage, node_id) = scope;
    let (col, side_used, threshold) = prem;
    let local = validity::Validity::below(node_id);
    let reason = branch_trail
        .kernel()
        .premise_reason(col, side_used, threshold);
    let premise_val = match reason {
        kernel_trail::TrailReason::Clause { id } => clauses.clause_validity(id).unwrap_or(local),
        kernel_trail::TrailReason::ObjectiveCutoff { .. } => {
            objective::View::new(active_level, active_position).at_cutoff()
        }
        kernel_trail::TrailReason::Constraint { id } => constraint_origin(km, id)
            .map_or(local, |o| origin_validity(o, base_validity, active_level)),
        kernel_trail::TrailReason::Implication { trigger } => {
            let derived = kernel_trail::Literal::new(col, side_used, threshold);
            st.and_then(|s| implication_validity_from_trail(s, branch_trail, trigger, derived))
                .unwrap_or(local)
        }
        kernel_trail::TrailReason::Clique { index } => st
            .and_then(|s| s.cliques.records().get(index).map(|r| r.validity))
            .unwrap_or(local),
        kernel_trail::TrailReason::Symmetry => local,
        _ => *validity_scope,
    };
    *validity_scope = join_validity(*validity_scope, premise_val, lineage)?;
    if branch_trail.is_sym_tainted(col, side_used) {
        *validity_scope = join_validity(*validity_scope, local, lineage)?;
    }
    Some(())
}

/// Returns `true` when `v` holds unconditionally across all levels and the entire search tree.
#[must_use]
pub(super) fn is_global_all_levels(v: validity::Validity) -> bool {
    matches!(
        (v.region(), v.reach()),
        (validity::Region::Global, validity::Reach::AllLevels)
    )
}

/// Returns the originating [`constraint::Origin`] for a linear, indicator, or cardinality row.
#[must_use]
pub(super) fn constraint_origin(
    km: &model::Model,
    id: constraint::Id,
) -> Option<constraint::Origin> {
    match km.constraint_slot(id)? {
        model::ConstraintSlot::Linear(slot) => km.linear_rows().get(slot).map(|r| r.origin),
        model::ConstraintSlot::Indicator(slot) => km.indicators().get(slot).map(|r| r.origin),
        model::ConstraintSlot::Cardinality(slot) => km.cardinalities().get(slot).map(|r| r.origin),
    }
}

/// Returns `true` when `id` names a level-scoped constraint (or cannot be resolved).
#[must_use]
pub(super) fn constraint_is_level_scoped(km: &model::Model, id: constraint::Id) -> bool {
    match constraint_origin(km, id) {
        Some(constraint::Origin::Model(_)) => false,
        Some(constraint::Origin::Level(_)) | None => true,
    }
}

/// Maps a [`constraint::Origin`] to its conservative [`validity::Validity`] at `active_level`.
#[must_use]
pub(super) fn origin_validity(
    origin: constraint::Origin,
    base_validity: validity::Validity,
    active_level: objective::LevelId,
) -> validity::Validity {
    match origin {
        constraint::Origin::Model(_) => base_validity,
        constraint::Origin::Level(lvl) => {
            if active_level > lvl {
                objective::View::new(lvl, objective::Position::Earlier).after()
            } else {
                objective::View::new(active_level, objective::Position::Last).at_cutoff()
            }
        }
    }
}

/// Looks up the tightest matching implication edge validity for a propagated literal derived from
/// `trigger_col` fixed to `trigger_val` on `trigger_side`.
///
/// Prefers an unconditionally global, all-levels edge when multiple edges justify the same literal.
/// Returns `None` if no matching edge exists in `st.implications`.
#[must_use]
pub(super) fn matching_implication_validity(
    st: &structure::Structure,
    trigger_col: column::Id,
    trigger_side: domain::Side,
    trigger_val: i64,
    derived_lit: kernel_trail::Literal,
) -> Option<validity::Validity> {
    let mut fallback = None;
    for &edge_idx in st.implications.edges_of(trigger_col) {
        let Some(edge) = st.implications.edges().get(edge_idx) else {
            continue;
        };
        if edge.trigger.side != trigger_side || edge.trigger.value != trigger_val {
            continue;
        }
        if edge.implied.column != derived_lit.column || edge.implied.side != derived_lit.side {
            continue;
        }
        let implies_derived = match derived_lit.side {
            domain::Side::Lower => edge.implied.value >= derived_lit.value,
            domain::Side::Upper => edge.implied.value <= derived_lit.value,
        };
        if !implies_derived {
            continue;
        }
        if is_global_all_levels(edge.validity) {
            return Some(edge.validity);
        }
        if fallback.is_none() {
            fallback = Some(edge.validity);
        }
    }
    fallback
}

/// Looks up the validity of the implication edge on `st` that justifies `derived_lit` given the
/// current fixed state of `trigger_col` on `branch_trail`.
#[must_use]
pub(super) fn implication_validity_from_trail(
    st: &structure::Structure,
    branch_trail: &trail::BranchTrail,
    trigger_col: column::Id,
    derived_lit: kernel_trail::Literal,
) -> Option<validity::Validity> {
    let tbox = branch_trail.box_of(trigger_col)?;
    let tval = tbox.fixed_value()?;
    let trigger_side = match tval {
        0 => domain::Side::Upper,
        1 => domain::Side::Lower,
        _ => return None,
    };
    matching_implication_validity(st, trigger_col, trigger_side, tval, derived_lit)
}

/// Returns `true` when `clique_index` is absent or not unconditionally global across all levels.
#[must_use]
pub(super) fn clique_is_non_global(st: &structure::Structure, clique_index: usize) -> bool {
    st.cliques
        .records()
        .get(clique_index)
        .is_none_or(|rec| !is_global_all_levels(rec.validity))
}
