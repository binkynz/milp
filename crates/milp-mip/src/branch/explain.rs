//! Conflict antecedent reconstruction translating kernel trail propagation reasons into
//! normalized disjunctive conflict clauses for 1-UIP resolution.

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{self, column, constraint, objective};
use milp_core::space::validity;
use milp_exact::number;

use crate::branch::{self, learn, pseudocost, reduced_costs, state, store, trail};
use crate::kernel::{conflict, metrics, model, propagation, structure, trail as kernel_trail};
use crate::lp_bridge::session;
use crate::policy;
use crate::symmetry::propagate as sym_prop;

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
        kernel_trail::TrailReason::Constraint { id } => match km.constraint_slot(id) {
            Some(model::ConstraintSlot::Linear(row_slot)) => explain_linear_terms(
                km,
                branch_trail,
                km.linear_terms(row_slot),
                derived_lit,
                None,
            ),
            Some(model::ConstraintSlot::Indicator(ind_slot)) => {
                let Some(ind) = km.indicators().get(ind_slot) else {
                    return ExplainOutcome::Unexplainable;
                };
                if derived_lit.column == ind.literal {
                    return ExplainOutcome::Unexplainable;
                }
                let Some(lit_box) = branch_trail.box_of(ind.literal) else {
                    return ExplainOutcome::Unexplainable;
                };
                let lit_fixed = lit_box.fixed_value();
                let uses_active_trigger = match ind.mode {
                    constraint::IndicatorMode::If => {
                        if lit_fixed != Some(ind.active_on.value()) {
                            return ExplainOutcome::Unexplainable;
                        }
                        true
                    }
                    constraint::IndicatorMode::OnlyIf => {
                        if lit_fixed != Some(ind.active_on.other().value()) {
                            return ExplainOutcome::Unexplainable;
                        }
                        false
                    }
                    constraint::IndicatorMode::Iff => match lit_fixed {
                        Some(v) if v == ind.active_on.value() => true,
                        Some(v) if v == ind.active_on.other().value() => false,
                        _ => return ExplainOutcome::Unexplainable,
                    },
                    _ => return ExplainOutcome::Unexplainable,
                };
                let terms = km.indicator_terms(ind_slot);
                let mut coeff_target = 0_i64;
                for &t in terms {
                    if t.column == derived_lit.column {
                        coeff_target = coeff_target.saturating_add(t.coeff);
                    }
                }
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
                    let all_int =
                        km.columns()
                            .get(derived_lit.column.slot())
                            .is_some_and(|c| c.integrality == column::Integrality::Integer)
                            && terms.iter().all(|t| {
                                t.coeff == 0
                                    || km.columns().get(t.column.slot()).is_some_and(|c| {
                                        c.integrality == column::Integrality::Integer
                                    })
                            });
                    all_int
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
                if branch_trail.origin_of(ind.literal, trigger_premise_side)
                    == trail::BoxOrigin::Steered
                {
                    return ExplainOutcome::Unexplainable;
                }
                let trigger_tainted =
                    branch_trail.is_sym_tainted(ind.literal, trigger_premise_side);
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
            Some(model::ConstraintSlot::Cardinality(card_slot)) => {
                explain_cardinality(km, branch_trail, card_slot, derived_lit)
            }
            None => ExplainOutcome::Unexplainable,
        },
        kernel_trail::TrailReason::Implication { trigger } => {
            let Some(st) = st else {
                return ExplainOutcome::Unexplainable;
            };
            let _ = st;
            let Some(tbox) = branch_trail.box_of(trigger) else {
                return ExplainOutcome::Unexplainable;
            };
            let Some(tval) = tbox.fixed_value() else {
                return ExplainOutcome::Unexplainable;
            };
            let neg_trigger = if tval == 0 {
                kernel_trail::Literal::lower(trigger, 1)
            } else {
                kernel_trail::Literal::upper(trigger, 0)
            };
            let taint = branch_trail.is_sym_tainted(
                trigger,
                if tval == 0 {
                    domain::Side::Upper
                } else {
                    domain::Side::Lower
                },
            );

            ExplainOutcome::Antecedent {
                literals: vec![derived_lit, neg_trigger],
                tainted: taint,
            }
        }
        kernel_trail::TrailReason::Decision
        | kernel_trail::TrailReason::Root
        | kernel_trail::TrailReason::Clause { .. }
        | kernel_trail::TrailReason::ObjectiveCutoff { .. } => ExplainOutcome::Unexplainable,
    }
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
        let col_spec = km.columns().get(term.column.slot())?;
        let cbox = branch_trail.box_of(term.column)?;
        let use_upper_bound = if lower_violated {
            term.coeff > 0
        } else {
            term.coeff < 0
        };
        let (side_used, bound_val) = if use_upper_bound {
            (domain::Side::Upper, cbox.upper.finite()?)
        } else {
            (domain::Side::Lower, cbox.lower.finite()?)
        };
        if col_spec.integrality != column::Integrality::Integer {
            // Continuous bounds lack discrete negated literals `x >= v + 1` / `x <= v - 1`, so a
            // continuous variable can be omitted ONLY if its active bound equals its global
            // un-steered root model bound.
            let root_ep = match side_used {
                domain::Side::Lower => col_spec.lower,
                domain::Side::Upper => col_spec.upper,
            };
            if root_ep != domain::Endpoint::Finite(bound_val)
                || branch_trail.origin_of(term.column, side_used) == trail::BoxOrigin::Steered
            {
                return None;
            }
            continue;
        }
        let neg_lit = match side_used {
            domain::Side::Upper => {
                let next = bound_val.checked_add(1)?;
                kernel_trail::Literal::lower(term.column, next)
            }
            domain::Side::Lower => {
                let prev = bound_val.checked_sub(1)?;
                kernel_trail::Literal::upper(term.column, prev)
            }
        };
        if branch_trail.origin_of(term.column, side_used) == trail::BoxOrigin::Steered {
            return None;
        }
        tainted |= branch_trail.is_sym_tainted(term.column, side_used);
        lits.push(neg_lit);
    }

    if lits.is_empty() {
        None
    } else {
        Some((kernel_trail::normalize_disjunction(&lits), tainted))
    }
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
        let Some(col_spec) = km.columns().get(t.column.slot()) else {
            return ExplainOutcome::Unexplainable;
        };
        if col_spec.integrality != column::Integrality::Integer {
            return ExplainOutcome::Unexplainable;
        }
        let Some(cbox) = branch_trail.box_of(t.column) else {
            return ExplainOutcome::Unexplainable;
        };
        // Same residual polarity as conflict explanation on the constraining row side.
        let use_upper_bound = if uses_row_lower {
            t.coeff > 0
        } else {
            t.coeff < 0
        };
        let (side_used, bound_opt) = if use_upper_bound {
            (domain::Side::Upper, cbox.upper.finite())
        } else {
            (domain::Side::Lower, cbox.lower.finite())
        };
        let Some(bound_val) = bound_opt else {
            return ExplainOutcome::Unexplainable;
        };
        if branch_trail.origin_of(t.column, side_used) == trail::BoxOrigin::Steered {
            return ExplainOutcome::Unexplainable;
        }
        tainted |= branch_trail.is_sym_tainted(t.column, side_used);
        let negated = match side_used {
            domain::Side::Upper => match bound_val.checked_add(1) {
                Some(v) => kernel_trail::Literal::lower(t.column, v),
                None => return ExplainOutcome::Unexplainable,
            },
            domain::Side::Lower => match bound_val.checked_sub(1) {
                Some(v) => kernel_trail::Literal::upper(t.column, v),
                None => return ExplainOutcome::Unexplainable,
            },
        };
        lits.push(negated);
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
    /// Shared active global domain fixings valid across workers.
    pub global_fixings: &'a [reduced_costs::GlobalFixing],
    /// Active verified incumbent objective bound, if available.
    pub incumbent_bound: Option<&'a number::Rational>,
    /// Active solver policy bundle.
    pub mip: policy::MipPolicy,
    /// Worker domain trail.
    pub trail: &'a mut trail::BranchTrail,
    /// Worker simplex session.
    pub lp: &'a mut session::LpSession,
    /// Kernel propagation engine.
    pub propagator: &'a mut propagation::Propagation,
    /// Worker-local symmetry propagator (if symmetry is enabled).
    pub sym_prop: Option<&'a mut sym_prop::SymmetryPropagator>,
    /// Conflict clause store (if enabled).
    pub clauses: Option<&'a mut conflict::ConflictStore>,
    /// Accumulated worker metrics delta.
    pub metrics: &'a mut metrics::MetricsDelta,
    /// Accumulated pseudocost conflict bumps.
    pub pseudocosts: &'a mut pseudocost::PendingPseudocostUpdates,
    /// Epoch-barrier learned clause queue.
    pub learned_clauses: &'a mut Vec<learn::LearnedClauseRecord>,
    /// Cumulative search nodes processed so far (for symmetry orbital gate checks).
    pub nodes_explored: u64,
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
    let entries_before_prop = st.trail.kernel().len();
    let outcome = {
        let mut pframe = clock.push_frame_sub_ticks(cap_sub_ticks);
        let out = st.propagator.propagate(
            st.trail.kernel_mut(),
            &st.ctx.problems.structure,
            st.ctx.objective.active_level,
            Some(&st.node.tree.lineage),
            pframe.clock_mut(),
        );
        let _ = pframe.finish();
        out
    };
    st.trail
        .sync_propagated_entries_from(entries_before_prop, trail::BoxOrigin::Exact);
    st.metrics
        .record_phase_elapsed(metrics::Phase::PropagationConflict, prop_before, clock);

    if let propagation::PropagateOutcome::Conflict { constraint } = outcome {
        if let Some(clauses) = st.clauses.as_deref_mut()
            && let Some(cid) = constraint
            && let Some(row_slot) = find_linear_row_slot(&st.ctx.problems.problem, cid)
            && let Some((conf_lits, _)) =
                explain_linear_conflict(&st.ctx.problems.kernel_model, st.trail, row_slot)
        {
            learn::ConflictAnalyzer::record_conflict(
                (st.ctx, st.node, st.mip),
                &conf_lits,
                st.trail,
                clauses,
                learn::ConflictRecordingTargets {
                    metrics: st.metrics,
                    pseudocosts: st.pseudocosts,
                    learned_clauses: st.learned_clauses,
                },
                clock,
            );
        }
        return Ok(false);
    }

    trail::sync_trail_entries_to_lp(
        st.trail,
        entries_before_prop,
        st.lp,
        &mut st.metrics.tightenings,
    )
}

/// Applies valid global fixings and node bound deltas before running kernel/symmetry/clause propagation.
pub fn tighten_and_propagate_node(
    st: &mut PropagateNodeState<'_>,
    clock: &mut clock::DetClock,
) -> Result<bool, branch::BranchError> {
    for fixing in st.global_fixings {
        if !fixing
            .validity
            .reach()
            .holds_at(st.ctx.objective.active_level)
            || fixing.validity.region() != validity::Region::Global
        {
            continue;
        }
        if !trail::tighten_trail_and_lp(
            st.trail,
            st.lp,
            &mut st.metrics.tightenings,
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
        if target_depth > st.trail.depth() {
            let lit = kernel_trail::Literal::new(delta.column, delta.side, delta.value);
            let out = st.trail.push_decision(lit, delta.origin).map_err(|_| {
                branch::BranchError::InvalidDomainBound {
                    col: delta.column,
                    lower: delta.value,
                    upper: delta.value,
                }
            })?;
            if out == kernel_trail::TightenOutcome::Conflict {
                return Ok(false);
            }
            if out == kernel_trail::TightenOutcome::Tightened {
                st.metrics.tightenings = st.metrics.tightenings.saturating_add(1);
                if st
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
                    .lp
                    .tighten_column(delta.column, delta.side, delta.value)
                    .map_err(branch::BranchError::Session)?;
            }
        } else if !trail::tighten_trail_and_lp(
            st.trail,
            st.lp,
            &mut st.metrics.tightenings,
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

    if !matches!(st.mip.cert.mode, policy::CertifiedMode::Vipr)
        && st.mip.symmetry.enabled.is_on()
        && let Some(sym_prop_local) = st.sym_prop.as_deref_mut()
    {
        let sym_before = clock.spent_sub_ticks();
        let entries_before_sym = st.trail.kernel().len();
        let branch_path = build_symmetry_branch_path(st.node, &st.ctx.problems.kernel_model);
        let sym_out = {
            let mut sframe = clock.push_frame_sub_ticks(sym_cap);
            let out = sym_prop_local.propagate_trail(
                &st.mip.symmetry,
                st.trail.kernel_mut(),
                &branch_path,
                st.nodes_explored,
                None,
                sframe.clock_mut(),
            );
            let _ = sframe.finish();
            out
        };
        st.trail.sync_propagated_entries_with_taint(
            entries_before_sym,
            trail::BoxOrigin::Exact,
            true,
        );
        st.metrics
            .record_phase_elapsed(metrics::Phase::PropagationConflict, sym_before, clock);
        if matches!(sym_out, sym_prop::PropagationOutcome::Infeasible)
            || !trail::sync_trail_entries_to_lp(
                st.trail,
                entries_before_sym,
                st.lp,
                &mut st.metrics.tightenings,
            )?
        {
            return Ok(false);
        }
    }

    if st.mip.kernel.conflict_clauses.is_on()
        && let Some(clauses) = st.clauses.as_deref_mut()
    {
        let clause_before = clock.spent_sub_ticks();
        let entries_before_cl = st.trail.kernel().len();
        let c_out = {
            let mut cframe = clock.push_frame_sub_ticks(clause_cap);
            let out = clauses.propagate(
                st.trail.kernel_mut(),
                st.ctx.objective.active_level,
                Some(&st.node.tree.lineage),
                cframe.clock_mut(),
            );
            let _ = cframe.finish();
            out
        };
        st.trail
            .sync_propagated_entries_from(entries_before_cl, trail::BoxOrigin::Exact);
        st.metrics
            .record_phase_elapsed(metrics::Phase::PropagationConflict, clause_before, clock);

        match c_out {
            conflict::ConflictPropOutcome::Conflict { literals, .. } => {
                // Resolve 1-UIP clause and push into `learned_clauses` for delta sync.
                learn::ConflictAnalyzer::record_conflict(
                    (st.ctx, st.node, st.mip),
                    &literals,
                    st.trail,
                    clauses,
                    learn::ConflictRecordingTargets {
                        metrics: st.metrics,
                        pseudocosts: st.pseudocosts,
                        learned_clauses: st.learned_clauses,
                    },
                    clock,
                );
                return Ok(false);
            }
            conflict::ConflictPropOutcome::Consistent { applied }
                if applied > 0
                    && !trail::sync_trail_entries_to_lp(
                        st.trail,
                        entries_before_cl,
                        st.lp,
                        &mut st.metrics.tightenings,
                    )? =>
            {
                return Ok(false);
            }
            _ => {}
        }
    }

    if !matches!(st.mip.cert.mode, policy::CertifiedMode::Vipr)
        && let Some(incumbent) = st.incumbent_bound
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
                && st.propagator.is_objective_cutoff_clean(
                    st.ctx.objective.active_slot,
                    incumbent,
                    prune_ties,
                )
            {
                break;
            }
            first_round = false;
            let obj_before = obj_loop_frame.clock_mut().spent_sub_ticks();
            let entries_before_obj = st.trail.kernel().len();
            let obj_out = {
                let mut oframe = obj_loop_frame.push_frame_sub_ticks(follow_cap);
                let out = st.propagator.propagate_objective_cutoff(
                    st.ctx.objective.active_slot,
                    incumbent,
                    prune_ties,
                    st.trail.kernel_mut(),
                    oframe.clock_mut(),
                );
                let _ = oframe.finish();
                out
            };
            st.trail
                .sync_propagated_entries_from(entries_before_obj, trail::BoxOrigin::Exact);
            st.metrics.record_phase_elapsed(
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
                        st.trail,
                        entries_before_obj,
                        st.lp,
                        &mut st.metrics.tightenings,
                    )? {
                        return Ok(false);
                    }
                    if obj_loop_frame.is_expired() || !st.propagator.has_pending_work() {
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
            sibling_explored: false,
        });
    }

    path
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};

    use crate::branch::{explain, trail};
    use crate::kernel::{model, trail as kernel_trail};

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

        use crate::branch::{pseudocost, state, store};
        use crate::kernel::{conflict, metrics, propagation};
        use crate::lp_bridge::session;
        use crate::policy;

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
            global_fixings: &[],
            incumbent_bound: None,
            mip,
            trail: &mut tr,
            lp: &mut lp,
            propagator: &mut prop,
            sym_prop: None,
            clauses: Some(&mut clauses),
            metrics: &mut metrics,
            pseudocosts: &mut ps,
            learned_clauses: &mut learned,
            nodes_explored: 5,
        };
        assert!(explain::tighten_and_propagate_node(&mut st, &mut clk).unwrap());
        assert_eq!(st.trail.depth(), 2);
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
}
