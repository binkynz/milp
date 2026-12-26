//! Node-level bound delta application, kernel propagation, symmetry pruning, conflict-clause
//! propagation, and objective-cutoff fixpoint execution.

use milp_core::clock;
use milp_core::domain;
use milp_core::invariant;
use milp_core::problem::objective;
use milp_core::space::validity;
use milp_exact::number;
use milp_model::kernel::{
    cert_policy, conflict, metrics, model, propagation, trail as kernel_trail,
};
use milp_simplex::bound;
use milp_sym::propagate as sym_prop;

use crate::branch::{self, learn, state, store, trail};

/// Mutable worker handles borrowed during initial node tightening and propagation.
#[non_exhaustive]
pub struct PropagateNodeState<'a> {
    /// Active level context and structure tables.
    pub ctx: &'a state::LevelContext,
    /// Active search node record.
    pub node: &'a store::StoredNode,
    /// Active bounds, global fixings, policy, and explored node counter.
    pub bounds: super::PropagateBounds<'a>,
    /// Mutable trail, LP session, and propagators updated in place.
    pub engine: super::PropagateEngine<'a>,
    /// Mutable metrics, pseudocost, and learned-clause sinks.
    pub output: super::PropagateOutput<'a>,
}

pub(super) fn propagation_work_units(depth: u32) -> (u64, u64, u64) {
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

    match outcome {
        propagation::PropagateOutcome::Consistent { .. }
        | propagation::PropagateOutcome::BudgetExpired { .. } => {}
        propagation::PropagateOutcome::Invariant(err) => {
            return Err(branch::BranchError::Invariant(err));
        }
        propagation::PropagateOutcome::Conflict {
            constraint,
            witness,
        } => {
            let learn_before = clock.spent_sub_ticks();
            if let Some(clauses) = st.engine.clauses.as_deref_mut()
                && let Some((conf_lits, tainted)) = super::explain_propagation_conflict(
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
                match st
                    .engine
                    .lp
                    .tighten_column(delta.column, delta.side, delta.value)
                    .map_err(branch::BranchError::Session)?
                {
                    bound::Tightened::Applied | bound::Tightened::Unchanged => {}
                    bound::Tightened::Empty => {
                        return Err(branch::BranchError::Invariant(invariant::Error::new(
                            &"branch::explain::propagate::lp_box_desync",
                        )));
                    }
                }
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
        && !run_symmetry_pass(st, sym_cap, clock)?
    {
        return Ok(false);
    }

    if st.bounds.mip.kernel.conflict_clauses.is_on() && !run_clause_pass(st, clause_cap, clock)? {
        return Ok(false);
    }

    if !cert_policy::CertificationPolicy::from_policy(st.bounds.mip.cert).emit_vipr_certificate
        && let Some(incumbent) = st.bounds.incumbent_bound
    {
        let follow_cap = clock::DetClock::work_units_to_sub_ticks((prop_wu / 2).max(8));
        return run_objective_cutoff_passes(st, incumbent, follow_cap, clock);
    }

    Ok(true)
}

/// Propagates orbital fixings when the worker carries a symmetry propagator, returning `false`
/// when the node is infeasible.
fn run_symmetry_pass(
    st: &mut PropagateNodeState<'_>,
    cap_sub_ticks: u64,
    clock: &mut clock::DetClock,
) -> Result<bool, branch::BranchError> {
    let Some(sym_prop_local) = st.engine.sym_prop.as_deref_mut() else {
        return Ok(true);
    };
    let sym_before = clock.spent_sub_ticks();
    let entries_before_sym = st.engine.trail.kernel().len();
    let branch_path = build_symmetry_branch_path(st.node, &st.ctx.problems.kernel_model);
    let sym_out = {
        let mut sframe = clock.push_frame_sub_ticks(cap_sub_ticks);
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
    let sym_infeasible = settle_symmetry_outcome(sym_out)?;
    st.engine.trail.sync_propagated_entries_with_taint(
        entries_before_sym,
        trail::BoxOrigin::Exact,
        true,
    );
    st.output
        .metrics
        .record_phase_elapsed(metrics::Phase::PropagationConflict, sym_before, clock);

    Ok(!sym_infeasible
        && trail::sync_trail_entries_to_lp(
            st.engine.trail,
            entries_before_sym,
            st.engine.lp,
            &mut st.output.metrics.tightenings,
        )?)
}

/// Propagates learned clauses when the worker carries a store, learning from any conflict and
/// returning `false` when the node is infeasible.
fn run_clause_pass(
    st: &mut PropagateNodeState<'_>,
    cap_sub_ticks: u64,
    clock: &mut clock::DetClock,
) -> Result<bool, branch::BranchError> {
    let Some(clauses) = st.engine.clauses.as_deref_mut() else {
        return Ok(true);
    };
    let clause_before = clock.spent_sub_ticks();
    let entries_before_cl = st.engine.trail.kernel().len();
    let c_out = {
        let mut cframe = clock.push_frame_sub_ticks(cap_sub_ticks);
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
            Ok(false)
        }
        conflict::ConflictPropOutcome::Consistent { applied } if applied > 0 => {
            trail::sync_trail_entries_to_lp(
                st.engine.trail,
                entries_before_cl,
                st.engine.lp,
                &mut st.output.metrics.tightenings,
            )
        }
        conflict::ConflictPropOutcome::Invariant(err) => Err(branch::BranchError::Invariant(err)),
        conflict::ConflictPropOutcome::Consistent { .. }
        | conflict::ConflictPropOutcome::BudgetExpired { .. } => Ok(true),
        _ => Ok(true),
    }
}

/// Alternates objective-cutoff and kernel propagation to a fixpoint or four `follow_cap`s of
/// work, returning `false` when the node is infeasible.
fn run_objective_cutoff_passes(
    st: &mut PropagateNodeState<'_>,
    incumbent: &number::Rational,
    follow_cap: u64,
    clock: &mut clock::DetClock,
) -> Result<bool, branch::BranchError> {
    let prune_ties = st.ctx.objective.position == objective::Position::Last
        && st.ctx.problems.problem.tie().entries().is_empty()
        && st.bounds.incumbent_rank.is_none();
    let mut obj_loop_frame = clock.push_frame_sub_ticks(follow_cap.saturating_mul(4));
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

        let applied = match obj_out {
            propagation::PropagateOutcome::Invariant(err) => {
                return Err(branch::BranchError::Invariant(err));
            }
            propagation::PropagateOutcome::Conflict { .. } => return Ok(false),
            propagation::PropagateOutcome::Consistent { applied }
            | propagation::PropagateOutcome::BudgetExpired { applied } => applied,
        };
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
    let _ = obj_loop_frame.finish();

    Ok(true)
}

fn settle_symmetry_outcome(
    sym_out: sym_prop::PropagationOutcome,
) -> Result<bool, branch::BranchError> {
    match sym_out {
        sym_prop::PropagationOutcome::Invariant(err) => Err(branch::BranchError::Invariant(err)),
        sym_prop::PropagationOutcome::Infeasible => Ok(true),
        sym_prop::PropagationOutcome::Disabled
        | sym_prop::PropagationOutcome::SkippedGateOrCooldown
        | sym_prop::PropagationOutcome::Propagated { .. }
        | sym_prop::PropagationOutcome::Stopped { .. } => Ok(false),
        _ => Err(branch::BranchError::Invariant(invariant::Error::new(
            &"branch::explain::propagate::settle_symmetry_outcome",
        ))),
    }
}

pub(super) fn build_symmetry_branch_path(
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
        path.push(sym_prop::BranchDecision {
            column: delta.column,
            branched_val,
            sibling_explored: delta.sibling_explored,
        });
    }

    path
}

#[cfg(test)]
mod tests {
    use milp_core::invariant;
    use milp_sym::propagate as sym_prop;

    use crate::branch;

    #[test]
    fn settle_symmetry_outcome_propagates_invariant_error_and_distinguishes_infeasible() {
        let site = &"milp_sym::propagate::propagate_trail::lower";
        let inv_err = invariant::Error::new(site);
        let res = super::settle_symmetry_outcome(sym_prop::PropagationOutcome::Invariant(inv_err));
        assert!(matches!(
            res,
            Err(branch::BranchError::Invariant(err)) if err.at() == *site
        ));
        assert!(super::settle_symmetry_outcome(sym_prop::PropagationOutcome::Infeasible).unwrap());
        let fixings = Vec::new;
        for open in [
            sym_prop::PropagationOutcome::Disabled,
            sym_prop::PropagationOutcome::SkippedGateOrCooldown,
            sym_prop::PropagationOutcome::Propagated {
                fixings: fixings(),
                orbital_status: sym_prop::OrbitalStatus::Ran,
            },
            sym_prop::PropagationOutcome::Stopped { fixings: fixings() },
        ] {
            assert_eq!(super::settle_symmetry_outcome(open), Ok(false));
        }
    }
}
