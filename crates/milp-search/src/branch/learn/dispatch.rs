//! Conflict-recording entry points translating propagation and clause conflicts into scoped
//! 1-UIP learning calls without widening local or tainted premises.

use milp_core::clock;
use milp_core::space::validity;
use milp_model::kernel::{conflict, trail as kernel_trail};
use milp_model::policy;

use super::{
    ConflictAnalyzer, ConflictRecordingTargets, apply_learn_summary, build_learn_context,
    join_validity,
};
use crate::branch::{state, store, trail};

impl ConflictAnalyzer {
    /// Resolves `conflict_lits` along `trail`, inserts valid clauses into `clauses`, and records
    /// metrics, pseudocost bumps, and exported delta clauses into `targets`.
    #[expect(dead_code, reason = "retained conflict analyzer entry point")]
    pub fn record_conflict(
        spec: (&state::LevelContext, &store::StoredNode, policy::MipPolicy),
        conflict_lits: &[kernel_trail::Literal],
        branch_trail: &trail::BranchTrail,
        clauses: &mut conflict::ConflictStore,
        targets: ConflictRecordingTargets<'_>,
        clock: &mut clock::DetClock,
    ) {
        Self::record_conflict_with_scope(
            spec,
            conflict_lits,
            None,
            branch_trail,
            clauses,
            targets,
            clock,
        );
    }

    /// Resolves `conflict_lits` after narrowing `base_validity` by `scope_validity` (when `Some`),
    /// dropping the nogood silently if the scopes are incompatible along the node lineage.
    pub(crate) fn record_conflict_with_scope(
        spec: (&state::LevelContext, &store::StoredNode, policy::MipPolicy),
        conflict_lits: &[kernel_trail::Literal],
        scope_validity: Option<validity::Validity>,
        branch_trail: &trail::BranchTrail,
        clauses: &mut conflict::ConflictStore,
        targets: ConflictRecordingTargets<'_>,
        clock: &mut clock::DetClock,
    ) {
        let mut l_ctx = build_learn_context(spec.0, spec.1, spec.2);
        if let Some(scope) = scope_validity {
            let Some(joined) = join_validity(l_ctx.base_validity, scope, l_ctx.lineage) else {
                return;
            };
            l_ctx.base_validity = joined;
        }
        let sym = Self::analyze_and_export(
            l_ctx,
            conflict_lits,
            branch_trail,
            clauses,
            targets.learned_clauses,
            clock,
        );
        apply_learn_summary(targets.metrics, targets.pseudocosts, sym);
    }
}
