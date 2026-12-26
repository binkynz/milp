//! 1-UIP conflict resolution over active [`trail::BranchTrail`] histories, dual-infeasibility
//! nogood extraction, and epoch-barrier learned clause emission.

use milp_core::clock;
use milp_core::problem::{self, column, objective};
use milp_core::space::{node as space_node, validity};
use milp_core::util;
use milp_model::kernel::{cert_policy, conflict, metrics, model, structure, trail as kernel_trail};
use milp_model::lp_bridge::session;
use milp_model::policy;

use crate::branch::{explain, pseudocost, state, store, trail, validity_guard};

mod dispatch;
mod farkas;
mod farkas_extract;

/// Serialized learned conflict clause emitted by a worker for epoch-barrier delta sync.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LearnedClauseRecord {
    /// Canonical normalized bound disjunction `(x_j >= b)` / `(x_j <= b)`.
    pub literals: Vec<kernel_trail::Literal>,
    /// Literal Block Distance (`>= 1`).
    pub lbd: u16,
    /// Conservative scope and symmetry taint guaranteeing soundness across workers.
    pub guard: validity::ValidityGuard,
}

impl LearnedClauseRecord {
    /// Creates a normalized [`LearnedClauseRecord`].
    #[must_use]
    pub fn new(
        literals: Vec<kernel_trail::Literal>,
        lbd: u16,
        guard: validity::ValidityGuard,
    ) -> Self {
        Self {
            literals: kernel_trail::normalize_disjunction(&literals),
            lbd: lbd.max(1),
            guard,
        }
    }
}

/// Summary of conflict learning returned to a worker step for metrics and branching bumps.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LearnSummary {
    /// Newly resolved 1-UIP clause eligible for delta synchronization when non-certified.
    pub delta_clause: Option<LearnedClauseRecord>,
    /// Conflict clause identifier inserted into the local store, if accepted.
    pub clause_id: Option<kernel_trail::ClauseId>,
    /// Columns whose conflict/VSIDS score should receive an activity bump.
    pub conflict_columns: Vec<column::Id>,
    /// Backtrack assertion depth (`0` if root unit/global).
    pub backtrack_level: u32,
}

/// Immutable problem/scope inputs bundled for conflict learning to keep call sites concise.
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct LearnContext<'a> {
    /// Canonical kernel model.
    pub kernel_model: &'a model::Model,
    /// Extracted structure tables for implication/clique resolution.
    pub structure: Option<&'a structure::Structure>,
    /// Active objective level for cutoff scoping.
    pub active_level: objective::LevelId,
    /// Base validity scope at the active level.
    pub base_validity: validity::Validity,
    /// Current search node lineage for subtree-local clauses.
    pub lineage: Option<&'a space_node::Lineage>,
    /// Active node identifier (used for node-local fallback scope).
    pub node_id: space_node::NodeId,
    /// Certification mode (`Vipr` disables non-derived standalone conflict clauses).
    pub certified: policy::CertifiedMode,
    /// Whether conflict-clause learning and delta sync export are enabled.
    pub clauses_enabled: policy::Switch,
    /// Maximum literal width permitted for learned clauses.
    pub max_clause_len: usize,
}

/// Outputs recorded cleanly into worker metrics, pseudocost conflict bumps, and delta clauses.
#[non_exhaustive]
pub struct ConflictRecordingTargets<'a> {
    /// Metrics accumulator receiving clause count bumps.
    pub metrics: &'a mut metrics::MetricsDelta,
    /// Pseudocost conflict-bump accumulator.
    pub pseudocosts: &'a mut pseudocost::PendingPseudocostUpdates,
    /// Epoch-barrier learned clause queue.
    pub learned_clauses: &'a mut Vec<LearnedClauseRecord>,
}

/// Conflict-clause analyzer performing 1-UIP resolution, validity scoping, local insertion,
/// and deterministic emission into `pending_delta_clauses`.
pub struct ConflictAnalyzer;

impl ConflictAnalyzer {
    /// Synthesizes and records a nogood clause when dual LP relaxation proves infeasible on `trail`.
    pub fn record_infeasible_trail(
        spec: (&state::LevelContext, &store::StoredNode, policy::MipPolicy),
        branch_trail: &trail::BranchTrail,
        clauses: &mut conflict::ConflictStore,
        targets: ConflictRecordingTargets<'_>,
        clock: &mut clock::DetClock,
    ) {
        let l_ctx = build_learn_context(spec.0, spec.1, spec.2);
        let sym = Self::learn_from_infeasible_trail(
            l_ctx,
            &spec.0.problems.problem,
            branch_trail,
            clauses,
            targets.learned_clauses,
            clock,
        );
        apply_learn_summary(targets.metrics, targets.pseudocosts, sym);
    }

    /// Extracts a tight learned conflict clause and targeted VSIDS bumps from a verified
    /// LP Farkas ray, falling back to [`Self::record_infeasible_trail`] only if `farkas_ray` is
    /// `None` or uninformative.
    pub(crate) fn record_farkas_infeasible(
        spec: (&state::LevelContext, &store::StoredNode, policy::MipPolicy),
        farkas_ray: Option<&session::FarkasRay>,
        branch_trail: &trail::BranchTrail,
        clauses: &mut conflict::ConflictStore,
        targets: ConflictRecordingTargets<'_>,
        clock: &mut clock::DetClock,
    ) {
        let mut l_ctx = build_learn_context(spec.0, spec.1, spec.2);
        if let Some(ray) = farkas_ray
            && let Some(analysis) = farkas::extract_farkas_conflict(
                l_ctx,
                spec.0.objective.position,
                ray,
                branch_trail,
                clauses,
                clock,
            )
        {
            if !analysis.initial_literals.is_empty() {
                l_ctx.base_validity = analysis.validity;
                let mut sym = Self::analyze_and_export(
                    l_ctx,
                    &analysis.initial_literals,
                    branch_trail,
                    clauses,
                    targets.learned_clauses,
                    clock,
                );
                sym.conflict_columns.extend(analysis.support_columns);
                sym.conflict_columns.sort_unstable();
                sym.conflict_columns.dedup();
                apply_learn_summary(targets.metrics, targets.pseudocosts, sym);
                return;
            }
            if !analysis.support_columns.is_empty() {
                let mut sym = Self::learn_from_infeasible_trail(
                    l_ctx,
                    &spec.0.problems.problem,
                    branch_trail,
                    clauses,
                    targets.learned_clauses,
                    clock,
                );
                sym.conflict_columns.extend(analysis.support_columns);
                sym.conflict_columns.sort_unstable();
                sym.conflict_columns.dedup();
                apply_learn_summary(targets.metrics, targets.pseudocosts, sym);
                return;
            }
        }

        Self::record_infeasible_trail(spec, branch_trail, clauses, targets, clock);
    }

    /// Analyzes a falsified clause or constraint conflict using 1-UIP resolution along
    /// `branch_trail`, inserts valid clauses into `store`, and pushes newly learned clauses
    /// into `pending_delta_clauses` for epoch-barrier synchronization.
    pub fn analyze_and_export(
        ctx: LearnContext<'_>,
        initial_conflict: &[kernel_trail::Literal],
        branch_trail: &trail::BranchTrail,
        store: &mut conflict::ConflictStore,
        pending_delta_clauses: &mut Vec<LearnedClauseRecord>,
        clock: &mut clock::DetClock,
    ) -> LearnSummary {
        if initial_conflict.is_empty() {
            return LearnSummary::default();
        }
        let mut any_taint = false;
        let km = ctx.kernel_model;
        let st = ctx.structure;

        let mut resolve_ops = 0_u64;
        let learned = store.resolve_1uip(
            initial_conflict,
            km,
            branch_trail.kernel(),
            |col, side, applied, reason| {
                let lit = kernel_trail::Literal::new(col, side, applied);
                match explain::explain_trail_bound(km, st, branch_trail, lit, reason) {
                    explain::ExplainOutcome::Antecedent { literals, tainted } => {
                        any_taint |= tainted;
                        Some(literals)
                    }
                    explain::ExplainOutcome::Unexplainable => None,
                }
            },
            &mut resolve_ops,
        );
        // Charge the 1-UIP walk (trail entries visited, literals merged and re-depthed) at the
        // resolution itself, so rejected or uninserted clauses still pay for their analysis.
        clock.record(clock::CounterFamily::Propagation, resolve_ops);

        let (norm_lits, lbd, backtrack_level, resolved_clauses) = match learned {
            Some(c) if !c.literals.is_empty() && c.literals.len() <= ctx.max_clause_len => {
                (c.literals, c.lbd, c.backtrack_level, c.resolved_clauses)
            }
            _ => {
                clock.record(
                    clock::CounterFamily::Propagation,
                    util::sat_u64(initial_conflict.len()),
                );
                let norm = kernel_trail::normalize_disjunction(initial_conflict);
                if norm.is_empty() || norm.len() > ctx.max_clause_len {
                    return LearnSummary::default();
                }
                (norm, 1, branch_trail.depth(), Vec::new())
            }
        };

        let mut conflict_columns: Vec<column::Id> = Vec::with_capacity(norm_lits.len());
        for &lit in &norm_lits {
            conflict_columns.push(lit.column);
            if branch_trail.is_sym_tainted(lit.column, lit.side.other()) {
                any_taint = true;
            }
        }
        conflict_columns.sort_unstable();
        conflict_columns.dedup();

        // Compose validity from resolved premise clauses and symmetry taint before storing/exporting.
        let base = validity::ValidityGuard::from_authorized(ctx.base_validity, any_taint);
        let clause_guard = resolved_clauses
            .into_iter()
            .try_fold(base, |guard, cid| {
                let premise =
                    validity::ValidityGuard::from_authorized(store.clause_validity(cid)?, false);
                guard.join(premise, ctx.lineage)
            })
            .and_then(|guard| confine_taint(guard, &ctx));

        let is_certified =
            cert_policy::CertificationPolicy::from_mode(ctx.certified).emit_vipr_certificate;
        let (mut clause_id, mut delta_clause) = (None, None);
        if let Some(guard) = clause_guard
            && !is_certified
            && ctx.clauses_enabled.is_on()
        {
            clause_id =
                store.insert_with_lbd(&norm_lits, guard, lbd, ctx.active_level, ctx.lineage, clock);
            let record = LearnedClauseRecord::new(norm_lits, lbd, guard);
            if guard.can_emit_globally() {
                pending_delta_clauses.push(record.clone());
            }
            delta_clause = Some(record);
        } else {
            // No insertion charge follows: pay for the per-literal taint and column sweep here.
            clock.record(
                clock::CounterFamily::Propagation,
                util::sat_u64(norm_lits.len()),
            );
        }

        LearnSummary {
            delta_clause,
            clause_id,
            conflict_columns,
            backtrack_level,
        }
    }

    /// Synthesizes a valid conflict nogood from active non-tainted integer branching/fixing
    /// decisions along `branch_trail` when an LP solve proves dual infeasible (or cutoff),
    /// inserting and exporting it into `pending_delta_clauses`.
    pub fn learn_from_infeasible_trail(
        ctx: LearnContext<'_>,
        prob: &problem::Problem,
        branch_trail: &trail::BranchTrail,
        store: &mut conflict::ConflictStore,
        pending_delta_clauses: &mut Vec<LearnedClauseRecord>,
        clock: &mut clock::DetClock,
    ) -> LearnSummary {
        if cert_policy::CertificationPolicy::from_mode(ctx.certified).emit_vipr_certificate
            || !ctx.clauses_enabled.is_on()
            || ctx.max_clause_len == 0
        {
            return LearnSummary::default();
        }
        let (mut lits, mut any_taint, mut visited, mut aborted) = (Vec::new(), false, 0_u64, false);
        let mut clause_validity = ctx.base_validity;

        for entry in branch_trail.kernel().entries() {
            visited = visited.saturating_add(1);
            if branch_trail.origin_of(entry.column, entry.side) == trail::BoxOrigin::Steered {
                aborted = true;
                break;
            }
            any_taint |= branch_trail.is_sym_tainted(entry.column, entry.side);
            let Ok(narrowed) = validity_guard::trail_entry_validity(
                ctx.kernel_model,
                ctx.structure,
                branch_trail,
                store,
                ctx.base_validity,
                ctx.active_level,
                entry,
            ) else {
                aborted = true;
                break;
            };
            match narrowed {
                Some(v) if !validity_guard::is_global_all_levels(v) => {
                    let Some(j) = join_validity(clause_validity, v, ctx.lineage) else {
                        aborted = true;
                        break;
                    };
                    clause_validity = j;
                }
                None => any_taint = true,
                _ => {}
            }
            if !matches!(entry.reason, kernel_trail::TrailReason::Decision) {
                continue;
            }
            let Some(col_spec) = prob.columns().get(entry.column) else {
                aborted = true;
                break;
            };
            if col_spec.integrality() != column::Integrality::Integer {
                aborted = true;
                break;
            }
            let decision_lit = kernel_trail::Literal::new(entry.column, entry.side, entry.applied);
            if let Some(neg) = decision_lit.negated_integer(ctx.kernel_model.columns()) {
                lits.push(neg);
            } else {
                aborted = true;
                break;
            }
        }
        // Every trail entry inspected (origin, taint and clause-validity lookups) is charged,
        // including sweeps that abort without producing a nogood.
        clock.record(clock::CounterFamily::Propagation, visited);
        if aborted {
            return LearnSummary::default();
        }

        let norm = kernel_trail::normalize_disjunction(&lits);
        if norm.is_empty() || norm.len() > ctx.max_clause_len {
            return LearnSummary::default();
        }

        let guard = validity::ValidityGuard::from_authorized(clause_validity, any_taint);
        let Some(guard) = confine_taint(guard, &ctx) else {
            return LearnSummary::default();
        };
        let mut conflict_columns: Vec<column::Id> = norm.iter().map(|l| l.column).collect();
        conflict_columns.sort_unstable();
        conflict_columns.dedup();
        let lbd = u16::try_from(norm.len().clamp(1, usize::from(u16::MAX))).unwrap_or(u16::MAX);
        let clause_id =
            store.insert_with_lbd(&norm, guard, lbd, ctx.active_level, ctx.lineage, clock);
        let record = LearnedClauseRecord::new(norm, lbd, guard);
        if guard.can_emit_globally() {
            pending_delta_clauses.push(record.clone());
        }

        LearnSummary {
            delta_clause: Some(record),
            clause_id,
            conflict_columns,
            backtrack_level: 0,
        }
    }

    /// Merges synchronized global clauses from an epoch barrier into a worker's local
    /// [`conflict::ConflictStore`], skipping already-expired level scopes.
    pub fn apply_epoch_clauses(
        store: &mut conflict::ConflictStore,
        incoming: &[LearnedClauseRecord],
        active_level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> usize {
        let mut applied = 0_usize;
        for rec in incoming {
            if !rec.guard.validity().reach().holds_at(active_level) {
                continue;
            }
            if store
                .insert_with_lbd(
                    &rec.literals,
                    rec.guard,
                    rec.lbd,
                    active_level,
                    lineage,
                    clock,
                )
                .is_some()
            {
                applied = applied.saturating_add(1);
            }
        }

        applied
    }
}

/// Restricts a symmetry-tainted clause to the current node, where its premises were derived.
fn confine_taint(
    guard: validity::ValidityGuard,
    ctx: &LearnContext<'_>,
) -> Option<validity::ValidityGuard> {
    if guard.is_sym_tainted() {
        guard.mark_node_local(ctx.node_id, ctx.lineage)
    } else {
        Some(guard)
    }
}

fn build_learn_context<'a>(
    ctx: &'a state::LevelContext,
    node: &'a store::StoredNode,
    mip: policy::MipPolicy,
) -> LearnContext<'a> {
    LearnContext {
        kernel_model: &ctx.problems.kernel_model,
        structure: Some(&ctx.problems.structure),
        active_level: ctx.objective.active_level,
        base_validity: ctx.objective.base_validity,
        lineage: Some(&node.tree.lineage),
        node_id: node.id,
        certified: mip.cert.mode,
        clauses_enabled: mip.kernel.conflict_clauses,
        max_clause_len: mip.kernel.max_clause_width.as_usize(),
    }
}

fn apply_learn_summary(
    metrics_delta: &mut metrics::MetricsDelta,
    pseudocosts: &mut pseudocost::PendingPseudocostUpdates,
    sym: LearnSummary,
) {
    if sym.clause_id.is_some() || sym.delta_clause.is_some() {
        metrics_delta.clauses_learned = metrics_delta.clauses_learned.saturating_add(1);
    }
    for col in sym.conflict_columns {
        pseudocosts.conflict_bumps.push((col, 1.0));
    }
}

fn join_validity(
    lhs: validity::Validity,
    rhs: validity::Validity,
    lineage: Option<&space_node::Lineage>,
) -> Option<validity::Validity> {
    validity_guard::join_validity(lhs, rhs, lineage)
}

#[cfg(test)]
mod tests;
