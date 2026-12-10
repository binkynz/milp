//! 1-UIP conflict resolution over active [`trail::BranchTrail`] histories, dual-infeasibility
//! nogood extraction, and epoch-barrier learned clause emission.

use std::collections::BTreeSet;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{self, column, objective};
use milp_core::space::{node as space_node, validity};

use crate::branch::{explain, pseudocost, state, store, trail};
use crate::kernel::{conflict, metrics, model, structure, trail as kernel_trail};
use crate::policy;

/// Serialized learned conflict clause emitted by a worker for epoch-barrier delta sync.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LearnedClauseRecord {
    /// Canonical normalized bound disjunction `(x_j >= b)` / `(x_j <= b)`.
    pub literals: Vec<kernel_trail::Literal>,
    /// Literal Block Distance (`>= 1`).
    pub lbd: u16,
    /// Conservative reach/region validity scope guaranteeing soundness across workers.
    pub validity: validity::Validity,
}

impl LearnedClauseRecord {
    /// Creates a normalized [`LearnedClauseRecord`].
    #[must_use]
    pub fn new(
        literals: Vec<kernel_trail::Literal>,
        lbd: u16,
        validity: validity::Validity,
    ) -> Self {
        Self {
            literals: kernel_trail::normalize_disjunction(&literals),
            lbd: lbd.max(1),
            validity,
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
    /// Resolves `conflict_lits` along `trail`, inserts valid clauses into `clauses`, and records
    /// metrics, pseudocost bumps, and exported delta clauses into `targets`.
    pub fn record_conflict(
        spec: (&state::LevelContext, &store::StoredNode, policy::MipPolicy),
        conflict_lits: &[kernel_trail::Literal],
        branch_trail: &trail::BranchTrail,
        clauses: &mut conflict::ConflictStore,
        targets: ConflictRecordingTargets<'_>,
        clock: &mut clock::DetClock,
    ) {
        let l_ctx = build_learn_context(spec.0, spec.1, spec.2);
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

        let learned = store.resolve_1uip(
            initial_conflict,
            km,
            branch_trail.kernel(),
            |col, side, reason| {
                let lit = match side {
                    domain::Side::Lower => {
                        kernel_trail::Literal::lower(col, branch_trail.box_of(col)?.lower.finite()?)
                    }
                    domain::Side::Upper => {
                        kernel_trail::Literal::upper(col, branch_trail.box_of(col)?.upper.finite()?)
                    }
                };
                match explain::explain_trail_bound(km, st, branch_trail, lit, reason) {
                    explain::ExplainOutcome::Antecedent { literals, tainted } => {
                        any_taint |= tainted;
                        Some(literals)
                    }
                    explain::ExplainOutcome::Unexplainable => None,
                }
            },
        );

        let (norm_lits, lbd, backtrack_level) = match learned {
            Some(c) if !c.literals.is_empty() && c.literals.len() <= ctx.max_clause_len => {
                (c.literals, c.lbd, c.backtrack_level)
            }
            _ => {
                let norm = kernel_trail::normalize_disjunction(initial_conflict);
                if norm.is_empty() || norm.len() > ctx.max_clause_len {
                    return LearnSummary::default();
                }
                (norm, 1, branch_trail.depth())
            }
        };

        let mut bumped_cols: BTreeSet<column::Id> = BTreeSet::new();
        for &lit in &norm_lits {
            bumped_cols.insert(lit.column);
            if branch_trail.is_sym_tainted(lit.column, lit.side.other()) {
                any_taint = true;
            }
        }
        let conflict_columns: Vec<column::Id> = bumped_cols.into_iter().collect();

        // Symmetry-tainted derivations remain valid only inside the active node's subtree.
        let clause_validity = if any_taint {
            validity::Validity::below(ctx.node_id)
        } else {
            ctx.base_validity
        };

        let is_certified = matches!(ctx.certified, policy::CertifiedMode::Vipr);
        let mut clause_id = None;
        let mut delta_clause = None;
        if !is_certified && ctx.clauses_enabled.is_on() {
            clause_id = store.insert_with_lbd(
                &norm_lits,
                clause_validity,
                lbd,
                ctx.active_level,
                ctx.lineage,
                clock,
            );
            let record = LearnedClauseRecord::new(norm_lits, lbd, clause_validity);
            if clause_validity.region() == validity::Region::Global {
                pending_delta_clauses.push(record.clone());
            }
            delta_clause = Some(record);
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
        if matches!(ctx.certified, policy::CertifiedMode::Vipr)
            || !ctx.clauses_enabled.is_on()
            || ctx.max_clause_len == 0
        {
            return LearnSummary::default();
        }
        let mut lits = Vec::new();
        let mut any_taint = false;

        for entry in branch_trail.kernel().entries() {
            if !matches!(entry.reason, kernel_trail::TrailReason::Decision) {
                continue;
            }
            let Some(col_spec) = prob.columns().get(entry.column) else {
                continue;
            };
            if col_spec.integrality() != column::Integrality::Integer {
                continue;
            }
            if branch_trail.origin_of(entry.column, entry.side) == trail::BoxOrigin::Steered {
                return LearnSummary::default();
            }
            any_taint |= branch_trail.is_sym_tainted(entry.column, entry.side);
            let decision_lit = kernel_trail::Literal::new(entry.column, entry.side, entry.applied);
            if let Some(neg) = decision_lit.negated_integer(ctx.kernel_model.columns()) {
                lits.push(neg);
            } else {
                return LearnSummary::default();
            }
        }

        let norm = kernel_trail::normalize_disjunction(&lits);
        if norm.is_empty() || norm.len() > ctx.max_clause_len {
            return LearnSummary::default();
        }

        let clause_validity = if any_taint {
            validity::Validity::below(ctx.node_id)
        } else {
            ctx.base_validity
        };
        let conflict_columns = norm
            .iter()
            .map(|l| l.column)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let lbd = u16::try_from(norm.len().clamp(1, usize::from(u16::MAX))).unwrap_or(u16::MAX);
        let clause_id = store.insert_with_lbd(
            &norm,
            clause_validity,
            lbd,
            ctx.active_level,
            ctx.lineage,
            clock,
        );
        let record = LearnedClauseRecord::new(norm, lbd, clause_validity);
        if clause_validity.region() == validity::Region::Global {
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
            if !rec.validity.reach().holds_at(active_level) {
                continue;
            }
            if store
                .insert_with_lbd(
                    &rec.literals,
                    rec.validity,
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

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, objective};
    use milp_core::space::node as space_node;

    use crate::branch::{learn, trail};
    use crate::kernel::{conflict, model, structure, trail as kernel_trail};
    use crate::policy;

    #[test]
    fn resolves_1uip_and_exports_learned_clause_into_pending_delta_sync() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut store = conflict::ConflictStore::with_limits(64, 16);
        let level0 = objective::LevelId::new(0);
        let global = structure::global_validity();
        let mut tr = trail::BranchTrail::from_model(&km, global);

        // Clause C1: (x1 <= 0 OR x2 >= 1); Clause C2: (x1 <= 0 OR x3 >= 1)
        let c1_id = store
            .insert_with_lbd(
                &[
                    kernel_trail::Literal::upper(x1, 0),
                    kernel_trail::Literal::lower(x2, 1),
                ],
                global,
                1,
                level0,
                None,
                &mut clk,
            )
            .unwrap();
        let c2_id = store
            .insert_with_lbd(
                &[
                    kernel_trail::Literal::upper(x1, 0),
                    kernel_trail::Literal::lower(x3, 1),
                ],
                global,
                1,
                level0,
                None,
                &mut clk,
            )
            .unwrap();

        // Depth 1: x0 == 1. Depth 2: x1 == 1 -> propagates x2 >= 1 (C1) and x3 >= 1 (C2).
        let _ = tr
            .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr
            .push_decision(kernel_trail::Literal::lower(x1, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr
            .tighten(
                x2,
                domain::Side::Lower,
                1,
                kernel_trail::TrailReason::Clause { id: c1_id },
                trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();
        let _ = tr
            .tighten(
                x3,
                domain::Side::Lower,
                1,
                kernel_trail::TrailReason::Clause { id: c2_id },
                trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();

        // Initial conflict has TWO depth-2 literals: (x0 <= 0 OR x2 <= 0 OR x3 <= 0).
        // 1-UIP resolution resolves out x3 and x2 back to single UIP x1: (x0 <= 0 OR x1 <= 0).
        let node_id = space_node::NodeId::new(0, 1);
        let lin = space_node::Lineage::root(node_id);
        let mut pending_clauses = Vec::new();
        let summary = learn::ConflictAnalyzer::analyze_and_export(
            learn::LearnContext {
                kernel_model: &km,
                structure: Some(&st),
                active_level: level0,
                base_validity: global,
                lineage: Some(&lin),
                node_id,
                certified: policy::CertifiedMode::default(),
                clauses_enabled: policy::Switch::On,
                max_clause_len: 16,
            },
            &[
                kernel_trail::Literal::upper(x0, 0),
                kernel_trail::Literal::upper(x2, 0),
                kernel_trail::Literal::upper(x3, 0),
            ],
            &tr,
            &mut store,
            &mut pending_clauses,
            &mut clk,
        );

        assert!(summary.clause_id.is_some());
        assert_eq!(pending_clauses.len(), 1);
        let exported = pending_clauses.first().unwrap();
        assert_eq!(
            exported.literals,
            vec![
                kernel_trail::Literal::upper(x0, 0),
                kernel_trail::Literal::upper(x1, 0),
            ]
        );
        assert_eq!(exported.validity, global);

        // Delta-sync replay onto a peer worker's empty store succeeds identically.
        let mut peer_store = conflict::ConflictStore::with_limits(64, 16);
        let imported = learn::ConflictAnalyzer::apply_epoch_clauses(
            &mut peer_store,
            &pending_clauses,
            level0,
            None,
            &mut clk,
        );
        assert_eq!(imported, 1);

        let mut peer_tr = kernel_trail::Trail::from_model(&km);
        let _ = peer_tr
            .push_decision(kernel_trail::Literal::lower(x0, 1))
            .unwrap();
        let prop = peer_store.propagate(&mut peer_tr, level0, None, &mut clk);
        assert_eq!(
            prop,
            conflict::ConflictPropOutcome::Consistent { applied: 1 }
        );
        assert_eq!(peer_tr.box_of(x1).unwrap().fixed_value(), Some(0));

        // Certified VIPR mode must NOT emit standalone non-derived conflict clauses.
        let mut vipr_pending = Vec::new();
        let vipr_sum = learn::ConflictAnalyzer::learn_from_infeasible_trail(
            learn::LearnContext {
                kernel_model: &km,
                structure: Some(&st),
                active_level: level0,
                base_validity: global,
                lineage: Some(&lin),
                node_id,
                certified: policy::CertifiedMode::Vipr,
                clauses_enabled: policy::Switch::On,
                max_clause_len: 16,
            },
            &prob,
            &tr,
            &mut store,
            &mut vipr_pending,
            &mut clk,
        );
        assert!(vipr_sum.clause_id.is_none());
        assert!(vipr_pending.is_empty());

        let _ = column::Integrality::Integer;
    }
}
